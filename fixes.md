# Fixes Plan for Contrastive Learning Improvements

## Overview
This document outlines the implementation plan for four improvements to the contrastive learning pipeline:
1. Make `projection_dim` configurable
2. Handle same-molecule spectra for Barlow Twins (avoid pushing them apart)
3. Add flexibility to NT-Xent positive pair selection (jitter, same-molecule, or both)
4. Complete SSL disable option (save memory and compute)

---

## 1. Add `projection_dim` to ModelConfig

### Current State
- `projection_dim` is hardcoded to 128 in multiple locations:
  - `src/model/stage1_model.py:16`
  - `src/training/stage1_module.py:159`
  - `src/training/trainer.py:475,489`

### Implementation Steps

#### Step 1.1: Add field to ModelConfig
**File:** `src/config.py`
- Add `projection_dim: int = 128` to `ModelConfig` dataclass after `head_use_layer_norm: bool = True` (around line 75)

#### Step 1.2: Update Stage1LitModule
**File:** `src/training/stage1_module.py`
- Remove the hardcoded `projection_dim: int = 128` parameter from `__init__` signature (line 159)
- Pass `model_config.projection_dim` when initializing `SpectralFingerprintRegressor` (line 173)

#### Step 1.3: Update Trainer
**File:** `src/training/trainer.py`
- Remove hardcoded `projection_dim=128` in both places (lines 475, 489)
- The model will use the value from `model_config`

#### Step 1.4: Update config files
- Check `configs/` directory for any files that might need the new field added
- Default value of 128 maintains backward compatibility

---

## 2. Handle Same-Molecule Spectra for Barlow Twins

### Problem
Barlow Twins loss pushes representations apart to decorrelate off-diagonal elements. When same-molecule spectra (different collision energies) appear in the same batch, they are treated as negatives and pushed apart, which is counterproductive.

### Proposed Solution: Batch Filtering
**Approach:** Ensure no two spectra from the same molecule appear in the same batch.

#### Step 2.1: Create batch filtering utility
**New File:** `src/data/batch_utils.py`

```python
def create_molecule_exclusive_batch(
    dataset: Dataset, 
    batch_size: int,
    mol_label_col: str = 'mol_label'
) -> List[List[int]]:
    """
    Creates batch indices ensuring no duplicate molecules per batch.
    
    Returns list of batches, where each batch is a list of dataset indices.
    """
    # Group indices by molecule label
    # Sample batches ensuring each molecule appears at most once
    # Handle edge case: molecules with many spectra might need special handling
```

#### Step 2.2: Modify DataLoader creation
**File:** `src/data/lightning_spectral_datamodule.py`

Add a new parameter:
```python
barlow_exclusive_batches: bool = False
```

When `barlow_exclusive_batches=True` and `ssl_method="barlow_twins"`:
- Use a custom sampler that ensures no duplicate `mol_label` in a batch
- Log a warning if batch_size is larger than unique molecules (will result in smaller effective batches)

#### Step 2.3: Update TrainingConfig
**File:** `src/config.py`

Add to `TrainingConfig`:
```python
barlow_exclusive_batches: bool = True  # Default to True for safety
```

#### Step 2.4: Update Stage1LitModule
**File:** `src/training/stage1_module.py`

In `__init__`, log a message when using Barlow Twins with exclusive batches:
```python
if self.ssl_method == "barlow_twins" and training_config.barlow_exclusive_batches:
    print("[Stage1LitModule] Using molecule-exclusive batches for Barlow Twins")
```

---

## 3. Flexible Positive Pair Selection for NT-Xent

### Current State
NT-Xent supports:
- Standard SimCLR (augmentation pairs only) when `mol_labels=None`
- Supervised contrastive (same-molecule pairs) when `mol_labels` is provided

No option to control which type of positive pairs to use.

### Proposed Solution: Add `positive_mode` parameter

#### Step 3.1: Define positive modes
**File:** `src/config.py`

Add to `TrainingConfig`:
```python
positive_mode: Literal["augmentation", "same_molecule", "both"] = "both"
```

**Modes:**
- `"augmentation"`: Only jittered pairs (original vs augmented) are positive
- `"same_molecule"`: Only same-molecule pairs are positive (different energies)
- `"both"`: Both types are positive (current behavior)

#### Step 3.2: Update NTXentLoss
**File:** `src/training/stage1_module.py`

Modify `NTXentLoss.__init__`:
```python
def __init__(self, temperature: float = 0.1, positive_mode: str = "both"):
    super().__init__()
    self.temperature = temperature
    self.positive_mode = positive_mode
```

Modify `NTXentLoss.forward` to build positive pairs mask based on mode:
```python
if self.positive_mode == "augmentation":
    # Only (i, i+B) pairs are positive
    pos_mask = self._create_augmentation_pairs(batch_size, device)
elif self.positive_mode == "same_molecule":
    if mol_labels is None:
        raise ValueError("mol_labels required for 'same_molecule' positive_mode")
    pos_mask = self._create_same_molecule_pairs(mol_labels, batch_size, device)
elif self.positive_mode == "both":
    if mol_labels is None:
        pos_mask = self._create_augmentation_pairs(batch_size, device)
    else:
        pos_mask = self._create_both_pairs(mol_labels, batch_size, device)
```

Add helper methods:
```python
def _create_augmentation_pairs(self, batch_size: int, device: torch.device) -> torch.Tensor:
    """Creates mask where (i, i+B) and (i+B, i) are positive."""
    mask = torch.zeros(2 * batch_size, 2 * batch_size, device=device)
    for i in range(batch_size):
        mask[i, i + batch_size] = 1
        mask[i + batch_size, i] = 1
    return mask

def _create_same_molecule_pairs(self, mol_labels: torch.Tensor, batch_size: int, device: torch.device) -> torch.Tensor:
    """Creates mask where same-molecule pairs are positive."""
    labels = mol_labels.view(-1, 1) == mol_labels.view(1, -1)
    full_labels = labels.repeat(2, 2).float()
    full_labels = full_labels - torch.eye(2 * batch_size, device=device)
    return full_labels

def _create_both_pairs(self, mol_labels: torch.Tensor, batch_size: int, device: torch.device) -> torch.Tensor:
    """Creates mask including both augmentation and same-molecule pairs."""
    aug_mask = self._create_augmentation_pairs(batch_size, device)
    mol_mask = self._create_same_molecule_pairs(mol_labels, batch_size, device)
    return torch.clamp(aug_mask + mol_mask, 0, 1)
```

#### Step 3.3: Update Stage1LitModule
**File:** `src/training/stage1_module.py`

Pass `positive_mode` to NTXentLoss:
```python
if self.ssl_method == "barlow_twins":
    self.ssl_criterion = BarlowTwinsLoss()
else:
    self.ssl_criterion = NTXentLoss(
        temperature=training_config.temperature,
        positive_mode=training_config.positive_mode
    )
```

---

## 4. Complete SSL Disable Option

### Problem
Currently, SSL can be "disabled" by setting `ssl_weight=0`, but this still:
- Allocates memory for the projection head
- Performs forward passes through the projection head
- Creates augmented views
- Computes (but doesn't use) SSL loss

### Goal
Add a way to completely disable SSL to save memory and computation when only doing supervised fingerprint prediction.

### Implementation Steps

#### Step 4.1: Add `use_ssl` flag to TrainingConfig
**File:** `src/config.py`

Add to `TrainingConfig`:
```python
use_ssl: bool = True  # Set to False to completely disable SSL
```

#### Step 4.2: Modify Stage1LitModule initialization
**File:** `src/training/stage1_module.py`

In `__init__`, conditionally create SSL components:
```python
self.use_ssl = training_config.use_ssl and training_config.ssl_weight > 0

if self.use_ssl:
    # Only create augmenter if SSL is enabled
    self.augmenter = SpectralAugmenter(
        prob=training_config.aug_prob,
        noise_std=training_config.aug_noise_std,
        intensity_idx=data_config.formula_length + 1
    )
    
    # Only create SSL criterion if SSL is enabled
    if self.ssl_method == "barlow_twins":
        self.ssl_criterion = BarlowTwinsLoss()
    else:
        self.ssl_criterion = NTXentLoss(
            temperature=training_config.temperature,
            positive_mode=training_config.positive_mode
        )
else:
    self.augmenter = None
    self.ssl_criterion = None
    # Note: projection_head in model will still exist but not be used
```

#### Step 4.3: Modify SpectralFingerprintRegressor
**File:** `src/model/stage1_model.py`

Add option to skip projection head creation:
```python
def __init__(
    self,
    config: ModelConfig,
    norm_vec_formula_elements: torch.Tensor,
    max_dbe_val: torch.Tensor,
    fingerprint_dim: int = 2048,
    projection_dim: int = 128,
    use_projection_head: bool = True
):
    super().__init__()
    self.encoder = SpectralEncoder(config, norm_vec_formula_elements, max_dbe_val)
    
    # Fingerprint head is always needed
    self.fingerprint_head = create_mlp_head(
        input_dim=self.encoder.output_dim,
        output_dim=fingerprint_dim,
        num_layers=config.head_num_layers,
        dropout_rate=config.dropout,
        use_layer_norm=config.head_use_layer_norm,
    )
    
    # Projection head only if SSL enabled
    if use_projection_head:
        self.projection_head = create_mlp_head(
            input_dim=self.encoder.output_dim,
            output_dim=projection_dim,
            num_layers=config.head_num_layers,
            dropout_rate=config.dropout,
            use_layer_norm=config.head_use_layer_norm,
        )
    else:
        self.projection_head = None

def forward(self, batch: Data):
    x = self.encoder(batch)
    fp_logits = self.fingerprint_head(x)
    
    # Only compute projection if head exists
    if self.projection_head is not None:
        proj = self.projection_head(x)
        return fp_logits, proj
    else:
        return fp_logits, None
```

#### Step 4.4: Update training_step
**File:** `src/training/stage1_module.py`

Skip all SSL-related code when disabled:
```python
def training_step(self, batch, batch_idx):
    if self.use_ssl:
        # Create augmented view
        batch_aug = batch.clone()
        batch_aug.x = self.augmenter(batch_aug.x, formula_length=self.data_config.formula_length)
        
        # Forward both views
        fp_pred_1, proj_1 = self.model(batch)
        fp_pred_2, proj_2 = self.model(batch_aug)
        
        # Compute SSL loss
        if self.current_epoch >= self.training_config.ssl_start_epoch:
            if self.ssl_method == "barlow_twins":
                loss_ssl = self.ssl_criterion(proj_1, proj_2)
            else:
                mol_labels = getattr(batch, 'mol_label', None)
                loss_ssl = self.ssl_criterion(proj_1, proj_2, mol_labels=mol_labels)
            
            self.log("train/loss_ssl", loss_ssl, batch_size=batch.num_graphs)
            total_loss = self.training_config.ssl_weight * loss_ssl
    else:
        # Just single forward pass for fingerprint prediction
        fp_pred_1, _ = self.model(batch)
        total_loss = 0.0
    
    # Fingerprint loss (always computed)
    if self.training_config.fingerprint_weight > 0:
        targets = batch.y
        if targets is not None and targets.shape == fp_pred_1.shape:
            loss_fp = self.fp_criterion(fp_pred_1, targets.float())
            self.log("train/loss_fp", loss_fp, batch_size=batch.num_graphs)
            total_loss += self.training_config.fingerprint_weight * loss_fp
    
    self.log("train/loss", total_loss, batch_size=batch.num_graphs)
    return total_loss
```

#### Step 4.5: Update validation_step and test_step
**File:** `src/training/stage1_module.py`

These already use `self.model.predict()` which calls `forward()` and ignores projection, so minimal changes needed. Just ensure they work when projection_head is None.

---

## Backward Compatibility

All changes maintain backward compatibility:
- `projection_dim` defaults to 128 (current hardcoded value)
- `barlow_exclusive_batches` defaults to `True` (safer behavior)
- `positive_mode` defaults to `"both"` (current behavior)
- `use_ssl` defaults to `True` (current behavior)

Existing configs will work without modification.

---

## Implementation Order

1. **Fix 1 (projection_dim)** - Simplest, establishes pattern for config changes
2. **Fix 4 (SSL disable)** - Self-contained, saves memory immediately
3. **Fix 3 (NT-Xent modes)** - Self-contained to loss function
4. **Fix 2 (Barlow Twins batching)** - Most complex, interacts with data loading
