"""
Batch utilities for creating molecule-exclusive batches and molecule-grouped batches.
"""
import logging
import random
from typing import Iterator, List, Optional

import torch
from torch.utils.data import Dataset, Sampler

logger = logging.getLogger(__name__)


class MoleculeExclusiveSampler(Sampler):
    """
    Sampler that ensures no duplicate molecules appear in the same batch.

    This is useful for Barlow Twins which pushes representations apart - we don't
    want to push apart spectra from the same molecule (different collision energies).
    """

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int,
        mol_label_attr: str = 'mol_label',
        shuffle: bool = True,
        drop_last: bool = False,
        mol_labels: Optional[List[int]] = None,
    ):
        super().__init__()
        self.dataset = dataset
        self.batch_size = batch_size
        self.mol_label_attr = mol_label_attr
        self.shuffle = shuffle
        self.drop_last = drop_last

        # Group indices by molecule label
        self.mol_to_indices = {}

        if mol_labels is not None:
            # Use provided mol_labels list (avoids reading from dataset during grouping)
            for idx, mol_label in enumerate(mol_labels):
                if mol_label is not None:
                    mol_label = int(mol_label)
                    if mol_label not in self.mol_to_indices:
                        self.mol_to_indices[mol_label] = []
                    self.mol_to_indices[mol_label].append(idx)
        else:
            # Read from dataset (legacy behavior)
            for idx in range(len(dataset)):
                try:
                    data = dataset[idx]
                    mol_label = vars(data).get(mol_label_attr)
                    if mol_label is not None:
                        if isinstance(mol_label, torch.Tensor):
                            mol_label = mol_label.item()
                        mol_label = int(mol_label)
                        if mol_label not in self.mol_to_indices:
                            self.mol_to_indices[mol_label] = []
                        self.mol_to_indices[mol_label].append(idx)
                except Exception:
                    # If we can't get mol_label, skip this sample
                    continue

        self.num_unique_molecules = len(self.mol_to_indices)
        
        if self.num_unique_molecules < batch_size:
            print(f"[MoleculeExclusiveSampler] Warning: batch_size ({batch_size}) > unique molecules ({self.num_unique_molecules}). "
                  f"Effective batch size will be {self.num_unique_molecules}.")
    
    def __iter__(self):
        # Get list of molecule labels
        mol_labels = list(self.mol_to_indices.keys())
        
        if self.shuffle:
            import random
            random.shuffle(mol_labels)
        
        # Select one random spectrum per molecule
        selected_indices = []
        for mol_label in mol_labels:
            indices = self.mol_to_indices[mol_label]
            if self.shuffle:
                import random
                selected_idx = random.choice(indices)
            else:
                selected_idx = indices[0]
            selected_indices.append(selected_idx)
        
        # Yield batches
        batch = []
        for idx in selected_indices:
            batch.append(idx)
            if len(batch) == self.batch_size:
                yield batch
                batch = []
        
        # Handle remaining samples
        if len(batch) > 0 and not self.drop_last:
            yield batch
    
    def __len__(self):
        # Approximate length
        effective_batch_size = min(self.batch_size, self.num_unique_molecules)
        if effective_batch_size == 0:
            return 0
        num_batches = self.num_unique_molecules // effective_batch_size
        if not self.drop_last and self.num_unique_molecules % effective_batch_size > 0:
            num_batches += 1
        return num_batches


def create_molecule_exclusive_batch(
    dataset: Dataset,
    batch_size: int,
    mol_label_attr: str = 'mol_label',
    shuffle: bool = True,
    mol_labels: Optional[List[int]] = None,
) -> List[List[int]]:
    """
    Creates batch indices ensuring no duplicate molecules per batch.
    
    Args:
        dataset: PyTorch Dataset with mol_label attribute
        batch_size: Target batch size (may be smaller if unique molecules < batch_size)
        mol_label_attr: Name of the molecule label attribute
        shuffle: Whether to shuffle molecules and their spectra
        mol_labels: Optional list of mol_labels (avoids reading from dataset during grouping)
        
    Returns:
        List of batches, where each batch is a list of dataset indices.
    """
    # Group indices by molecule label
    mol_to_indices = {}
    
    if mol_labels is not None:
        # Use provided mol_labels list (avoids reading from dataset during grouping)
        for idx, mol_label in enumerate(mol_labels):
            if mol_label is not None:
                mol_label = int(mol_label)
                if mol_label not in mol_to_indices:
                    mol_to_indices[mol_label] = []
                mol_to_indices[mol_label].append(idx)
    else:
        # Read from dataset (legacy behavior)
        for idx in range(len(dataset)):
            try:
                data = dataset[idx]
                mol_label = vars(data).get(mol_label_attr)
                if mol_label is not None:
                    if isinstance(mol_label, torch.Tensor):
                        mol_label = mol_label.item()
                    mol_label = int(mol_label)
                    if mol_label not in mol_to_indices:
                        mol_to_indices[mol_label] = []
                    mol_to_indices[mol_label].append(idx)
            except Exception:
                continue
    
    mol_labels = list(mol_to_indices.keys())
    
    if shuffle:
        import random
        random.shuffle(mol_labels)
    
    # Select one spectrum per molecule
    selected_indices = []
    for mol_label in mol_labels:
        indices = mol_to_indices[mol_label]
        if shuffle:
            import random
            selected_idx = random.choice(indices)
        else:
            selected_idx = indices[0]
        selected_indices.append(selected_idx)
    
    # Create batches
    batches = []
    batch = []
    for idx in selected_indices:
        batch.append(idx)
        if len(batch) == batch_size:
            batches.append(batch)
            batch = []
    
    # Handle remaining
    if batch:
        batches.append(batch)
    
    return batches


class MoleculeGroupingBatchSampler(Sampler[list[int]]):
    """Yield batches containing ALL spectra of each molecule, packed up to
    max_spectra_per_batch. No molecule is split across batches. Molecules
    larger than max_spectra_per_batch form their own (oversized) batch with
    a one-time warning.

    Uses first-fit-decreasing bin-packing: molecules are sorted by spectrum
    count descending, then each molecule's full index set is added to the
    current batch until max_spectra_per_batch would be exceeded.

    Args:
        mol_labels: List of molecule labels aligned with dataset indices
            (same length as the dataset). Index ``i`` in the dataset has
            molecule label ``mol_labels[i]``.
        max_spectra_per_batch: Maximum number of spectra in a batch.
        shuffle: Whether to shuffle molecule order before bin-packing.
            Does not shuffle within-molecule index order (order within a
            molecule does not affect pooling).
        seed: Random seed for shuffling.
    """

    def __init__(
        self,
        mol_labels: list[int],
        max_spectra_per_batch: int,
        shuffle: bool = True,
        seed: int = 0,
        allow_subsample: bool = True,
    ):
        if max_spectra_per_batch < 1:
            raise ValueError(
                f"max_spectra_per_batch must be >= 1, got {max_spectra_per_batch}"
            )

        # Build mol_to_indices: group dataset indices by molecule label.
        self.mol_to_indices: dict[int, list[int]] = {}
        for idx, ml in enumerate(mol_labels):
            ml_int = int(ml)
            if ml_int not in self.mol_to_indices:
                self.mol_to_indices[ml_int] = []
            self.mol_to_indices[ml_int].append(idx)

        self.max_spectra_per_batch = max_spectra_per_batch
        self.shuffle = shuffle
        self.seed = seed
        self.allow_subsample = allow_subsample

        # Pre-compute batches using first-fit-decreasing bin-packing.
        self._oversized_warned = False
        self._batches: list[list[int]] = self._build_batches()

    def _build_batches(self) -> list[list[int]]:
        """Run first-fit-decreasing bin-packing and return list of batches."""
        # Get mol_labels sorted by descending spectrum count.
        mol_order = list(self.mol_to_indices.keys())
        if self.shuffle:
            rng = random.Random(self.seed)
            rng.shuffle(mol_order)
            # After shuffling, sort by size descending (stable in Python).
            mol_order.sort(
                key=lambda ml: len(self.mol_to_indices[ml]), reverse=True
            )
        else:
            mol_order.sort(
                key=lambda ml: len(self.mol_to_indices[ml]), reverse=True
            )

        batches: list[list[int]] = []
        current_batch: list[int] = []
        current_size = 0

        for ml in mol_order:
            indices = self.mol_to_indices[ml]
            mol_size = len(indices)

            if mol_size > self.max_spectra_per_batch and self.allow_subsample:
                # Training may subsample oversized molecules to fit the batch limit.
                # With shuffle=True, a different random subset is drawn each
                # epoch, so the model still sees all spectra over training.
                if not self._oversized_warned:
                    logger.warning(
                        "Molecule %s has %d spectra, exceeding max_spectra_per_batch=%d. "
                        "Subsampling to %d spectra per batch.",
                        ml, mol_size, self.max_spectra_per_batch, self.max_spectra_per_batch,
                    )
                    self._oversized_warned = True

                # Determine RNG: for deterministic subsampling per molecule
                # across calls (val/test reproducibility), seed with
                # molecule id.  For shuffle-based randomness each epoch,
                # add the shuffle seed.  Both give different subsets per
                # epoch but same subset for a given epoch+batch.
                rng = random.Random(self.seed + ml)
                subsampled = rng.sample(indices, self.max_spectra_per_batch)
                # Use first-fit-decreasing bin-packing for the subsampled
                # indices — if they fit in current batch, extend; otherwise
                # start a new batch.
                if current_size + self.max_spectra_per_batch <= self.max_spectra_per_batch:
                    current_batch.extend(subsampled)
                    current_size += self.max_spectra_per_batch
                else:
                    if current_batch:
                        batches.append(current_batch)
                    current_batch = list(subsampled)
                    current_size = self.max_spectra_per_batch
                continue

            if mol_size > self.max_spectra_per_batch:
                # Evaluation must never drop spectra: emit the complete molecule,
                # even when it exceeds the nominal batch-size bound.
                if current_batch:
                    batches.append(current_batch)
                batches.append(list(indices))
                current_batch = []
                current_size = 0
                continue

            # First-fit: try to add to current batch.
            if current_size + mol_size <= self.max_spectra_per_batch:
                current_batch.extend(indices)
                current_size += mol_size
            else:
                # Start a new batch.
                if current_batch:
                    batches.append(current_batch)
                current_batch = list(indices)
                current_size = mol_size

        if current_batch:
            batches.append(current_batch)

        return batches

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self._batches)

    def __len__(self) -> int:
        return len(self._batches)
