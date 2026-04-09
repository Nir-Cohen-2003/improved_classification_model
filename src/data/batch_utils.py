"""
Batch utilities for creating molecule-exclusive batches.
"""
from typing import List, Optional
import torch
from torch.utils.data import Dataset, Sampler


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
                    mol_label = getattr(data, mol_label_attr, None)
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
                mol_label = getattr(data, mol_label_attr, None)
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
