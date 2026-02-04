import torch
from typing import Optional

class SpectralAugmenter:
    """
    Augments spectral data by adding random noise to peak intensities.
    Used for contrastive learning (Stage 1) and robust training.
    """
    def __init__(self, prob: float = 0.5, noise_std: float = 0.01, intensity_idx: int = 2):
        """
        Args:
            prob: Probability of applying augmentation to a given batch/sample.
                  (Note: In a typical Barlow Twins setup, you might apply different augs to views,
                   so 'prob' logic might be handled by the caller, but here we provide a switch.)
            noise_std: Standard deviation of Gaussian noise added to intensities.
            intensity_idx: The feature index in x corresponding to intensity.
                           Default is 2 (formula_len + dbe + intensity...).
                           Check graph_builder.py:
                           nodes_arr = [formulas (len=F), dbe (1), intensity (1), energy (1), ion_mode (2)]
                           So if formula_len=6 (default in config):
                           0-5: formula
                           6: dbe
                           7: intensity
                           So index is 6 + 1 = 7?
                           Wait, graph_builder.py line 133:
                           nodes_arr = np.concatenate([formulas_np_arr, dbe_arr, intensity_arr, energy_node_arr, ion_mode_node_arr], axis=1)
                           
                           formulas_np_arr width = data_config.formula_length
                           dbe_arr width = 1
                           intensity_arr width = 1
                           
                           So intensity index = formula_length + 1 (0-based: 0..F-1 are formulas, F is dbe, F+1 is intensity)
        """
        self.prob = prob
        self.noise_std = noise_std
        self.intensity_idx = intensity_idx
        # If intensity_idx is None, we need to know formula_length to calculate it. 
        # Better to pass it in or calculate it dynamically if possible, but static config is easier.
        # We will assume the caller knows the index or we provide a helper.

    def __call__(self, x: torch.Tensor, formula_length: Optional[int] = None) -> torch.Tensor:
        """
        Apply jitter to the intensity feature of node features x.
        x: [num_nodes, num_features]
        """
        if self.prob < 1.0 and torch.rand(1).item() > self.prob:
            return x

        # Calculate index if not provided but formula_length is
        idx = self.intensity_idx
        if formula_length is not None:
             idx = formula_length + 1
        
        # We want to modify x in place or return a copy? 
        # Modifying in place is risky if x is shared. Let's clone.
        out = x.clone()
        
        # Get intensities
        intensities = out[:, idx]
        
        # Generate noise
        noise = torch.randn_like(intensities) * self.noise_std
        
        # Apply noise
        intensities = intensities + noise
        
        # Clip to valid range [0, 1] (assuming normalized intensities)
        intensities = torch.clamp(intensities, 0.0, 1.0)
        
        # Assign back
        out[:, idx] = intensities
        
        return out
