import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch_geometric.data import Data, Batch
from typing import Union, Optional, Tuple, Dict, Any, Literal, List
import warnings

# Base formula elements (11 dims, example values, ensure these are accurate for your dataset)
NORM_VEC_FORMULA_ELEMENTS = torch.tensor([105, 57, 13, 24, 27, 1, 4, 6, 10, 4, 4], dtype=torch.float32) 

# Individual component max values (ensure these are accurate for your dataset)
MAX_DBE_VAL = torch.tensor([33.0], dtype=torch.float32) # Example max DBE
MAX_INTENSITY_VAL = torch.tensor([1.0], dtype=torch.float32) # the intesity is normalized.
MAX_DIRECTION_VAL = torch.tensor([1.0], dtype=torch.float32) # For edge direction (+1 or -1 maps to 2 classes)

# Default NORM_VEC_NODE: formula_elements + DBE + intensity
# This should align with config.num_node_features (formula_length + 2)
DEFAULT_NORM_VEC_NODE = torch.cat((
    NORM_VEC_FORMULA_ELEMENTS, 
    MAX_DBE_VAL, 
    MAX_INTENSITY_VAL
), dim=0)

# Default NORM_VEC_EDGE for undirected_tree (formula_length)
DEFAULT_NORM_VEC_EDGE_UNDIRECTED = NORM_VEC_FORMULA_ELEMENTS

# Default NORM_VEC_EDGE for anti_directed_tree (1 for direction + formula_length)
DEFAULT_NORM_VEC_EDGE_ANTIDIRECTED = torch.cat((
    MAX_DIRECTION_VAL, # Placeholder for direction, actual embedding is fixed to 2D one-hot
    NORM_VEC_FORMULA_ELEMENTS
), dim=0)


class BaseFeaturizer(nn.Module):
    """
    Base class for featurizing graph nodes or edges.
    It processes a multi-component feature tensor by applying specific embedding
    strategies to each component (e.g., formula, DBE, intensity, direction).
    Subclasses define the actual embedding logic for these components.
    """
    def __init__(self,
                 formula_length: int,
                 norm_vec_formula_elements: torch.Tensor,
                 max_dbe_val: torch.Tensor):
        super().__init__()
        if not isinstance(formula_length, int) or formula_length <= 0:
            raise ValueError("formula_length must be a positive integer.")
        if not isinstance(norm_vec_formula_elements, torch.Tensor) or norm_vec_formula_elements.ndim != 1 or len(norm_vec_formula_elements) != formula_length:
            raise ValueError(f"norm_vec_formula_elements must be a 1D tensor of length {formula_length}.")
        if not isinstance(max_dbe_val, torch.Tensor) or not (max_dbe_val.ndim == 1 and len(max_dbe_val) == 1 or max_dbe_val.ndim == 0) :
            raise ValueError("max_dbe_val must be a 1D tensor with a single element or a scalar tensor.")

        self.formula_length = formula_length
        self.norm_vec_formula_elements = norm_vec_formula_elements.squeeze().float() # Ensure float
        self.max_dbe_val = max_dbe_val.squeeze().float() # Ensure float
        
        # Ensure they are 1D even if original input was scalar for formula_length=1
        if self.norm_vec_formula_elements.ndim == 0:
            self.norm_vec_formula_elements = self.norm_vec_formula_elements.unsqueeze(0)
        if self.max_dbe_val.ndim == 0:
            self.max_dbe_val = self.max_dbe_val.unsqueeze(0)


    def _one_hot_binary_pm(self, x: torch.Tensor) -> torch.Tensor:
        """
        Embeds a binary (+1/-1) component using one-hot encoding.
        Input x: (N, 1), contains +1 or -1.
        Output: (N, 2).
        """
        # Map +1 to 1, -1 to 0 for indexing
        indices = ((x.squeeze(-1) + 1) / 2).long()
        # Clamp to ensure indices are strictly 0 or 1, though they should be by design
        indices_clamped = torch.clamp(indices, 0, 1)
        return F.one_hot(indices_clamped, num_classes=2).float().to(x.device)

    # --- Methods to be implemented by subclasses for each component type ---
    # These methods take a single column tensor (Batch, 1) and return an embedded tensor (Batch, D_component)

    def embed_formula_component(self, x: torch.Tensor, component_idx: int, max_val: int) -> torch.Tensor:
        """Embeds a single formula element (integer count)."""
        raise NotImplementedError

    def embed_dbe_component(self, x: torch.Tensor, max_val: float) -> torch.Tensor:
        """Embeds a DBE value (half-integer)."""
        raise NotImplementedError

    def embed_direction_component(self, x: torch.Tensor) -> torch.Tensor:
        """Embeds a direction component (+1/-1). Defaults to one-hot."""
        return self._one_hot_binary_pm(x)

    def embed_charge_component(self, x: torch.Tensor) -> torch.Tensor:
        """Embeds a charge component (+1/-1). Defaults to one-hot.
           If charge is already one-hot and intended as passthrough by the forward logic, this method might not be called."""
        return self._one_hot_binary_pm(x)

    def embed_intensity_component(self, x: torch.Tensor) -> torch.Tensor:
        """Embeds an intensity value (normalized float). Defaults to identity.
           If intensity is intended as passthrough by the forward logic, this method might not be called."""
        return x.to(torch.float32) # Ensure float type

    # --- Main forward pass ---
    def forward(self, features: torch.Tensor, feature_kind: Literal["node", "edge_undirected", "edge_antidirected"]) -> torch.Tensor:
        """
        Processes the raw feature tensor and returns the concatenated embedded features.
        Any features beyond those explicitly processed by 'feature_kind' will be appended raw at the end.
        Args:
            features: Raw feature tensor of shape (num_items, num_raw_features).
            feature_kind: Specifies the type of features being processed.
        Returns:
            Concatenated embedded features tensor. The dimension of this tensor might be larger
            than what `get_output_dim` reports if there are passthrough features.
        """
        if features.ndim != 2:
            raise ValueError(f"Input features must be 2D (num_items, num_raw_features), got shape {features.shape}")

        embedded_parts: List[torch.Tensor] = []
        current_raw_feature_idx = 0
        device = features.device

        self.norm_vec_formula_elements = self.norm_vec_formula_elements.to(device)
        self.max_dbe_val = self.max_dbe_val.to(device)

        if feature_kind == "node":
            # Expected node features to explicitly embed: [formula_0, ..., formula_L-1, dbe]
            # Intensity and pre-embedded charge (if present after DBE) will be handled by remaining_features.
            # Formula elements
            for i in range(self.formula_length):
                comp_tensor = features[:, current_raw_feature_idx:current_raw_feature_idx+1]
                max_val = int(self.norm_vec_formula_elements[i].item())
                embedded_parts.append(self.embed_formula_component(comp_tensor, i, max_val))
                current_raw_feature_idx += 1
            # DBE
            comp_tensor = features[:, current_raw_feature_idx:current_raw_feature_idx+1]
            max_val_dbe = self.max_dbe_val.item()
            embedded_parts.append(self.embed_dbe_component(comp_tensor, max_val_dbe))
            current_raw_feature_idx += 1
            # Intensity and Charge are no longer explicitly processed here.
            # They will be picked up by the 'remaining_features' logic if present
            # in the input tensor after formula and DBE.
        
        elif feature_kind == "edge_undirected":
            # Expected edge features: [formula_0, ..., formula_L-1]
            for i in range(self.formula_length):
                comp_tensor = features[:, current_raw_feature_idx:current_raw_feature_idx+1]
                max_val = int(self.norm_vec_formula_elements[i].item())
                embedded_parts.append(self.embed_formula_component(comp_tensor, i, max_val))
                current_raw_feature_idx += 1

        elif feature_kind == "edge_antidirected":
            # Expected edge features: [direction, formula_0, ..., formula_L-1]
            # Direction
            comp_tensor = features[:, current_raw_feature_idx:current_raw_feature_idx+1]
            embedded_parts.append(self.embed_direction_component(comp_tensor))
            current_raw_feature_idx += 1
            # Formula elements
            for i in range(self.formula_length):
                comp_tensor = features[:, current_raw_feature_idx:current_raw_feature_idx+1]
                max_val = int(self.norm_vec_formula_elements[i].item())
                embedded_parts.append(self.embed_formula_component(comp_tensor, i, max_val))
                current_raw_feature_idx += 1
        else:
            raise ValueError(f"Unknown feature_kind: {feature_kind}")

        # Append any remaining features that were not explicitly processed.
        if features.shape[1] > current_raw_feature_idx:
            remaining_features = features[:, current_raw_feature_idx:]
            embedded_parts.append(remaining_features.to(torch.float32)) # Ensure float for concatenation
            # Optional: Log that passthrough features are being appended.
            # print(f"INFO: Appending {remaining_features.shape[1]} passthrough features for '{feature_kind}'.")
        
        return torch.cat(embedded_parts, dim=-1)

    def get_output_dim(self, feature_kind: Literal["node", "edge_undirected", "edge_antidirected"]) -> int:
        """
        Calculates the total dimension of the concatenated embedded features.
        This must be implemented by subclasses based on their specific embedding strategies.
        """
        raise NotImplementedError


class OneHotFeaturizer(BaseFeaturizer):
    def __init__(self, formula_length: int, norm_vec_formula_elements: torch.Tensor, max_dbe_val: torch.Tensor):
        super().__init__(formula_length, norm_vec_formula_elements, max_dbe_val)

    def embed_formula_component(self, x: torch.Tensor, component_idx: int, max_val: int) -> torch.Tensor:
        # x: (N, 1), integer counts. Output: (N, max_val + 1)
        x_long = x.squeeze(-1).long()
        # Clamp to ensure indices are within [0, max_val]
        x_clamped = torch.clamp(x_long, 0, max_val)
        return F.one_hot(x_clamped, num_classes=max_val + 1).float().to(x.device)

    def embed_dbe_component(self, x: torch.Tensor, max_val: float) -> torch.Tensor:
        # x: (N, 1), half-integers (e.g., 0.0, 0.5, ..., max_val)
        # Convert 0, 0.5, 1, 1.5... to 0, 1, 2, 3...
        # Max index will be int(max_val * 2). Num classes = int(max_val * 2) + 1.
        # Output: (N, int(max_val * 2) + 1)
        indices = (x.squeeze(-1) * 2).long()
        num_classes = int(max_val * 2) + 1
        # Clamp to ensure indices are within [0, num_classes - 1]
        indices_clamped = torch.clamp(indices, 0, num_classes - 1)
        return F.one_hot(indices_clamped, num_classes=num_classes).float().to(x.device)

    # embed_direction_component uses _one_hot_binary_pm via BaseFeaturizer default
    # embed_charge_component uses _one_hot_binary_pm via BaseFeaturizer default
    # embed_intensity_component uses identity via BaseFeaturizer default

    def get_output_dim(self, feature_kind: Literal["node", "edge_undirected", "edge_antidirected"]) -> int:
        total_dim = 0
        device = self.norm_vec_formula_elements.device # Use a device from initialized tensors
        
        dummy_input_single_item = torch.zeros(1, 1, device=device) 

        if feature_kind == "node":
            for i in range(self.formula_length):
                max_val = int(self.norm_vec_formula_elements[i].item())
                total_dim += self.embed_formula_component(dummy_input_single_item, i, max_val).shape[-1]
            total_dim += self.embed_dbe_component(dummy_input_single_item, self.max_dbe_val.item()).shape[-1]
            # Intensity and Charge dimensions are no longer added as they are passthrough
        elif feature_kind == "edge_undirected":
            for i in range(self.formula_length):
                max_val = int(self.norm_vec_formula_elements[i].item())
                total_dim += self.embed_formula_component(dummy_input_single_item, i, max_val).shape[-1]
        elif feature_kind == "edge_antidirected":
            total_dim += self.embed_direction_component(dummy_input_single_item).shape[-1]
            for i in range(self.formula_length):
                max_val = int(self.norm_vec_formula_elements[i].item())
                total_dim += self.embed_formula_component(dummy_input_single_item, i, max_val).shape[-1]
        return total_dim


class LearnedFeaturizer(BaseFeaturizer):
    def __init__(self,
                 formula_length: int,
                 norm_vec_formula_elements: torch.Tensor,
                 max_dbe_val: torch.Tensor,
                 component_embedding_dim: int,
                 direction_embedding_dim: int = 2): # Renamed
        super().__init__(formula_length, norm_vec_formula_elements, max_dbe_val)
        self.component_embedding_dim = component_embedding_dim
        self.direction_embedding_dim = direction_embedding_dim # Renamed

        self.formula_embedders = nn.ModuleList()
        for i in range(formula_length):
            max_val = int(self.norm_vec_formula_elements[i].item())
            self.formula_embedders.append(nn.Embedding(num_embeddings=max_val + 1, embedding_dim=component_embedding_dim))

        dbe_num_classes = int(self.max_dbe_val.item() * 2) + 1
        self.dbe_embedder = nn.Embedding(num_embeddings=dbe_num_classes, embedding_dim=component_embedding_dim)
        
        self.direction_embedder = nn.Embedding(num_embeddings=2, embedding_dim=self.direction_embedding_dim)
        # self.charge_embedder removed


    def embed_formula_component(self, x: torch.Tensor, component_idx: int, max_val: int) -> torch.Tensor:
        x_long = x.squeeze(-1).long()
        x_clamped = torch.clamp(x_long, 0, max_val) # max_val from args is num_embeddings - 1
        return self.formula_embedders[component_idx](x_clamped)

    def embed_dbe_component(self, x: torch.Tensor, max_val: float) -> torch.Tensor:
        indices = (x.squeeze(-1) * 2).long()
        num_classes = int(max_val * 2) + 1
        indices_clamped = torch.clamp(indices, 0, num_classes - 1)
        return self.dbe_embedder(indices_clamped)

    def embed_direction_component(self, x: torch.Tensor) -> torch.Tensor:
        indices = ((x.squeeze(-1) + 1) / 2).long()
        indices_clamped = torch.clamp(indices, 0, 1)
        return self.direction_embedder(indices_clamped)

    # embed_charge_component is not overridden; uses BaseFeaturizer's (which won't be called by forward for node charge)
    # Intensity uses identity from BaseFeaturizer (which won't be called by forward for node intensity)

    def get_output_dim(self, feature_kind: Literal["node", "edge_undirected", "edge_antidirected"]) -> int:
        total_dim = 0
        if feature_kind == "node":
            total_dim += self.formula_length * self.component_embedding_dim
            total_dim += self.component_embedding_dim  # DBE
            # Intensity and Charge dimensions are not added (passthrough)
        elif feature_kind == "edge_undirected":
            total_dim += self.formula_length * self.component_embedding_dim
        elif feature_kind == "edge_antidirected":
            total_dim += self.direction_embedding_dim # Direction
            total_dim += self.formula_length * self.component_embedding_dim
        return total_dim


# NEW FOURIER FEATURIZER CLASSES START HERE
class _BaseFourierVariantFeaturizer(BaseFeaturizer):
    def __init__(self,
                 formula_length: int,
                 norm_vec_formula_elements: torch.Tensor,
                 max_dbe_val: torch.Tensor,
                 num_frequencies_per_component: int = 4):
        super().__init__(formula_length, norm_vec_formula_elements, max_dbe_val)
        if not isinstance(num_frequencies_per_component, int) or num_frequencies_per_component <= 0:
            raise ValueError("num_frequencies_per_component must be a positive integer.")
        self.num_frequencies = num_frequencies_per_component
        
        # Using register_buffer to ensure freq_bands is part of the module's state
        # and moved to the correct device along with the module.
        # persistent=False means it won't be saved in state_dict, which is fine as it's recomputed.
        self.register_buffer('freq_bands', (0.5 ** torch.arange(self.num_frequencies, dtype=torch.float32)) * (2 * np.pi), persistent=False)

    def _project_to_freq_bands(self, x: torch.Tensor) -> torch.Tensor:
        # x is (N, 1), self.freq_bands is (K,) -> args is (N,K)
        # Ensure freq_bands is on the same device as x
        current_freq_bands = self.freq_bands.to(x.device)
        return x.float() * current_freq_bands[None, :]

    def _compute_specific_fourier_features(self, args: torch.Tensor) -> torch.Tensor:
        """To be implemented by subclasses."""
        raise NotImplementedError

    def embed_formula_component(self, x: torch.Tensor, component_idx: int, max_val: int) -> torch.Tensor:
        args = self._project_to_freq_bands(x)
        return self._compute_specific_fourier_features(args)

    def embed_dbe_component(self, x: torch.Tensor, max_val: float) -> torch.Tensor:
        args = self._project_to_freq_bands(x)
        return self._compute_specific_fourier_features(args)

    def get_output_dim_factor(self) -> int:
        """Returns the multiplier for num_frequencies (1 or 2)."""
        raise NotImplementedError

    def get_output_dim(self, feature_kind: Literal["node", "edge_undirected", "edge_antidirected"]) -> int:
        comp_fourier_dim = self.num_frequencies * self.get_output_dim_factor()
        total_dim = 0
        if feature_kind == "node":
            total_dim += self.formula_length * comp_fourier_dim
            total_dim += comp_fourier_dim  # DBE
            # Intensity and Charge dimensions are not added (passthrough)
        elif feature_kind == "edge_undirected":
            total_dim += self.formula_length * comp_fourier_dim
        elif feature_kind == "edge_antidirected":
            total_dim += 2 # Direction (default one-hot from BaseFeaturizer)
            total_dim += self.formula_length * comp_fourier_dim
        return total_dim


class FourierConcatCosSinFeaturizer(_BaseFourierVariantFeaturizer):
    def _compute_specific_fourier_features(self, args: torch.Tensor) -> torch.Tensor:
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    def get_output_dim_factor(self) -> int:
        return 2

class FourierSinOnlyFeaturizer(_BaseFourierVariantFeaturizer):
    def _compute_specific_fourier_features(self, args: torch.Tensor) -> torch.Tensor:
        return torch.sin(args)

    def get_output_dim_factor(self) -> int:
        return 1

class FourierCosOnlyFeaturizer(_BaseFourierVariantFeaturizer):
    def _compute_specific_fourier_features(self, args: torch.Tensor) -> torch.Tensor:
        return torch.cos(args)

    def get_output_dim_factor(self) -> int:
        return 1

class FourierAbsSinFeaturizer(_BaseFourierVariantFeaturizer):
    def _compute_specific_fourier_features(self, args: torch.Tensor) -> torch.Tensor:
        return torch.abs(torch.sin(args))

    def get_output_dim_factor(self) -> int:
        return 1

class FourierPosCosFeaturizer(_BaseFourierVariantFeaturizer):
    def _compute_specific_fourier_features(self, args: torch.Tensor) -> torch.Tensor:
        return -torch.cos(args) + 1 # (-cos(x)+1)

    def get_output_dim_factor(self) -> int:
        return 1

# NEW FOURIER FEATURIZER CLASSES END HERE

class RBFFeaturizer(BaseFeaturizer):
    def __init__(self,
                 formula_length: int,
                 norm_vec_formula_elements: torch.Tensor,
                 max_dbe_val: torch.Tensor,
                 num_rbf_kernels: int = 16):
        super().__init__(formula_length, norm_vec_formula_elements, max_dbe_val)
        if num_rbf_kernels <= 0:
            raise ValueError("num_rbf_kernels must be positive.")
        self.num_kernels = num_rbf_kernels
        # Note: Centers and widths might need to be adaptive per component if max_vals vary significantly.
        # For simplicity, this example assumes a somewhat generic RBF application or that
        # input values are somewhat normalized or within a reasonable range for fixed centers/widths.
        # A more advanced RBF would create centers/widths per component type based on its max_val.

    def _compute_rbf_features(self, x: torch.Tensor, max_val_for_centers: float) -> torch.Tensor:
        # x is (N, 1)
        device = x.device
        # Define centers and widths based on max_val_for_centers
        # Centers: 0, ..., max_val_for_centers
        centers = torch.linspace(0, max_val_for_centers, self.num_kernels, device=device) # (num_kernels,)
        
        # Width: Heuristic, could be (max_val_for_centers / num_kernels) or learned
        # Ensure width is not zero if max_val_for_centers is 0
        width = (max_val_for_centers / self.num_kernels) if max_val_for_centers > 0 else 1.0
        width = torch.tensor(width, device=device)
        if width <= 1e-6: # Avoid division by zero or too small width
            width = torch.tensor(1.0, device=device)

        # x is (N,1), centers is (K,) -> diff is (N,K)
        diff = x.float() - centers[None, :]
        # RBF: exp(-gamma * diff^2), gamma = 1 / (2 * width^2)
        # Here, using width directly in denominator as in some formulations: exp(- (diff/width)^2 / 2)
        return torch.exp(-0.5 * (diff / width) ** 2)

    def embed_formula_component(self, x: torch.Tensor, component_idx: int, max_val: int) -> torch.Tensor:
        return self._compute_rbf_features(x, float(max_val))

    def embed_dbe_component(self, x: torch.Tensor, max_val: float) -> torch.Tensor:
        # For DBE, values are 0, 0.5, 1.0, etc. max_val is the max true value (e.g. 33.0)
        return self._compute_rbf_features(x, max_val) # Use the true max_val for RBF centers

    # Direction/Charge use default one-hot from BaseFeaturizer
    # Intensity uses default identity from BaseFeaturizer

    def get_output_dim(self, feature_kind: Literal["node", "edge_undirected", "edge_antidirected"]) -> int:
        comp_rbf_dim = self.num_kernels
        total_dim = 0
        if feature_kind == "node":
            total_dim += self.formula_length * comp_rbf_dim
            total_dim += comp_rbf_dim  # DBE
            # Intensity and Charge dimensions are not added here as they are passthrough.
        elif feature_kind == "edge_undirected":
            total_dim += self.formula_length * comp_rbf_dim
        elif feature_kind == "edge_antidirected":
            total_dim += 2 # Direction (default one-hot from BaseFeaturizer)
            total_dim += self.formula_length * comp_rbf_dim
        return total_dim


def get_graph_featurizer(
    featurizer_type: str,
    formula_length: int,
    norm_vec_formula_elements: torch.Tensor,
    max_dbe_val: torch.Tensor,
    # Specific params for different featurizers
    component_embedding_dim: Optional[int] = 32, 
    direction_embedding_dim: Optional[int] = 2, # Renamed
    num_fourier_frequencies: Optional[int] = 4,    
    fourier_variant: Optional[str] = "concat_cos_sin", 
    num_rbf_kernels: Optional[int] = 16,           
    **kwargs 
) -> BaseFeaturizer:
    """
    Factory function to create graph featurizers.
    """
    featurizer_map = {
        "onehot": OneHotFeaturizer,
        "learned": LearnedFeaturizer,
        "fourier": FourierConcatCosSinFeaturizer, 
        "rbf": RBFFeaturizer,
        "fourier-sines": FourierSinOnlyFeaturizer,
        "fourier-cos": FourierCosOnlyFeaturizer,
        "abs-sines": FourierAbsSinFeaturizer,
        "pos-cos": FourierPosCosFeaturizer,
    }

    if featurizer_type not in featurizer_map:
        raise NotImplementedError(f"Featurizer type '{featurizer_type}' not implemented. "
                                f"Available types: {list(featurizer_map.keys())}")

    featurizer_class = featurizer_map[featurizer_type]

    if featurizer_class == LearnedFeaturizer:
        return featurizer_class(formula_length, norm_vec_formula_elements, max_dbe_val,
                                component_embedding_dim=component_embedding_dim,
                                direction_embedding_dim=direction_embedding_dim) # Arg renamed
    elif issubclass(featurizer_class, _BaseFourierVariantFeaturizer): 
        # This covers FourierConcatCosSinFeaturizer and other Fourier variants
        # that inherit from _BaseFourierVariantFeaturizer
        return featurizer_class(formula_length, norm_vec_formula_elements, max_dbe_val,
                                num_frequencies_per_component=num_fourier_frequencies)
    elif featurizer_class == RBFFeaturizer:
        return featurizer_class(formula_length, norm_vec_formula_elements, max_dbe_val,
                                num_rbf_kernels=num_rbf_kernels)
    # Default for OneHotFeaturizer 
    return featurizer_class(formula_length, norm_vec_formula_elements, max_dbe_val)


# --- Deprecated/Removed ---
# BaseGraphFeaturizer and its subclasses (FourierGraphFeaturizer, RBFGraphFeaturizer, etc.)
# that used MAX_COUNT_FLOAT, NUM_DISCRETE_VALUES are effectively replaced by the new structure.
# The old get_graph_embedder is replaced by get_graph_featurizer.
# normalize_features function is no longer used by these featurizers.

# --- Functions for PyTorch Geometric integration (conceptual, adapt to new featurizers) ---
# These would now use the new featurizer's forward method and get_output_dim.
# The model using these featurizers (in net_builder.py) will be responsible for:
# 1. Initializing the featurizer: `node_featurizer = get_graph_featurizer(...)`
# 2. Applying it: `embedded_x = node_featurizer(data.x, feature_kind="node")`
# 3. Knowing the output dimension: `input_to_gnn_dim = node_featurizer.get_output_dim(feature_kind="node")`

def embed_features_for_pyg(
    raw_features: Optional[torch.Tensor],
    featurizer: Optional[BaseFeaturizer],
    feature_kind: Literal["node", "edge_undirected", "edge_antidirected"]
) -> Optional[torch.Tensor]:
    """
    Helper to apply a featurizer to raw features.
    Returns raw_features if featurizer is None, or if raw_features is None.
    """
    if featurizer is None or raw_features is None:
        return raw_features
    return featurizer(raw_features, feature_kind=feature_kind)

# Example of how create_embedded_data might look (highly conceptual)
# def create_embedded_pyg_data(
#     data: Union[Data, Batch],
#     node_featurizer_instance: Optional[BaseFeaturizer] = None,
#     edge_featurizer_instance: Optional[BaseFeaturizer] = None,
#     # Assuming edge_feature_kind is known or can be derived (e.g. from config.graph_type)
#     edge_feature_kind: Literal["edge_undirected", "edge_antidirected"] = "edge_antidirected" 
# ) -> Union[Data, Batch]:
#     new_data = data.clone()
    
#     if node_featurizer_instance is not None and hasattr(data, 'x') and data.x is not None:
#         new_data.x = node_featurizer_instance(data.x, feature_kind="node")
    
#     if edge_featurizer_instance is not None and hasattr(data, 'edge_attr') and data.edge_attr is not None:
#         new_data.edge_attr = edge_featurizer_instance(data.edge_attr, feature_kind=edge_feature_kind)
    
#     return new_data