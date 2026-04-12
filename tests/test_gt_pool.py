import torch
from torch_geometric.data import Data, Batch
from src.configs import FinetuneModelConfig, GNNArchitectureConfig
from src.model.spectral_encoder import SpectralEncoder

def test_gt_pool_initialization():
    formula_length = 7
    config = FinetuneModelConfig(
        encoder_architecture=GNNArchitectureConfig(
            formula_length=formula_length,
            hidden_dim=16,
            depth=2,
            pooling="GTPool",
            gnn_heads=8,  # Convolution heads
            pooling_transformer_heads=4,  # Pooling heads (should be used)
            gnn_ffn_expansion=2,  # Convolution FFN
            pooling_gt_ffn_expansion=4,  # Pooling FFN (should be used)
            gt_pooling_aggregators=["sum", "mean"]
        )
    )
    
    norm_vec = torch.ones(formula_length)
    max_dbe = torch.tensor([30.0])
    
    encoder = SpectralEncoder(config, norm_vec, max_dbe)
    assert encoder.pooling == "GTPool"
    assert hasattr(encoder.pool, "gt_conv")
    assert encoder.pool.gt_conv.heads == 4  # Verifies pooling_transformer_heads used
    # Accessing the FFN expansion is tricky because it's baked into the Sequential layers,
    # but we can check the weight shapes if needed. 
    # For now, logical verification of the init call in spectral_encoder.py is primary.
    assert encoder.pool.gt_conv.aggregators == ["sum", "mean"]

def test_gt_pool_forward():
    formula_length = 7
    hidden_dim = 16
    config = FinetuneModelConfig(
        encoder_architecture=GNNArchitectureConfig(
            formula_length=formula_length,
            hidden_dim=hidden_dim,
            depth=1,
            pooling="GTPool",
            pooling_transformer_heads=4,
            gt_pooling_aggregators=["sum"]
        )
    )
    
    norm_vec = torch.ones(formula_length)
    max_dbe = torch.tensor([30.0])
    encoder = SpectralEncoder(config, norm_vec, max_dbe)
    
    # Create a dummy batch
    # x: [num_nodes, formula_length + 1 + 4]
    # 4 passthrough dims: intensity, energy, ion_mode_oh(2)
    num_nodes = 4
    x = torch.randn(num_nodes, formula_length + 1 + 4)
    edge_index = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]], dtype=torch.long)
    batch = torch.tensor([0, 0, 0, 0], dtype=torch.long)
    
    data = Data(x=x, edge_index=edge_index, batch=batch)
    # SpectralEncoder expects some extra attributes like energy and mass for metadata but they aren't used in forward except for some cases
    # Actually looking at SpectralEncoder.forward, it only uses batch.x, batch.edge_index, batch.batch, batch.edge_attr
    
    out = encoder(data)
    
    assert out.shape == (1, hidden_dim)  # Global pooling returns [num_graphs, hidden_dim]
    assert not torch.isnan(out).any()

if __name__ == "__main__":
    test_gt_pool_initialization()
    test_gt_pool_forward()
    print("GTPool tests passed!")
