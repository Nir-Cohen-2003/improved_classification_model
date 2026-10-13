from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
import torch
from torch import nn

from src.common_tabpfn import _get_finetuned_embedding_extractor
from src.configs.definitions import (
    ClassifierConfig,
    EncoderArchitectureConfig,
    FinetuneDataConfig,
    FinetuneModelConfig,
    XGBoostExternalMemoryConfig,
)
from src.data import target_generation
from src.data.mol_annotation import annotation_column_name
from src.model.simple_token_classifier import SimpleTokenClassifier


def test_finetuned_embedding_override_reaches_constructed_classifier_sources():
    class FingerprintHead(nn.Module):
        target_kind = "FINGERPRINT"
        single_target = True
        output_dim = 2
        last_hidden_layer_dim = 3

        def __init__(self):
            super().__init__()
            self.hidden = nn.Linear(16, self.last_hidden_layer_dim)
            self.output = nn.Linear(self.last_hidden_layer_dim, self.output_dim)

        def get_last_hidden_layer(self, x):
            return torch.tanh(self.hidden(x))

        def forward(self, x):
            return self.output(self.get_last_hidden_layer(x))

    config = FinetuneModelConfig(
        encoder_architecture=EncoderArchitectureConfig(hidden_dim=16, depth=0),
        classifier=ClassifierConfig(
            classifier_type="xgboost",
            embedding_source="encoder",
            xgboost_num_boost_round=1,
            xgboost_external_memory=XGBoostExternalMemoryConfig(
                batch_size=16, on_host=True, cache_dir="cache",
                min_cache_page_bytes=0, max_quantile_batches=None,
                cache_host_ratio=1.0,
                compute_device="cuda", iterator_array_backend="cupy", cuda_oom_fallback="cpu",
            ),
            xgboost_params={
                "objective": "binary:logistic", "tree_method": "hist", "device": "cuda",
                "max_bin": 16, "predict_batch_size": 32,
            },
        ),
        mask_logic="none",
        use_collision_energy="never",
    )
    model = SimpleTokenClassifier(
        config,
        norm_vec_formula_elements=torch.ones(7),
        max_dbe_val=torch.tensor(10.0),
        num_classes=2,
        pretraining_head=FingerprintHead(),
    )
    # Keep the real constructed SimpleTokenClassifier/checkpoint-style head,
    # while making the encoder input deterministic for this source dispatch test.
    model.encoder = nn.Identity()
    model.encoder.output_dim = 16
    batch = torch.ones(2, 16)

    encoder_fn, encoder_dim = _get_finetuned_embedding_extractor(
        model, "encoder", Path("checkpoint.ckpt")
    )
    head_fn, head_dim = _get_finetuned_embedding_extractor(
        model, "head", Path("checkpoint.ckpt")
    )
    hidden_fn, hidden_dim = _get_finetuned_embedding_extractor(
        model, "last_hidden_layer", Path("checkpoint.ckpt")
    )
    assert encoder_fn(batch).shape == (2, 16)
    assert head_fn(batch).shape == (2, 2)
    assert hidden_fn(batch).shape == (2, 3)
    assert (encoder_dim, head_dim, hidden_dim) == (16, 2, 3)
    # No override retains the configured encoder source.
    assert model.get_embedding(batch).shape == (2, 16)

    # The serialized fingerprint_head is also valid when its Stage-1 target is
    # a known molecular embedding such as ChemBERTa.
    class EmbeddingHead(FingerprintHead):
        target_kind = "EMBEDDING"
        target_name = "chemberta-v3"
        output_dim = 384

    embedding_model = SimpleTokenClassifier(
        config,
        norm_vec_formula_elements=torch.ones(7),
        max_dbe_val=torch.tensor(10.0),
        num_classes=2,
        pretraining_head=EmbeddingHead(),
    )
    embedding_model.encoder = nn.Identity()
    embedding_model.encoder.output_dim = 16
    embedding_head_fn, embedding_head_dim = _get_finetuned_embedding_extractor(
        embedding_model, "head", Path("checkpoint.ckpt")
    )
    embedding_hidden_fn, embedding_hidden_dim = _get_finetuned_embedding_extractor(
        embedding_model, "last_hidden_layer", Path("checkpoint.ckpt")
    )
    assert embedding_head_fn(batch).shape == (2, 384)
    assert embedding_hidden_fn(batch).shape == (2, 3)
    assert (embedding_head_dim, embedding_hidden_dim) == (384, 3)

    class UnknownEmbeddingHead(EmbeddingHead):
        target_name = "not-chemberta"

    with pytest.raises(ValueError, match="known embedding target"):
        SimpleTokenClassifier(
            config,
            norm_vec_formula_elements=torch.ones(7),
            max_dbe_val=torch.tensor(10.0),
            num_classes=2,
            pretraining_head=UnknownEmbeddingHead(),
        )

    class MismatchedEmbeddingHead(EmbeddingHead):
        output_dim = 2

    with pytest.raises(ValueError, match="does not match its attested target"):
        SimpleTokenClassifier(
            config,
            norm_vec_formula_elements=torch.ones(7),
            max_dbe_val=torch.tensor(10.0),
            num_classes=2,
            pretraining_head=MismatchedEmbeddingHead(),
        )

    with pytest.raises(ValueError, match="Unknown embedding_source"):
        _get_finetuned_embedding_extractor(model, "invalid", Path("checkpoint.ckpt"))
    model_without_head = SimpleTokenClassifier(
        config,
        norm_vec_formula_elements=torch.ones(7),
        max_dbe_val=torch.tensor(10.0),
        num_classes=2,
    )
    model_without_head.encoder = nn.Identity()
    model_without_head.encoder.output_dim = 16
    with pytest.raises(ValueError, match="requires an attested pretraining_head"):
        _get_finetuned_embedding_extractor(model_without_head, "head", Path("checkpoint.ckpt"))


@pytest.mark.parametrize("model_name", ["chemberta-v3", "mol-jepa"])
def test_finetune_embedding_annotation_uses_embedding_config(monkeypatch, model_name):
    calls = {}

    def fake_get_embedding_polars(smiles, *, model_name, cache_dir, batch_size, device):
        calls.update(
            model_name=model_name,
            smiles=smiles.to_list(),
            cache_dir=cache_dir,
            batch_size=batch_size,
            device=device,
        )
        return pl.Series("embedding", [[0.1, 0.2], [0.3, 0.4]])

    monkeypatch.setattr(target_generation, "get_embedding_polars", fake_get_embedding_polars)
    data_config = FinetuneDataConfig(
        embedding_cache_dir="data/embedding-cache",
        embedding_batch_size=17,
        embedding_device="cpu",
    )

    result = target_generation.add_annotation(
        pl.DataFrame({"smiles": ["CCO", "CCN"]}),
        model_name,
        data_config,
    )

    assert calls == {
        "model_name": model_name,
        "smiles": ["CCO", "CCN"],
        "cache_dir": "data/embedding-cache",
        "batch_size": 17,
        "device": "cpu",
    }
    assert annotation_column_name(model_name) in result.columns
