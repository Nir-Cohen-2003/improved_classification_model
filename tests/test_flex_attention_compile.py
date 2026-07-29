import torch

import src.model.spectral_token_encoder as spectral_encoder
import src.training.trainer as trainer


def test_small_per_head_dimension_uses_eager_attention(monkeypatch):
    layer = spectral_encoder.FlexTransformerEncoderLayer(
        d_model=16,
        nhead=4,
        dim_feedforward=32,
        dropout=0.0,
        flex_attention_compile=True,
    )
    calls = []

    def eager(q, k, v, *, block_mask, kernel_options):
        calls.append(q.shape[-1])
        return torch.zeros_like(q)

    def compiled(*args, **kwargs):
        raise AssertionError("unsupported per-head dimension was compiled")

    monkeypatch.setattr(spectral_encoder, "_eager_flex_attention", eager)
    monkeypatch.setattr(spectral_encoder, "_hybrid_flex_attention", compiled)

    output = layer._sa_block(torch.zeros(3, 16), block_mask=None)

    assert output.shape == (3, 16)
    assert calls == [4]


def test_hybrid_wrapper_guards_unsupported_dimension(monkeypatch):
    q = torch.zeros(1, 4, 3, 4)
    calls = []

    def eager(q, k, v, *, block_mask, kernel_options):
        calls.append(q.shape[-1])
        return torch.zeros_like(q)

    def compiled(*args, **kwargs):
        raise AssertionError("unsupported per-head dimension was compiled")

    monkeypatch.setattr(spectral_encoder, "_eager_flex_attention", eager)
    monkeypatch.setattr(spectral_encoder, "_get_compiled_flex_attention", compiled)

    output = spectral_encoder._hybrid_flex_attention(
        q, q, q, block_mask=None, kernel_options={}
    )

    assert output.shape == q.shape
    assert calls == [4]


def test_hybrid_wrapper_uses_compiled_attention_for_supported_dimension(monkeypatch):
    q = torch.zeros(1, 4, 3, 16)
    calls = []

    def compiled(q, k, v, *, block_mask, kernel_options):
        calls.append(q.shape[-1])
        return torch.ones_like(q)

    monkeypatch.setattr(spectral_encoder, "_get_compiled_flex_attention", lambda: compiled)

    output = spectral_encoder._hybrid_flex_attention(
        q, q, q, block_mask=None, kernel_options={}
    )

    assert torch.equal(output, torch.ones_like(q))
    assert calls == [16]


def test_hybrid_wrapper_uses_eager_attention_when_value_dimension_is_unsupported(monkeypatch):
    q = torch.zeros(1, 4, 3, 16)
    v = torch.zeros(1, 4, 3, 8)
    calls = []

    def eager(q, k, v, *, block_mask, kernel_options):
        calls.append((q.shape[-1], v.shape[-1]))
        return torch.zeros_like(q)

    def compiled(*args, **kwargs):
        raise AssertionError("unsupported value dimension was compiled")

    monkeypatch.setattr(spectral_encoder, "_eager_flex_attention", eager)
    monkeypatch.setattr(spectral_encoder, "_get_compiled_flex_attention", compiled)

    output = spectral_encoder._hybrid_flex_attention(
        q, q, v, block_mask=None, kernel_options={}
    )

    assert output.shape == q.shape
    assert calls == [(16, 8)]


def test_compile_probe_failure_disables_flex_compile_and_uses_eager_attention(monkeypatch):
    class ProbeEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            layer = spectral_encoder.FlexTransformerEncoderLayer(
                d_model=16,
                nhead=1,
                dim_feedforward=32,
                dropout=0.0,
                flex_attention_compile=True,
            )
            self.transformer = spectral_encoder.FlexTransformerEncoder(layer, num_layers=2)
            self.probe_parameter = torch.nn.Parameter(torch.zeros(()))
            self.formula_length = 1
            self.cls_cont_proj = torch.nn.Linear(2, 2)
            self.cont_proj = torch.nn.Linear(3, 2)

    class FailedProbe:
        def train(self):
            return self

        def __call__(self, _dummy):
            raise RuntimeError("probe failed")

    encoder = ProbeEncoder()
    compile_calls = []

    def compile_encoder(module, **kwargs):
        compile_calls.append((module, kwargs))
        return FailedProbe()

    monkeypatch.delenv("DISABLE_TORCH_COMPILE", raising=False)
    monkeypatch.setattr(trainer.torch, "compile", compile_encoder)
    monkeypatch.setattr(trainer, "_cleanup_cuda_after_compile_failure", lambda: None)

    returned = trainer._compile_encoder(encoder)

    assert returned is encoder
    assert compile_calls == [(encoder, {"dynamic": True, "mode": "reduce-overhead"})]
    assert [layer.flex_attention_compile for layer in encoder.transformer.layers] == [False, False]

    eager_calls = []

    def eager(q, k, v, *, block_mask, kernel_options):
        eager_calls.append(q.shape[-1])
        return torch.zeros_like(q)

    def compiled(*args, **kwargs):
        raise AssertionError("failed compile probe left a compiled attention path enabled")

    monkeypatch.setattr(spectral_encoder, "_eager_flex_attention", eager)
    monkeypatch.setattr(spectral_encoder, "_hybrid_flex_attention", compiled)

    device = next(returned.parameters()).device
    for layer in returned.transformer.layers:
        output = layer._sa_block(torch.zeros(3, 16, device=device), block_mask=None)
        assert output.shape == (3, 16)

    assert eager_calls == [16, 16]


def test_disable_torch_compile_forces_eager_flex_attention(monkeypatch):
    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            layer = spectral_encoder.FlexTransformerEncoderLayer(
                d_model=16,
                nhead=1,
                dim_feedforward=32,
                dropout=0.0,
                flex_attention_compile=True,
            )
            self.transformer = spectral_encoder.FlexTransformerEncoder(layer, num_layers=2)

    def compile_encoder(*args, **kwargs):
        raise AssertionError("DISABLE_TORCH_COMPILE must skip encoder compilation")

    encoder = Encoder()
    monkeypatch.setenv("DISABLE_TORCH_COMPILE", "1")
    monkeypatch.setattr(trainer.torch, "compile", compile_encoder)

    returned = trainer._compile_encoder(encoder)

    assert returned is encoder
    assert [layer.flex_attention_compile for layer in encoder.transformer.layers] == [False, False]
