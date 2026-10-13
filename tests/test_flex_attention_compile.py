import pytest
import torch

from src.configs.definitions import EncoderArchitectureConfig, PretrainEncoderConfig
from src.data.token_dataloader import TokenBatch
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


def test_compile_probe_failure_disables_flex_compile_and_uses_eager_attention(monkeypatch, caplog):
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
    assert compile_calls == [(encoder, {"mode": "default"})]
    assert [layer.flex_attention_compile for layer in encoder.transformer.layers] == [False, False]
    assert "RuntimeError: probe failed" in caplog.text
    assert "Traceback (most recent call last)" in caplog.text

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


def test_compile_probe_success_retains_flex_compile_flags(monkeypatch):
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

    class SuccessfulProbe:
        def train(self):
            return self

        def __call__(self, _dummy):
            return torch.zeros(1)

    encoder = ProbeEncoder()
    compile_calls = []

    def compile_encoder(module, **kwargs):
        compile_calls.append((module, kwargs))
        return SuccessfulProbe()

    monkeypatch.delenv("DISABLE_TORCH_COMPILE", raising=False)
    monkeypatch.setattr(trainer.torch, "compile", compile_encoder)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    returned = trainer._compile_encoder(encoder)

    assert isinstance(returned, SuccessfulProbe)
    assert compile_calls == [(encoder, {"mode": "default"})]
    assert [layer.flex_attention_compile for layer in encoder.transformer.layers] == [True, True]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Flex Attention compilation")
def test_default_dynamic_compile_matches_eager_and_reuses_changing_lengths():
    torch.manual_seed(71)
    architecture = EncoderArchitectureConfig(
        formula_featurizer_type="learned",
        hidden_dim=64,
        depth=1,
        pooling="cls",
        dropout=0.0,
        heads=4,
        formula_length=7,
        positional_encoding_type="learned",
        flex_attention_backend="TRITON",
        flex_attention_compile=True,
        cls_layer_concat=False,
    )
    config = PretrainEncoderConfig(
        architecture=architecture,
        mask_logic="formula_dominance",
        use_collision_energy="when_available",
    )

    def make_encoder():
        return spectral_encoder.SpectralTokenEncoder(
            config, torch.ones(7), torch.tensor(10.0), "formula_dominance"
        ).cuda().train()

    def make_batch(lengths, seed):
        torch.manual_seed(seed)
        lens = torch.tensor(lengths, dtype=torch.int64, device="cuda")
        offsets = torch.cat((torch.zeros(1, dtype=torch.int64, device="cuda"), torch.cumsum(1 + lens, 0)))
        positions = torch.cat([torch.arange(int(length) + 1, device="cuda") for length in lens])
        formula = torch.randint(0, 5, (int(offsets[-1]), 7), dtype=torch.int32, device="cuda")
        formula[positions == 0] = 0
        return TokenBatch(
            formula=formula,
            cont=torch.randn(int(lens.sum()), 3, device="cuda"),
            cls_cont=torch.randn(len(lengths), 5, device="cuda"),
            offsets=offsets,
            position_ids=positions,
            lengths=lens,
            spectrum_id=torch.arange(len(lengths), dtype=torch.int64, device="cuda"),
            y=None,
            possible_targets=None,
        )

    eager = make_encoder()
    compiled_source = make_encoder()
    compiled_source.load_state_dict(eager.state_dict())
    # Activate the attention residual in this parity fixture; production initialization is unchanged.
    for encoder in (eager, compiled_source):
        with torch.no_grad():
            encoder.transformer.layers[0].out_proj.weight.copy_(torch.eye(64, device="cuda") * 0.15)
            encoder.transformer.layers[0].out_proj.bias.fill_(0.01)

    compiled = trainer._compile_encoder(compiled_source)
    assert compiled is not compiled_source
    assert [layer.flex_attention_compile for layer in compiled_source.transformer.layers] == [True]

    first_batch = make_batch([3, 5], 72)
    eager_output = eager(first_batch)
    compiled_output = compiled(first_batch)
    weights = torch.linspace(0.25, 1.75, eager_output.numel(), device="cuda").reshape_as(eager_output)
    eager_loss = (eager_output * weights).square().mean()
    compiled_loss = (compiled_output * weights).square().mean()
    eager_loss.backward()
    compiled_loss.backward()
    torch.cuda.synchronize()

    torch.testing.assert_close(compiled_output, eager_output, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(compiled_loss, eager_loss, rtol=1e-4, atol=1e-5)
    for name in ("q_proj", "k_proj", "v_proj"):
        expected = getattr(eager.transformer.layers[0], name).weight.grad
        actual = getattr(compiled_source.transformer.layers[0], name).weight.grad
        assert expected.norm().item() > 1e-8
        assert actual.norm().item() > 1e-8
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)

    optimizer = torch.optim.Adam(compiled_source.parameters(), lr=1e-4)
    before = compiled_source.transformer.layers[0].q_proj.weight.detach().clone()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    assert not torch.equal(before, compiled_source.transformer.layers[0].q_proj.weight)

    next_output = compiled(make_batch([7, 2], 73))
    next_output.square().mean().backward()
    torch.cuda.synchronize()
    assert torch.isfinite(compiled_source.transformer.layers[0].q_proj.weight.grad).all()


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
