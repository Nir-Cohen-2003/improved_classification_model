# Copilot / Assistant Guidelines

Concise, actionable rules for editing this repository. Keep changes explicit, fail fast on missing resources, and prefer clarity over cleverness.

---

## Project context (why this matters)
- This is a machine-learning project for chemistry: detection of compound classes from high-resolution mass spectra (HRMS).
- Primary libraries: PyTorch, PyTorch Geometric, Lightning for training/tuning/inference; Polars for dataframe work; hrms_utils (project-specific HRMS helpers); pixi for environment management.
- Configs must be dataclasses for clear contracts and automatic type checking.

---

## Core rules (highest priority)
- Use Polars for all dataframe work. Example: `import polars as pl` and use `pl.DataFrame`, `pl.read_csv`, etc.
- Use dataclasses for configs. Include explicit type hints (typing + np.typing.NDArray) and document array/tensor shapes.
- If you introduce a breaking change in one module, update every dependent module to match the new contract. Remove legacy fallbacks unless backward-compatibility is explicitly requested.
- Fail fast when a required resource, file, or configuration is missing (raise AssertionError or custom exception).
- Comments should explain *why* a decision was made or why the code is required, not restate *what* the code does.
- Use clear, descriptive names (no abbreviations). Prefer longer names that convey purpose.
- Avoid nested functions. Define helpers as private methods on a class or as standalone functions in a module.

---

## Practical patterns and examples

Polars
```python
# Why: Polars improves performance and memory consistency across the codebase.
import polars as pl
df: pl.DataFrame = pl.read_csv("data.csv")
```

Dataclass config with typing and shapes
```python
# Why: dataclasses make config contracts explicit and easy to validate.
from dataclasses import dataclass
from typing import List
import numpy as np
import numpy.typing as npt

@dataclass(frozen=True)
class TrainingConfig:
    # batch_size: number of samples per batch
    batch_size: int
    # learning_rate: optimizer learning rate
    learning_rate: float
    # class_names: list of target class labels
    class_names: List[str]
    # feature_mean: per-feature mean used for normalization
    feature_mean: npt.NDArray[np.float32]  # shape: (n_features,)
```

Config dataclass handling pattern (recommended)
- Use small nested dataclasses for option groups (e.g., EdgeConfig, PoolingConfig).
- Each dataclass implements:
  - to_dict() — returns asdict(self) for YAML/JSON output
  - from_dict(cls, data) — strict constructor that:
    - asserts input is a mapping
    - checks for unknown keys and fails fast
    - converts nested dicts to nested dataclasses by calling the nested class's from_dict
    - relies on __post_init__ for additional validation/defaulting

Why: this pattern is explicit, easy to reason about, and keeps file I/O simple (yaml.safe_load -> top-level dict -> call top-level.from_dict). It avoids external libraries (dacite/cattrs) while remaining deterministic.

Concrete copy-paste example to follow in code (repeatable pattern)
```python
# Why: provide a small, repeatable example for nested config (fail-fast, explicit conversion).
from dataclasses import dataclass, fields, asdict
from typing import Type, TypeVar, Dict, Any, Optional
import yaml

T = TypeVar("T")

@dataclass
class SubConfig:
    param_a: int = 4
    param_b: str = "default"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls: Type[T], data: Dict[str, Any]) -> "SubConfig":
        # Why: fail fast on unexpected keys so configs are explicit and typos surface early.
        assert isinstance(data, dict), "SubConfig.from_dict expects a dict"
        allowed = {f.name for f in fields(cls)}
        extra = set(data) - allowed
        assert not extra, f"Unknown fields for SubConfig: {extra}"
        return cls(**data)

@dataclass
class MainConfig:
    name: str = "experiment"
    subconfig: SubConfig = SubConfig()
    flag: bool = True

    def to_dict(self) -> Dict[str, Any]:
        # Why: asdict handles nested dataclasses; keep a thin wrapper for clarity and symmetry with from_dict.
        return asdict(self)

    @classmethod
    def from_dict(cls: Type[T], data: Dict[str, Any]) -> "MainConfig":
        assert isinstance(data, dict), "MainConfig.from_dict expects a dict"
        allowed = {f.name for f in fields(cls)}
        extra = set(data) - allowed
        assert not extra, f"Unknown fields for MainConfig: {extra}"

        # Why: convert nested mapping to SubConfig instance using its own constructor
        if "subconfig" in data and isinstance(data["subconfig"], dict):
            data = dict(data)  # avoid mutating caller mapping
            data["subconfig"] = SubConfig.from_dict(data["subconfig"])
        return cls(**data)

# YAML helpers used across codebase (simple, deterministic)
def save_dataclass_yaml(obj: Any, path: str) -> None:
    assert hasattr(obj, "to_dict"), "Object must implement to_dict()"
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(obj.to_dict(), fh, sort_keys=False)

def load_dataclass_yaml(cls: Type[T], path: str) -> T:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except FileNotFoundError as e:
        raise AssertionError(f"Config file not found: {path}") from e
    assert isinstance(data, dict), "Top-level config must be a mapping"
    assert hasattr(cls, "from_dict"), f"{cls.__name__} must implement from_dict"
    return cls.from_dict(data)
```

PyTorch / TorchGeometric / Lightning
- Annotate tensor shapes in comments.
- Example: `features: torch.Tensor  # shape: (batch_size, n_nodes, n_features)`
- Prefer explicit device handling and deterministic seeds in training utilities.

Fail-fast example
```python
# Why: downstream processing assumes this config exists; crashing early prevents silent data corruption.
assert config.model_path, "config.model_path is required"
```

HRMS and domain libraries
- Use hrms_utils for parsing/standardizing spectra. Prefer its utilities over ad-hoc parsing.
- Document any domain-specific assumptions (e.g., mass tolerance, ionization mode) in code comments.

Array/tensor shape comments
- Always document shapes where ambiguity exists.
  - Good: `# features: np.ndarray(shape=(n_samples, n_features))`
  - Good: `# node_feats: torch.Tensor  # shape: (batch_size, n_nodes, node_feature_dim)`

Type hints
- Use typing and numpy typing.
- Use explicit return types for functions.
- Avoid Any unless unavoidable; document why.

Naming
- Use long, descriptive names. E.g.:
  - good: `compute_mass_spectrum_similarity_score`
  - bad: `compSim`

Breaking-change propagation
- If you change a function signature or return type, update:
  - callers in the same package
  - tests
  - any serialization/deserialization code
- Remove code that handled the old contract unless the change request explicitly asked for backward compatibility.

---

## Testing and CI
- Add/update unit tests for any changed contract.
- Use polars in tests that exercise dataframe logic.
- Tests should assert shapes and types where relevant (e.g., tensor shapes produced by dataset/collate logic).

---

## Commenting style
- Explain the rationale, trade-offs, and non-obvious constraints.
  - Good: `# Why: use deterministic seed so training runs are reproducible across CI`
  - Bad: `# sets random seed`

---

## Pull request checklist
- All changed modules that depend on modified logic are updated.
- Unit tests updated/added for new contracts.
- No silent fallbacks left behind.
- Dataframe code uses Polars.
- Configs are dataclasses with type hints and documented shapes.
- Domain-specific settings (HRMS tolerances, ionization mode) are documented and validated.

---

## When in doubt
- Prefer clarity and explicit contracts that make reasoning about data and errors straightforward.
- Ask the reviewer if backward compatibility is required before adding fallbacks.
- If a required dependency (like hrms_utils) or config is missing, fail fast and explain the missing requirement in the exception message.