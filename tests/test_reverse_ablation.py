from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src.configs import ReverseAblationConfig, load_yaml_to_dataclass
from src.data.mol_annotation import EMBEDDING_DIMS, FLAT_CLASSES, annotation_column_name
from src.training.reverse_ablation import build_reverse_ablation_arrays


def _targets(ids, labels, embedding):
    n_classes = len(FLAT_CLASSES)
    vectors = [([1.0] + [0.0] * (n_classes - 1)) for _ in ids]
    masks = [([1.0] * n_classes) for _ in ids]
    return pl.DataFrame({
        "spectrum_id": ids,
        "mol_label": labels,
        annotation_column_name("all_classes"): vectors,
        "possible_targets": masks,
        annotation_column_name("chemberta-v3"): [embedding for _ in ids],
    })


@pytest.mark.parametrize(
    "config_path",
    sorted(Path("configs/reverse_ablation").glob("chemberta-v3_*.yaml")),
)
def test_reverse_ablation_configs_preserve_benzodiazepine_mass_key(config_path):
    config = load_yaml_to_dataclass(config_path, ReverseAblationConfig, strict=True)
    mass_map = config.data_config.per_class_max_mass

    assert mass_map["benzodiazepine_1,4"] == 400
    assert "benzodiazepine_1" not in mass_map


def test_reverse_ablation_deduplicates_and_keeps_molecule_ids():
    emb = [0.0] * EMBEDDING_DIMS["chemberta-v3"]
    class_targets = {}
    embedding_targets = {}
    for split, ids, labels in (("train", [1, 2], [10, 20]), ("val", [3], [30]), ("test", [4], [40])):
        frame = _targets(ids, labels, emb)
        class_targets[split] = frame.drop(annotation_column_name("chemberta-v3"))
        embedding_targets[split] = frame.select(["spectrum_id", "mol_label", annotation_column_name("chemberta-v3")])
    arrays = build_reverse_ablation_arrays(
        class_targets, embedding_targets, target_names=[FLAT_CLASSES[0]]
    )
    assert arrays["train"][0].shape == (2, EMBEDDING_DIMS["chemberta-v3"])
    assert arrays["train"][3].tolist() == [10, 20]
    assert arrays["val"][3].tolist() == [30]


def test_reverse_ablation_rejects_duplicate_disagreement():
    emb = [0.0] * EMBEDDING_DIMS["chemberta-v3"]
    frame = _targets([1, 2], [10, 10], emb).drop(annotation_column_name("chemberta-v3"))
    changed = frame.with_columns(
        pl.when(pl.col("spectrum_id") == 2)
        .then(pl.lit([0.0] * len(FLAT_CLASSES)))
        .otherwise(pl.col(annotation_column_name("all_classes")))
        .alias(annotation_column_name("all_classes"))
    )
    embedding = _targets([1, 2], [10, 10], emb).select(["spectrum_id", "mol_label", annotation_column_name("chemberta-v3")])
    with pytest.raises(ValueError, match="disagreeing"):
        build_reverse_ablation_arrays(
            {"train": changed, "val": frame.head(1), "test": frame.head(1)},
            {"train": embedding, "val": embedding.head(1), "test": embedding.head(1)},
            target_names=[FLAT_CLASSES[0]],
        )


def test_reverse_ablation_rejects_nonfinite_embeddings():
    embedding = [0.0] * EMBEDDING_DIMS["chemberta-v3"]
    embedding[3] = np.nan
    embedding[7] = np.inf
    bad_frame = _targets([1], [10], embedding)
    bad_class = bad_frame.drop(annotation_column_name("chemberta-v3"))
    bad_embedding = bad_frame.select(["spectrum_id", "mol_label", annotation_column_name("chemberta-v3")])
    finite = _targets([2], [20], [0.0] * EMBEDDING_DIMS["chemberta-v3"])
    finite_class = finite.drop(annotation_column_name("chemberta-v3"))
    finite_embedding = finite.select(["spectrum_id", "mol_label", annotation_column_name("chemberta-v3")])

    with pytest.raises(ValueError) as error:
        build_reverse_ablation_arrays(
            {"train": bad_class, "val": finite_class, "test": finite_class},
            {"train": bad_embedding, "val": finite_embedding, "test": finite_embedding},
            target_names=[FLAT_CLASSES[0]],
        )

    message = str(error.value)
    assert "split='train'" in message
    assert "mol_label=10" in message
    assert "embedding_annotation='chemberta-v3'" in message
    assert "offending_values=[nan, inf]" in message
    assert "offending_count=2" in message


def test_reverse_ablation_rejects_split_overlap_and_wrong_dimension():
    emb = [0.0] * EMBEDDING_DIMS["chemberta-v3"]
    frame = _targets([1], [10], emb)
    class_frame = frame.drop(annotation_column_name("chemberta-v3"))
    embedding = frame.select(["spectrum_id", "mol_label", annotation_column_name("chemberta-v3")])
    with pytest.raises(ValueError, match="split isolation"):
        build_reverse_ablation_arrays(
            {"train": class_frame, "val": class_frame, "test": class_frame},
            {"train": embedding, "val": embedding, "test": embedding},
            target_names=[FLAT_CLASSES[0]],
        )
    bad = embedding.with_columns(pl.lit([0.0]).alias(annotation_column_name("chemberta-v3")))
    with pytest.raises(ValueError, match="dimension mismatch"):
        build_reverse_ablation_arrays(
            {"train": class_frame, "val": class_frame, "test": class_frame},
            {"train": bad, "val": embedding, "test": embedding},
            target_names=[FLAT_CLASSES[0]],
        )


def test_reverse_ablation_mlp_trains_on_vectors_only(tmp_path):
    from src.configs import ClassifierConfig, FinetuneDataConfig, FinetuneTrainingConfig, ReverseAblationConfig
    from src.training.reverse_ablation import _run_mlp

    data_cfg = FinetuneDataConfig(
        annotations_to_generate=["all_classes", "chemberta-v3"],
        spectral_library_path="library.parquet",
        lmdb_dir=str(tmp_path / "lmdb"),
    )
    training_cfg = FinetuneTrainingConfig(
        random_seed=0,
        epochs=2,
        batch_size=2,
        target_classes=[FLAT_CLASSES[0]],
        train_annotation="all_classes",
        precision="32-true",
    )
    config = ReverseAblationConfig(
        data_config=data_cfg,
        classifier=ClassifierConfig(classifier_type="mlp"),
        training_config=training_cfg,
        output_dir=str(tmp_path / "out"),
    )
    arrays = {}
    for split, ids in (("train", [1, 2]), ("val", [3]), ("test", [4])):
        X = np.zeros((len(ids), 4), dtype=np.float32)
        y = np.zeros((len(ids), 1), dtype=np.float32)
        y[0, 0] = 1.0
        mask = np.ones_like(y)
        arrays[split] = (X, y, mask, np.asarray(ids, dtype=np.int64), None)
    result = _run_mlp(arrays, config, tmp_path / "out")
    assert set(result["per_class_metrics"]) == {"train", "val", "test"}
    assert (tmp_path / "out" / "mlp_classifier.pt").is_file()
    assert (tmp_path / "out" / "predictions.parquet").is_file()
