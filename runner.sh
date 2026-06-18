#!/usr/bin/env bash
set -euo pipefail

cd /home/analytit_admin/dev/tidy_amphetamines

# Abort early if pixi is not available; avoids silent no-ops later.
command -v pixi >/dev/null || { echo "pixi not found in PATH"; exit 1; }

# =============================================================================
# Phase 1: Run with current configs (v18 + mces)
# =============================================================================
echo "=== Phase 1: Running with current configs (v18 + mces) ==="
pixi run finetune-random-forest
pixi run finetune-xgboost
pixi run finetune-mlp-on-head
pixi run finetune-from-encoder
pixi run finetune-tabicl
pixi run finetune-tabpfn

# =============================================================================
# Phase 2: Edit configs -> v17 + multilabel stratified
# =============================================================================
echo "=== Phase 2: Editing configs to v17 + multilabel stratified ==="
# Finetune: pretrained model v18 -> v17
sed -i 's|version_18|version_17|g' configs/finetune/training_from_encoder.yaml
# Finetune data: mces -> multilabel_stratified
sed -i 's|splitting_method: mces|splitting_method: multilabel_stratified|g' configs/finetune/data.yaml
sed -i 's|mces_0.1_0.1_42|multilabel_stratified_0.1_0.1_42|g' configs/finetune/data.yaml
# Pretrain encoder data: mces -> multilabel_stratified
sed -i 's|splitting_method: mces|splitting_method: multilabel_stratified|g' configs/pretrain_encoder/data.yaml
sed -i 's|mces_0.1_0.1_42|multilabel_stratified_0.1_0.1_42|g' configs/pretrain_encoder/data.yaml

# =============================================================================
# Phase 3: Re-run with edited configs (v17 + multilabel stratified)
# =============================================================================
echo "=== Phase 3: Re-running with edited configs (v17 + multilabel stratified) ==="
pixi run finetune-random-forest
pixi run finetune-xgboost
pixi run finetune-mlp-on-head
pixi run finetune-from-encoder
pixi run finetune-tabicl
pixi run finetune-tabpfn

# =============================================================================
# Phase 4: Four encoder pretraining runs
# (fingerprint / chemberta-v3) × (multilabel_stratified / mces)
# =============================================================================
echo "=== Phase 4: Four encoder pretraining runs ==="

# Helper to restore encoder training config back to chemeleon + multilabel_stratified
restore_encoder_configs() {
  sed -i 's|train_annotation: fingerprint|train_annotation: chemeleon|g' configs/pretrain_encoder/training.yaml
  sed -i 's|train_annotation: chemberta-v3|train_annotation: chemeleon|g' configs/pretrain_encoder/training.yaml
  sed -i 's|splitting_method: mces|splitting_method: multilabel_stratified|g' configs/pretrain_encoder/data.yaml
  sed -i 's|mces_0.1_0.1_42|multilabel_stratified_0.1_0.1_42|g' configs/pretrain_encoder/data.yaml
}

# Run 1: fingerprint + multilabel_stratified
echo "--- Run 1: fingerprint + multilabel_stratified ---"
sed -i 's|train_annotation: chemeleon|train_annotation: fingerprint|g' configs/pretrain_encoder/training.yaml
pixi run train-pretrain-encoder

# Run 2: fingerprint + mces
echo "--- Run 2: fingerprint + mces ---"
sed -i 's|splitting_method: multilabel_stratified|splitting_method: mces|g' configs/pretrain_encoder/data.yaml
sed -i 's|multilabel_stratified_0.1_0.1_42|mces_0.1_0.1_42|g' configs/pretrain_encoder/data.yaml
pixi run train-pretrain-encoder

# Run 3: chemberta-v3 + mces
echo "--- Run 3: chemberta-v3 + mces ---"
sed -i 's|train_annotation: fingerprint|train_annotation: chemberta-v3|g' configs/pretrain_encoder/training.yaml
pixi run train-pretrain-encoder

# Run 4: chemberta-v3 + multilabel_stratified
echo "--- Run 4: chemberta-v3 + multilabel_stratified ---"
sed -i 's|splitting_method: mces|splitting_method: multilabel_stratified|g' configs/pretrain_encoder/data.yaml
sed -i 's|mces_0.1_0.1_42|multilabel_stratified_0.1_0.1_42|g' configs/pretrain_encoder/data.yaml
pixi run train-pretrain-encoder

# Restore encoder configs
echo "--- Restoring encoder configs ---"
restore_encoder_configs

# =============================================================================
# Phase 5: Hyperparameter tuning on encoder (chemeleon, multilabel_stratified, cosine)
# =============================================================================
echo "=== Phase 5: Hyperparameter tuning on encoder (chemeleon, multilabel_stratified, cosine) ==="

# Ensure encoder data uses multilabel_stratified split
sed -i 's|splitting_method: mces|splitting_method: multilabel_stratified|g' configs/pretrain_encoder/data.yaml
sed -i 's|mces_0.1_0.1_42|multilabel_stratified_0.1_0.1_42|g' configs/pretrain_encoder/data.yaml

# Write a dedicated tuning config for this run
cat > configs/pretrain_encoder/tuning_chemeleon.yaml << 'EOF'
# Stage 1: Encoder Pretraining - Tuning Configuration (chemeleon, cosine)
tuning_config:
  trials: 50
  direction: maximize
  study_name: chemeleon_encoder_tuning
  n_jobs: 1
  seed: 42
  epochs_per_trial: 100

  lr_min: 1.0e-05
  lr_max: 0.005

  hidden_dim_choices:
    - 8
    - 16
    - 32
  depth_min: 2
  depth_max: 2
  dropout_min: 0.0
  dropout_max: 0.3

  optimizer_choices:
    - adam
    - sgd
    - muon

  conv_type_choices:
    - GTConv

  pooling_choices:
    - TopK
    - SAG
    - Transformer
    - GTPool

  batch_size_choices:
    - 64

  transformer_gate_choices:
    - true
    - false
  transformer_qkv_bias_choices:
    - true
    - false

  node_featurizer_type_choices:
    - learned
    - pos-cos
    - none
  edge_featurizer_type_choices:
    - none
    - learned

  gnn_heads_choices:
    - 4
    - 8
    - 16

  pooling_transformer_heads_choices:
    - 4
    - 8
  pooling_transformer_dim_feedforward_choices:
    - 8
    - 16
    - 32

  pooling_gt_ffn_expansion_choices:
    - 2
    - 4
  pooling_gt_concat_heads_choices:
    - true
    - false

  gt_pooling_aggregators_choices:
    - [sum]
    - [mean]
    - [sum, mean]

  embedding_loss_type_choices:
    - mse
    - cosine
    - mse_cosine
EOF

# Run tuning directly (pixi task hardcodes --tuning-config, so invoke python explicitly)
python -m src.training.hyperparam_tune \
  --stage pretrain \
  --data-config configs/pretrain_encoder/data.yaml \
  --model-config configs/pretrain_encoder/model.yaml \
  --training-config configs/pretrain_encoder/training.yaml \
  --tuning-config configs/pretrain_encoder/tuning_chemeleon.yaml

# =============================================================================
# Phase 6: Train encoder with best tuning config (will be version 23)
# =============================================================================
echo "=== Phase 6: Training encoder with best tuning config (version 23) ==="

python3 << 'PYEOF'
import json
import yaml
from pathlib import Path

tuning_results = json.loads(Path('tuning_results.json').read_text())
log_dir = Path(tuning_results['log_dir'])
summary = json.loads((log_dir / 'study_summary.json').read_text())
best_num = summary['best_trial']['number']
trial_cfg = json.loads((log_dir / f'trial_{best_num}' / 'trial_config.json').read_text())

def write_yaml(path, top_key, data):
    header = f"# Auto-generated from tuning best trial #{best_num}\n"
    content = yaml.dump({top_key: data}, default_flow_style=False, sort_keys=False)
    Path(path).write_text(header + content)

write_yaml('configs/pretrain_encoder/model.yaml', 'model_config', trial_cfg['model_config'])
write_yaml('configs/pretrain_encoder/training.yaml', 'training_config', trial_cfg['training_config'])
print(f"Applied best trial #{best_num} configs to pretrain_encoder/")
PYEOF

pixi run train-pretrain-encoder

# =============================================================================
# Phase 7: Finetune from best encoder (version 23) for all stage-1 options
# =============================================================================
echo "=== Phase 7: Finetuning from best encoder (version 23) ==="

# Ensure finetune data uses multilabel_stratified split
sed -i 's|splitting_method: mces|splitting_method: multilabel_stratified|g' configs/finetune/data.yaml
sed -i 's|mces_0.1_0.1_42|multilabel_stratified_0.1_0.1_42|g' configs/finetune/data.yaml

# Point all finetune-from-encoder tasks to the new best checkpoint
sed -i 's|checkpoint_path: logs/gnn_pretrain/version_[0-9]*/best_model.ckpt|checkpoint_path: logs/gnn_pretrain/version_23/best_model.ckpt|g' configs/finetune/training_from_encoder.yaml

pixi run finetune-random-forest
pixi run finetune-xgboost
pixi run finetune-mlp-on-head
pixi run finetune-from-encoder
pixi run finetune-tabicl
pixi run finetune-tabpfn

echo "=== All runs complete ==="
