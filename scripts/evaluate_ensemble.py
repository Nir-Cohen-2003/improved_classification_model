import polars as pl
import numpy as np
import glob
import os

CLASSES = [
    'amphetamine',
    'cathinone',
    'piprazine_benzyl',
    'piprazine_phenyl',
    'fentanyl_common',
    'cannabinoid_aminoalkylindole',
    'benzodiazepine_1,4',
    'benzodiazepine_thein'
]

def load_data(base_glob):
    base_dirs = [d for d in glob.glob(base_glob, recursive=True) if os.path.isdir(d)]
    if not base_dirs:
        raise ValueError(f"No directories found for pattern: {base_glob}")

    single_val_preds = {c: [] for c in CLASSES}
    single_test_preds = {c: [] for c in CLASSES}

    prob_cols = [f'prob_{c}' for c in CLASSES]
    target_cols = [f'target_{c}' for c in CLASSES]
    agg_exprs = [pl.col(c).mean() for c in prob_cols] + [pl.col(c).first() for c in target_cols]

    dfs = []
    for d in base_dirs:
        file_path = os.path.join(d, "test_predictions.parquet")
        if os.path.exists(file_path):
            df = pl.read_parquet(file_path)
        elif os.path.exists(os.path.join(d, "test_predictions.csv")):
            df = pl.read_csv(os.path.join(d, "test_predictions.csv"))
        else:
            continue
        dfs.append(df)

        val_path = os.path.join(d, "val_predictions.parquet")
        if os.path.exists(val_path):
            val_df = pl.read_parquet(val_path)
        elif os.path.exists(os.path.join(d, "val_predictions.csv")):
            val_df = pl.read_csv(os.path.join(d, "val_predictions.csv"))
        else:
            val_df = None

        for c in CLASSES:
            has_test = f'target_{c}' in df.columns and f'prob_{c}' in df.columns
            has_val = val_df is not None and f'target_{c}' in val_df.columns and f'prob_{c}' in val_df.columns
            if has_val and has_test:
                single_val_preds[c].append(val_df.select(['spectrum_id', f'target_{c}', f'prob_{c}']))
                single_test_preds[c].append(df.select(['spectrum_id', f'target_{c}', f'prob_{c}']))
            elif has_test and not has_val:
                print(f"Warning: Directory {d} missing val predictions for class {c}; skipping for single-model baseline.")

    if not dfs:
        raise ValueError(f"No top-level prediction files found in directories matched by {base_glob}")

    combined = pl.concat(dfs, how="diagonal_relaxed")
    df_ensemble = combined.group_by('spectrum_id').agg(agg_exprs)
    return df_ensemble, single_val_preds, single_test_preds

def calc_metrics(y_true, y_prob, threshold):
    # Filter out nulls
    mask = ~(np.isnan(y_true) | np.isnan(y_prob))
    y_true = y_true[mask]
    y_prob = y_prob[mask]

    y_pred = (y_prob >= threshold).astype(int)
    tp = ((y_pred == 1) & (y_true == 1)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()

    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0

    def f_beta(r, p, beta):
        if r == 0 and p == 0:
            return 0.0
        return (1 + beta**2) * (p * r) / ((beta**2 * p) + r)

    return {
        'threshold': threshold,
        'recall': recall,
        'precision': precision,
        'f1': f_beta(recall, precision, 1),
        'f2': f_beta(recall, precision, 2),
        'f3': f_beta(recall, precision, 3),
        'f4': f_beta(recall, precision, 4)
    }

def calculate_all_metrics(df_ensemble, thresholds, single_val_preds, single_test_preds):
    results = []
    for cls in CLASSES:
        if f'target_{cls}' not in df_ensemble.columns or f'prob_{cls}' not in df_ensemble.columns:
            continue
            
        y_true = df_ensemble[f'target_{cls}'].to_numpy()
        y_prob = df_ensemble[f'prob_{cls}'].to_numpy()

        # Precompute metrics for single models on val (selection) and test (reporting)
        single_val_metrics = []
        single_test_metrics = []
        for val_df, test_df in zip(single_val_preds[cls], single_test_preds[cls]):
            y_true_val = val_df[f'target_{cls}'].to_numpy()
            y_prob_val = val_df[f'prob_{cls}'].to_numpy()
            y_true_test = test_df[f'target_{cls}'].to_numpy()
            y_prob_test = test_df[f'prob_{cls}'].to_numpy()
            
            val_thresh_metrics = {}
            test_thresh_metrics = {}
            for t in thresholds:
                val_thresh_metrics[t] = calc_metrics(y_true_val, y_prob_val, t)
                test_thresh_metrics[t] = calc_metrics(y_true_test, y_prob_test, t)
            single_val_metrics.append(val_thresh_metrics)
            single_test_metrics.append(test_thresh_metrics)

        for t in thresholds:
            metrics = calc_metrics(y_true, y_prob, t)
            metrics['class'] = cls
            
            # Select best single model by validation performance, report its test performance
            if single_val_metrics and single_test_metrics:
                best_f1_idx = max(range(len(single_val_metrics)), key=lambda i: single_val_metrics[i][t]['f1'])
                best_f1 = single_test_metrics[best_f1_idx][t]['f1']
                
                best_f2_idx = max(range(len(single_val_metrics)), key=lambda i: single_val_metrics[i][t]['f2'])
                best_f2 = single_test_metrics[best_f2_idx][t]['f2']
                
                best_f3_idx = max(range(len(single_val_metrics)), key=lambda i: single_val_metrics[i][t]['f3'])
                best_f3 = single_test_metrics[best_f3_idx][t]['f3']
                
                best_f4_idx = max(range(len(single_val_metrics)), key=lambda i: single_val_metrics[i][t]['f4'])
                best_f4 = single_test_metrics[best_f4_idx][t]['f4']
            else:
                best_f1 = 0.0
                best_f2 = 0.0
                best_f3 = 0.0
                best_f4 = 0.0
            
            metrics['f1_over_best_single'] = metrics['f1'] - best_f1
            metrics['f2_over_best_single'] = metrics['f2'] - best_f2
            metrics['f3_over_best_single'] = metrics['f3'] - best_f3
            metrics['f4_over_best_single'] = metrics['f4'] - best_f4

            results.append(metrics)

    return pl.DataFrame(results)

if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Evaluate an ensemble of models from multiple experiment runs.")
    parser.add_argument("glob_pattern", type=str, help="Glob pattern matching the parent directories of experiment runs. (e.g., 'logs/run_*')")
    
    parser.add_argument("--thresholds", nargs="+", type=float, 
                        default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
                        help="Space-separated list of thresholds to evaluate (e.g., 0.1 0.5 0.9)")
    parser.add_argument("-o", "--output", type=str, default="ensemble_results",
                        help="Base name for output files without extension (default: 'ensemble_results')")

    args = parser.parse_args()

    print(f"Loading global-model data for pattern: {args.glob_pattern}")
    
    try:
        df_ensemble, single_val_preds, single_test_preds = load_data(args.glob_pattern)
    except Exception as e:
        print(f"Error loading data: {e}")
        sys.exit(1)
        
    print(f"Ensemble predictions shape: {df_ensemble.shape}")
    print(f"Calculating metrics for thresholds: {args.thresholds}")
    
    metrics_df = calculate_all_metrics(df_ensemble, args.thresholds, single_val_preds, single_test_preds)
    
    out_parquet = f"{args.output}.parquet"
    out_excel = f"{args.output}.xlsx"
    
    metrics_df.write_parquet(out_parquet)
    print(f"Saved results to {out_parquet}")
    
    try:
        metrics_df.write_excel(out_excel)
        print(f"Saved results to {out_excel}")
    except Exception as e:
        print(f"Failed to write Excel file (missing dependencies like xlsxwriter or fastexcel?). Error: {e}")
        out_csv = f"{args.output}.csv"
        metrics_df.write_csv(out_csv)
        print(f"Saved results to CSV instead: {out_csv}")
