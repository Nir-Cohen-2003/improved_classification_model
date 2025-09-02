from hrms_utils.formula_annotation import annotate_chromatogram_with_formulas
import polars as pl
import torch
from torch_geometric.loader import DataLoader as PyGDataLoader
from torch_geometric.data import Batch
import numpy as np
from pathlib import Path

from ..training.trainer import GNNLitModule
from ..data.data_preprocessing import prepare_inference_data
from ..data.graph_building.graph_builder import get_graphs
from ..config import DataConfig, ModelConfig


def run_inference(
    spectra_df: pl.DataFrame,
    model: GNNLitModule,
    data_config: DataConfig,
    batch_size: int = 256,
) -> pl.DataFrame:
    """
    Runs inference on a DataFrame of spectra.

    Args:
        spectra_df: A DataFrame containing spectral data. Must include a unique 'peak_id' column.
        model: The trained GNNLitModule model.
        data_config: The data configuration object.
        batch_size: The batch size for the DataLoader.

    Returns:
        A DataFrame with 'peak_id' and the model's predictions ('score_amphetamine', 'score_other').
    """
    if "peak_id" not in spectra_df.columns:
        raise ValueError("Input DataFrame for inference must contain a 'peak_id' column.")

    # 1. Prepare data for inference
    inference_df = prepare_inference_data(spectra_df)

    # 2. Create graphs
    graphs = get_graphs(inference_df, data_config, inference=True)
    if not graphs:
        return pl.DataFrame({"peak_id": [], "score_amphetamine": [], "score_other": []})

    # 3. Create DataLoader
    inference_loader = PyGDataLoader(
        graphs,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=Batch.from_data_list,
    )

    # 4. Run model predictions
    model.eval()  # Set model to evaluation mode
    device = next(model.parameters()).device
    
    all_peak_ids = []
    all_predictions = []

    with torch.no_grad():
        for batch in inference_loader:
            batch = batch.to(device)
            logits = model(batch)
            # Apply softmax to get probabilities
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            
            all_peak_ids.extend(batch.id.cpu().numpy())
            all_predictions.append(probs)

    predictions_np = np.concatenate(all_predictions, axis=0)

    # 5. Format results into a DataFrame
    results_df = pl.DataFrame({
        "peak_id": all_peak_ids,
        "score_amphetamine": predictions_np[:, 0],
        "score_other": predictions_np[:, 1]
    })

    return results_df


if __name__ == '__main__':
    # This is an example of how to use the inference pipeline.
    # You will need to replace the placeholder paths and data loading.

    # --- Configuration ---
    # Ensure these match the configurations used for training the model
    DATA_CONFIG = DataConfig(graph_type="undirected_tree", formula_length=6)
    MODEL_CONFIG = ModelConfig(graph_type="undirected_tree", formula_length=6)
    CHECKPOINT_PATH = "path/to/your/best-model.ckpt" # IMPORTANT: Update this path

    # --- Load Model ---
    print(f"Loading model from checkpoint: {CHECKPOINT_PATH}")
    lit_model = GNNLitModule.load_from_checkpoint(
        checkpoint_path=CHECKPOINT_PATH,
        # Provide the necessary arguments that were saved with the model
        model=None, # The model architecture will be loaded from the checkpoint
        training_config=None, # Not needed for inference
        map_location=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    )
    print("Model loaded successfully.")

    # --- Load and Prepare Data (Example) ---
    # In a real scenario, you would load your chromatogram data here.
    # For this example, we'll create a dummy DataFrame.
    # The structure should match what `prepare_inference_data` expects.
    # IMPORTANT: You need to generate this data from your chromatogram.
    
    # Let's assume you have a parquet file from your chromatogram processing
    # chromatogram_features_path = "path/to/your/chromatogram_features.parquet"
    # try:
    #     input_spectra = pl.read_parquet(chromatogram_features_path)
    # except Exception as e:
    #     print(f"Could not load example data: {e}")
    #     print("Please prepare your input data and update the path.")
    #     input_spectra = pl.DataFrame() # Empty DF

    # if not input_spectra.is_empty():
    #     # --- Run Inference ---
    #     print("Running inference...")
    #     results = run_inference(
    #         spectra_df=input_spectra,
    #         model=lit_model,
    #         data_config=DATA_CONFIG
    #     )
    #     print("Inference complete.")
    #     print("Results:")
    #     print(results)

    #     # You can now save or further process the results
    #     results.write_csv("inference_results.csv")
    #     print("Results saved to inference_results.csv")

    print("\nInference script example is set up. Please update the checkpoint path and data loading logic.")