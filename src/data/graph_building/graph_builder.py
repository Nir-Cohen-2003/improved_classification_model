import polars as pl
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric import EdgeIndex
from torch_geometric.transforms import AddLaplacianEigenvectorPE, AddRandomWalkPE, VirtualNode, Compose, virtual_node
from time import time
from typing import List, Iterable
from hrms_utils.rdkit import get_fp_polars, sanitize_smiles_polars
from .mol_annotation import is_amphetamine_polars
from .edge_generation import get_edges_undirected_tree, get_edges_antidirected_tree, get_edges_all_to_all
from ...config import DataConfig
####################################### graph creation ############################



def get_graphs(
    data: pl.DataFrame | pl.LazyFrame,
    data_config: DataConfig,
    inference: bool = False,
) -> List[Data]:
    """
    Create graphs for training or inference.
    Args:
        data: Input dataframe with spectrum data
        data_config: Data configuration (from config.py)
        config: MSEncoder configuration
        inference: If True, skip fingerprint generation (no SMILES/NIST_ID needed)
    """

    graph_type = data_config.graph_type

    # Required columns depend on whether we're doing inference or training
    required_columns = [
            'PrecursorMZ', 'clean_spectrum_formula_array',
            'clean_spectrum_intensity', 'spectrum_DBE', 'num_clean_peaks',
            'Collision_energy_NCE', 'mol_label','Ion_mode']
    if not inference:
        required_columns.extend(['CanonicalSMILES', 'NIST_ID'])
    
    if isinstance(data, pl.LazyFrame):
        present_columns = data.collect_schema().names()
    elif isinstance(data, pl.DataFrame):
        present_columns = data.columns
    missing_columns = [col for col in required_columns if col not in present_columns]
    if missing_columns:
        raise ValueError(f"Missing required columns in dataframe: {missing_columns}")

    ########### end of testing that stuff are present ############

    data = data.select(required_columns)

    if isinstance(data, pl.LazyFrame):
        data = data.collect()

    start_data_prep = time()
    data = data.sort(pl.col('PrecursorMZ'))
    
    # Only process SMILES and fingerprints if not doing inference
    if not inference:
        data = data.with_columns(pl.col('CanonicalSMILES').map_batches(function=sanitize_smiles_polars, return_dtype=pl.String, is_elementwise=True).alias('smiles'))
        end_smiles_clean = time()
        match data_config.mol_annotation:
            case "fingerprint":
                data = data.with_columns(pl.col('smiles').map_batches(function=lambda smiles: get_fp_polars(smiles, data_config.fingerprint_params), return_dtype=pl.Array(pl.Float32, data_config.fingerprint_params.fpSize), is_elementwise=True).alias('mol_annotation')) #type: ignore
                end_fingerprint = time()
            case "amphetamine":
                data = data.with_columns(pl.col('smiles').map_batches(function=is_amphetamine_polars, return_dtype=pl.Array(inner=pl.Float32, shape=(2,)), is_elementwise=True).alias('mol_annotation'))

    data = data.with_columns(pl.col('PrecursorMZ').round(4))
    num_spectra = data.height
    if num_spectra == 0:
        return []
    end_data_prep = time()
    start_edge_gen = time()

    match graph_type:
        case "undirected_tree":
            data = data.with_columns(pl.col('clean_spectrum_formula_array').map_batches(lambda spec: get_edges_undirected_tree(spectra=spec,formula_length=data_config.formula_length), return_dtype=pl.List(pl.Int64),is_elementwise=True).alias('edges'))
        case "anti_directed_tree":
            data = data.with_columns(pl.col('clean_spectrum_formula_array').map_batches(lambda spec: get_edges_antidirected_tree(spectra=spec,formula_length=data_config.formula_length), return_dtype=pl.List(pl.Int64),is_elementwise=True).alias('edges'))
        case _:
            raise ValueError(f"Invalid graph type: {graph_type}")
    end_edge_gen = time()
    start_graph_gen = time()
    
    # Select columns based on inference mode
    columns_to_select = [
        'clean_spectrum_formula_array',
        'clean_spectrum_intensity',     
        'spectrum_DBE',
        'num_clean_peaks',
        'Collision_energy_NCE',
        'PrecursorMZ',
        'mol_label',
        'edges',
        'Ion_mode'  
    ]
    if not inference:
        columns_to_select.extend(['mol_annotation', 'NIST_ID'])
        
    data = data.select(columns_to_select)
    
    # Initialize graphs list
    graphs: List[Data] = []
    if __name__ == '__main__':
        mode_str = "inference" if inference else "training"
        print(f"converting {num_spectra} spectra to graphs for {mode_str}...")

    
    
    for row in data.iter_rows(named=True):
        # Build node features
        num_frag = row['num_clean_peaks']
        formulas_np_arr = np.array(row['clean_spectrum_formula_array'], dtype=np.float32).reshape(num_frag, data_config.formula_length)
        dbe_arr = np.array(row['spectrum_DBE'], dtype=np.float32).reshape(num_frag, 1)
        intensity_arr = np.array(row['clean_spectrum_intensity'], dtype=np.float32).reshape(num_frag, 1)
        
        # Other metadata
        energy_val = row['Collision_energy_NCE']
        mass_val = row['PrecursorMZ']
        ion_mode_val = row['Ion_mode']

        # Create energy feature for nodes
        energy_node_arr = np.full((num_frag, 1), energy_val, dtype=np.float32)
        # divide by 100 so the enrgy is at most around 1.0
        energy_node_arr /= 100.0
        # Create one-hot encoded ion_mode feature for nodes
        if ion_mode_val == 'P':
            ion_mode_one_hot = np.array([1.0, 0.0], dtype=np.float32)
        elif ion_mode_val == 'N':
            ion_mode_one_hot = np.array([0.0, 1.0], dtype=np.float32)
        else:
            #those are the only 2 ion modes that can exist, so if we get here, it means the data is corrupted
            raise ValueError(f"Invalid ion mode value: {ion_mode_val}")
        ion_mode_node_arr = np.tile(ion_mode_one_hot, (num_frag, 1))
        
        nodes_arr = np.concatenate([formulas_np_arr, dbe_arr, intensity_arr, energy_node_arr, ion_mode_node_arr], axis=1)
        
        # Convert edges to COO format
        edges_arr = np.array(row['edges'], dtype=np.int64)
        edges_arr = edges_arr.reshape(-1, data_config.num_edge_features+2)
        edge_index = edges_arr[:, :2].T
        edge_index = torch.tensor(edge_index, dtype=torch.long).contiguous()

        edges_attr = edges_arr[:, 2:]
        edge_attr = torch.tensor(edges_attr, dtype=torch.float32)

        # Convert to PyTorch tensors
        x = torch.tensor(nodes_arr, dtype=torch.float32)

        # Create graph data with different attributes based on mode
        if inference:
            label_val = row['mol_label']
            g = Data(
                x=x,
                edge_index=edge_index, 
                edge_attr=edge_attr,
                energy=torch.tensor(energy_val, dtype=x.dtype),
                mass=torch.tensor(mass_val, dtype=x.dtype),
                label=torch.tensor(label_val, dtype=torch.int64),
                #id is not used in inference, but we still need to create it due to tech debt, so we use the label as id
                id=torch.tensor(label_val, dtype=torch.int64)
            )
        else:
            # Training mode - include fingerprint and labels
            fp_arr = np.array(row['mol_annotation'], dtype=np.float32).reshape(1, -1)
            y = torch.tensor(fp_arr, dtype=torch.float32)
            label_val = row['mol_label']
            id_val = row['NIST_ID']
            
            g = Data(
                x=x,
                y=y,
                edge_index=edge_index, 
                edge_attr=edge_attr,
                energy=torch.tensor(energy_val, dtype=x.dtype),
                id=torch.tensor(id_val, dtype=torch.int64),
                label=torch.tensor(label_val, dtype=torch.int64),
                mass=torch.tensor(mass_val, dtype=x.dtype),
            )
        
        g.edge_index = EdgeIndex(g.edge_index)
            
        graphs.append(g)

    end_graph_gen = time()

    if __name__ == '__main__':
        print(f"Data preparation time: {end_data_prep - start_data_prep:.2f}s")
        if not inference:
            print(f"SMILES cleaning time: {end_smiles_clean - start_data_prep:.2f}s")
            print(f"Fingerprint generation time: {end_fingerprint - end_smiles_clean:.2f}s")
        print(f"Edge generation time: {end_edge_gen - start_edge_gen:.2f}s")
        print(f"Graph generation time: {end_graph_gen - start_graph_gen:.2f}s")
        print(f"Total processing time for {num_spectra} spectra: {end_graph_gen - start_data_prep:.2f}s")   

    return graphs
