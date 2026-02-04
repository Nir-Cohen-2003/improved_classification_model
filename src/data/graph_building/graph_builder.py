import polars as pl
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric import EdgeIndex
from torch_geometric.transforms import AddLaplacianEigenvectorPE, AddRandomWalkPE, VirtualNode, Compose, virtual_node
from time import time
from typing import List, Iterable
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
        inference: Whether the data contains molecular information
    """

    graph_type = data_config.graph_type

    # Required columns depend on whether we're doing inference or training
    required_columns = [
            'precursor_mass', 'clean_spectrum_formula_array',
            'clean_spectrum_intensity', 'spectrum_DBE', 'num_clean_peaks',
            'Collision_energy_NCE', 'spectrum_id', 'Ion_mode']
    if not inference:
        # mol_annotation is provided during data preparation now (instead of smiles)
        required_columns.extend(['mol_annotation', 'mol_label'])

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
    data = data.sort(pl.col('precursor_mass'))
    
    data = data.with_columns(pl.col('precursor_mass').round(4))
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
        case "all_to_all":
            data = data.with_columns(pl.col('num_clean_peaks').map_batches(function=get_edges_all_to_all, return_dtype=pl.List(pl.Int64),is_elementwise=True).alias('edges'))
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
        'precursor_mass',
        'spectrum_id',
        'edges',
        'Ion_mode'  
    ]
    if not inference:
        columns_to_select.extend(['mol_annotation', 'mol_label'])
        
    data = data.select(columns_to_select)
    
    # Initialize graphs list
    graphs: List[Data] = []
    if __name__ == '__main__':
        mode_str = "inference" if inference else "training"
        print(f"converting {num_spectra} spectra to graphs for {mode_str}...")

    
    
    for row in data.iter_rows(named=True):
        # Build node features
        num_frag = row['num_clean_peaks']

        try:
            formulas_np_arr = np.array(row['clean_spectrum_formula_array'], dtype=np.float32).reshape(num_frag, data_config.formula_length)
        except Exception as e:
            print(f"num_frag: {num_frag}, cleaned_formulas: {row['clean_spectrum_formula_array']}, spectrum_id: {row['spectrum_id']}")
            raise e
        dbe_arr = np.array(row['spectrum_DBE'], dtype=np.float32).reshape(num_frag, 1)
        intensity_arr = np.array(row['clean_spectrum_intensity'], dtype=np.float32).reshape(num_frag, 1)
        
        # Other metadata
        energy_val = row['Collision_energy_NCE']
        mass_val = row['precursor_mass']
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

        # determine expected per-edge length
        if graph_type == "undirected_tree":
            per_edge_len = 2 + data_config.formula_length # 2 for indexes
        elif graph_type == "anti_directed_tree":
            per_edge_len = 3 + data_config.formula_length # 2 for indexes, 1 for direction flag
        elif graph_type == "all_to_all":
            per_edge_len = 2  # 2 for indexes and no additional features
        else:
            raise ValueError(f"Unknown graph_type: {graph_type}")

        if edges_arr.size % per_edge_len != 0:
            raise ValueError(
                f"Edge array length {edges_arr.size} is not divisible by expected per-edge length {per_edge_len}. "
                "This indicates a mismatch between edge generation and config (formula_length / graph_type)."
            )
        edges_arr = edges_arr.reshape(-1, per_edge_len)
        edge_index = edges_arr[:, :2].T
        edge_index = torch.tensor(edge_index, dtype=torch.long).contiguous()
        edge_attr = edges_arr[:, 2:]
        edge_attr = torch.tensor(edge_attr, dtype=torch.float32)

        # Convert to PyTorch tensors
        x = torch.tensor(nodes_arr, dtype=torch.float32)

        # Create graph data with different attributes based on mode
        if inference:
            g = Data(
                x=x,
                edge_index=edge_index, 
                edge_attr=edge_attr,
                energy=torch.tensor(energy_val, dtype=x.dtype),
                mass=torch.tensor(mass_val, dtype=x.dtype),
                spectrum_id=torch.tensor(row['spectrum_id'], dtype=torch.int64)
                # mol_label is not used in inference, but we still need to create it due to tech debt, so we use the label as id
            )
        else:
            # Training mode - include annotation and labels
            # Determine dtype: if fingerprint (int8 in polars/numpy), keep as int8. If class (float32), keep as float32.
            # We avoid explicit casting to float32 here to save memory for fingerprints.
            target_dtype = np.float32
            if data_config.mol_annotation == "fingerprint":
                target_dtype = np.int8
                
            molecular_annotation = np.array(row['mol_annotation'], dtype=target_dtype).reshape(1, -1)
            # Use torch.from_numpy to preserve dtype (int8 -> int8)
            mol_annotation = torch.from_numpy(molecular_annotation)
            
            label_val = row['mol_label']
            id_val = row['spectrum_id']

            g = Data(
                x=x,
                y=mol_annotation,
                edge_index=edge_index, 
                edge_attr=edge_attr,
                energy=torch.tensor(energy_val, dtype=x.dtype),
                spectrum_id=torch.tensor(id_val, dtype=torch.int64),
                mol_label=torch.tensor(label_val, dtype=torch.int64),
                mass=torch.tensor(mass_val, dtype=x.dtype),
            )
        
        g.edge_index = EdgeIndex(g.edge_index)
            
        graphs.append(g)

    end_graph_gen = time()

    if __name__ == '__main__':
        print(f"Data preparation time: {end_data_prep - start_data_prep:.2f}s")
        print(f"Edge generation time: {end_edge_gen - start_edge_gen:.2f}s")
        print(f"Graph generation time: {end_graph_gen - start_graph_gen:.2f}s")
        print(f"Total processing time for {num_spectra} spectra: {end_graph_gen - start_data_prep:.2f}s")   

    return graphs
