import polars as pl
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric import EdgeIndex
from torch_geometric.transforms import AddLaplacianEigenvectorPE, AddRandomWalkPE, VirtualNode, Compose, virtual_node
from time import time
from numba import jit
from typing import List, Iterable
from hrms_utils.rdkit.fingerprint import get_fp_polars, FingerprintParams
from hrms_utils.rdkit.mol import sanitize_smiles_polars
from MSEncoderConfig import MSEncoderConfig
####################################### graph creation ############################
def get_graphs(
    data: pl.DataFrame | pl.LazyFrame,
    config: MSEncoderConfig,
    inference: bool = False,
) -> List[Data]:
    """
    Create graphs for training or inference.
    
    Args:
        data: Input dataframe with spectrum data
        config: MSEncoder configuration
        inference: If True, skip fingerprint generation (no SMILES/NIST_ID needed)
    """

    fp_config = config.fingerprint if not inference else None
    graph_type = config.graph_type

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


    # Initialize PE transform if k > 0
    pe_transform = None
    match config.positional_encoding_type:
        case "laplacian":
            pe_transform = AddLaplacianEigenvectorPE(
                k=config.positional_encoding_dim, 
                attr_name='pe', 
                is_undirected=False)
        case "random":
            pe_transform = AddRandomWalkPE(
                walk_length=config.positional_encoding_dim,
                attr_name='pe')
    transform = Compose([
        pe_transform,
        VirtualNode()]
    )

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
        data = data.with_columns(pl.col('smiles').map_batches(function=lambda smiles: get_fp_polars(smiles, fp_config), return_dtype=pl.Array(pl.Float32, fp_config.fpSize), is_elementwise=True).alias('fingerprint'))
        end_fingerprint = time()
    
    data = data.with_columns(pl.col('PrecursorMZ').round(4))
    num_spectra = data.height
    if num_spectra == 0:
        return []
    end_data_prep = time()
    start_edge_gen = time()

    match graph_type:
        case "undirected_tree":
            data = data.with_columns(pl.col('clean_spectrum_formula_array').map_batches(lambda spec: get_edges_undirected_tree(spectra=spec,formula_length=config.formula_length), return_dtype=pl.List(pl.Int64),is_elementwise=True).alias('edges'))
        case "anti_directed_tree":
            data = data.with_columns(pl.col('clean_spectrum_formula_array').map_batches(lambda spec: get_edges_antidirected_tree(spectra=spec,formula_length=config.formula_length), return_dtype=pl.List(pl.Int64),is_elementwise=True).alias('edges'))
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
        columns_to_select.extend(['fingerprint', 'NIST_ID'])
        
    data = data.select(columns_to_select)
    
    # Initialize graphs list
    graphs: List[Data] = []
    if __name__ == '__main__':
        mode_str = "inference" if inference else "training"
        print(f"converting {num_spectra} spectra to graphs for {mode_str}...")

    
    
    for row in data.iter_rows(named=True):
        # Build node features
        num_frag = row['num_clean_peaks']
        formulas_np_arr = np.array(row['clean_spectrum_formula_array'], dtype=np.float32).reshape(num_frag, config.formula_length)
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
        edges_arr = edges_arr.reshape(-1, config.num_edge_features+2)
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
            fp_arr = np.array(row['fingerprint'], dtype=np.float32).reshape(1, -1)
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
        
        g = transform(g)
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

def concat_spectra(formula_array:list,dbe:list[float],intensity:list[float]):
    new_spectra = []
    for i in range(len(formula_array)):
        formula = formula_array[i]
        dbe_ = dbe[i]
        intensity_ = intensity[i]
        formula_len = len(formula)
        # Convert to numpy arrays
        spec = np.zeros((formula_len+2), dtype=np.float32)
        spec[0:formula_len] = formula
        spec[formula_len] = dbe_
        spec[formula_len+1] = intensity_
        # concatenate to a single array
        new_spectra.append(spec)
    return new_spectra

def concat_spectra_udf(formula_array_series, dbe_series, intensity_series):
    '''
    Concatenate the formula array, DBE, and intensity into a single array for each spectrum.
    Args:
        formula_array_series: A series of formula arrays.
        dbe_series: A series of DBE values.
        intensity_series: A series of intensity values.
    Returns:
        A series of concatenated arrays.
    '''
    spectra = []
    for i in range(len(formula_array_series)):
        spec = concat_spectra(formula_array_series[i], dbe_series[i], intensity_series[i])
        spectra.append(spec)
    return pl.Series(spectra,dtype=pl.List(pl.Array(inner=pl.Float32,shape=(12,))))

def get_edges_all_to_all(number_of_fragments: Iterable[int]) -> pl.Series:
    spectra_edges = []
    for num in number_of_fragments:
        spectra_edges.append(get_edges_all_to_all_numba(num))
    
    return pl.Series(values=spectra_edges,dtype=pl.List(pl.Int64))


@jit(nopython=True)
def get_edges_all_to_all_numba(num_frag: int)-> np.ndarray:
    """
    Generates a complete graph (all-to-all) edge index for a given number of fragments.
    Each fragment is connected to every other fragment.
    Args:
        num_frag: Number of fragments (nodes) in the graph.
    Returns:
        A NumPy array representing the edge index in flattened COO format (shape: (2*num_edges)), which is pairs of src dst.

    """
    max_edges = num_frag * num_frag
    
    idx = 0
    result = np.empty((2 * max_edges), dtype=np.int64)
    for i in range(num_frag):
        for j in range(num_frag):
            if i != j:
                result[idx] = i
                result[idx + 1] = j
                idx += 2
    # Remove unused space in the result array   
    result = result[:idx]
    
    return result

def get_edges_undirected_tree(spectra, formula_length: int = 10):
    spectra_edges = []
    for spectrum in spectra:
        spectrum = np.array(spectrum)
        spectra_edges.append(get_edges_undirected_tree_numba(spectrum, formula_length=formula_length))
    
    return pl.Series(values=spectra_edges,dtype=pl.List(pl.Int64))

@jit(nopython=True)
def get_edges_undirected_tree_numba(spectrum: np.ndarray, formula_length: int = 10):
    """
    Calculates edges for an undirected tree graph based on fragment formulas.

    An edge exists between fragments i and j if the formula of i is element-wise
    greater than or equal to the formula of j, OR if the formula of j is
    element-wise greater than or equal to the formula of i.

    Args:
        spectrum: A NumPy array where each row represents a fragment's formula
                    (e.g., counts of C, H, O, N, ...). Shape (num_frag, num_elements).

    Returns:
        A NumPy array representing the edge index in flattened COO format
        (shape: (2 + num_edge_features * num_edges,)), storing pairs [src1, dst1, src2, dst2, ...].
    """
    num_frag = spectrum.shape[0]
    if num_frag < 2:
        return np.empty(0, dtype=np.int64)

    # Maximum possible directed edges = num_frag * (num_frag - 1).
    # Each directed edge (src, dst) takes 2 slots in the flattened array.
    max_elements = (2+formula_length) * num_frag * (num_frag - 1)
    # Ensure max_elements is not negative if num_frag is 0 or 1 (though caught by num_frag < 2)
    if max_elements < 0:
        max_elements = 0
        
    result_array = np.empty(max_elements, dtype=np.int64)
    current_idx = 0  # Index for the flattened result_array

    # Iterate through unique pairs of fragments (i, j) where i < j.
    for i in range(num_frag):
        for j in range(i + 1, num_frag):
            # Calculate the difference between fragment formulas.
            diff = spectrum[i] - spectrum[j]

            # Check if all elements in the difference are non-negative (i >= j element-wise).
            all_positive = np.all(diff >= 0)

            # Check if all elements in the difference are non-positive (i <= j element-wise).
            all_negative = np.all(diff <= 0)

            # If either condition is met, add edges in both directions (i, j) and (j, i).
            if all_positive or all_negative:
                # Add edge (i, j)
                result_array[current_idx] = i
                result_array[current_idx + 1] = j
                current_idx += 2
                result_array[current_idx:current_idx + formula_length] = diff # so the formula of the nuetral loss
                current_idx += formula_length
                # Add edge (j, i)
                result_array[current_idx] = j
                result_array[current_idx + 1] = i
                current_idx += 2
                result_array[current_idx:current_idx + formula_length] = diff
                current_idx += formula_length

    return result_array[:current_idx]

def get_edges_antidirected_tree(spectra, formula_length: int = 10):
    spectra_edges = []
    for spectrum in spectra:
        spectrum = np.array(spectrum)
        spectra_edges.append(get_edges_antidirected_tree_numba(spectrum,formula_length=formula_length))
    
    return pl.Series(values=spectra_edges,dtype=pl.List(pl.Int64))

@jit(nopython=True)
def get_edges_antidirected_tree_numba(spectrum: np.ndarray, formula_length: int = 10):
    """
    Calculates edges for an anti-deircted tree graph based on fragment formulas, where the edge from parent to child is positive and the edge from child to parent is negative, and both are added to the graph.

    An edge exists between fragments i and j if the formula of i is element-wise
    greater than or equal to the formula of j, OR if the formula of j is
    element-wise greater than or equal to the formula of i.

    Args:
        spectrum: A NumPy array where each row represents a fragment's formula
                    (e.g., counts of C, H, O, N, ...). Shape (num_frag, num_elements).

    Returns:
        A NumPy array representing the edge index in flattened COO format
        (shape: (3 * num_edges,)), storing pairs [src1, dst1, weight, ...].
    """
    num_frag = spectrum.shape[0]
    if num_frag < 2:
        return np.empty(0, dtype=np.int64)

    # Maximum possible directed edges = num_frag * (num_frag - 1).
    # Each directed edge (src, dst) takes 2 slots in the flattened array.
    max_elements = (3+formula_length) * num_frag * (num_frag - 1)
    # Ensure max_elements is not negative if num_frag is 0 or 1 (though caught by num_frag < 2)
    if max_elements < 0:
        max_elements = 0
        
    result_array = np.empty(max_elements, dtype=np.int64)
    current_idx = 0  # Index for the flattened result_array

    # Iterate through unique pairs of fragments (i, j) where i < j.
    for i in range(num_frag):
        for j in range(i + 1, num_frag):
            # Calculate the difference between fragment formulas.
            diff = spectrum[i] - spectrum[j]

            # Check if all elements in the difference are non-negative (i >= j element-wise).
            all_positive = np.all(diff >= 0)

            # Check if all elements in the difference are non-positive (i <= j element-wise).
            all_negative = np.all(diff <= 0)

            # from parent to child is positive and from child to parent is negative. the 2 conditions are there only since the spectra might not be sorted, but sicne there can't be 2 identical fragments, they are mutually exclusive.
            if all_positive:
                result_array[current_idx] = i
                result_array[current_idx + 1] = j
                result_array[current_idx + 2] = 1  # Positive edge
                current_idx += 3
                result_array[current_idx:current_idx+formula_length] = diff
                current_idx += formula_length
                result_array[current_idx] = j
                result_array[current_idx + 1] = i
                result_array[current_idx + 2] = -1
                current_idx += 3
                result_array[current_idx:current_idx+formula_length] = -diff
                current_idx += formula_length
            elif all_negative:
                result_array[current_idx] = i
                result_array[current_idx + 1] = j
                result_array[current_idx + 2] = -1
                current_idx += 3
                result_array[current_idx:current_idx+formula_length] = diff
                current_idx += formula_length
                result_array[current_idx] = j
                result_array[current_idx + 1] = i
                result_array[current_idx + 2] = 1
                current_idx += 3
                result_array[current_idx:current_idx+formula_length] = -diff
                current_idx += formula_length

    return result_array[:current_idx]

if __name__ == '__main__':
    # pl.set_random_seed(42)
    
    # Path configuration
    data_path = "data/test.parquet"
    data= pl.scan_parquet(data_path).filter(
        pl.col('clean_spectrum_formula_array').list.len() > 3
    ).collect()
    config = MSEncoderConfig(
        graph_type="anti_directed_tree",
        positional_encoding_type='random',
        positional_encoding_dim=10,
        formula_length=11
    )

    # Create output directory if it doesn't exist
    
    # Process undirected tree graphs
    print("Processing graphs...")
    start = time()
    graphs = get_graphs(
        data=data,
        config=config,
    )
    print(f"Processing completed. Time: {time()-start:.2f}s")
    print(f"Number of graphs created: {len(graphs)}")
    print(f"Graph 0: {graphs[0]}")
    print(graphs[0].pe)
    print(graphs[0].pe.dtype)

    # edges_arr = np.array([0,1,1, 1,0,-1, 0,2,1, 2,0,-1, 1,2,1, 2,1,-1], dtype=np.int64)

    # print(edges_arr[0::3])
    # print(edges_arr[1::3])
    # print(edges_arr[2::3])
    # print(EdgeIndex(np.array([edges_arr[0::3], edges_arr[1::3]])))
    # print(torch.tensor(np.array([edges_arr[0::3], edges_arr[1::3]]).reshape(2,-1), dtype=torch.long)) # correct shape
    # print(torch.tensor(np.array([edges_arr[0::3], edges_arr[1::3]]).reshape(-1,2), dtype=torch.long))
