import polars as pl
from scipy.stats import entropy 
from pathlib import Path
import numpy as np
# from ms_utils.pubchem import get_pubchem_isomers_by_mass

####################################### Data preprocessing for training purposes ############################

def prepare_spectral_library(spectral_library: pl.DataFrame, pubchem_path: Path | str | None) -> pl.DataFrame:
    '''formats the spectral_library data for training purposes, fitting to amphetamines, so for pfas or other classes, this function should be adjusted- mostly the formula reduction function or the combination of halogens'''

    REQUIRED_INPUT_COLUMNS = [
    "precursor_mass",
    "clean_spectrum_formula_array",
    "clean_spectrum_intensity",
    "num_clean_peaks",
    "Collision_energy_NCE",
    "spectrum_id",
    "Ion_mode",
    "mol_label",
    ]
    missing = []
    for col in REQUIRED_INPUT_COLUMNS:
        if col not in spectral_library.columns:
            missing.append(col)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    print('preparing spectral_library data')
    print(f'initially {spectral_library.height=} rows')
    spectral_library = filter_metadata(spectral_library) # here you control the data you want to keep
    spectral_library = filter_spectra(spectral_library) # here you control the data you want to keep
    print(f'after filtering {spectral_library.height=} rows')
    if "mol_label" not in spectral_library.columns:
        if pubchem_path is not None:
            pubchem = pl.scan_parquet(Path(pubchem_path))
            spectral_library = label_mols(spectral_library,pubchem) # this is the CID from pubchem, and the base InChIKey
        else:
            raise ValueError("PubChem data is required for molecular labeling if 'mol_label' is not present.")
    print(f'after adding cid, {spectral_library.unique(subset=['mol_label']).height=} unique labels') 
    # assure there are no rows missing the mol_label
    spectral_library = spectral_library.filter(pl.col('mol_label').is_not_null())
    print(f'after removing missing mol_label, {spectral_library.height=} rows, should remain the sames')
    spectral_library = compute_DBE(spectral_library)# keep this before the formula reduction, as it depends on the element positions
    spectral_library = reduce_formula_and_combine_halogens(spectral_library) 
    spectral_library = normalize_intensity(spectral_library)

    
    return spectral_library

def prepare_chromatogram(chromatogram:pl.DataFrame) -> pl.DataFrame:

    needed_columns = [
    "precursor_mass",                 # used to filter by mass and later as graph/mass feature
    "Formula_array",                  # molecular formula vector for parent molecule
    "clean_spectrum_formula_array",   # list of fragment formula vectors
    "clean_spectrum_intensity",       # list of fragment intensities (normalized later)
    "num_clean_peaks",                # number of fragments (can be derived but validated here)


    # acquisition / metadata
    "Collision_energy_NCE",           # collision energy used (node feature)
    "spectrum_id",                    # unique id used to join/track spectra
    ]
    # now we make sure they are all present
    missing = []
    for col in needed_columns:
        if col not in chromatogram.columns:
            missing.append(col)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    chromatogram = filter_spectra(chromatogram)
    chromatogram = compute_DBE(chromatogram)# keep this before the formula reduction, as it depends on the element positions
    chromatogram = reduce_formula_and_combine_halogens(chromatogram) 
    chromatogram = normalize_intensity(chromatogram)
    return chromatogram

def apply_bounds_filter(df: pl.DataFrame, bounds: dict) -> pl.DataFrame:
    """
    Filters an inference dataframe based on pre-calculated formula and DBE bounds.
    Args:
        df: The inference dataframe. Must have 'Formula_array' and 'DBE' columns.
        bounds: A dictionary with 'min_formula', 'max_formula', 'min_dbe', 'max_dbe'.
    Returns:
        A filtered Polars DataFrame.
    """
    min_formula, max_formula = bounds.get("min_formula"), bounds.get("max_formula")
    min_dbe, max_dbe = bounds.get("min_dbe"), bounds.get("max_dbe")

    if any(b is None for b in [min_formula, max_formula, min_dbe, max_dbe]):
        print("[WARNING] Invalid bounds provided for inference; skipping filter.")
        return df

    initial_rows = df.height
    filtered_df = df.filter(
        pl.col("Formula_array").map_batches(lambda arr: is_in_bounds(arr, min_formula, max_formula), return_dtype=pl.Boolean) &
        pl.col("DBE").is_between(min_dbe, max_dbe)
    )
    print(f"[apply_bounds_filter] Filtered inference data from {initial_rows} to {filtered_df.height} rows.")
    return filtered_df


def is_in_bounds(formula_arrays, min_arr, max_arr):
        is_in_bounds = np.empty(len(formula_arrays), dtype=bool)
        formula_arrays = np.array(formula_arrays)
        for i in range(len(formula_arrays)):
            if np.all(np.greater_equal(formula_arrays[i],min_arr))  and np.all(np.greater_equal(max_arr,formula_arrays[i])):
                is_in_bounds[i] = True
            else:
                is_in_bounds[i] = False
        return is_in_bounds

def filter_metadata(spectral_library: pl.DataFrame) -> pl.DataFrame:
    spectral_library = spectral_library.filter(
        pl.col('Collision_energy_NCE').is_not_null(),
        pl.col('num_clean_peaks').ge(3), #this ensures that there is the minimal information needed, maybe
        pl.col('Instrument_type').eq('HCD') | pl.col('Instrument_type').str.contains('FT'),
        pl.col('Precursor_type').eq('[M+H]+'),
        #| pl.col('Precursor_type').eq('[M+Na]+') | 
        #| pl.col('Precursor_type').eq('[M-H]-'),
        
    )
    return spectral_library

def filter_spectra(spectral_library:pl.DataFrame) -> pl.DataFrame:

    spectral_library = spectral_library.filter(
        pl.col('precursor_mass').cast(dtype=pl.Float64).le(900.0),
        # we focus on those with protonated precursors, and very few have Si, B or As, so we filter them out. as to Na and K, they don't appear as this is a protonated dataset.
        pl.col('Formula_array').arr.get(1).eq(0) & #B
        pl.col('Formula_array').arr.get(6).eq(0) & #Na
        pl.col('Formula_array').arr.get(7).eq(0) & #Si
        pl.col('Formula_array').arr.get(11).eq(0) & # K
        pl.col('Formula_array').arr.get(12).eq(0) # As
    )
    return spectral_library
        



def reduce_formula_and_combine_halogens(spectral_library: pl.LazyFrame | pl.DataFrame) -> pl.LazyFrame| pl.DataFrame:
    '''combines all halogens to x, in index 5, and keeps only H,C,N,O,S in the formula arrays, in postions 0-5.'''
    spectral_library = spectral_library.filter( # note that this is in the formula, not the precursor formula. so removing Na doesn't remove sodiated spectra
        pl.col('Formula_array').arr.get(1).eq(0) & #B
        pl.col('Formula_array').arr.get(6).eq(0) & #Na
        pl.col('Formula_array').arr.get(7).eq(0) & #Si
        pl.col('Formula_array').arr.get(8).eq(0) & #P
        pl.col('Formula_array').arr.get(11).eq(0) & # K
        pl.col('Formula_array').arr.get(12).eq(0) # As
    )

    spectral_library = spectral_library.with_columns(
        pl.col('Formula_array').arr.to_list().list.gather([5,10,13,14]).list.to_array(width=4).arr.sum().alias('Halogen_sum'),
        pl.col('Formula_array').arr.to_list().list.gather([0,2,3,4,9]).alias('non_halogens'))
    spectral_library = spectral_library.with_columns(
        pl.col('non_halogens').list.concat(pl.col('Halogen_sum')).list.to_array(width=6).alias('new_formula_array'))
    
    spectral_library = spectral_library.drop('Formula_array','Halogen_sum','non_halogens')  
    spectral_library = spectral_library.with_columns(pl.col('new_formula_array').alias('Formula_array'))
    spectral_library = spectral_library.drop('new_formula_array')

    #this is for the fragments' formula arrays
    spectral_library = spectral_library.with_columns(
        pl.col('clean_spectrum_formula_array').list.eval(pl.element().arr.to_list().list.gather([5,10,13,14]).list.sum().cast(pl.List(pl.Int64))).alias('Halogen_sum'), # F,Cl,Br,I
        pl.col('clean_spectrum_formula_array').list.eval(pl.element().arr.to_list().list.gather([0,2,3,4,9])).alias('non_halogens') # H,C,N,O,S
    )
    spectral_library2 = spectral_library.select(['spectrum_id','non_halogens','Halogen_sum'])
    spectral_library2 = (
        spectral_library2.explode('non_halogens', 'Halogen_sum')
        .with_columns(
            new_clean_spectrum_formula_array=pl.concat_list([pl.col('non_halogens'), pl.col('Halogen_sum')])
            ).group_by('spectrum_id').agg(
                pl.col('new_clean_spectrum_formula_array').list.to_array(width=6).alias('new_clean_spectrum_formula_array')
        ))

    spectral_library = spectral_library.join(spectral_library2, on='spectrum_id', how='inner').drop('non_halogens','Halogen_sum','clean_spectrum_formula_array')
    spectral_library = spectral_library.with_columns(pl.col('new_clean_spectrum_formula_array').alias('clean_spectrum_formula_array'))
    spectral_library = spectral_library.drop('new_clean_spectrum_formula_array')
    return spectral_library

def compute_DBE(spectral_library: pl.DataFrame) -> pl.DataFrame:
    '''computes the double bond equivalent for each molecule and each fragment, for the reduced formula'''
    spectral_library = spectral_library.with_columns(
        pl.col('clean_spectrum_formula_array').list.eval(
            pl.element().arr.get(2) + # C
            pl.lit(1) +
            pl.element().arr.get(0)*(pl.lit(-0.5)) + # H
            pl.element().arr.get(3)*(pl.lit(0.5)) + # N
            pl.element().arr.get(8)*(pl.lit(0.5)) + # P
            pl.element().arr.get(5)*(pl.lit(-0.5)) + # F
            pl.element().arr.get(10)*(pl.lit(-0.5)) + # Cl
            pl.element().arr.get(13)*(pl.lit(-0.5)) + # Br
            pl.element().arr.get(14)*(pl.lit(-0.5))  # I
        ).alias('spectrum_DBE'),
    )
    spectral_library = spectral_library.with_columns(
        DBE=(
            pl.col('Formula_array').arr.get(2) + # C    
            pl.lit(1) +
            pl.col('Formula_array').arr.get(0)*(pl.lit(-0.5)) + # H
            pl.col('Formula_array').arr.get(3)*(pl.lit(0.5)) + # N
            pl.col('Formula_array').arr.get(4)*(pl.lit(0.5)) + # P
            pl.col('Formula_array').arr.get(5)*(pl.lit(-0.5)) + # F
            pl.col('Formula_array').arr.get(10)*(pl.lit(-0.5)) + # Cl
            pl.col('Formula_array').arr.get(13)*(pl.lit(-0.5)) + # Br
            pl.col('Formula_array').arr.get(14)*(pl.lit(-0.5))  # I
        )
    )
    return spectral_library

def normalize_intensity(spectral_library: pl.DataFrame) -> pl.DataFrame:
    '''normalizes the intensity of the spectra'''
    spectral_library = spectral_library.with_columns(
        clean_spectrum_intensity = pl.col('clean_spectrum_intensity').truediv(pl.col('clean_spectrum_intensity').list.max())
    )
    return spectral_library


def add_spectrum_entropy(spectral_library: pl.DataFrame ) -> pl.DataFrame:
    spectral_library = spectral_library.with_columns(
        spectrum_entropy = pl.col('clean_spectrum_intensity').map_elements(function=entropy,return_dtype=pl.Float64).alias('spectrum_entropy')
    )
    return spectral_library

def label_mols(spectral_library: pl.DataFrame, pubchem: pl.LazyFrame) -> pl.DataFrame:
    '''labels the molecules with their CID from pubchem, and the base InChIKey'''

    pubchem = pubchem = pubchem.with_columns(
    base_inchikey = pl.col("InChIKey").str.split("-").list.first()).sort(by="CID",descending=False).unique(subset=["base_inchikey"],keep="first").select(["base_inchikey", "CID","SMILES"])
    spectral_library_lf = spectral_library.lazy()
    spectral_library_lf = spectral_library_lf.with_columns(
        base_inchikey = pl.col("InChIKey").str.split("-").list.first())
    spectral_library_lf = spectral_library_lf.join(pubchem, on="base_inchikey", how="left").rename({"CID": "mol_label"})
    return spectral_library_lf.collect(engine='streaming')


