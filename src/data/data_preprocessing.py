import polars as pl
from scipy.stats import entropy 
from pathlib import Path
# from ms_utils.pubchem import get_pubchem_isomers_by_mass

####################################### Data preprocessing for training purposes ############################

def prepare_NIST(NIST: pl.DataFrame) -> pl.DataFrame :
    '''formats the NIST data for training purposes, fitting to amphetamines, so for pfas or other classes, this function should be adjusted- mostly the formula reduction function or the combination of halogens'''
    print('preparing NIST data')
    print(f'initially {NIST.height=} rows')
    NIST = filter_to_specs(NIST)
    print(f'after filtering {NIST.height=} rows')
    NIST = reduce_formula(NIST)
    NIST = compute_DBE(NIST)
    NIST = normalize_intensity(NIST)
    NIST = label_mols(NIST)
    print(f'after adding cid, {NIST.unique(subset=['mol_label']).height=} unique labels') 
    NIST = add_spectrum_entropy(NIST) # not really necessary, but fast enough.
    if 'base_InChIKey' not in NIST.columns:
        NIST = NIST.with_columns(
            pl.col('InChIKey').str.split(by='-').list.get(0).alias('base_InChIKey'),
        )

    return NIST

def filter_to_specs(NIST: pl.DataFrame) -> pl.DataFrame:
    NIST = NIST.filter(
        pl.col('num_clean_peaks').ge(3), #this ensures that there is the minimal information needed, maybe
        pl.col('Collision_energy_NCE').is_not_null(),
        pl.col('Instrument_type').eq('HCD') | pl.col('Instrument_type').str.contains('FT'),
        pl.col('Precursor_type').eq('[M+H]+') | pl.col('Precursor_type').eq('[M+Na]+') | pl.col('Precursor_type').eq('[M-H]-'),
        pl.col('CanonicalSMILES').is_not_null(),
        pl.col('PrecursorMZ').cast(dtype=pl.Float64).le(900.0),
        # we focus on those with protonated precursors, and very few have Si, B or As, so we filter them out. as to Na and K, they don't appear as this is a protonated dataset.
        pl.col('Formula_array').arr.get(1).eq(0) & #B
        pl.col('Formula_array').arr.get(6).eq(0) & #Na
        pl.col('Formula_array').arr.get(7).eq(0) & #Si
        pl.col('Formula_array').arr.get(11).eq(0) & # K
        pl.col('Formula_array').arr.get(12).eq(0) # As
    )
    return NIST

        



def reduce_formula(NIST: pl.LazyFrame | pl.DataFrame) -> pl.LazyFrame| pl.DataFrame:
    '''reduces the formula to a list of 11 elements, for H,C,N,O,F,Na,P,S,Cl,Br,I'''

    NIST = NIST.with_columns(
        pl.col('Formula_array').arr.to_list().list.gather([0,2,3,4,5,6,8,9,10,13,14]).list.to_array(width=11).alias('Formula_array'))

    #this is for the fragments' formula arrays
    NIST = NIST.with_columns(
        pl.col('clean_spectrum_formula_array').list.eval(pl.element().arr.to_list().list.gather([0,2,3,4,5,6,8,9,10,13,14]).list.to_array(width=11)).alias('clean_spectrum_formula_array') # H,C,N,O,F,Na,P,S,Cl,Br,I
    )
    return NIST

def compute_DBE(NIST: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
    '''computes the double bond equivalent for each molecule and each fragment, for the reduced formula'''
    NIST = NIST.with_columns(
        pl.col('clean_spectrum_formula_array').list.eval(
            pl.element().arr.get(1) + # C
            pl.lit(1) +
            pl.element().arr.get(0)*(pl.lit(-0.5)) + # H
            pl.element().arr.get(2)*(pl.lit(0.5)) + # N
            pl.element().arr.get(4)*(pl.lit(0.5)) + # P
            pl.element().arr.get(6)*(pl.lit(-0.5)) + # F
            pl.element().arr.get(7)*(pl.lit(-0.5)) + # Cl
            pl.element().arr.get(8)*(pl.lit(-0.5)) + # Br
            pl.element().arr.get(9)*(pl.lit(-0.5))  # I
        ).alias('spectrum_DBE'),
    )
    NIST = NIST.with_columns(
        DBE=(
            pl.col('Formula_array').arr.get(1) + # C    
            pl.lit(1) +
            pl.col('Formula_array').arr.get(0)*(pl.lit(-0.5)) + # H
            pl.col('Formula_array').arr.get(2)*(pl.lit(0.5)) + # N
            pl.col('Formula_array').arr.get(4)*(pl.lit(0.5)) + # P
            pl.col('Formula_array').arr.get(6)*(pl.lit(-0.5)) + # F
            pl.col('Formula_array').arr.get(7)*(pl.lit(-0.5)) + # Cl
            pl.col('Formula_array').arr.get(8)*(pl.lit(-0.5)) + # Br
            pl.col('Formula_array').arr.get(9)*(pl.lit(-0.5))  # I
        )
    )

    return NIST

def normalize_intensity(NIST: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
    '''normalizes the intensity of the spectra'''
    NIST = NIST.with_columns(
        clean_spectrum_intensity = pl.col('clean_spectrum_intensity').truediv(pl.col('clean_spectrum_intensity').list.max())
    )
    return NIST


def add_spectrum_entropy(NIST: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
    NIST = NIST.with_columns(
        spectrum_entropy = pl.col('clean_spectrum_intensity').map_elements(function=entropy,return_dtype=pl.Float64).alias('spectrum_entropy')
    )
    return NIST

def label_mols(NIST: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
    '''labels the molecules with their CID from pubchem, and the base InChIKey'''
    NIST = NIST.with_columns(
        mol_label = pl.col('CID').min().over('base_InChIKey')
        )
    NIST = NIST.filter(
        pl.col('mol_label').is_not_null()
    )
    return NIST


####################################### Data selection ############################
def split_by_given_column(
    frame: pl.DataFrame, 
    column: str='base_InChIKey', 
    test_fraction: float=0.1, 
    validate_fraction: float=0.1,
    sorted: bool = False,
    smallest_groups_in_test: bool = False) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """
    Splits a DataFrame or LazyFrame into training, validation, and test sets based on a given column. random splitting. dandom seed is always 42
    
    Parameters:
        frame: The input DataFrame or LazyFrame to be split.
        column: The column name based on which the split will be performed.
        test_fraction: The fraction of the data to be used for the test set.
        validate_fraction: The fraction of the data to be used for the validation set.
        sorted: If True, the data will be sorted by the specified column before splitting.
        smallest_groups_in_test (optional): Does it put the biggest groups in training, then in validation, and the smallest groups in test, or not.
                           Note that this tends to result in a larger bias between the training set and test set, compared to random splitting based on the given property.
    
    Returns:
        tuple: A tuple containing three DataFrames or LazyFrames: (train_data, validate_data, test_data).

    Example:
        if column is name, then the data is split by the name of the molecule- so the same molecule can't be in both the test and the train set.
        if column is formula, then the data is split by the formula of the molecule- so the isomers can't be in both the test and the train set.
        this means the fractions are not exact, but the data is column-property-disjoint.
    """
    pl.set_random_seed(42)
    if sorted:
        frame = frame.sort(column,descending=True)
    groupes = frame.group_by(column).__iter__()
    test_data = []
    validate_data = []
    vaidation_spectra_count = 0
    train_data = []
    train_spectra_count = 0
    if smallest_groups_in_test:
        sorted_groupes = sorted(groupes, key=lambda x: x[1].height, reverse=True)
        groupes = sorted_groupes
        
    for size, group in groupes:

        if train_spectra_count < frame.height*(1-test_fraction-validate_fraction):
            train_data.append(group)
            train_spectra_count += group.height
        else:
            if vaidation_spectra_count < frame.height*validate_fraction:
                validate_data.append(group)
                vaidation_spectra_count += group.height
            else:
                test_data.append(group)

    
    test_data = pl.concat(test_data)
    if validate_data == []:
        validate_data = None
    else:
        validate_data = pl.concat(validate_data)
    train_data = pl.concat(train_data)


    return train_data, validate_data, test_data

def get_nist_isomers_from_pubchem(
        nist_path:str| Path, 
        pubchem_path: str| Path,
        tolerance_in_ppm=3.0) -> pl.DataFrame | pl.LazyFrame: #TODO: finish this
    '''gets the isomers from pubchem for the NIST data, and adds them to the NIST data.'''
    nist_path = Path(nist_path)
    pubchem_path = Path(pubchem_path)
    if not nist_path.exists():
        raise FileNotFoundError(f"NIST file not found at {nist_path}")
    if not pubchem_path.exists():
        raise FileNotFoundError(f"Pubchem file not found at {pubchem_path}")
    nist = pl.scan_parquet(nist_path).unique(subset=['ExactMass']).cast({"ExactMass":pl.Float32}).select(['ExactMass'])
    pubchem = pl.scan_parquet(pubchem_path).select(
        ['monoisotopic_mass', 'SMILES', 'CID']
    ).cast({"monoisotopic_mass":pl.Float32})

    pubchem = pubchem.filter(
        pl.col('SMILES').is_not_null(),
        pl.col('SMILES').str.contains(pattern='.',literal=True).not_() # to ensure this is a single molecule
    )
    
    pubchem = pubchem.join_where(
        nist,
        pl.col('monoisotopic_mass').le(pl.col('ExactMass')*(1+tolerance_in_ppm/1e6)) & 
        pl.col('monoisotopic_mass').ge(pl.col('ExactMass')*(1-tolerance_in_ppm/1e6))
    )
    return pubchem



if __name__ == "__main__":
    nist_path = Path("/home/analytit_admin/Data/NIST_hr_msms/NIST_hr_msms.parquet")
    nist = pl.scan_parquet(nist_path).collect()
    pubchem = pl.scan_parquet('data/pubchem.parquet').select(
        pl.col('CID'),
        pl.col('InChIKey'),
    ).with_columns(
        pl.col('InChIKey').str.split(by='-').list.get(0).alias('base_InChIKey'),
    ).drop(
        'InChIKey'
    ).sort(
        by='CID'
    ).unique(
        subset=['base_InChIKey'],
        keep='first'
        )
    
    nist_temp =  nist.select(
        pl.col('base_InChIKey'),
        pl.col('NIST_ID'),
    ).lazy()

    nist_temp = nist_temp.join(
        pubchem,
        left_on='base_InChIKey',
        right_on='base_InChIKey',
        how='left'
    ).select(
        pl.col('CID'),
        pl.col('NIST_ID'),
    ).collect(
        engine='streaming'
        )
    print(f'collecting done, {nist_temp.height=} rows')
    nist = nist.join(
        nist_temp,
        left_on='NIST_ID',
        right_on='NIST_ID',
        how='left')
    print(f'joining done,{nist.height=} rows ')
    nist.write_parquet('data/NIST_with_CID_mock.parquet')
    print('writing done')
    # nist = pl.read_parquet('data/NIST_prepared_labeled.parquet')
    # nist = prepare_NIST(nist)
    # print(nist)
    # print(nist.schema)
