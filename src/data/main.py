import logging
from pathlib import Path
from ..configs import FinetuneDataConfig, FinetuneModelConfig
from .lightning_spectral_datamodule import SpectralLightningDataModule

logger = logging.getLogger(__name__)

def main():
    spectral_path = "/home/analytit_admin/dev/tidy_amphetamines/data/raw_data/NIST_hr_msms.parquet"
    lmdb_dir = "/home/analytit_admin/dev/tidy_amphetamines/data/lmdb_splits"

    data_config = FinetuneDataConfig(batch_size=64)
    model_config = FinetuneModelConfig()

    dm = SpectralLightningDataModule(
        spectral_library_path=spectral_path,
        pubchem_path="/home/analytit_admin/Data/pubchem/pubchem_reduced.parquet",
        data_config=data_config,
        mask_logic="formula_dominance",
        test_fraction=data_config.test_fraction,
        val_fraction=data_config.val_fraction,
        batch_size=64,
        lmdb_dir=lmdb_dir,
        target_classes=None,
    )

    # Create LMDBs (if needed) and load datasets
    dm.prepare_data()
    dm.setup()

    # Get a dataloader and inspect one batch
    train_loader = dm.train_dataloader()
    for i, batch in enumerate(train_loader):
        print("Got batch:", type(batch))
        # if batch supports len(), show number of graphs in the batch
        try:
            print("Batch size (len):", len(batch))
            print(batch)
        except Exception as e:
            logger.warning(f"Failed to print batch info: {e}")
        if i >= 0:
            break

if __name__ == "__main__":
    main()