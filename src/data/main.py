from pathlib import Path
from ..config import DataConfig, ModelConfig, TrainingConfig
from .lightning_spectral_datamodule import SpectralLightningDataModule


def main():
    spectral_path = "/home/analytit_admin/dev/tidy_amphetamines/data/raw_data/NIST_hr_msms.parquet"
    lmdb_dir = "/home/analytit_admin/dev/tidy_amphetamines/data/lmdb_splits"

    data_config = DataConfig(spectral_library_path=spectral_path)
    model_config = ModelConfig()
    training_config = TrainingConfig(batch_size=64)

    dm = SpectralLightningDataModule(
        spectral_library_path=data_config.spectral_library_path,
        data_config=data_config,
        training_config=training_config,
        test_fraction=0.2,
        batch_size=64,
        lmdb_dir=lmdb_dir,
        force_rebuild=False,  # set True to re-generate LMDBs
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
        except Exception:
            pass
        if i >= 0:
            break

if __name__ == "__main__":
    main()