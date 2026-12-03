"""Train a Chemprop v2 D-MPNN on one saved split and return its test-set predictions."""
import numpy as np
from lightning import pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from chemprop import data, featurizers, models, nn


def to_datapoints(df):
    """One Chemprop datapoint per row: the molecule plus its logS."""
    return [data.MoleculeDatapoint.from_smi(s, [y]) for s, y in zip(df["smiles"], df["logS"])]


def train_chemprop(train, val, test, seed, max_epochs=50, ckpt_dir="/content/checkpoints/run"):
    pl.seed_everything(seed)                        # same seed -> same starting weights
    featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()

    # Datasets: scale logS using the TRAINING set only, then apply that same scaling to val
    train_ds = data.MoleculeDataset(to_datapoints(train), featurizer)
    scaler = train_ds.normalize_targets()
    val_ds = data.MoleculeDataset(to_datapoints(val), featurizer)
    val_ds.normalize_targets(scaler)
    test_ds = data.MoleculeDataset(to_datapoints(test), featurizer)

    train_loader = data.build_dataloader(train_ds, num_workers=0)
    val_loader = data.build_dataloader(val_ds, num_workers=0, shuffle=False)
    test_loader = data.build_dataloader(test_ds, num_workers=0, shuffle=False)

    # The model: message passing -> mean aggregation -> feed-forward network
    ffn = nn.RegressionFFN(output_transform=nn.UnscaleTransform.from_standard_scaler(scaler))
    metrics = [nn.metrics.RMSE(), nn.metrics.MAE()]   # the first one decides the "best" epoch
    mpnn = models.MPNN(nn.BondMessagePassing(), nn.MeanAggregation(), ffn, True, metrics)  # True = batch norm

    # Training: keep the checkpoint with the lowest validation error
    checkpoint = ModelCheckpoint(dirpath=ckpt_dir, filename="best", monitor="val_loss", mode="min")
    trainer = pl.Trainer(logger=False, enable_progress_bar=False, accelerator="auto",
                         devices=1, max_epochs=max_epochs, callbacks=[checkpoint])
    trainer.fit(mpnn, train_loader, val_loader)

    # Predict the test set with the best checkpoint, in real logS units
    preds = trainer.predict(mpnn, test_loader, ckpt_path="best", weights_only=False)
    return np.concatenate([p.cpu().numpy() for p in preds]).ravel()
