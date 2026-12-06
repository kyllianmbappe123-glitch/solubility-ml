"""Train a Chemprop v2 D-MPNN on one saved split and return its test-set predictions."""
import numpy as np
from lightning import pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from chemprop import data, featurizers, models, nn


def to_datapoints(df):
    """One Chemprop datapoint per row: the molecule plus its logS."""
    return [data.MoleculeDatapoint.from_smi(s, [y]) for s, y in zip(df["smiles"], df["logS"])]


def train_chemprop(train, val, test, seed, max_epochs=50, ckpt_dir="/content/checkpoints/run", mve=False):
    """Returns test predictions; with mve=True, returns (predictions, variances)."""
    pl.seed_everything(seed)
    featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()

    train_ds = data.MoleculeDataset(to_datapoints(train), featurizer)
    scaler = train_ds.normalize_targets()
    val_ds = data.MoleculeDataset(to_datapoints(val), featurizer)
    val_ds.normalize_targets(scaler)
    test_ds = data.MoleculeDataset(to_datapoints(test), featurizer)

    train_loader = data.build_dataloader(train_ds, num_workers=0)
    val_loader = data.build_dataloader(val_ds, num_workers=0, shuffle=False)
    test_loader = data.build_dataloader(test_ds, num_workers=0, shuffle=False)

    output_transform = nn.UnscaleTransform.from_standard_scaler(scaler)
    if mve:
        ffn = nn.MveFFN(output_transform=output_transform)          # predicts a mean AND a variance
    else:
        ffn = nn.RegressionFFN(output_transform=output_transform)
    metrics = [nn.metrics.RMSE(), nn.metrics.MAE()]
    mpnn = models.MPNN(nn.BondMessagePassing(), nn.MeanAggregation(), ffn, True, metrics)

    checkpoint = ModelCheckpoint(dirpath=ckpt_dir, filename="best", monitor="val_loss", mode="min")
    trainer = pl.Trainer(logger=False, enable_progress_bar=False, accelerator="auto",
                         devices=1, max_epochs=max_epochs, callbacks=[checkpoint])
    trainer.fit(mpnn, train_loader, val_loader)

    preds = trainer.predict(mpnn, test_loader, ckpt_path="best", weights_only=False)
    out = np.concatenate([p.cpu().numpy() for p in preds])
    if mve:
        return out[..., 0].ravel(), out[..., 1].ravel()             # mean, variance (log units²)
    return out.ravel()
