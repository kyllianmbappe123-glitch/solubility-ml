"""Helpers for the error analysis: pooled predictions, molecule categories, similarity to training set."""
import glob
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
_fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def load_predictions(model, dataset, split):
    """All test-set predictions of one model on one split type, 5 seeds stacked, with a seed column."""
    frames = []
    for f in sorted(glob.glob(f"results/predictions/{dataset}_{model}_{split}_seed*.csv")):
        df = pd.read_csv(f)
        df["seed"] = int(f.split("seed")[-1].split(".")[0])
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["abs_error"] = out["error"].abs()
    return out


def per_molecule(preds):
    """One row per molecule, averaged over the seeds in which it was a test molecule."""
    return (preds.groupby("smiles", as_index=False)
                 .agg(logS=("logS", "first"), pred=("pred", "mean"), error=("error", "mean"),
                      abs_error=("abs_error", "mean"), n_tests=("seed", "size")))


def add_categories(df):
    """Add size and flexibility, raw and binned."""
    df = df.copy()
    mols = [Chem.MolFromSmiles(s) for s in df["smiles"]]
    df["heavy_atoms"] = [m.GetNumHeavyAtoms() for m in mols]
    df["rot_bonds"] = [Descriptors.NumRotatableBonds(m) for m in mols]
    df["size_bin"] = pd.cut(df["heavy_atoms"], [0, 10, 20, 30, 50, 10_000],
                            labels=["1-10", "11-20", "21-30", "31-50", ">50"])
    df["flex_bin"] = pd.cut(df["rot_bonds"], [-1, 0, 2, 5, 10, 10_000],
                            labels=["0", "1-2", "3-5", "6-10", ">10"])
    return df


def nn_similarity(train_smiles, test_smiles):
    """For each test molecule, its Tanimoto similarity to the MOST similar training molecule."""
    train_fps = [_fpgen.GetFingerprint(Chem.MolFromSmiles(s)) for s in train_smiles]
    return [max(DataStructs.BulkTanimotoSimilarity(_fpgen.GetFingerprint(Chem.MolFromSmiles(s)), train_fps))
            for s in test_smiles]
