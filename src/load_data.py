"""Load the raw solubility datasets into one format: smiles, logS."""
import pandas as pd

RAW = "data/raw"


def load_esol():
    """ESOL (Delaney, 2004). Source: DeepChem / MoleculeNet."""
    df = pd.read_csv(f"{RAW}/esol.csv")
    df = df.rename(columns={"measured log solubility in mols per litre": "logS"})
    return df[["smiles", "logS"]]


def load_aqsoldb():
    """AqSolDB (Sorkun et al., 2019). Source: Harvard Dataverse, doi:10.7910/DVN/OVHAW8."""
    df = pd.read_csv(f"{RAW}/aqsoldb.csv")
    df = df.rename(columns={"SMILES": "smiles", "Solubility": "logS"})
    return df[["smiles", "logS"]]


if __name__ == "__main__":
    for name, loader in [("ESOL", load_esol), ("AqSolDB", load_aqsoldb)]:
        df = loader()
        print(f"{name}: {len(df)} molecules, logS from {df.logS.min():.2f} to {df.logS.max():.2f}")
        print(df.head(3), "\n")
