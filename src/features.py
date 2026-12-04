"""Molecular features: the 4 ESOL descriptors and the full RDKit 2D descriptor set."""
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors

RDLogger.DisableLog("rdApp.*")


def esol_descriptors(smiles):
    """The 4 descriptors from Delaney's ESOL equation."""
    mol = Chem.MolFromSmiles(smiles)
    n_heavy = mol.GetNumHeavyAtoms()
    n_aromatic = sum(atom.GetIsAromatic() for atom in mol.GetAtoms())
    return {
        "logP": Crippen.MolLogP(mol),
        "MW": Descriptors.MolWt(mol),
        "RB": Descriptors.NumRotatableBonds(mol),
        "AP": n_aromatic / n_heavy if n_heavy else 0.0,
    }


def esol_table(smiles_list):
    X = pd.DataFrame([esol_descriptors(s) for s in smiles_list], index=smiles_list)
    X.index.name = "smiles"
    return X


def rdkit2d_table(smiles_list, fill_missing=False):
    """All ~200 RDKit 2D descriptors, keeping only the columns a model can use.

    fill_missing=True (AqSolDB): keep a column if it is missing for under 5% of molecules,
    and fill those few gaps with the column median.
    """
    rows = [Descriptors.CalcMolDescriptors(Chem.MolFromSmiles(s)) for s in smiles_list]
    X = pd.DataFrame(rows, index=smiles_list).astype(float)
    X.index.name = "smiles"
    X = X.replace([np.inf, -np.inf], np.nan)
    if fill_missing:
        X = X.loc[:, X.isna().mean() < 0.05]
        X = X.fillna(X.median())
    X = X.loc[:, X.notna().all()]
    X = X.loc[:, (X.abs() < 1e30).all()]
    X = X.loc[:, X.std() > 0]
    return X
