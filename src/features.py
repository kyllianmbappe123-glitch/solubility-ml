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
        "logP": Crippen.MolLogP(mol),               # calculated logP (Crippen method)
        "MW": Descriptors.MolWt(mol),               # molecular weight
        "RB": Descriptors.NumRotatableBonds(mol),   # rotatable bonds
        "AP": n_aromatic / n_heavy,                 # aromatic proportion
    }


def esol_table(smiles_list):
    """One row per molecule, indexed by SMILES."""
    X = pd.DataFrame([esol_descriptors(s) for s in smiles_list], index=smiles_list)
    X.index.name = "smiles"
    return X


def rdkit2d_table(smiles_list):
    """All ~200 RDKit 2D descriptors, keeping only the columns a model can use."""
    rows = [Descriptors.CalcMolDescriptors(Chem.MolFromSmiles(s)) for s in smiles_list]
    X = pd.DataFrame(rows, index=smiles_list).astype(float)
    X.index.name = "smiles"
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.loc[:, X.notna().all()]          # drop columns with missing values
    X = X.loc[:, (X.abs() < 1e30).all()]   # drop columns with absurdly large values
    X = X.loc[:, X.std() > 0]              # drop columns that are the same for every molecule
    return X
