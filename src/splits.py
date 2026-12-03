"""Make train/val/test splits once and save them, so every model uses identical data."""
import os
import random
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

SPLIT_DIR = "splits"
SEEDS = [0, 1, 2, 3, 4]
FRACTIONS = (0.8, 0.1, 0.1)   # train, val, test


def get_scaffold(smiles):
    """Bemis-Murcko scaffold: the ring systems and the links between them, side chains removed."""
    mol = Chem.MolFromSmiles(smiles)
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)


def random_split(n, seed, fractions=FRACTIONS):
    """Shuffle row numbers 0..n-1 and cut them into train / val / test."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_train = int(fractions[0] * n)
    n_val = int(fractions[1] * n)
    return idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]


def scaffold_split(smiles_list, seed, fractions=FRACTIONS):
    """Keep every scaffold group together on one side of the split."""
    n = len(smiles_list)
    n_train = int(fractions[0] * n)
    n_val = int(fractions[1] * n)
    n_test = n - n_train - n_val

    # 1. Group row numbers by scaffold
    groups = {}
    for i, s in enumerate(smiles_list):
        groups.setdefault(get_scaffold(s), []).append(i)

    # 2. Big groups go first (they would swamp val/test), then the small ones in a seeded random order
    big, small = [], []
    for g in groups.values():
        (big if len(g) > n_val / 2 or len(g) > n_test / 2 else small).append(g)
    rng = random.Random(seed)
    rng.shuffle(big)
    rng.shuffle(small)

    # 3. Fill train first, then val, and everything left goes to test
    train, val, test = [], [], []
    for g in big + small:
        if len(train) + len(g) <= n_train:
            train += g
        elif len(val) + len(g) <= n_val:
            val += g
        else:
            test += g
    return np.array(train), np.array(val), np.array(test)


def make_splits(df, name):
    """Make all 10 splits for one dataset and save each as splits/<name>_<method>_seed<k>.csv."""
    os.makedirs(SPLIT_DIR, exist_ok=True)
    smiles = df["smiles"].tolist()
    for method in ["random", "scaffold"]:
        for seed in SEEDS:
            if method == "random":
                tr, va, te = random_split(len(df), seed)
            else:
                tr, va, te = scaffold_split(smiles, seed)
            labels = np.empty(len(df), dtype=object)
            labels[tr], labels[va], labels[te] = "train", "val", "test"
            out = df[["smiles", "logS"]].copy()
            out["split"] = labels
            out.to_csv(f"{SPLIT_DIR}/{name}_{method}_seed{seed}.csv", index=False)


def load_split(name, method, seed):
    """Read one saved split and return the train, val and test tables."""
    df = pd.read_csv(f"{SPLIT_DIR}/{name}_{method}_seed{seed}.csv")
    return (df[df.split == "train"].reset_index(drop=True),
            df[df.split == "val"].reset_index(drop=True),
            df[df.split == "test"].reset_index(drop=True))
