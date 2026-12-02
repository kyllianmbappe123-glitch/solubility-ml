"""Standardise SMILES so the same molecule is always written the same way."""
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")   # hide RDKit's warning messages

_uncharger = rdMolStandardize.Uncharger()


def standardise_smiles(smiles):
    """Return one clean, canonical SMILES string, or None if RDKit can't read it."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = rdMolStandardize.Cleanup(mol)          # fix common drawing quirks (e.g. nitro groups)
    mol = rdMolStandardize.FragmentParent(mol)   # keep the biggest piece: drops Na+, Cl-, water
    mol = _uncharger.uncharge(mol)               # neutralise charges where possible
    return Chem.MolToSmiles(mol)                 # canonical SMILES: one spelling per molecule


def canonical_smiles(smiles):
    """Canonical SMILES with no other changes (used to compare before vs after)."""
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else None
