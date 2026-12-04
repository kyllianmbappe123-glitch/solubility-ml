"""Standardise SMILES so the same molecule is always written the same way."""
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

_uncharger = rdMolStandardize.Uncharger()

# Everything not in this set counts as a metal (metalloids like B, Si, As count as non-metals here)
NON_METALS = {"H", "He", "B", "C", "N", "O", "F", "Ne", "Si", "P", "S", "Cl", "Ar",
              "As", "Se", "Br", "Kr", "Te", "I", "Xe", "At", "Rn"}


def standardise_smiles(smiles, keep_fragments=False):
    """Return one clean, canonical SMILES string, or None if RDKit can't read it.

    keep_fragments=False (ESOL, and parent_smiles): keep only the largest piece, neutralised.
    keep_fragments=True  (AqSolDB): keep salts and mixtures whole, so a salt never merges
    with its parent compound.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = rdMolStandardize.Cleanup(mol)              # also splits metal-organic bonds into ions
    if not keep_fragments:
        mol = rdMolStandardize.FragmentParent(mol)
        mol = _uncharger.uncharge(mol)
    return Chem.MolToSmiles(mol)


def canonical_smiles(smiles):
    """Canonical SMILES with no other changes (used to compare before vs after)."""
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else None


def flag_molecule(smiles):
    """Labels for the error analysis. Nothing is deleted; these only mark molecules."""
    mol = Chem.MolFromSmiles(smiles)
    atoms = list(mol.GetAtoms())
    multi = len(Chem.GetMolFrags(mol)) > 1
    charged = any(a.GetFormalCharge() != 0 for a in atoms)
    return {
        "has_metal": any(a.GetSymbol() not in NON_METALS for a in atoms),
        "is_salt": multi and charged,          # several pieces, some charged: e.g. Na+ benzoate
        "is_mixture": multi and not charged,   # several neutral pieces: e.g. hydrates, mixtures
        "no_bonds": mol.GetNumBonds() == 0,    # single atoms or simple ions, e.g. NaCl
    }
