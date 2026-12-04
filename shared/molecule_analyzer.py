
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

def analyze_molecule(smiles):

    # 1. Convert SMILES into molecular structure
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError("Invalid SMILES representation")

    # 2. Extract basic information
    canonical = Chem.MolToSmiles(mol)

    formula = rdMolDescriptors.CalcMolFormula(mol)

    molecular_weight = Descriptors.MolWt(mol)

    logp = Descriptors.MolLogP(mol)

    tpsa = Descriptors.TPSA(mol)

    # 3. Extract atom information
    atoms = []

    for atom in mol.GetAtoms():

        atoms.append({
            "symbol": atom.GetSymbol(),
            "atomic_number": atom.GetAtomicNum(),
            "degree": atom.GetDegree(),
            "formal_charge": atom.GetFormalCharge(),
            "aromatic": atom.GetIsAromatic()
        })

    # 4. Extract bond information
    bonds = []

    for bond in mol.GetBonds():

        bonds.append({
            "begin_atom": bond.GetBeginAtomIdx(),
            "end_atom": bond.GetEndAtomIdx(),
            "bond_type": str(bond.GetBondType())
        })

    return {
        "smiles": smiles,
        "canonical_smiles": canonical,
        "formula": formula,
        "molecular_weight": molecular_weight,
        "logP": logp,
        "TPSA": tpsa,
        "atoms": atoms,
        "bonds": bonds
    }


if __name__ == "__main__":

    molecule = analyze_molecule("CCO")

    print("\nOTODUS MolLM-0 Molecular Analyzer")
    print("=" * 45)

    for key, value in molecule.items():
        print(f"\n{key}: {value}")
