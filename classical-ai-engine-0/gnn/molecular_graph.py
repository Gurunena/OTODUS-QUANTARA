
from rdkit import Chem
import numpy as np


# ==========================================
# OTODUS MolLM-0
# Molecular Graph Representation Engine
# ==========================================


HYBRIDIZATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D
]


BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC
]


def atom_features(atom):

    features = [
        atom.GetAtomicNum(),
        atom.GetDegree(),
        atom.GetFormalCharge(),
        atom.GetTotalNumHs(),
        int(atom.GetIsAromatic())
    ]

    # One-hot hybridization encoding
    hybridization = atom.GetHybridization()

    hybridization_features = [
        int(hybridization == h)
        for h in HYBRIDIZATIONS
    ]

    return features + hybridization_features


def bond_features(bond):

    bond_type = bond.GetBondType()

    features = [
        int(bond_type == b)
        for b in BOND_TYPES
    ]

    features.append(int(bond.GetIsConjugated()))
    features.append(int(bond.IsInRing()))

    return features


def build_molecular_graph(smiles):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError("Invalid SMILES")

    # --------------------------------------
    # 1. Extract node features
    # --------------------------------------

    node_features = []

    for atom in mol.GetAtoms():

        node_features.append(
            atom_features(atom)
        )

    node_features = np.array(
        node_features,
        dtype=np.float32
    )

    # --------------------------------------
    # 2. Extract edge features
    # --------------------------------------

    edge_indices = []
    edge_attributes = []

    adjacency = np.zeros(
        (mol.GetNumAtoms(), mol.GetNumAtoms()),
        dtype=np.float32
    )

    for bond in mol.GetBonds():

        start = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()

        features = bond_features(bond)

        # Undirected graph represented
        # using two directed edges

        edge_indices.append([start, end])
        edge_indices.append([end, start])

        edge_attributes.append(features)
        edge_attributes.append(features)

        adjacency[start, end] = 1
        adjacency[end, start] = 1

    edge_index = np.asarray(
        edge_indices,
        dtype=np.int64
    ).reshape(-1, 2).T

    edge_attributes = np.asarray(
        edge_attributes,
        dtype=np.float32
    ).reshape(-1, 6)

    return {
        "node_features": node_features,
        "edge_index": edge_index,
        "edge_attributes": edge_attributes,
        "adjacency_matrix": adjacency
    }


# ==========================================
# Testing
# ==========================================

if __name__ == "__main__":

    smiles = "CCO"

    graph = build_molecular_graph(smiles)

    print("\nOTODUS MolLM-0")
    print("Molecular Graph Engine")
    print("=" * 50)

    print("\nSMILES:", smiles)

    print("\nNode features:")
    print(graph["node_features"])

    print("\nNode feature shape:")
    print(graph["node_features"].shape)

    print("\nEdge index:")
    print(graph["edge_index"])

    print("\nEdge attributes:")
    print(graph["edge_attributes"])

    print("\nAdjacency matrix:")
    print(graph["adjacency_matrix"])

    print("\nGraph construction successful!")
