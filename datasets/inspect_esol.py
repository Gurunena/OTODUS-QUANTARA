
import pandas as pd
from pathlib import Path
from rdkit import Chem

# Project data directories
BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# Official DeepChem ESOL dataset
DATA_URL = (
    "https://deepchemdata.s3-us-west-1.amazonaws.com/"
    "datasets/delaney-processed.csv"
)

DATA_PATH = RAW_DIR / "delaney-processed.csv"

print("Downloading ESOL dataset...")

df = pd.read_csv(DATA_URL)

# Save an unchanged copy of the downloaded data
df.to_csv(DATA_PATH, index=False)

print("\nDataset downloaded successfully!")
print("Saved to:", DATA_PATH)

# Inspect dataset
print("\nDataset shape:", df.shape)
print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst five compounds:")
print(df.head())

# Identify the relevant columns
smiles_column = "smiles"
target_column = "measured log solubility in mols per litre"

# Check missing values
print("\nMissing values:")
print(df[[smiles_column, target_column]].isnull().sum())

# Validate molecular structures
valid_count = 0
invalid_count = 0

for smiles in df[smiles_column].dropna():
    molecule = Chem.MolFromSmiles(smiles)

    if molecule is not None:
        valid_count += 1
    else:
        invalid_count += 1

print("\nMolecular structure validation:")
print("Valid molecules:", valid_count)
print("Invalid molecules:", invalid_count)

# Statistical analysis of target values
print("\nSolubility statistics:")
print(df[target_column].describe())

print("\nDataset inspection complete!")
