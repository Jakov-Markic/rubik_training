# check_labels.py
import pandas as pd

# Read the CSV
df = pd.read_csv("rubiks_cube_data/training/training/labels.csv")

print("=== CSV Structure ===")
print(f"Number of rows: {len(df)}")
print(f"\nColumns: {df.columns.tolist()}")
print(f"\nFirst 5 rows:")
print(df.head(10).to_string())
print(f"\nData types:")
print(df.dtypes)
print(f"\nUnique values in first column (if any):")
print(df.iloc[:, 0].unique()[:10])