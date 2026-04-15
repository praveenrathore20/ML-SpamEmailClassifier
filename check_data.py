import pandas as pd

# Load dataset
data = pd.read_csv("data/spam.csv", encoding='latin-1')

# Keep only useful columns
data = data[['v1', 'v2']]

# Rename columns
data.columns = ['label', 'message']

# Check data
print(data.head())

print("\nColumns:", data.columns)
print("\nInfo:")
print(data.info())