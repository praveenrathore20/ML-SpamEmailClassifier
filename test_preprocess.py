import pandas as pd
from src.preprocess import clean_text

# Load data
data = pd.read_csv("data/spam.csv", encoding='latin-1')
data = data[['v1', 'v2']]
data.columns = ['label', 'message']

# Apply cleaning
data['cleaned'] = data['message'].apply(clean_text)

print(data[['message', 'cleaned']].head())