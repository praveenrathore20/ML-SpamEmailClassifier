import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder

from src.preprocess import clean_text

# =========================
# 1. Load Data
# =========================
data = pd.read_csv("data/spam.csv", encoding='latin-1')
data = data[['v1', 'v2']]
data.columns = ['label', 'message']

# =========================
# 2. Preprocess
# =========================
data['message'] = data['message'].apply(clean_text)

# =========================
# 3. Feature Engineering (STRONG TF-IDF 🔥)
# =========================
vectorizer = TfidfVectorizer(
    ngram_range=(1,2),
    max_features=7000,
    stop_words='english'
)

X = vectorizer.fit_transform(data['message'])

# =========================
# 4. Encode Labels
# =========================
encoder = LabelEncoder()
y = encoder.fit_transform(data['label'])

# =========================
# 5. Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 6. MODEL (Balanced + Strong 🔥)
# =========================
model = LogisticRegression(max_iter=2000, class_weight='balanced')
model.fit(X_train, y_train)

# =========================
# 7. Evaluation
# =========================
y_pred = model.predict(X_test)
print("\nModel Evaluation:\n")
print(classification_report(y_test, y_pred))

# =========================
# 8. Save
# =========================
pickle.dump(model, open("model/spam_model.pkl", "wb"))
pickle.dump(vectorizer, open("model/vectorizer.pkl", "wb"))
pickle.dump(encoder, open("model/encoder.pkl", "wb"))

print("\n✅ FINAL MODEL SAVED SUCCESSFULLY!")