import streamlit as st
import pickle
import sys
import os

# Fix path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocess import clean_text

# Load model
model = pickle.load(open("model/spam_model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))
encoder = pickle.load(open("model/encoder.pkl", "rb"))

# UI
st.title("📧 Spam Email Classifier")

st.write("Enter a message to check if it's Spam or Not")

message = st.text_area("Message")

if st.button("Predict"):
    if message.strip() == "":
        st.warning("Please enter a message")
    else:
        cleaned = clean_text(message)
        data = vectorizer.transform([cleaned])
        prediction = model.predict(data)
        result = encoder.inverse_transform(prediction)

        if result[0] == "spam":
            st.error("🚫 This is SPAM")
        else:
            st.success("✅ This is NOT Spam")