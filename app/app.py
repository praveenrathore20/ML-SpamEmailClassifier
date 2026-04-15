from flask import Flask, request
import pickle
import sys
import os

# Fix path to access src folder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocess import clean_text

app = Flask(__name__)

# Load model components
model = pickle.load(open("model/spam_model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))
encoder = pickle.load(open("model/encoder.pkl", "rb"))  # IMPORTANT

# Home route
@app.route("/")
def home():
    return "Spam Email Classifier API is Running 🚀"

# Prediction route
@app.route("/predict", methods=["POST"])
def predict():
    message = request.form['message']

    # Clean text
    cleaned_message = clean_text(message)

    # Transform
    data = vectorizer.transform([cleaned_message])

    # Predict
    prediction = model.predict(data)

    # Decode label
    result = encoder.inverse_transform(prediction)

    return result[0]

# Test route
@app.route("/test")
def test():
    message = "Win money now!!!"

    cleaned_message = clean_text(message)
    data = vectorizer.transform([cleaned_message])

    prediction = model.predict(data)
    result = encoder.inverse_transform(prediction)

    return f"Message: {message} → Prediction: {result[0]}"

# Run app
if __name__ == "__main__":
    app.run(debug=True)