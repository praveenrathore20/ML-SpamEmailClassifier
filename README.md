# 📧 Spam Email Classifier (Machine Learning Project)

## 📌 Project Overview
The Spam Email Classifier is a machine learning-based application designed to detect whether a given message is spam or not spam (ham).  
It uses Natural Language Processing (NLP) techniques and a Logistic Regression model trained on a labeled dataset.

This project demonstrates the complete ML pipeline including data preprocessing, feature engineering, model training, evaluation, and deployment using Flask and Streamlit.

---

## 🚀 Features
- Text preprocessing (lowercasing, punctuation removal, stopword removal)
- Tokenization and cleaning using NLTK
- TF-IDF vectorization (unigrams + bigrams)
- Logistic Regression model for classification
- Class imbalance handling using class weighting
- Model evaluation using precision, recall, and F1-score
- REST API built using Flask
- Interactive UI using Streamlit
- Real-time spam prediction

---

## 🛠️ Tech Stack
- **Programming Language:** Python  
- **Libraries:**  
  - Pandas  
  - NumPy  
  - Scikit-learn  
  - NLTK  
- **Frameworks:**  
  - Flask (API)  
  - Streamlit (UI)  

---

## 📊 Machine Learning Workflow

### 1. Data Collection
- Dataset: SMS Spam Collection Dataset  
- Contains labeled messages (spam / ham)

### 2. Data Preprocessing
- Lowercasing text
- Removing punctuation
- Removing stopwords
- Cleaning and normalization

### 3. Feature Engineering
- TF-IDF (Term Frequency - Inverse Document Frequency)
- Used unigrams and bigrams for better context understanding

### 4. Model Building
- Logistic Regression model
- Hyperparameter tuning (max_iter, class_weight)

### 5. Model Evaluation
- Confusion Matrix
- Precision
- Recall
- F1-score

### 6. Deployment
- Model saved using Pickle
- Flask API for backend predictions
- Streamlit UI for user interaction

---

## 📁 Project Structure

spam-email-classifier/
│
├── data/
│ └── spam.csv
│
├── src/
│ └── preprocess.py
│
├── model/
│ ├── spam_model.pkl
│ ├── vectorizer.pkl
│ └── encoder.pkl
│
├── app/
│ ├── app.py
│ └── streamlit_app.py
│
├── main.py
├── requirements.txt
├── README.md

---

## ▶️ How to Run the Project

### 1. Clone the Repository
git clone - https://github.com/praveenrathore20/ML-SpamEmailClassifier.git


### 2. Navigate to Project Folder

cd spam-email-classifier


### 3. Install Dependencies

pip install -r requirements.txt


### 4. Train the Model

python main.py


### 5. Run Flask API

python app/app.py


### 6. Run Streamlit UI

streamlit run app/streamlit_app.py


---
![Screenshot](screenshots/combined.jpg)

## 📷 Example Predictions

| Message                      | Prediction |
|-----------------------------|-----------|
| Win money now!!!            | Spam      |
| Hello, how are you?         | Not Spam  |
| Congratulations! You won!   | Spam      |
| Let's meet tomorrow         | Not Spam  |

---

## 🎯 Key Highlights
- End-to-end Machine Learning project
- NLP-based text classification
- Real-time prediction system
- Deployment-ready architecture
- Handles class imbalance effectively
