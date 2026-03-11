# Hate Speech & Offensive Language Detection System
# This script performs data loading, preprocessing, model training, evaluation, and visualization.

import pandas as pd
import numpy as np
import re
import joblib
import nltk
import matplotlib.pyplot as plt
import seaborn as sns
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

# Ensure NLTK data is available
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Configuration
DATA_PATH = 'labeled_data.csv'
MODEL_PATH = 'hate_speech_model.pkl'
HEATMAP_PATH = 'confusion_matrix.png'

# --- Preprocessing Utils ---
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    """
    Cleans and preprocesses the input text.
    1. Lowercasing
    2. Removing URLs
    3. Removing user handles (@user)
    4. Removing special characters and numbers
    5. Tokenization and Stemming
    """
    if not isinstance(text, str):
        return ""
    
    # Lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove user handles
    text = re.sub(r'@\w+', '', text)
    
    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Tokenization and Stemming
    tokens = text.split()
    tokens = [stemmer.stem(word) for word in tokens if word not in stop_words]
    
    return " ".join(tokens)

# --- Main Execution ---

def main():
    print("Step 1: Loading Data...")
    try:
        df = pd.read_csv(DATA_PATH)
        print(f"Data loaded. Shape: {df.shape}")
        # The dataset has 'class' column: 0 - hate speech, 1 - offensive language, 2 - neither
    except FileNotFoundError:
        print(f"Error: {DATA_PATH} not found.")
        return

    print("Step 2: Preprocessing Text...")
    df['clean_text'] = df['tweet'].apply(preprocess_text)
    
    X = df['clean_text']
    y = df['class']

    print("Step 3: Splitting Data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Step 4: Training Model (TF-IDF + Logistic Regression)...")
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000)),
        ('clf', LogisticRegression(class_weight='balanced', max_iter=1000))
    ])
    
    pipeline.fit(X_train, y_train)
    print("Model training complete.")

    print("Step 5: Evaluation...")
    y_pred = pipeline.predict(X_test)
    
    report = classification_report(y_test, y_pred, target_names=['Hate Speech', 'Offensive', 'Neither'])
    print("\nClassification Report:\n")
    print(report)
    
    print("Step 6: Saving Artifacts...")
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

    print("Step 7: Generating Visualization...")
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Hate Speech', 'Offensive', 'Neither'], 
                yticklabels=['Hate Speech', 'Offensive', 'Neither'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.savefig(HEATMAP_PATH)
    print(f"Confusion Matrix heatmap saved to {HEATMAP_PATH}")

if __name__ == "__main__":
    main()
