import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from utils import preprocess_text
import os

def train():
    # Load dataset
    print("Loading dataset...")
    df = pd.read_csv('labeled_data.csv')
    
    # The dataset has 'class' column: 0 - hate speech, 1 - offensive language, 2 - neither
    # We will use 'tweet' as the feature and 'class' as the target.
    
    print("Preprocessing text...")
    df['clean_text'] = df['tweet'].apply(preprocess_text)
    
    X = df['clean_text']
    y = df['class']
    
    # Split data
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Create pipeline
    print("Training model...")
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000)),
        ('clf', LogisticRegression(class_weight='balanced', max_iter=1000))
    ])
    
    pipeline.fit(X_train, y_train)
    
    # Evaluate
    print("Evaluating...")
    y_pred = pipeline.predict(X_test)
    print(classification_report(y_test, y_pred, target_names=['Hate Speech', 'Offensive', 'Neither']))
    
    # Save model
    print("Saving model artifacts...")
    joblib.dump(pipeline, 'hate_speech_model.pkl')
    
    # Confusion Matrix Heatmap
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Hate Speech', 'Offensive', 'Neither'], yticklabels=['Hate Speech', 'Offensive', 'Neither'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.savefig('confusion_matrix.png')
    print("Confusion matrix saved as confusion_matrix.png")
    print("Done.")

if __name__ == "__main__":
    train()
