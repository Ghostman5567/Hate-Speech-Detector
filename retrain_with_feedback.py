"""
Retrain the model using collected user feedback
This script incorporates user corrections to improve model accuracy
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from utils import preprocess_text
from feedback import export_feedback_for_training, get_feedback_stats
import matplotlib.pyplot as plt
import seaborn as sns

def retrain_with_feedback():
    """
    Retrain the model incorporating user feedback
    """
    print("=" * 60)
    print("RETRAINING MODEL WITH USER FEEDBACK")
    print("=" * 60)
    
    # Get feedback statistics
    stats = get_feedback_stats()
    print(f"\n📊 Feedback Statistics:")
    print(f"   Total feedback: {stats['total_feedback']}")
    print(f"   Correct predictions: {stats['correct_predictions']}")
    print(f"   Incorrect predictions: {stats['incorrect_predictions']}")
    print(f"   Current accuracy: {stats['accuracy']}%")
    
    if stats['total_feedback'] == 0:
        print("\n⚠️  No feedback data available yet. Please collect some feedback first.")
        return
    
    # Load original training data
    print("\n📁 Loading original training data...")
    df_original = pd.read_csv('labeled_data.csv')
    print(f"   Original dataset size: {len(df_original)}")
    
    # Load feedback data
    print("\n📁 Loading user feedback...")
    feedback_data = export_feedback_for_training()
    print(f"   Feedback entries: {len(feedback_data)}")
    
    if len(feedback_data) < 10:
        print("\n⚠️  Warning: Very few feedback samples. Consider collecting more feedback for better results.")
        response = input("   Continue anyway? (y/n): ")
        if response.lower() != 'y':
            return
    
    # Create feedback dataframe
    df_feedback = pd.DataFrame(feedback_data, columns=['tweet', 'class'])
    
    # Combine original data with feedback
    print("\n🔄 Combining datasets...")
    df_combined = pd.concat([df_original[['tweet', 'class']], df_feedback], ignore_index=True)
    print(f"   Combined dataset size: {len(df_combined)}")
    
    # Preprocess
    print("\n🧹 Preprocessing text...")
    df_combined['clean_text'] = df_combined['tweet'].apply(preprocess_text)
    
    X = df_combined['clean_text']
    y = df_combined['class']
    
    # Split data
    print("\n✂️  Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train model
    print("\n🤖 Training improved model...")
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000)),
        ('clf', LogisticRegression(class_weight='balanced', max_iter=1000))
    ])
    
    pipeline.fit(X_train, y_train)
    print("   ✓ Training complete!")
    
    # Evaluate
    print("\n📈 Evaluating model...")
    y_pred = pipeline.predict(X_test)
    
    class_names = ['Hate Speech', 'Offensive', 'Neither']
    report = classification_report(y_test, y_pred, target_names=class_names)
    
    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    print(report)
    
    # Save improved model
    print("\n💾 Saving improved model...")
    
    # Backup old model
    try:
        import shutil
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_name = f'hate_speech_model_backup_{timestamp}.pkl'
        shutil.copy('hate_speech_model.pkl', backup_name)
        print(f"   ✓ Old model backed up as: {backup_name}")
    except Exception as e:
        print(f"   ⚠️  Could not backup old model: {e}")
    
    # Save new model
    joblib.dump(pipeline, 'hate_speech_model.pkl')
    print("   ✓ New model saved as: hate_speech_model.pkl")
    
    # Generate confusion matrix
    print("\n📊 Generating confusion matrix...")
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix (Retrained Model)')
    plt.savefig('confusion_matrix_retrained.png')
    print("   ✓ Confusion matrix saved as: confusion_matrix_retrained.png")
    
    print("\n" + "=" * 60)
    print("✅ RETRAINING COMPLETE!")
    print("=" * 60)
    print("\n💡 Tip: Restart your API server to use the new model.")
    print("   Run: python app.py")

if __name__ == "__main__":
    retrain_with_feedback()
