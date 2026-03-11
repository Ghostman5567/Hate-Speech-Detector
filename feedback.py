"""
Feedback storage and management for active learning
Stores user feedback to improve the model over time
"""

import csv
import os
from datetime import datetime
from typing import Optional

FEEDBACK_FILE = 'user_feedback.csv'

def initialize_feedback_file():
    """Create feedback CSV file if it doesn't exist"""
    if not os.path.exists(FEEDBACK_FILE):
        with open(FEEDBACK_FILE, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'timestamp',
                'text',
                'model_prediction',
                'model_confidence',
                'user_correction',
                'is_correct',
                'feedback_reason',
                'all_probabilities'
            ])

def save_feedback(
    text: str,
    model_prediction: str,
    model_confidence: float,
    user_correction: str,
    is_correct: bool,
    feedback_reason: str,
    all_probabilities: dict
):
    """
    Save user feedback to CSV file
    
    Args:
        text: Original text that was analyzed
        model_prediction: What the model predicted
        model_confidence: Confidence score of prediction
        user_correction: User's correction (if model was wrong)
        is_correct: Whether user agrees with model
        feedback_reason: User's explanation for their feedback
        all_probabilities: All class probabilities from model
    """
    initialize_feedback_file()
    
    timestamp = datetime.now().isoformat()
    
    with open(FEEDBACK_FILE, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            timestamp,
            text,
            model_prediction,
            model_confidence,
            user_correction,
            is_correct,
            feedback_reason,
            str(all_probabilities)
        ])

def get_feedback_stats():
    """Get statistics about collected feedback"""
    if not os.path.exists(FEEDBACK_FILE):
        return {
            'total_feedback': 0,
            'correct_predictions': 0,
            'incorrect_predictions': 0,
            'accuracy': 0.0
        }
    
    total = 0
    correct = 0
    
    with open(FEEDBACK_FILE, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            total += 1
            if row['is_correct'].lower() == 'true':
                correct += 1
    
    accuracy = (correct / total * 100) if total > 0 else 0.0
    
    return {
        'total_feedback': total,
        'correct_predictions': correct,
        'incorrect_predictions': total - correct,
        'accuracy': round(accuracy, 2)
    }

def export_feedback_for_training():
    """
    Export feedback data in format suitable for model retraining
    Returns list of (text, label) tuples
    """
    if not os.path.exists(FEEDBACK_FILE):
        return []
    
    training_data = []
    label_map = {
        'Hate Speech': 0,
        'Offensive Language': 1,
        'Neither': 2
    }
    
    with open(FEEDBACK_FILE, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Use user correction if model was wrong, otherwise use model prediction
            if row['is_correct'].lower() == 'false':
                label = label_map.get(row['user_correction'])
            else:
                label = label_map.get(row['model_prediction'])
            
            if label is not None:
                training_data.append((row['text'], label))
    
    return training_data
