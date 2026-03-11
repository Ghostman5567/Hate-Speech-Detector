# User Feedback System - Documentation

## Overview

The hate speech detection application now includes a comprehensive feedback system that allows users to correct model predictions and provide reasoning. This enables **active learning** - the model can be continuously improved based on real user feedback.

---

## Features

### 1. Feedback Collection
After each prediction, users can:
- ✅ Confirm if the classification is correct
- ❌ Indicate if the classification is wrong
- 📝 Provide the correct classification (if wrong)
- 💬 Explain their reasoning (optional but helpful)

### 2. Data Storage
All feedback is stored in `user_feedback.csv` with the following fields:
- `timestamp` - When the feedback was submitted
- `text` - Original text that was analyzed
- `model_prediction` - What the model predicted
- `model_confidence` - Confidence score (0-1)
- `user_correction` - User's correction (if model was wrong)
- `is_correct` - Boolean indicating if model was right
- `feedback_reason` - User's explanation
- `all_probabilities` - All class probabilities from model

### 3. Model Retraining
The `retrain_with_feedback.py` script allows you to:
- Combine original training data with user feedback
- Retrain the model with corrected labels
- Evaluate the improved model
- Backup the old model automatically
- Generate new confusion matrix

---

## How It Works

### User Flow

1. **User analyzes text** → Gets prediction results
2. **Feedback section appears** → User indicates if correct/incorrect
3. **If incorrect** → Correction section appears with radio options
4. **User provides reasoning** → Optional but encouraged
5. **Submit feedback** → Data saved to CSV
6. **Success message** → Thanks user for contribution

### Backend Flow

```
User Feedback → POST /feedback → feedback.py → user_feedback.csv
                                                      ↓
                                          retrain_with_feedback.py
                                                      ↓
                                          Improved Model → hate_speech_model.pkl
```

---

## API Endpoints

### POST /feedback
Submit user feedback on a prediction

**Request Body:**
```json
{
  "text": "original text that was analyzed",
  "model_prediction": "Hate Speech",
  "model_confidence": 0.85,
  "user_correction": "Neither",
  "is_correct": false,
  "feedback_reason": "This is actually a quote from a movie",
  "all_probabilities": {
    "Hate Speech": 0.85,
    "Offensive Language": 0.10,
    "Neither": 0.05
  }
}
```

**Response:**
```json
{
  "status": "success",
  "message": "Thank you for your feedback! This will help improve the model."
}
```

### GET /feedback/stats
Get statistics about collected feedback

**Response:**
```json
{
  "total_feedback": 150,
  "correct_predictions": 135,
  "incorrect_predictions": 15,
  "accuracy": 90.0
}
```

---

## Retraining the Model

### When to Retrain
- After collecting at least 50-100 feedback samples
- When accuracy drops below acceptable threshold
- Periodically (e.g., weekly/monthly)
- When users report systematic errors

### How to Retrain

1. **Check feedback statistics:**
```bash
python -c "from feedback import get_feedback_stats; print(get_feedback_stats())"
```

2. **Run retraining script:**
```bash
python retrain_with_feedback.py
```

3. **Review the results:**
- Check the classification report
- Compare with previous model performance
- Review `confusion_matrix_retrained.png`

4. **Restart the API:**
```bash
# Stop the current server (Ctrl+C)
python app.py
```

### What Happens During Retraining

1. ✅ Loads original training data
2. ✅ Loads user feedback from CSV
3. ✅ Combines both datasets
4. ✅ Preprocesses all text
5. ✅ Trains new model
6. ✅ Evaluates performance
7. ✅ Backs up old model (with timestamp)
8. ✅ Saves new model
9. ✅ Generates confusion matrix

---

## File Structure

```
Hatespeech-V1/
├── app.py                          # API with feedback endpoint
├── feedback.py                     # Feedback management module
├── retrain_with_feedback.py        # Retraining script
├── user_feedback.csv               # Collected feedback (created automatically)
├── hate_speech_model.pkl           # Current model
├── hate_speech_model_backup_*.pkl  # Backup models (timestamped)
├── confusion_matrix_retrained.png  # Latest retraining results
└── static/
    ├── index.html                  # Feedback UI
    ├── styles.css                  # Feedback styling
    └── script.js                   # Feedback handler
```

---

## Benefits of Active Learning

### 1. Continuous Improvement
- Model learns from real-world usage
- Adapts to new patterns and edge cases
- Improves accuracy over time

### 2. Domain Adaptation
- Learns specific terminology from your users
- Adapts to your specific use case
- Handles context-specific language

### 3. Error Correction
- Identifies systematic errors
- Corrects misclassifications
- Reduces false positives/negatives

### 4. User Engagement
- Users feel heard and valued
- Transparency in model improvement
- Builds trust in the system

---

## Best Practices

### For Users
1. **Be specific in reasoning** - Explain why the classification is wrong
2. **Provide context** - Mention if it's a quote, sarcasm, etc.
3. **Be honest** - Only correct if you're confident
4. **Consider nuance** - Some text may be borderline

### For Administrators
1. **Review feedback regularly** - Check for patterns
2. **Quality over quantity** - A few good corrections > many poor ones
3. **Monitor accuracy** - Track feedback stats endpoint
4. **Retrain periodically** - Don't wait too long between retraining
5. **Backup models** - Keep old versions in case of issues
6. **Validate improvements** - Compare metrics before/after retraining

---

## Example Feedback Scenarios

### Scenario 1: Sarcasm Misclassified
**Text:** "Oh great, another wonderful day..."  
**Model Prediction:** Offensive Language (0.75)  
**User Correction:** Neither  
**Reason:** "This is sarcasm, not offensive language"

### Scenario 2: Quote Misclassified
**Text:** "The villain said 'I hate everyone'"  
**Model Prediction:** Hate Speech (0.82)  
**User Correction:** Neither  
**Reason:** "This is a quote from a character, not actual hate speech"

### Scenario 3: Subtle Hate Speech Missed
**Text:** "Those people should go back where they came from"  
**Model Prediction:** Offensive Language (0.65)  
**User Correction:** Hate Speech  
**Reason:** "This targets a group based on origin, which is hate speech"

---

## Monitoring & Analytics

### Track These Metrics
- **Feedback rate** - % of predictions that receive feedback
- **Agreement rate** - % of feedback confirming model was correct
- **Correction patterns** - Which classes are most often corrected
- **Confidence correlation** - Do low-confidence predictions get more corrections?

### Future Enhancements
- 📊 Dashboard for feedback analytics
- 🔔 Alerts when accuracy drops
- 🤖 Automated retraining triggers
- 👥 Multi-user feedback aggregation
- 📈 A/B testing of model versions
- 🎯 Confidence threshold tuning based on feedback

---

## Troubleshooting

### Issue: No feedback file created
**Solution:** The file is created automatically on first feedback submission. Try submitting feedback through the UI.

### Issue: Retraining fails with "not enough data"
**Solution:** Collect more feedback samples (at least 10-20 recommended, 50+ ideal).

### Issue: New model performs worse
**Solution:** Check if feedback quality is good. You can restore the backup model:
```bash
cp hate_speech_model_backup_TIMESTAMP.pkl hate_speech_model.pkl
```

### Issue: Feedback endpoint returns 500 error
**Solution:** Check that `feedback.py` is in the same directory as `app.py`.

---

## Security Considerations

1. **Data Privacy** - Feedback contains user-submitted text
2. **Storage** - CSV file should be secured appropriately
3. **Validation** - Input validation prevents malicious data
4. **Rate Limiting** - Consider adding rate limits to prevent abuse

---

## Conclusion

The feedback system transforms your hate speech detector from a static model into a **living, learning system** that improves with every user interaction. By collecting corrections and reasoning, you build a valuable dataset for continuous improvement through active learning.

**Key Takeaway:** Every piece of feedback makes the model smarter! 🧠✨

---

**Last Updated:** 2026-02-07  
**Version:** 1.0
