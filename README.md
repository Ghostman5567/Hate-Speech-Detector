# 🚫 Hate Speech Detection API with Active Learning

![Version](https://img.shields.io/badge/version-1.0.0-blue.svg)
![Python](https://img.shields.io/badge/python-3.8%2B-green.svg)
![FastAPI](https://img.shields.io/badge/framework-FastAPI-009688.svg)

A professional, high-performance API for detecting hate speech and offensive language in text. This system features an **Active Learning** feedback loop, allowing the model to improve continuously based on real-world user corrections.

---

## ✨ Key Features

- **🚀 Real-time Detection**: Extremely fast text classification using optimized ML models.
- **🧠 Active Learning System**: Integrated feedback mechanism that collects user corrections to improve performance over time.
- **📊 Detailed Analytics**: Returns probabilities for all classes: Hate Speech, Offensive Language, and Neither.
- **🎨 Modern Frontend**: Sleek, responsive web interface for easy interaction and feedback submission.
- **🔄 Systematic Retraining**: Dedicated scripts to incorporate user feedback into the model automatically.

---

## 🛠️ Tech Stack

- **Backend**: FastAPI (Python)
- **Machine Learning**: Scikit-learn, Joblib, Pandas, NLTK
- **Frontend**: Vanilla HTML5, CSS3, JavaScript (Modern Responsive Design)
- **Deployment**: Uvicorn (ASGI Server)

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- Pip (Python package manager)

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/YOUR_USERNAME/Hatespeech-V1.git
   cd Hatespeech-V1
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the initial model (if not present):**
   ```bash
   python train_model.py
   ```

4. **Launch the API:**
   ```bash
   python app.py
   ```

The server will be available at `http://localhost:8000`.

---

## 📖 API Documentation

The API includes built-in interactive documentation:
- **Swagger UI**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **Redoc**: [http://localhost:8000/redoc](http://localhost:8000/redoc)

### Key Endpoints

- `POST /predict`: Submit text for analysis.
- `POST /feedback`: Submit user corrections for a prediction.
- `GET /feedback/stats`: View performance statistics based on user feedback.

---

## 🔄 Active Learning Loop

This project implements a continuous improvement cycle:

1. **Prediction**: Model classifies incoming text.
2. **Feedback**: User confirms or corrects the classification.
3. **Storage**: Feedback is logged in `user_feedback.csv`.
4. **Retraining**: Run `retrain_with_feedback.py` to update the model with new data.
5. **Deployment**: Restart the API with the improved model.

For more details, see [FEEDBACK_SYSTEM.md](./FEEDBACK_SYSTEM.md).

---

## 📂 Project Structure

```text
Hatespeech-V1/
├── app.py                  # Main FastAPI Application
├── train_model.py          # Initial training script
├── retrain_with_feedback.py # Active learning retraining script
├── feedback.py             # Feedback handling logic
├── utils.py                # Text preprocessing utilities
├── hate_speech_model.pkl   # The trained ML model
├── requirements.txt         # Project dependencies
├── static/                 # Web interface (HTML/CSS/JS)
└── FEEDBACK_SYSTEM.md      # Detailed feedback system documentation
```

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 🌟 Acknowledgments

- Built as part of an Internship project for Hate Speech detection.
- Inspired by modern NLP and Active Learning techniques.
