# Smart Checker Backend

This is a Flask-based backend for a medical symptom checker and triage recommendation system. It uses a trained machine learning model to predict diseases based on user-reported symptoms and provides urgency recommendations for medical care.

## Features
- REST API for symptom checking and triage
- Machine learning model for disease prediction
- Advanced logic for urgency classification (routine, urgent, emergency)
- CORS enabled for frontend integration

## Project Structure
```
smart-checker-backend/
├── app.py                  # Main Flask application
├── requirements.txt        # Python dependencies
├── model/
│   ├── trained_model.pkl   # Trained ML model
│   ├── symptom_columns.txt # List of symptom features
│   └── disease_encoder.pkl # Encoder for disease labels
```

## Setup Instructions

### 1. Clone the Repository
```powershell
git clone <repo-url>
cd smart-checker-backend
```

### 2. Create a Virtual Environment (Recommended)
```powershell
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies
If you are behind a corporate proxy or have SSL issues, use:
```powershell
pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org -r requirements.txt
```
Otherwise:
```powershell
pip install -r requirements.txt
```

### 4. Train the Model (If not already present)
Run the model trainer script to generate model files:
```powershell
python model/model_trainer.py
```

### 5. Start the Backend Server
```powershell
python app.py
```
The server will start at `http://localhost:5000`.

## API Endpoints

### `/api/check_symptoms` (POST)
- **Description:** Predicts disease and provides triage recommendation.
- **Request JSON:**
  ```json
  {
    "symptoms": ["fatigue", "headache", "high_fever"]
  }
  ```
- **Response JSON:**
  ```json
  {
    "predicted_disease": "Encephalitis",
    "triage_level": "🚨 Emergency — Seek Immediate Care",
    "triage_token": "very_urgent",
    "triage_icon": "🚨",
    "triage_color": "red",
    "urgency_reason": "High-risk condition matched: 'Encephalitis'",
    "symptom_count": 3
  }
  ```

### `/api/health` (GET)
- **Description:** Health check for backend and model status.
- **Response JSON:**
  ```json
  {
    "status": "OK",
    "message": "Symptom Checker API is running!",
    "feature_count": 50
  }
  ```

## Notes
- Ensure model files are present in the `model/` directory before starting the server.
- For SSL issues with pip, see the troubleshooting section above.
- The backend is designed for integration with a frontend application.

## License
MIT
