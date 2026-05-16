# IPL Match Prediction Model

This project contains a machine learning model that predicts the outcome of IPL cricket matches based on historical data.

## Setup

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

2. Place your matches dataset in the root directory as `matches (1).csv`

## Usage

1. Train the model:
```bash
python model_ji.py
```

This will:
- Load and preprocess the data
- Train a Random Forest model
- Save the trained model and necessary components
- Display model accuracy and classification report

2. To make predictions for a new match, you can use the following code:

```python
import joblib

# Load the saved model and components
model = joblib.load('ipl_model.joblib')
feature_columns = joblib.load('feature_columns.joblib')
label_encoder = joblib.load('label_encoder.joblib')

# Example prediction
team1 = "CSK"
team2 = "MI"
venue = "MA Chidambaram Stadium"
city = "Chennai"
season = 2024
toss_winner = "CSK"

predicted_winner, probabilities = predict_match(
    model, feature_columns, label_encoder,
    team1, team2, venue, city, season, toss_winner
)

print(f"Predicted winner: {predicted_winner}")
print(f"Win probabilities: {probabilities}")
```

## Features Used

The model uses the following features to make predictions:
- Teams playing (team1, team2)
- Venue
- City
- Home ground advantage
- Toss winner
- Season

## Model Performance

The model's performance metrics will be displayed after training, including:
- Accuracy score
- Classification report with precision, recall, and F1-score for each team 