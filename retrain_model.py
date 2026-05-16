import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import os

def load_and_preprocess_data():
    """Load and preprocess the matches data"""
    matches = pd.read_csv("matches (1).csv")
    df = matches.copy()
    
    # Convert date to datetime
    df['date'] = pd.to_datetime(df['date'], format='%d-%m-%Y', errors='coerce')
    
    # Standardize team names
    team_mapping = {
        'Royal Challengers Bengaluru': 'RCB', 'Royal Challengers Bangalore': 'RCB',
        'Mumbai Indians': 'MI', 'Chennai Super Kings': 'CSK',
        'Kolkata Knight Riders': 'KKR', 'Rajasthan Royals': 'RR',
        'Punjab Kings': 'PBKS', 'Kings XI Punjab': 'PBKS',
        'Deccan Chargers': 'SRH', 'Sunrisers Hyderabad': 'SRH',
        'Delhi Capitals': 'DC', 'Delhi Daredevils': 'DC',
        'Gujarat Titans': 'GT', 'Gujarat Lions': 'GT',
        'Lucknow Super Giants': 'LSG', 'Kochi Tuskers Kerala': 'KTK',
        'Rising Pune Supergiants': 'RPS', 'Rising Pune Supergiant': 'RPS',
        'Pune Warriors': 'RPS'
    }
    
    # Replace team names
    for col in ['team1', 'team2', 'toss_winner', 'winner']:
        if col in df.columns:
            df[col] = df[col].replace(team_mapping)
    
    # Standardize venue names
    venue_mapping = {
        'MA Chidambaram Stadium, Chepauk, Chennai': 'MA Chidambaram Stadium',
        'Narendra Modi Stadium, Ahmedabad': 'Narendra Modi Stadium',
        'Rajiv Gandhi International Stadium, Uppal, Hyderabad': 'Rajiv Gandhi International Stadium',
        'M Chinnaswamy Stadium, Bengaluru': 'M Chinnaswamy Stadium',
        'Wankhede Stadium, Mumbai': 'Wankhede Stadium',
        'Eden Gardens, Kolkata': 'Eden Gardens',
        'Arun Jaitley Stadium, Delhi': 'Arun Jaitley Stadium',
        'Sawai Mansingh Stadium, Jaipur': 'Sawai Mansingh Stadium',
        'Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow': 'Ekana Cricket Stadium',
        'Maharaja Yadavindra Singh International Cricket Stadium, Mullanpur': 'Mullanpur Stadium',
        'Himachal Pradesh Cricket Association Stadium, Dharamsala': 'HPCA Stadium',
        'Barsapara Cricket Stadium, Guwahati': 'Barsapara Cricket Stadium',
        'Dr DY Patil Sports Academy, Mumbai': 'Dr DY Patil Sports Academy',
        'Brabourne Stadium, Mumbai': 'Brabourne Stadium',
        'Maharashtra Cricket Association Stadium, Pune': 'Maharashtra Cricket Association Stadium',
        'M. A. Chidambaram Stadium': 'MA Chidambaram Stadium',
        'Rajiv Gandhi Intl. Stadium': 'Rajiv Gandhi International Stadium',
        'BRSABV Ekana Cricket Stadium': 'Ekana Cricket Stadium'
    }
    
    if 'venue' in df.columns:
        df['venue'] = df['venue'].replace(venue_mapping)
    
    # Remove rows with missing essential data
    df = df.dropna(subset=['team1', 'team2', 'venue', 'winner'])
    
    return df

def train_simple_model(df):
    """Train a simple model that works with the simulator"""
    # Create encoders
    team_le = LabelEncoder()
    venue_le = LabelEncoder()
    winner_le = LabelEncoder()
    
    # Fit encoders
    all_teams = pd.concat([df['team1'], df['team2'], df['winner']]).unique()
    team_le.fit(all_teams)
    venue_le.fit(df['venue'].unique())
    winner_le.fit(df['winner'].unique())
    
    # Encode features
    df['team1_encoded'] = team_le.transform(df['team1'])
    df['team2_encoded'] = team_le.transform(df['team2'])
    df['venue_encoded'] = venue_le.transform(df['venue'])
    df['winner_encoded'] = winner_le.transform(df['winner'])
    
    # Prepare features (simple 3-feature model)
    X = df[['team1_encoded', 'team2_encoded', 'venue_encoded']].values
    y = df['winner_encoded'].values
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy:.4f}")
    
    return model, team_le, venue_le, winner_le

def main():
    print("Loading and preprocessing data...")
    df = load_and_preprocess_data()
    print(f"Loaded {len(df)} matches")
    
    print("\nTraining model...")
    model, team_le, venue_le, winner_le = train_simple_model(df)
    
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    print("\nSaving model and encoders...")
    joblib.dump(model, 'models/ipl_model.joblib')
    joblib.dump(team_le, 'models/team_encoders.joblib')
    joblib.dump(venue_le, 'models/venue_encoder.joblib')
    joblib.dump(winner_le, 'models/winner_le.joblib')
    
    print("\nModel training completed successfully!")
    print(f"Teams in encoder: {len(team_le.classes_)}")
    print(f"Venues in encoder: {len(venue_le.classes_)}")
    print(f"Winners in encoder: {len(winner_le.classes_)}")

if __name__ == "__main__":
    main()

