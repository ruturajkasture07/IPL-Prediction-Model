import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, precision_score, recall_score, f1_score, roc_auc_score
import joblib
import networkx as nx
from collections import defaultdict
import json

# Load and preprocess data
def load_data():
    matches = pd.read_csv("matches (1).csv")
    return matches

def preprocess_data(matches):
    # Create a copy to avoid modifying original data
    df = matches.copy()
    
    # Convert date to datetime
    df['date'] = pd.to_datetime(df['date'], format='%d-%m-%Y')
    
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
        'Maharashtra Cricket Association Stadium, Pune': 'Maharashtra Cricket Association Stadium'
    }
    df['venue'] = df['venue'].replace(venue_mapping)
    
    # Create home ground feature
    ipl_homegrd = {
        'CSK': ['MA Chidambaram Stadium'],
        'GT': ['Narendra Modi Stadium'],
        'SRH': ['Rajiv Gandhi International Stadium'],
        'RCB': ['M Chinnaswamy Stadium'],
        'MI': ['Wankhede Stadium', 'Dr DY Patil Sports Academy', 'Brabourne Stadium'],
        'PBKS': ['Mullanpur Stadium', 'HPCA Stadium'],
        'DC': ['Arun Jaitley Stadium'],
        'RR': ['Sawai Mansingh Stadium', 'Barsapara Cricket Stadium'],
        'LSG': ['Ekana Cricket Stadium'],
        'KKR': ['Eden Gardens']
    }

    def is_home(team, venue):
        return int(venue in ipl_homegrd.get(team, []))

    df['team1_home'] = df.apply(lambda x: is_home(x['team1'], x['venue']), axis=1)
    df['team2_home'] = df.apply(lambda x: is_home(x['team2'], x['venue']), axis=1)
    
    # Create features
    df['toss_win_team1'] = (df['toss_winner'] == df['team1']).astype(int)
    df['toss_win_team2'] = (df['toss_winner'] == df['team2']).astype(int)
    
    # Calculate team form (last 5 matches)
    df = df.sort_values('date')
    team_form = {}
    
    for idx, row in df.iterrows():
        team1, team2 = row['team1'], row['team2']
        winner = row['winner']
        
        # Initialize form if not exists
        if team1 not in team_form:
            team_form[team1] = {'wins': 0, 'matches': 0}
        if team2 not in team_form:
            team_form[team2] = {'wins': 0, 'matches': 0}
        
        # Update form for both teams
        for team in [team1, team2]:
            if team_form[team]['matches'] >= 5:
                team_form[team]['wins'] = team_form[team]['wins'] * 0.8
                team_form[team]['matches'] = team_form[team]['matches'] * 0.8
            
            team_form[team]['matches'] += 1
            if team == winner:
                team_form[team]['wins'] += 1
        
        # Add form features
        df.at[idx, 'team1_form'] = team_form[team1]['wins'] / max(1, team_form[team1]['matches'])
        df.at[idx, 'team2_form'] = team_form[team2]['wins'] / max(1, team_form[team2]['matches'])
    
    # Encode categorical variables with separate encoders
    venue_le = LabelEncoder()
    city_le = LabelEncoder()
    winner_le = LabelEncoder()
    df['venue_encoded'] = venue_le.fit_transform(df['venue'])
    df['city_encoded'] = city_le.fit_transform(df['city'])
    df['winner_encoded'] = winner_le.fit_transform(df['winner'])
    
    # Fix season column to be integer
    def fix_season(val):
        if isinstance(val, str) and '/' in val:
            return int(val.split('/')[-1]) + 2000 if len(val.split('/')[-1]) == 2 else int(val.split('/')[-1])
        try:
            return int(val)
        except:
            return 0
    df['season'] = df['season'].apply(fix_season)
    
    return df, venue_le, city_le, winner_le

def prepare_features(df):
    # Select features for training
    features = [
        'team1', 'team2', 'venue_encoded', 'city_encoded',
        'team1_home', 'team2_home', 'toss_win_team1', 'toss_win_team2',
        'team1_form', 'team2_form', 'season'
    ]
    
    X = pd.get_dummies(df[features], columns=['team1', 'team2'])
    y = df['winner_encoded']
    
    return X, y

def get_model_metrics(y_true, y_pred, y_prob):
    """Calculate and return all classification metrics"""
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='weighted'),
        'recall': recall_score(y_true, y_pred, average='weighted'),
        'f1_score': f1_score(y_true, y_pred, average='weighted'),
        'roc_auc': roc_auc_score(y_true, y_prob, multi_class='ovr')
    }
    return metrics

def train_model(X, y):
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Get predictions and probabilities
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)
    
    # Calculate metrics
    metrics = get_model_metrics(y_test, y_pred, y_prob)
    
    # Print metrics
    print("\nModel Performance Metrics:")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.3f}")
    
    return model, X.columns, metrics

def save_model(model, feature_columns, venue_le, city_le, winner_le, metrics):
    # Save model and necessary components
    joblib.dump(model, 'ipl_model.joblib')
    joblib.dump(feature_columns, 'feature_columns.joblib')
    joblib.dump(venue_le, 'venue_le.joblib')
    joblib.dump(city_le, 'city_le.joblib')
    joblib.dump(winner_le, 'winner_le.joblib')
    
    # Save metrics
    with open('model_metrics.json', 'w') as f:
        json.dump(metrics, f)

def predict_match(model, feature_columns, venue_le, city_le, winner_le, team1, team2, venue, city, season, toss_winner):
    # Create input data
    input_data = pd.DataFrame(columns=feature_columns)
    
    # Handle venue encoding
    try:
        venue_encoded = venue_le.transform([venue])[0]
    except ValueError:
        venue_encoded = venue_le.transform(['M Chinnaswamy Stadium'])[0]
    
    # Handle city encoding
    try:
        city_encoded = city_le.transform([city])[0]
    except ValueError:
        city_encoded = city_le.transform(['Bangalore'])[0]
    
    # Handle team encoding
    try:
        team1_encoded = winner_le.transform([team1])[0]
        team2_encoded = winner_le.transform([team2])[0]
        toss_winner_encoded = winner_le.transform([toss_winner])[0]
    except ValueError:
        raise ValueError("Team names must be from the training data")
    
    # Fill input data
    input_data.loc[0] = 0  # Initialize with zeros
    
    # Add encoded features
    input_data['venue_encoded'] = venue_encoded
    input_data['city_encoded'] = city_encoded
    input_data['season'] = season
    
    # Add team-specific features
    input_data[f'team1_{team1}'] = 1
    input_data[f'team2_{team2}'] = 1
    
    # Add home ground features
    ipl_homegrd = {
        'CSK': ['MA Chidambaram Stadium'],
        'GT': ['Narendra Modi Stadium'],
        'SRH': ['Rajiv Gandhi International Stadium'],
        'RCB': ['M Chinnaswamy Stadium'],
        'MI': ['Wankhede Stadium', 'Dr DY Patil Sports Academy', 'Brabourne Stadium'],
        'PBKS': ['Mullanpur Stadium', 'HPCA Stadium'],
        'DC': ['Arun Jaitley Stadium'],
        'RR': ['Sawai Mansingh Stadium', 'Barsapara Cricket Stadium'],
        'LSG': ['Ekana Cricket Stadium'],
        'KKR': ['Eden Gardens']
    }
    
    input_data['team1_home'] = 1 if venue in ipl_homegrd.get(team1, []) else 0
    input_data['team2_home'] = 1 if venue in ipl_homegrd.get(team2, []) else 0
    
    # Add toss features
    input_data['toss_win_team1'] = 1 if toss_winner == team1 else 0
    input_data['toss_win_team2'] = 1 if toss_winner == team2 else 0
    
    # Add form features (default to 0.5)
    input_data['team1_form'] = 0.5
    input_data['team2_form'] = 0.5
    
    # Make prediction
    prediction = model.predict_proba(input_data)[0]
    winner_idx = np.argmax(prediction)
    winner = winner_le.inverse_transform([winner_idx])[0]
    
    # Get probabilities for both teams
    probabilities = {
        team1: float(prediction[winner_le.transform([team1])[0]] * 100),
        team2: float(prediction[winner_le.transform([team2])[0]] * 100)
    }
    
    return {
        'predicted_winner': winner,
        'probabilities': probabilities
    }

def simulate_season(model, feature_columns, venue_le, city_le, winner_le, teams, venues, n_simulations=1000):
    """Monte Carlo simulation with temporal awareness"""
    playoff_probs = {team: 0 for team in teams}
    team_forms = {team: 0.5 for team in teams}  # Initial form for all teams
    
    for _ in range(n_simulations):
        # Reset forms for each simulation
        current_form = team_forms.copy()
        team_points = {team: 0 for team in teams}
        
        # Simulate round-robin matches
        for team1 in teams:
            for team2 in teams:
                if team1 != team2:
                    # Randomly select venue
                    venue = np.random.choice(venues)
                    city = venue.split(',')[0] if ',' in venue else venue
                    
                    # Randomly decide toss winner
                    toss_winner = np.random.choice([team1, team2])
                    
                    # Predict match
                    winner, probs = predict_match(
                        model, feature_columns, venue_le, city_le, winner_le,
                        team1, team2, venue, city, 2024, toss_winner
                    )
                    
                    # Update points
                    if winner == team1:
                        team_points[team1] += 2
                        current_form[team1] = current_form[team1] * 0.9 + 0.1
                        current_form[team2] = current_form[team2] * 0.9
                    else:
                        team_points[team2] += 2
                        current_form[team2] = current_form[team2] * 0.9 + 0.1
                        current_form[team1] = current_form[team1] * 0.9
        
        # Update playoff probabilities
        top_4 = sorted(team_points.items(), key=lambda x: x[1], reverse=True)[:4]
        for team, _ in top_4:
            playoff_probs[team] += 1
    
    # Convert to probabilities
    return {team: prob/n_simulations for team, prob in playoff_probs.items()}

def main():
    # Load and preprocess data
    matches = load_data()
    df, venue_le, city_le, winner_le = preprocess_data(matches)
    
    # Prepare features
    X, y = prepare_features(df)
    
    # Train model
    model, feature_columns, metrics = train_model(X, y)
    
    # Save model and components
    save_model(model, feature_columns, venue_le, city_le, winner_le, metrics)
    
    # Get unique teams and venues for simulation
    teams = df['team1'].unique()
    venues = df['venue'].unique()
    
    # Run season simulation
    print("\nSimulating 2024 IPL Season...")
    playoff_probs = simulate_season(model, feature_columns, venue_le, city_le, winner_le, teams, venues)
    
    print("\n2024 IPL Playoff Predictions:")
    for team, prob in sorted(playoff_probs.items(), key=lambda x: -x[1]):
        print(f"{team}: {prob:.1%} chance of making playoffs")
    
    print("\nModel training and simulation completed successfully!")

if __name__ == "__main__":
    main() 