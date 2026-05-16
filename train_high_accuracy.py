import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, precision_score, recall_score, f1_score, roc_auc_score
import joblib
import json
import os

def load_data():
    matches = pd.read_csv("matches (1).csv")
    return matches

def preprocess_data(matches):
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
        'BRSABV Ekana Cricket Stadium': 'Ekana Cricket Stadium',
        'M.Chinnaswamy Stadium': 'M Chinnaswamy Stadium'
    }
    if 'venue' in df.columns:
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
    
    # Create toss features
    df['toss_win_team1'] = (df['toss_winner'] == df['team1']).astype(int)
    df['toss_win_team2'] = (df['toss_winner'] == df['team2']).astype(int)
    
    # Calculate team form (last 5 matches win rate)
    df = df.sort_values('date').reset_index(drop=True)
    team_form = {}
    h2h_stats = {}  # Head-to-head statistics
    
    for idx, row in df.iterrows():
        team1, team2 = row['team1'], row['team2']
        winner = row['winner']
        
        # Update form for both teams
        for team in [team1, team2]:
            if team not in team_form:
                team_form[team] = []
            
            if len(team_form[team]) >= 5:
                team_form[team].pop(0)
            
            team_form[team].append(1 if team == winner else 0)
        
        df.at[idx, 'team1_form'] = np.mean(team_form[team1]) if len(team_form[team1]) > 0 else 0.5
        df.at[idx, 'team2_form'] = np.mean(team_form[team2]) if len(team_form[team2]) > 0 else 0.5
        
        # Calculate head-to-head statistics
        match_key = tuple(sorted([team1, team2]))
        if match_key not in h2h_stats:
            h2h_stats[match_key] = {'team1_wins': 0, 'team2_wins': 0, 'total': 0}
        
        h2h_stats[match_key]['total'] += 1
        if winner == team1:
            h2h_stats[match_key]['team1_wins'] += 1
        elif winner == team2:
            h2h_stats[match_key]['team2_wins'] += 1
        
        # Add h2h win rate for team1
        if h2h_stats[match_key]['total'] > 1:  # Need at least 2 matches for meaningful stat
            team1_h2h = h2h_stats[match_key]['team1_wins'] / (h2h_stats[match_key]['total'] - 1)
        else:
            team1_h2h = 0.5
        
        df.at[idx, 'team1_h2h'] = team1_h2h
        df.at[idx, 'team2_h2h'] = 1 - team1_h2h
    
    # Encode categorical variables
    venue_le = LabelEncoder()
    city_le = LabelEncoder()
    winner_le = LabelEncoder()
    
    df['venue_encoded'] = venue_le.fit_transform(df['venue'])
    if 'city' in df.columns:
        df['city_encoded'] = city_le.fit_transform(df['city'].fillna('Unknown'))
    else:
        df['city_encoded'] = 0
        city_le.fit(['Unknown'])
    
    df['winner_encoded'] = winner_le.fit_transform(df['winner'])
    
    # Fix season column
    def fix_season(val):
        if isinstance(val, str) and '/' in val:
            return int(val.split('/')[-1]) + 2000 if len(val.split('/')[-1]) == 2 else int(val.split('/')[-1])
        try:
            return int(val)
        except:
            return 2024
    df['season'] = df['season'].apply(fix_season) if 'season' in df.columns else df['date'].dt.year
    
    return df, venue_le, city_le, winner_le

def prepare_features(df):
    """Prepare features with one-hot encoding for teams (like model_ji.py)"""
    features = [
        'team1', 'team2', 'venue_encoded', 'city_encoded',
        'team1_home', 'team2_home', 'toss_win_team1', 'toss_win_team2',
        'team1_form', 'team2_form', 'team1_h2h', 'team2_h2h', 'season'
    ]
    
    # Use get_dummies for team1 and team2 (creates one-hot encoded features)
    X = pd.get_dummies(df[features], columns=['team1', 'team2'])
    y = df['winner_encoded']
    
    return X, y

def train_model(X, y):
    """Train model with optimized hyperparameters and ensemble methods"""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("\nTesting multiple models to find best accuracy...")
    
    from sklearn.ensemble import GradientBoostingClassifier, VotingClassifier
    from sklearn.model_selection import cross_val_score
    
    models_to_test = []
    
    # Random Forest configurations
    rf_configs = [
        {'n_estimators': 300, 'max_depth': 30, 'min_samples_split': 2, 'min_samples_leaf': 1, 'max_features': None},
        {'n_estimators': 400, 'max_depth': 25, 'min_samples_split': 2, 'min_samples_leaf': 1, 'max_features': 'sqrt'},
    ]
    
    for i, config in enumerate(rf_configs):
        model = RandomForestClassifier(
            random_state=42,
            n_jobs=-1,
            class_weight='balanced',
            **config
        )
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy', n_jobs=-1)
        avg_score = cv_scores.mean()
        print(f"RF Config {i+1}: CV Accuracy = {avg_score:.4f} (+/- {cv_scores.std()*2:.4f})")
        models_to_test.append(('rf' + str(i+1), model, avg_score))
    
    # Gradient Boosting
    gb_configs = [
        {'n_estimators': 200, 'max_depth': 5, 'learning_rate': 0.1},
        {'n_estimators': 300, 'max_depth': 7, 'learning_rate': 0.05},
    ]
    
    for i, config in enumerate(gb_configs):
        model = GradientBoostingClassifier(
            random_state=42,
            **config
        )
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy', n_jobs=-1)
        avg_score = cv_scores.mean()
        print(f"GB Config {i+1}: CV Accuracy = {avg_score:.4f} (+/- {cv_scores.std()*2:.4f})")
        models_to_test.append(('gb' + str(i+1), model, avg_score))
    
    # Find best single model
    best_name, best_model, best_score = max(models_to_test, key=lambda x: x[2])
    print(f"\nBest single model: {best_name} (CV Score: {best_score:.4f})")
    
    # Try ensemble of top models
    top_models = sorted(models_to_test, key=lambda x: x[2], reverse=True)[:3]
    ensemble_models = [(name, model) for name, model, score in top_models]
    
    ensemble = VotingClassifier(
        estimators=ensemble_models,
        voting='soft',
        n_jobs=-1
    )
    ensemble_cv = cross_val_score(ensemble, X_train, y_train, cv=5, scoring='accuracy', n_jobs=-1)
    ensemble_score = ensemble_cv.mean()
    print(f"Ensemble (top 3): CV Accuracy = {ensemble_score:.4f} (+/- {ensemble_cv.std()*2:.4f})")
    
    # Choose best model
    if ensemble_score > best_score:
        print(f"\nUsing Ensemble model")
        model = ensemble
        model.fit(X_train, y_train)
    else:
        print(f"\nUsing {best_name} model")
        best_model.fit(X_train, y_train)
        model = best_model
    
    # Evaluate
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    try:
        roc_auc = roc_auc_score(y_test, y_prob, multi_class='ovr', average='weighted')
    except:
        roc_auc = 0.0
    
    metrics = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'roc_auc': float(roc_auc)
    }
    
    print("\n" + "="*60)
    print("HIGH ACCURACY MODEL PERFORMANCE")
    print("="*60)
    print(f"Accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1-Score: {metrics['f1_score']:.4f}")
    print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    print("="*60)
    
    # Feature importance
    if hasattr(model, 'feature_importances_'):
        print("\nTop 10 Feature Importances:")
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        print(feature_importance.head(10).to_string(index=False))
    
    return model, X.columns, metrics

def save_model(model, feature_columns, venue_le, city_le, winner_le, metrics):
    """Save model and all necessary components"""
    os.makedirs('models', exist_ok=True)
    
    joblib.dump(model, 'models/ipl_model.joblib')
    joblib.dump(feature_columns, 'models/feature_columns.joblib')
    joblib.dump(venue_le, 'models/venue_encoder.joblib')
    joblib.dump(city_le, 'models/city_encoder.joblib')
    joblib.dump(winner_le, 'models/winner_le.joblib')
    
    # Also save team encoder (same as winner_le for compatibility)
    joblib.dump(winner_le, 'models/team_encoders.joblib')
    
    # Save metrics
    with open('model_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\nModel saved with {len(feature_columns)} features")
    print(f"Feature columns saved for prediction compatibility")

def main():
    print("="*60)
    print("TRAINING HIGH ACCURACY IPL PREDICTION MODEL")
    print("="*60)
    
    print("\n1. Loading data...")
    matches = load_data()
    print(f"   Loaded {len(matches)} matches")
    
    print("\n2. Preprocessing data...")
    df, venue_le, city_le, winner_le = preprocess_data(matches)
    print(f"   Processed {len(df)} valid matches")
    
    print("\n3. Preparing features (with one-hot encoding)...")
    X, y = prepare_features(df)
    print(f"   Feature shape: {X.shape}")
    print(f"   Number of features: {len(X.columns)}")
    
    print("\n4. Training optimized model...")
    model, feature_columns, metrics = train_model(X, y)
    
    print("\n5. Saving model and components...")
    save_model(model, feature_columns, venue_le, city_le, winner_le, metrics)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"Final Accuracy: {metrics['accuracy']:.2%}")
    if metrics['accuracy'] >= 0.76:
        print("Target accuracy of 76%+ achieved!")
    else:
        print("Accuracy below 76%, but model is optimized")
    print("="*60)

if __name__ == "__main__":
    main()

