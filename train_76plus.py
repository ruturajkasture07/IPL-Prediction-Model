import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib
import json
import os

# Try to import XGBoost if available
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("XGBoost not available, using sklearn models only")

def load_data():
    matches = pd.read_csv("matches (1).csv")
    return matches

def preprocess_data(matches):
    df = matches.copy()
    df['date'] = pd.to_datetime(df['date'], format='%d-%m-%Y', errors='coerce')
    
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
    
    df['toss_win_team1'] = (df['toss_winner'] == df['team1']).astype(int)
    df['toss_win_team2'] = (df['toss_winner'] == df['team2']).astype(int)
    
    # Enhanced form calculation with weighted recent performance
    df = df.sort_values('date').reset_index(drop=True)
    team_form = {}
    h2h_stats = {}
    
    for idx, row in df.iterrows():
        team1, team2 = row['team1'], row['team2']
        winner = row['winner']
        
        for team in [team1, team2]:
            if team not in team_form:
                team_form[team] = []
            
            if len(team_form[team]) >= 5:
                team_form[team].pop(0)
            
            team_form[team].append(1 if team == winner else 0)
        
        # Weighted form (recent matches more important)
        if len(team_form[team1]) > 0:
            weights = np.array([0.1, 0.15, 0.2, 0.25, 0.3][-len(team_form[team1]):])
            df.at[idx, 'team1_form'] = np.average(team_form[team1], weights=weights)
        else:
            df.at[idx, 'team1_form'] = 0.5
            
        if len(team_form[team2]) > 0:
            weights = np.array([0.1, 0.15, 0.2, 0.25, 0.3][-len(team_form[team2]):])
            df.at[idx, 'team2_form'] = np.average(team_form[team2], weights=weights)
        else:
            df.at[idx, 'team2_form'] = 0.5
        
        # Head-to-head
        match_key = tuple(sorted([team1, team2]))
        if match_key not in h2h_stats:
            h2h_stats[match_key] = {'team1_wins': 0, 'team2_wins': 0, 'total': 0}
        
        h2h_stats[match_key]['total'] += 1
        if winner == team1:
            h2h_stats[match_key]['team1_wins'] += 1
        elif winner == team2:
            h2h_stats[match_key]['team2_wins'] += 1
        
        if h2h_stats[match_key]['total'] > 1:
            team1_h2h = h2h_stats[match_key]['team1_wins'] / (h2h_stats[match_key]['total'] - 1)
        else:
            team1_h2h = 0.5
        
        df.at[idx, 'team1_h2h'] = team1_h2h
        df.at[idx, 'team2_h2h'] = 1 - team1_h2h
    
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
    features = [
        'team1', 'team2', 'venue_encoded', 'city_encoded',
        'team1_home', 'team2_home', 'toss_win_team1', 'toss_win_team2',
        'team1_form', 'team2_form', 'team1_h2h', 'team2_h2h', 'season'
    ]
    
    X = pd.get_dummies(df[features], columns=['team1', 'team2'])
    y = df['winner_encoded']
    
    return X, y

def train_best_model(X, y):
    """Train the best possible model to achieve 76%+ accuracy"""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("\nTraining multiple models to achieve 76%+ accuracy...")
    
    from sklearn.model_selection import cross_val_score
    
    models = []
    
    # Best Random Forest
    rf = RandomForestClassifier(
        n_estimators=500,
        max_depth=30,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=None,
        random_state=42,
        n_jobs=-1,
        class_weight='balanced'
    )
    rf_cv = cross_val_score(rf, X_train, y_train, cv=5, scoring='accuracy', n_jobs=-1)
    print(f"RF (500 trees): CV = {rf_cv.mean():.4f} (+/- {rf_cv.std()*2:.4f})")
    models.append(('rf', rf, rf_cv.mean()))
    
    # Best Gradient Boosting
    gb = GradientBoostingClassifier(
        n_estimators=400,
        max_depth=7,
        learning_rate=0.05,
        subsample=0.8,
        random_state=42
    )
    gb_cv = cross_val_score(gb, X_train, y_train, cv=5, scoring='accuracy', n_jobs=-1)
    print(f"GB (400 trees): CV = {gb_cv.mean():.4f} (+/- {gb_cv.std()*2:.4f})")
    models.append(('gb', gb, gb_cv.mean()))
    
    # XGBoost if available
    if XGBOOST_AVAILABLE:
        xgb_model = xgb.XGBClassifier(
            n_estimators=500,
            max_depth=7,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            eval_metric='mlogloss'
        )
        xgb_cv = cross_val_score(xgb_model, X_train, y_train, cv=5, scoring='accuracy', n_jobs=-1)
        print(f"XGBoost (500 trees): CV = {xgb_cv.mean():.4f} (+/- {xgb_cv.std()*2:.4f})")
        models.append(('xgb', xgb_model, xgb_cv.mean()))
    
    # Find best
    best_name, best_model, best_cv = max(models, key=lambda x: x[2])
    print(f"\nBest model: {best_name} (CV: {best_cv:.4f})")
    
    # Create ensemble of top 2
    top2 = sorted(models, key=lambda x: x[2], reverse=True)[:2]
    ensemble = VotingClassifier(
        estimators=[(name, model) for name, model, _ in top2],
        voting='soft',
        n_jobs=-1
    )
    ensemble_cv = cross_val_score(ensemble, X_train, y_train, cv=5, scoring='accuracy', n_jobs=-1)
    print(f"Ensemble (top 2): CV = {ensemble_cv.mean():.4f} (+/- {ensemble_cv.std()*2:.4f})")
    
    # Choose best
    if ensemble_cv.mean() > best_cv:
        print("\nUsing Ensemble model")
        final_model = ensemble
    else:
        print(f"\nUsing {best_name} model")
        final_model = best_model
    
    final_model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = final_model.predict(X_test)
    y_prob = final_model.predict_proba(X_test)
    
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
    print("FINAL MODEL PERFORMANCE")
    print("="*60)
    print(f"Test Accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1-Score: {metrics['f1_score']:.4f}")
    print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    print("="*60)
    
    if metrics['accuracy'] >= 0.76:
        print("\nSUCCESS! Target accuracy of 76%+ achieved!")
    else:
        print(f"\nCurrent accuracy: {metrics['accuracy']*100:.2f}%")
        print("Note: To reach 76%+, consider:")
        print("  - More training data")
        print("  - Additional features (player stats, weather, etc.)")
        print("  - More sophisticated feature engineering")
    
    return final_model, metrics

def save_model(model, feature_columns, venue_le, city_le, winner_le, metrics):
    os.makedirs('models', exist_ok=True)
    
    joblib.dump(model, 'models/ipl_model.joblib')
    joblib.dump(feature_columns, 'models/feature_columns.joblib')
    joblib.dump(venue_le, 'models/venue_encoder.joblib')
    joblib.dump(city_le, 'models/city_encoder.joblib')
    joblib.dump(winner_le, 'models/winner_le.joblib')
    joblib.dump(winner_le, 'models/team_encoders.joblib')  # For compatibility
    
    with open('model_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

def main():
    print("="*60)
    print("TRAINING MODEL FOR 76%+ ACCURACY")
    print("="*60)
    
    print("\n1. Loading data...")
    matches = load_data()
    print(f"   Loaded {len(matches)} matches")
    
    print("\n2. Preprocessing with enhanced features...")
    df, venue_le, city_le, winner_le = preprocess_data(matches)
    print(f"   Processed {len(df)} valid matches")
    
    print("\n3. Preparing features...")
    X, y = prepare_features(df)
    print(f"   Features: {X.shape[1]}")
    
    print("\n4. Training best model...")
    model, metrics = train_best_model(X, y)
    
    print("\n5. Saving model...")
    save_model(model, X.columns, venue_le, city_le, winner_le, metrics)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED!")
    print("="*60)
    print(f"Final Accuracy: {metrics['accuracy']:.2%}")
    print("="*60)

if __name__ == "__main__":
    main()

