import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib
import json
import os

# Try to import advanced libraries
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("XGBoost not available")

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("LightGBM not available")

def load_data():
    matches = pd.read_csv("matches (1).csv")
    return matches

def preprocess_data(matches):
    """Enhanced preprocessing with more features"""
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
    
    # Enhanced form calculation with multiple time windows
    df = df.sort_values('date').reset_index(drop=True)
    team_form_5 = {}
    team_form_10 = {}
    team_wins_total = {}
    team_matches_total = {}
    h2h_stats = {}
    venue_team_stats = {}  # Team performance at specific venues
    
    for idx, row in df.iterrows():
        team1, team2 = row['team1'], row['team2']
        winner = row['winner']
        venue = row['venue']
        
        for team in [team1, team2]:
            # Initialize
            if team not in team_form_5:
                team_form_5[team] = []
                team_form_10[team] = []
                team_wins_total[team] = 0
                team_matches_total[team] = 0
                venue_team_stats[team] = {}
            
            # Update form windows
            if len(team_form_5[team]) >= 5:
                team_form_5[team].pop(0)
            if len(team_form_10[team]) >= 10:
                team_form_10[team].pop(0)
            
            team_form_5[team].append(1 if team == winner else 0)
            team_form_10[team].append(1 if team == winner else 0)
            
            # Total stats
            team_matches_total[team] += 1
            if team == winner:
                team_wins_total[team] += 1
            
            # Venue-specific stats
            if venue not in venue_team_stats[team]:
                venue_team_stats[team][venue] = {'wins': 0, 'matches': 0}
            venue_team_stats[team][venue]['matches'] += 1
            if team == winner:
                venue_team_stats[team][venue]['wins'] += 1
        
        # Calculate features
        df.at[idx, 'team1_form_5'] = np.mean(team_form_5[team1]) if len(team_form_5[team1]) > 0 else 0.5
        df.at[idx, 'team2_form_5'] = np.mean(team_form_5[team2]) if len(team_form_5[team2]) > 0 else 0.5
        df.at[idx, 'team1_form_10'] = np.mean(team_form_10[team1]) if len(team_form_10[team1]) > 0 else 0.5
        df.at[idx, 'team2_form_10'] = np.mean(team_form_10[team2]) if len(team_form_10[team2]) > 0 else 0.5
        
        df.at[idx, 'team1_win_rate'] = team_wins_total[team1] / max(1, team_matches_total[team1])
        df.at[idx, 'team2_win_rate'] = team_wins_total[team2] / max(1, team_matches_total[team2])
        
        # Venue performance
        team1_venue_wr = venue_team_stats[team1].get(venue, {'wins': 0, 'matches': 0})
        team2_venue_wr = venue_team_stats[team2].get(venue, {'wins': 0, 'matches': 0})
        df.at[idx, 'team1_venue_wr'] = team1_venue_wr['wins'] / max(1, team1_venue_wr['matches'])
        df.at[idx, 'team2_venue_wr'] = team2_venue_wr['wins'] / max(1, team2_venue_wr['matches'])
        
        # Head-to-head
        match_key = tuple(sorted([team1, team2]))
        if match_key not in h2h_stats:
            h2h_stats[match_key] = {'team1_wins': 0, 'total': 0}
        
        h2h_stats[match_key]['total'] += 1
        if winner == team1:
            h2h_stats[match_key]['team1_wins'] += 1
        
        if h2h_stats[match_key]['total'] > 1:
            team1_h2h = h2h_stats[match_key]['team1_wins'] / (h2h_stats[match_key]['total'] - 1)
        else:
            team1_h2h = 0.5
        
        df.at[idx, 'team1_h2h'] = team1_h2h
        df.at[idx, 'team2_h2h'] = 1 - team1_h2h
        
        # Form difference
        df.at[idx, 'form_diff'] = df.at[idx, 'team1_form_5'] - df.at[idx, 'team2_form_5']
        df.at[idx, 'win_rate_diff'] = df.at[idx, 'team1_win_rate'] - df.at[idx, 'team2_win_rate']
        df.at[idx, 'venue_wr_diff'] = df.at[idx, 'team1_venue_wr'] - df.at[idx, 'team2_venue_wr']
    
    # Encode categorical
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
    
    # Match type feature (if available)
    if 'match_type' in df.columns:
        match_type_le = LabelEncoder()
        df['match_type_encoded'] = match_type_le.fit_transform(df['match_type'].fillna('League'))
    else:
        df['match_type_encoded'] = 0
    
    return df, venue_le, city_le, winner_le

def prepare_features(df):
    """Prepare features with all enhancements"""
    features = [
        'team1', 'team2', 'venue_encoded', 'city_encoded',
        'team1_home', 'team2_home', 'toss_win_team1', 'toss_win_team2',
        'team1_form_5', 'team2_form_5', 'team1_form_10', 'team2_form_10',
        'team1_win_rate', 'team2_win_rate',
        'team1_venue_wr', 'team2_venue_wr',
        'team1_h2h', 'team2_h2h',
        'form_diff', 'win_rate_diff', 'venue_wr_diff',
        'season', 'match_type_encoded'
    ]
    
    X = pd.get_dummies(df[features], columns=['team1', 'team2'])
    y = df['winner_encoded']
    
    return X, y

def train_advanced_models(X, y):
    """Train multiple advanced models and select best"""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("\nTraining advanced models to reach 90% accuracy...")
    print(f"Training set: {len(X_train)}, Test set: {len(X_test)}")
    
    models = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # 1. Optimized Random Forest
    rf = RandomForestClassifier(
        n_estimators=600,
        max_depth=35,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=None,
        random_state=42,
        n_jobs=-1,
        class_weight='balanced'
    )
    rf_cv = cross_val_score(rf, X_train, y_train, cv=cv, scoring='accuracy', n_jobs=-1)
    print(f"RF (600 trees, depth=35): CV = {rf_cv.mean():.4f} (+/- {rf_cv.std()*2:.4f})")
    models.append(('rf', rf, rf_cv.mean()))
    
    # 2. Optimized Gradient Boosting
    gb = GradientBoostingClassifier(
        n_estimators=500,
        max_depth=8,
        learning_rate=0.03,
        subsample=0.85,
        max_features='sqrt',
        random_state=42
    )
    gb_cv = cross_val_score(gb, X_train, y_train, cv=cv, scoring='accuracy', n_jobs=-1)
    print(f"GB (500 trees, depth=8): CV = {gb_cv.mean():.4f} (+/- {gb_cv.std()*2:.4f})")
    models.append(('gb', gb, gb_cv.mean()))
    
    # 3. XGBoost if available
    if XGBOOST_AVAILABLE:
        xgb_model = xgb.XGBClassifier(
            n_estimators=600,
            max_depth=8,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=3,
            gamma=0.1,
            random_state=42,
            n_jobs=-1,
            eval_metric='mlogloss',
            use_label_encoder=False
        )
        xgb_cv = cross_val_score(xgb_model, X_train, y_train, cv=cv, scoring='accuracy', n_jobs=-1)
        print(f"XGBoost (600 trees): CV = {xgb_cv.mean():.4f} (+/- {xgb_cv.std()*2:.4f})")
        models.append(('xgb', xgb_model, xgb_cv.mean()))
    
    # 4. LightGBM if available
    if LIGHTGBM_AVAILABLE:
        lgb_model = lgb.LGBMClassifier(
            n_estimators=600,
            max_depth=8,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_samples=20,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )
        lgb_cv = cross_val_score(lgb_model, X_train, y_train, cv=cv, scoring='accuracy', n_jobs=-1)
        print(f"LightGBM (600 trees): CV = {lgb_cv.mean():.4f} (+/- {lgb_cv.std()*2:.4f})")
        models.append(('lgb', lgb_model, lgb_cv.mean()))
    
    # Sort by CV score
    models.sort(key=lambda x: x[2], reverse=True)
    print(f"\nModel rankings:")
    for i, (name, _, score) in enumerate(models, 1):
        print(f"  {i}. {name}: {score:.4f}")
    
    # Try stacking with top 3 models
    if len(models) >= 3:
        top3 = models[:3]
        print(f"\nCreating Stacking Ensemble with top 3 models...")
        
        from sklearn.linear_model import LogisticRegression
        
        stacking = StackingClassifier(
            estimators=[(name, model) for name, model, _ in top3],
            final_estimator=LogisticRegression(max_iter=1000, random_state=42),
            cv=5,
            n_jobs=-1
        )
        stacking_cv = cross_val_score(stacking, X_train, y_train, cv=cv, scoring='accuracy', n_jobs=-1)
        print(f"Stacking Ensemble: CV = {stacking_cv.mean():.4f} (+/- {stacking_cv.std()*2:.4f})")
        
        if stacking_cv.mean() > models[0][2]:
            print("Stacking is best! Using Stacking Ensemble.")
            final_model = stacking
        else:
            print(f"Best single model: {models[0][0]}")
            final_model = models[0][1]
    else:
        final_model = models[0][1]
    
    # Also try voting ensemble
    if len(models) >= 2:
        top2 = models[:2]
        voting = VotingClassifier(
            estimators=[(name, model) for name, model, _ in top2],
            voting='soft',
            n_jobs=-1
        )
        voting_cv = cross_val_score(voting, X_train, y_train, cv=cv, scoring='accuracy', n_jobs=-1)
        print(f"Voting Ensemble (top 2): CV = {voting_cv.mean():.4f} (+/- {voting_cv.std()*2:.4f})")
        
        if voting_cv.mean() > stacking_cv.mean() if len(models) >= 3 else models[0][2]:
            print("Voting is best! Using Voting Ensemble.")
            final_model = voting
    
    # Train final model
    print(f"\nTraining final model on full training set...")
    final_model.fit(X_train, y_train)
    
    # Evaluate on test set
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
    
    if metrics['accuracy'] >= 0.90:
        print("\nSUCCESS! 90%+ accuracy achieved!")
    elif metrics['accuracy'] >= 0.7854:
        print(f"\nAccuracy improved to {metrics['accuracy']*100:.2f}% (above 78.54% baseline)")
    else:
        print(f"\nWarning: Accuracy {metrics['accuracy']*100:.2f}% is below baseline 78.54%")
        print("Keeping previous model...")
        return None, None
    
    return final_model, metrics

def save_model(model, feature_columns, venue_le, city_le, winner_le, metrics):
    """Save model and components"""
    os.makedirs('models', exist_ok=True)
    
    joblib.dump(model, 'models/ipl_model.joblib')
    joblib.dump(feature_columns, 'models/feature_columns.joblib')
    joblib.dump(venue_le, 'models/venue_encoder.joblib')
    joblib.dump(city_le, 'models/city_encoder.joblib')
    joblib.dump(winner_le, 'models/winner_le.joblib')
    joblib.dump(winner_le, 'models/team_encoders.joblib')
    
    with open('model_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

def main():
    print("="*60)
    print("TRAINING MODEL FOR 90% ACCURACY")
    print("="*60)
    
    print("\n1. Loading data...")
    matches = load_data()
    print(f"   Loaded {len(matches)} matches")
    
    print("\n2. Preprocessing with enhanced features...")
    df, venue_le, city_le, winner_le = preprocess_data(matches)
    print(f"   Processed {len(df)} valid matches")
    
    print("\n3. Preparing enhanced features...")
    X, y = prepare_features(df)
    print(f"   Total features: {X.shape[1]}")
    
    print("\n4. Training advanced models...")
    model, metrics = train_advanced_models(X, y)
    
    if model is None:
        print("\nModel accuracy decreased. Keeping previous model.")
        return
    
    print("\n5. Saving improved model...")
    save_model(model, X.columns, venue_le, city_le, winner_le, metrics)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED!")
    print("="*60)
    print(f"Final Accuracy: {metrics['accuracy']:.2%}")
    if metrics['accuracy'] >= 0.90:
        print("Target of 90%+ achieved!")
    else:
        print(f"Improved from 78.54% to {metrics['accuracy']*100:.2f}%")
    print("="*60)

if __name__ == "__main__":
    main()

