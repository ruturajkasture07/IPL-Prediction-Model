import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier, BaggingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.feature_selection import SelectKBest, f_classif
import joblib
import json
import os

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

def load_data():
    matches = pd.read_csv("matches (1).csv")
    return matches

def preprocess_data_maximum(matches):
    """Maximum feature engineering"""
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
    
    # Toss decision impact
    if 'toss_decision' in df.columns:
        df['toss_bat'] = (df['toss_decision'] == 'bat').astype(int)
        df['toss_field'] = (df['toss_decision'] == 'field').astype(int)
    else:
        df['toss_bat'] = 0
        df['toss_field'] = 0
    
    # Enhanced form calculation
    df = df.sort_values('date').reset_index(drop=True)
    team_form_3 = {}
    team_form_5 = {}
    team_form_10 = {}
    team_momentum = {}
    team_wins_total = {}
    team_matches_total = {}
    h2h_stats = {}
    venue_team_stats = {}
    season_team_stats = {}
    team_streak = {}  # Win/loss streaks
    
    for idx, row in df.iterrows():
        team1, team2 = row['team1'], row['team2']
        winner = row['winner']
        venue = row['venue']
        
        def fix_season_val(val):
            if isinstance(val, str) and '/' in val:
                return int(val.split('/')[-1]) + 2000 if len(val.split('/')[-1]) == 2 else int(val.split('/')[-1])
            try:
                return int(val)
            except:
                return 2024
        
        if 'season' in row:
            season = fix_season_val(row['season'])
        elif isinstance(row.get('date'), pd.Timestamp):
            season = row['date'].year
        else:
            season = 2024
        
        for team in [team1, team2]:
            if team not in team_form_3:
                team_form_3[team] = []
                team_form_5[team] = []
                team_form_10[team] = []
                team_momentum[team] = []
                team_wins_total[team] = 0
                team_matches_total[team] = 0
                venue_team_stats[team] = {}
                season_team_stats[team] = {}
                team_streak[team] = 0
            
            # Update form windows
            for form_list, max_len in [(team_form_3[team], 3), (team_form_5[team], 5), (team_form_10[team], 10)]:
                if len(form_list) >= max_len:
                    form_list.pop(0)
                form_list.append(1 if team == winner else 0)
            
            # Momentum
            if len(team_momentum[team]) >= 3:
                team_momentum[team].pop(0)
            team_momentum[team].append(1 if team == winner else 0)
            
            # Streak
            if team == winner:
                team_streak[team] = max(0, team_streak[team]) + 1
            else:
                team_streak[team] = min(0, team_streak[team]) - 1
            
            # Total stats
            team_matches_total[team] += 1
            if team == winner:
                team_wins_total[team] += 1
            
            # Venue stats
            if venue not in venue_team_stats[team]:
                venue_team_stats[team][venue] = {'wins': 0, 'matches': 0}
            venue_team_stats[team][venue]['matches'] += 1
            if team == winner:
                venue_team_stats[team][venue]['wins'] += 1
            
            # Season stats
            if season not in season_team_stats[team]:
                season_team_stats[team][season] = {'wins': 0, 'matches': 0}
            season_team_stats[team][season]['matches'] += 1
            if team == winner:
                season_team_stats[team][season]['wins'] += 1
        
        # Calculate features
        df.at[idx, 'team1_form_3'] = np.mean(team_form_3[team1]) if len(team_form_3[team1]) > 0 else 0.5
        df.at[idx, 'team2_form_3'] = np.mean(team_form_3[team2]) if len(team_form_3[team2]) > 0 else 0.5
        df.at[idx, 'team1_form_5'] = np.mean(team_form_5[team1]) if len(team_form_5[team1]) > 0 else 0.5
        df.at[idx, 'team2_form_5'] = np.mean(team_form_5[team2]) if len(team_form_5[team2]) > 0 else 0.5
        df.at[idx, 'team1_form_10'] = np.mean(team_form_10[team1]) if len(team_form_10[team1]) > 0 else 0.5
        df.at[idx, 'team2_form_10'] = np.mean(team_form_10[team2]) if len(team_form_10[team2]) > 0 else 0.5
        
        df.at[idx, 'team1_momentum'] = np.mean(team_momentum[team1][-3:]) if len(team_momentum[team1]) >= 2 else 0.5
        df.at[idx, 'team2_momentum'] = np.mean(team_momentum[team2][-3:]) if len(team_momentum[team2]) >= 2 else 0.5
        
        df.at[idx, 'team1_streak'] = team_streak[team1]
        df.at[idx, 'team2_streak'] = team_streak[team2]
        
        df.at[idx, 'team1_win_rate'] = team_wins_total[team1] / max(1, team_matches_total[team1])
        df.at[idx, 'team2_win_rate'] = team_wins_total[team2] / max(1, team_matches_total[team2])
        
        team1_venue = venue_team_stats[team1].get(venue, {'wins': 0, 'matches': 0})
        team2_venue = venue_team_stats[team2].get(venue, {'wins': 0, 'matches': 0})
        df.at[idx, 'team1_venue_wr'] = team1_venue['wins'] / max(1, team1_venue['matches'])
        df.at[idx, 'team2_venue_wr'] = team2_venue['wins'] / max(1, team2_venue['matches'])
        
        team1_season = season_team_stats[team1].get(season, {'wins': 0, 'matches': 0})
        team2_season = season_team_stats[team2].get(season, {'wins': 0, 'matches': 0})
        df.at[idx, 'team1_season_wr'] = team1_season['wins'] / max(1, team1_season['matches'])
        df.at[idx, 'team2_season_wr'] = team2_season['wins'] / max(1, team2_season['matches'])
        
        # H2H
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
        
        # All difference features
        df.at[idx, 'form_diff_3'] = df.at[idx, 'team1_form_3'] - df.at[idx, 'team2_form_3']
        df.at[idx, 'form_diff_5'] = df.at[idx, 'team1_form_5'] - df.at[idx, 'team2_form_5']
        df.at[idx, 'form_diff_10'] = df.at[idx, 'team1_form_10'] - df.at[idx, 'team2_form_10']
        df.at[idx, 'win_rate_diff'] = df.at[idx, 'team1_win_rate'] - df.at[idx, 'team2_win_rate']
        df.at[idx, 'venue_wr_diff'] = df.at[idx, 'team1_venue_wr'] - df.at[idx, 'team2_venue_wr']
        df.at[idx, 'season_wr_diff'] = df.at[idx, 'team1_season_wr'] - df.at[idx, 'team2_season_wr']
        df.at[idx, 'momentum_diff'] = df.at[idx, 'team1_momentum'] - df.at[idx, 'team2_momentum']
        df.at[idx, 'h2h_diff'] = df.at[idx, 'team1_h2h'] - df.at[idx, 'team2_h2h']
        df.at[idx, 'streak_diff'] = df.at[idx, 'team1_streak'] - df.at[idx, 'team2_streak']
        df.at[idx, 'home_advantage'] = df.at[idx, 'team1_home'] - df.at[idx, 'team2_home']
    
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
    
    if 'match_type' in df.columns:
        match_type_le = LabelEncoder()
        df['match_type_encoded'] = match_type_le.fit_transform(df['match_type'].fillna('League'))
    else:
        df['match_type_encoded'] = 0
    
    return df, venue_le, city_le, winner_le

def prepare_features_maximum(df):
    """Prepare all possible features"""
    features = [
        'team1', 'team2', 'venue_encoded', 'city_encoded',
        'team1_home', 'team2_home', 'toss_win_team1', 'toss_win_team2',
        'toss_bat', 'toss_field',
        'team1_form_3', 'team2_form_3', 'team1_form_5', 'team2_form_5',
        'team1_form_10', 'team2_form_10', 'team1_momentum', 'team2_momentum',
        'team1_streak', 'team2_streak',
        'team1_win_rate', 'team2_win_rate',
        'team1_venue_wr', 'team2_venue_wr',
        'team1_season_wr', 'team2_season_wr',
        'team1_h2h', 'team2_h2h',
        'form_diff_3', 'form_diff_5', 'form_diff_10',
        'win_rate_diff', 'venue_wr_diff', 'season_wr_diff',
        'momentum_diff', 'h2h_diff', 'streak_diff', 'home_advantage',
        'season', 'match_type_encoded'
    ]
    
    X = pd.get_dummies(df[features], columns=['team1', 'team2'])
    y = df['winner_encoded']
    
    return X, y

def train_90percent_final(X, y):
    """Final attempt to reach 90%"""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print(f"\nTraining set: {len(X_train)}, Test set: {len(X_test)}")
    print(f"Features: {X.shape[1]}")
    
    # Feature selection to keep best features
    print("\nPerforming feature selection...")
    selector = SelectKBest(f_classif, k=min(50, X.shape[1]))
    X_train_selected = selector.fit_transform(X_train, y_train)
    X_test_selected = selector.transform(X_test)
    selected_features = X.columns[selector.get_support()]
    print(f"Selected {len(selected_features)} best features")
    
    models = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # Use selected features for training
    X_train_use = X_train_selected
    X_test_use = X_test_selected
    
    # 1. Very Deep Random Forest
    rf = RandomForestClassifier(
        n_estimators=1000,
        max_depth=50,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=None,
        random_state=42,
        n_jobs=-1,
        class_weight='balanced'
    )
    rf_cv = cross_val_score(rf, X_train_use, y_train, cv=cv, scoring='accuracy', n_jobs=-1)
    print(f"RF (1000 trees, depth=50): CV = {rf_cv.mean():.4f} (+/- {rf_cv.std()*2:.4f})")
    models.append(('rf', rf, rf_cv.mean()))
    
    # 2. Deep Gradient Boosting
    gb = GradientBoostingClassifier(
        n_estimators=800,
        max_depth=10,
        learning_rate=0.01,
        subsample=0.9,
        max_features='sqrt',
        random_state=42
    )
    gb_cv = cross_val_score(gb, X_train_use, y_train, cv=cv, scoring='accuracy', n_jobs=-1)
    print(f"GB (800 trees, depth=10): CV = {gb_cv.mean():.4f} (+/- {gb_cv.std()*2:.4f})")
    models.append(('gb', gb, gb_cv.mean()))
    
    # 3. XGBoost
    if XGBOOST_AVAILABLE:
        xgb_model = xgb.XGBClassifier(
            n_estimators=1000,
            max_depth=10,
            learning_rate=0.01,
            subsample=0.9,
            colsample_bytree=0.9,
            min_child_weight=1,
            gamma=0.01,
            reg_alpha=0.1,
            reg_lambda=1,
            random_state=42,
            n_jobs=-1,
            eval_metric='mlogloss'
        )
        xgb_cv = cross_val_score(xgb_model, X_train_use, y_train, cv=cv, scoring='accuracy', n_jobs=-1)
        print(f"XGBoost (1000 trees): CV = {xgb_cv.mean():.4f} (+/- {xgb_cv.std()*2:.4f})")
        models.append(('xgb', xgb_model, xgb_cv.mean()))
    
    # 4. LightGBM
    if LIGHTGBM_AVAILABLE:
        lgb_model = lgb.LGBMClassifier(
            n_estimators=1000,
            max_depth=10,
            learning_rate=0.01,
            subsample=0.9,
            colsample_bytree=0.9,
            min_child_samples=10,
            reg_alpha=0.1,
            reg_lambda=1,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )
        lgb_cv = cross_val_score(lgb_model, X_train_use, y_train, cv=cv, scoring='accuracy', n_jobs=-1)
        print(f"LightGBM (1000 trees): CV = {lgb_cv.mean():.4f} (+/- {lgb_cv.std()*2:.4f})")
        models.append(('lgb', lgb_model, lgb_cv.mean()))
    
    models.sort(key=lambda x: x[2], reverse=True)
    print(f"\nModel Rankings:")
    for i, (name, _, score) in enumerate(models, 1):
        print(f"  {i}. {name}: {score:.4f}")
    
    # Multi-level stacking
    if len(models) >= 3:
        print(f"\nCreating advanced Stacking Ensemble...")
        
        base_models = [(name, model) for name, model, _ in models[:4]]
        
        # Level 1: Base models
        level1 = StackingClassifier(
            estimators=base_models[:2],
            final_estimator=LogisticRegression(max_iter=2000, random_state=42, C=0.1),
            cv=3,
            n_jobs=-1,
            passthrough=True
        )
        
        # Level 2: Final ensemble
        final_estimators = [('level1', level1)]
        if len(base_models) > 2:
            final_estimators.extend(base_models[2:])
        
        stacking = StackingClassifier(
            estimators=final_estimators,
            final_estimator=LogisticRegression(max_iter=2000, random_state=42, C=0.1),
            cv=3,
            n_jobs=-1,
            passthrough=True
        )
        
        stacking_cv = cross_val_score(stacking, X_train_use, y_train, cv=cv, scoring='accuracy', n_jobs=-1)
        print(f"Multi-Level Stacking: CV = {stacking_cv.mean():.4f} (+/- {stacking_cv.std()*2:.4f})")
        
        # Voting
        voting = VotingClassifier(
            estimators=base_models,
            voting='soft',
            n_jobs=-1
        )
        voting_cv = cross_val_score(voting, X_train_use, y_train, cv=cv, scoring='accuracy', n_jobs=-1)
        print(f"Voting Ensemble: CV = {voting_cv.mean():.4f} (+/- {voting_cv.std()*2:.4f})")
        
        best_cv = max(stacking_cv.mean(), voting_cv.mean(), models[0][2])
        if stacking_cv.mean() == best_cv:
            print("Using Multi-Level Stacking")
            final_model = stacking
        elif voting_cv.mean() == best_cv:
            print("Using Voting Ensemble")
            final_model = voting
        else:
            print(f"Using best single model: {models[0][0]}")
            final_model = models[0][1]
    else:
        final_model = models[0][1]
    
    # Train
    print(f"\nTraining final model...")
    final_model.fit(X_train_use, y_train)
    
    # Evaluate
    y_pred = final_model.predict(X_test_use)
    y_prob = final_model.predict_proba(X_test_use)
    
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
    
    # Check baseline
    try:
        with open('model_metrics.json', 'r') as f:
            old_metrics = json.load(f)
        old_accuracy = old_metrics.get('accuracy', 0.7854)
    except:
        old_accuracy = 0.7854
    
    if metrics['accuracy'] < old_accuracy:
        print(f"\nWARNING: Accuracy decreased from {old_accuracy*100:.2f}% to {metrics['accuracy']*100:.2f}%")
        print("Keeping previous model.")
        return None, None, None
    elif metrics['accuracy'] >= 0.90:
        print("\nSUCCESS! 90%+ accuracy achieved!")
    else:
        improvement = metrics['accuracy'] - old_accuracy
        print(f"\nAccuracy improved from {old_accuracy*100:.2f}% to {metrics['accuracy']*100:.2f}% (+{improvement*100:.2f}%)")
        print(f"Still {((0.90 - metrics['accuracy']) * 100):.2f}% away from 90% target")
    
    return final_model, metrics, selected_features

def save_model(model, feature_columns, venue_le, city_le, winner_le, metrics, selected_features=None):
    os.makedirs('models', exist_ok=True)
    
    joblib.dump(model, 'models/ipl_model.joblib')
    joblib.dump(feature_columns, 'models/feature_columns.joblib')
    if selected_features is not None:
        joblib.dump(selected_features, 'models/selected_features.joblib')
    joblib.dump(venue_le, 'models/venue_encoder.joblib')
    joblib.dump(city_le, 'models/city_encoder.joblib')
    joblib.dump(winner_le, 'models/winner_le.joblib')
    joblib.dump(winner_le, 'models/team_encoders.joblib')
    
    with open('model_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

def main():
    print("="*60)
    print("FINAL ATTEMPT: TRAINING FOR 90% ACCURACY")
    print("="*60)
    
    print("\n1. Loading data...")
    matches = load_data()
    print(f"   Loaded {len(matches)} matches")
    
    print("\n2. Maximum feature engineering...")
    df, venue_le, city_le, winner_le = preprocess_data_maximum(matches)
    print(f"   Processed {len(df)} valid matches")
    
    print("\n3. Preparing all features...")
    X, y = prepare_features_maximum(df)
    print(f"   Total features: {X.shape[1]}")
    
    print("\n4. Training with advanced techniques...")
    model, metrics, selected_features = train_90percent_final(X, y)
    
    if model is None:
        print("\nModel accuracy decreased. Keeping previous model.")
        return
    
    print("\n5. Saving improved model...")
    save_model(model, X.columns, venue_le, city_le, winner_le, metrics, selected_features)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED!")
    print("="*60)
    print(f"Final Accuracy: {metrics['accuracy']:.2%}")
    if metrics['accuracy'] >= 0.90:
        print("Target of 90%+ achieved!")
    else:
        print(f"Progress: {metrics['accuracy']*100:.2f}% (target: 90%)")
    print("="*60)

if __name__ == "__main__":
    main()

