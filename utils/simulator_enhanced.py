import pandas as pd
import numpy as np
import joblib

def simulate_season(schedule_df, model, team_le, venue_le, winner_le):
    """
    Simulate the entire IPL season using the enhanced model with rich features.
    
    Args:
        schedule_df (pd.DataFrame): DataFrame containing match schedule
        model: Trained model for match prediction (with rich features)
        team_le: Label encoder for teams (same as winner_le)
        venue_le: Label encoder for venues
        winner_le: Label encoder for winners
    
    Returns:
        tuple: (results_df, final_4)
            - results_df: DataFrame with match predictions
            - final_4: Dictionary with top 4 teams
    """
    # Load feature columns and feature selector if available
    import os
    feature_path = os.path.join('models', 'feature_columns.joblib')
    selected_features_path = os.path.join('models', 'selected_features.joblib')
    
    if os.path.exists(feature_path):
        feature_columns = joblib.load(feature_path)
        use_rich_features = True
        
        # Check if feature selection was used
        if os.path.exists(selected_features_path):
            selected_features = joblib.load(selected_features_path)
            use_feature_selection = True
        else:
            selected_features = None
            use_feature_selection = False
    else:
        use_rich_features = False
        feature_columns = None
        selected_features = None
        use_feature_selection = False
    
    # Team name mapping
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
    
    # Venue name mapping
    venue_mapping = {
        'MA Chidambaram Stadium, Chepauk, Chennai': 'MA Chidambaram Stadium',
        'MA Chidambaram Stadium, Chepauk': 'MA Chidambaram Stadium',
        'M. A. Chidambaram Stadium': 'MA Chidambaram Stadium',
        'Narendra Modi Stadium, Ahmedabad': 'Narendra Modi Stadium',
        'Rajiv Gandhi International Stadium, Uppal, Hyderabad': 'Rajiv Gandhi International Stadium',
        'Rajiv Gandhi Intl. Stadium': 'Rajiv Gandhi International Stadium',
        'M Chinnaswamy Stadium, Bengaluru': 'M Chinnaswamy Stadium',
        'M. Chinnaswamy Stadium': 'M Chinnaswamy Stadium',
        'M.Chinnaswamy Stadium': 'M Chinnaswamy Stadium',
        'Wankhede Stadium, Mumbai': 'Wankhede Stadium',
        'Eden Gardens, Kolkata': 'Eden Gardens',
        'Arun Jaitley Stadium, Delhi': 'Arun Jaitley Stadium',
        'Sawai Mansingh Stadium, Jaipur': 'Sawai Mansingh Stadium',
        'Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow': 'Ekana Cricket Stadium',
        'BRSABV Ekana Cricket Stadium': 'Ekana Cricket Stadium',
        'Maharaja Yadavindra Singh International Cricket Stadium, Mullanpur': 'Mullanpur Stadium',
        'Himachal Pradesh Cricket Association Stadium, Dharamsala': 'HPCA Stadium',
        'Dharamsala': 'HPCA Stadium',
        'Barsapara Cricket Stadium, Guwahati': 'Barsapara Cricket Stadium',
        'Dr DY Patil Sports Academy, Mumbai': 'Dr DY Patil Sports Academy',
        'Brabourne Stadium, Mumbai': 'Brabourne Stadium',
        'Maharashtra Cricket Association Stadium, Pune': 'Maharashtra Cricket Association Stadium',
        'Punjab Cricket Association Stadium': 'Punjab Cricket Association Stadium, Mohali',
        'Punjab Cricket Association IS Bindra Stadium': 'Punjab Cricket Association IS Bindra Stadium, Mohali',
        'New Chandigarh': 'Mullanpur Stadium',
        'ACA-VDCA Cricket Stadium': 'Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium',
        'ACA-VDCA Cricket Stadium, Visakhapatnam': 'Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium, Visakhapatnam'
    }
    
    results_df = schedule_df.copy()
    
    # Clean venue names
    results_df['venue'] = results_df['venue'].str.replace('â€"', '-')
    results_df['venue'] = results_df['venue'].str.replace('–', '-')
    results_df['venue'] = results_df['venue'].str.replace('—', '-')
    
    if 'venue' in results_df.columns:
        results_df['venue'] = results_df['venue'].replace(venue_mapping)
    
    # Remove invalid rows
    initial_count = len(results_df)
    results_df = results_df.dropna(subset=['team1', 'team2', 'venue'])
    
    if 'team1' in results_df.columns:
        results_df['team1'] = results_df['team1'].astype(str).str.strip()
    if 'team2' in results_df.columns:
        results_df['team2'] = results_df['team2'].astype(str).str.strip()
    if 'venue' in results_df.columns:
        results_df['venue'] = results_df['venue'].astype(str).str.strip()
    
    results_df = results_df[results_df['team1'] != '']
    results_df = results_df[results_df['team1'] != 'nan']
    results_df = results_df[results_df['team2'] != '']
    results_df = results_df[results_df['team2'] != 'nan']
    results_df = results_df[results_df['venue'] != '']
    results_df = results_df[results_df['venue'] != 'nan']
    
    # Map team names
    if 'team1' in results_df.columns:
        results_df['team1'] = results_df['team1'].replace(team_mapping)
    if 'team2' in results_df.columns:
        results_df['team2'] = results_df['team2'].replace(team_mapping)
    
    removed_count = initial_count - len(results_df)
    if removed_count > 0:
        print(f"\nWarning: Removed {removed_count} row(s) with missing or invalid data")
    
    if len(results_df) == 0:
        raise ValueError("No valid matches found in the uploaded file.")
    
    try:
        # Check for unmapped teams/venues
        all_teams = pd.concat([results_df['team1'], results_df['team2']]).unique()
        unmapped_teams = [t for t in all_teams if t not in winner_le.classes_]
        if unmapped_teams:
            raise ValueError(f"Unmapped team names: {unmapped_teams}. Available: {list(winner_le.classes_)}")
        
        unmapped_venues = [v for v in results_df['venue'].unique() if v not in venue_le.classes_]
        if unmapped_venues:
            raise ValueError(f"Unmapped venue names: {unmapped_venues}. Available: {list(venue_le.classes_)}")
        
        # Prepare features based on model type
        if use_rich_features:
            # Use rich features (one-hot encoded teams, form, h2h, etc.)
            predictions = []
            
            # Home ground mapping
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
            
            # Track form and h2h as we process matches
            team_form = {}
            h2h_stats = {}
            
            # Get city encoder if available
            city_path = os.path.join('models', 'city_encoder.joblib')
            if os.path.exists(city_path):
                city_le = joblib.load(city_path)
            else:
                city_le = None
            
            for idx, row in results_df.iterrows():
                team1, team2 = row['team1'], row['team2']
                venue = row['venue']
                
                # Encode basic features
                venue_encoded = venue_le.transform([venue])[0]
                city_encoded = city_le.transform([row.get('city', 'Unknown')])[0] if city_le else 0
                
                # Home advantage
                team1_home = is_home(team1, venue)
                team2_home = is_home(team2, venue)
                
                # Toss (random for prediction, or use if provided)
                if 'toss_winner' in row and pd.notna(row['toss_winner']):
                    toss_winner = row['toss_winner'].replace(team_mapping)
                    toss_win_team1 = int(toss_winner == team1)
                else:
                    # Random toss for prediction
                    toss_win_team1 = np.random.randint(0, 2)
                toss_win_team2 = 1 - toss_win_team1
                
                # Form tracking with multiple windows
                if team1 not in team_form:
                    team_form[team1] = {'form_3': [], 'form_5': [], 'form_10': [], 'momentum': [], 'streak': 0}
                if team2 not in team_form:
                    team_form[team2] = {'form_3': [], 'form_5': [], 'form_10': [], 'momentum': [], 'streak': 0}
                
                # Update form windows
                for form_list, max_len in [(team_form[team1]['form_3'], 3), (team_form[team1]['form_5'], 5), (team_form[team1]['form_10'], 10)]:
                    if len(form_list) >= max_len:
                        form_list.pop(0)
                
                for form_list, max_len in [(team_form[team2]['form_3'], 3), (team_form[team2]['form_5'], 5), (team_form[team2]['form_10'], 10)]:
                    if len(form_list) >= max_len:
                        form_list.pop(0)
                
                # Calculate form metrics (will be updated after prediction)
                team1_form_3 = np.mean(team_form[team1]['form_3']) if len(team_form[team1]['form_3']) > 0 else 0.5
                team2_form_3 = np.mean(team_form[team2]['form_3']) if len(team_form[team2]['form_3']) > 0 else 0.5
                team1_form_5 = np.mean(team_form[team1]['form_5']) if len(team_form[team1]['form_5']) > 0 else 0.5
                team2_form_5 = np.mean(team_form[team2]['form_5']) if len(team_form[team2]['form_5']) > 0 else 0.5
                team1_form_10 = np.mean(team_form[team1]['form_10']) if len(team_form[team1]['form_10']) > 0 else 0.5
                team2_form_10 = np.mean(team_form[team2]['form_10']) if len(team_form[team2]['form_10']) > 0 else 0.5
                
                # Momentum
                if len(team_form[team1]['momentum']) >= 3:
                    team_form[team1]['momentum'].pop(0)
                if len(team_form[team2]['momentum']) >= 3:
                    team_form[team2]['momentum'].pop(0)
                
                team1_momentum = np.mean(team_form[team1]['momentum'][-3:]) if len(team_form[team1]['momentum']) >= 2 else 0.5
                team2_momentum = np.mean(team_form[team2]['momentum'][-3:]) if len(team_form[team2]['momentum']) >= 2 else 0.5
                
                # Streak (will be updated after prediction)
                team1_streak = team_form[team1]['streak']
                team2_streak = team_form[team2]['streak']
                
                # Win rates (simplified - using form as proxy)
                team1_win_rate = team1_form_10
                team2_win_rate = team2_form_10
                
                # Venue win rates (simplified)
                team1_venue_wr = 0.5  # Default, could be enhanced
                team2_venue_wr = 0.5
                
                # Season win rates (simplified)
                team1_season_wr = team1_form_10
                team2_season_wr = team2_form_10
                
                # H2H
                match_key = tuple(sorted([team1, team2]))
                if match_key not in h2h_stats:
                    h2h_stats[match_key] = {'team1_wins': 0, 'total': 0}
                
                if h2h_stats[match_key]['total'] > 0:
                    team1_h2h = h2h_stats[match_key]['team1_wins'] / h2h_stats[match_key]['total']
                else:
                    team1_h2h = 0.5
                team2_h2h = 1 - team1_h2h
                
                # Season (use 2025 as default)
                season = row.get('season', 2025)
                if isinstance(season, str) and '/' in season:
                    season = int(season.split('/')[-1]) + 2000 if len(season.split('/')[-1]) == 2 else int(season.split('/')[-1])
                else:
                    try:
                        season = int(season)
                    except:
                        season = 2025
                
                # Create feature row with all features
                feature_dict = {
                    'venue_encoded': venue_encoded,
                    'city_encoded': city_encoded,
                    'team1_home': team1_home,
                    'team2_home': team2_home,
                    'toss_win_team1': toss_win_team1,
                    'toss_win_team2': toss_win_team2,
                    'toss_bat': 0,  # Default, can be enhanced if toss_decision available
                    'toss_field': 1,  # Default to field (opposite of bat)
                    'team1_form_3': team1_form_3,
                    'team2_form_3': team2_form_3,
                    'team1_form_5': team1_form_5,
                    'team2_form_5': team2_form_5,
                    'team1_form_10': team1_form_10,
                    'team2_form_10': team2_form_10,
                    'team1_momentum': team1_momentum,
                    'team2_momentum': team2_momentum,
                    'team1_streak': team1_streak,
                    'team2_streak': team2_streak,
                    'team1_win_rate': team1_win_rate,
                    'team2_win_rate': team2_win_rate,
                    'team1_venue_wr': team1_venue_wr,
                    'team2_venue_wr': team2_venue_wr,
                    'team1_season_wr': team1_season_wr,
                    'team2_season_wr': team2_season_wr,
                    'team1_h2h': team1_h2h,
                    'team2_h2h': team2_h2h,
                    'form_diff_3': team1_form_3 - team2_form_3,
                    'form_diff_5': team1_form_5 - team2_form_5,
                    'form_diff_10': team1_form_10 - team2_form_10,
                    'win_rate_diff': team1_win_rate - team2_win_rate,
                    'venue_wr_diff': team1_venue_wr - team2_venue_wr,
                    'season_wr_diff': team1_season_wr - team2_season_wr,
                    'momentum_diff': team1_momentum - team2_momentum,
                    'h2h_diff': team1_h2h - team2_h2h,
                    'streak_diff': team1_streak - team2_streak,
                    'home_advantage': team1_home - team2_home,
                    'season': season,
                    'match_type_encoded': 0  # Default for league matches
                }
                
                # Add one-hot encoded team features
                for col in feature_columns:
                    if col.startswith('team1_'):
                        feature_dict[col] = 1 if col == f'team1_{team1}' else 0
                    elif col.startswith('team2_'):
                        feature_dict[col] = 1 if col == f'team2_{team2}' else 0
                    elif col not in feature_dict:
                        feature_dict[col] = 0
                
                # Create DataFrame row
                feature_row = pd.DataFrame([feature_dict])
                feature_row = feature_row.reindex(columns=feature_columns, fill_value=0)
                
                # Apply feature selection if used during training
                if use_feature_selection and selected_features is not None:
                    # Select only the features that were used during training
                    feature_row_selected = feature_row[selected_features]
                else:
                    feature_row_selected = feature_row
                
                # Predict
                pred = model.predict(feature_row_selected)[0]
                predictions.append(pred)
                
                # Update form and h2h for next predictions
                winner_team = winner_le.inverse_transform([pred])[0]
                
                # Update all form windows
                for form_list in [team_form[team1]['form_3'], team_form[team1]['form_5'], team_form[team1]['form_10']]:
                    form_list.append(1 if winner_team == team1 else 0)
                
                for form_list in [team_form[team2]['form_3'], team_form[team2]['form_5'], team_form[team2]['form_10']]:
                    form_list.append(1 if winner_team == team2 else 0)
                
                # Update momentum
                team_form[team1]['momentum'].append(1 if winner_team == team1 else 0)
                team_form[team2]['momentum'].append(1 if winner_team == team2 else 0)
                
                # Update streak
                if winner_team == team1:
                    team_form[team1]['streak'] = max(0, team_form[team1]['streak']) + 1
                    team_form[team2]['streak'] = min(0, team_form[team2]['streak']) - 1
                else:
                    team_form[team1]['streak'] = min(0, team_form[team1]['streak']) - 1
                    team_form[team2]['streak'] = max(0, team_form[team2]['streak']) + 1
                
                h2h_stats[match_key]['total'] += 1
                if winner_team == team1:
                    h2h_stats[match_key]['team1_wins'] += 1
            
            results_df['predicted_winner'] = winner_le.inverse_transform(predictions)
            
        else:
            # Simple 3-feature model (fallback)
            results_df['team1_encoded'] = team_le.transform(results_df['team1'])
            results_df['team2_encoded'] = team_le.transform(results_df['team2'])
            results_df['venue_encoded'] = venue_le.transform(results_df['venue'])
            
            X = results_df[['team1_encoded', 'team2_encoded', 'venue_encoded']].values
            predictions = model.predict(X)
            results_df['predicted_winner'] = winner_le.inverse_transform(predictions)
        
        # Calculate points table
        points_table = {}
        for team in winner_le.classes_:
            wins = len(results_df[results_df['predicted_winner'] == team])
            points_table[team] = wins * 2
        
        # Sort teams by points
        sorted_teams = sorted(points_table.items(), key=lambda x: x[1], reverse=True)
        
        # Get top 4 teams
        final_4 = {
            'winner': sorted_teams[0][0],
            'runner_up': sorted_teams[1][0],
            'second_runner_up': sorted_teams[2][0],
            'eliminator': sorted_teams[3][0]
        }
        
        return results_df, final_4
        
    except ValueError as e:
        print(f"\nError: {str(e)}")
        print("\nAvailable teams:", list(winner_le.classes_))
        print("\nAvailable venues:", list(venue_le.classes_))
        raise

