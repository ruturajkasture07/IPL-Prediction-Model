import pandas as pd
import numpy as np

def simulate_season(schedule_df, model, team_le, venue_le, winner_le):
    """
    Simulate the entire IPL season and return match predictions and final standings.
    
    Args:
        schedule_df (pd.DataFrame): DataFrame containing match schedule
        model: Trained model for match prediction
        team_le: Label encoder for teams
        venue_le: Label encoder for venues
        winner_le: Label encoder for winners
    
    Returns:
        tuple: (results_df, final_4)
            - results_df: DataFrame with match predictions
            - final_4: Dictionary with top 4 teams
    """
    # Team name mapping from full names to abbreviations
    team_mapping = {
        'Royal Challengers Bengaluru': 'RCB', 
        'Royal Challengers Bangalore': 'RCB',
        'Mumbai Indians': 'MI', 
        'Chennai Super Kings': 'CSK',
        'Kolkata Knight Riders': 'KKR', 
        'Rajasthan Royals': 'RR',
        'Punjab Kings': 'PBKS', 
        'Kings XI Punjab': 'PBKS',
        'Deccan Chargers': 'SRH', 
        'Sunrisers Hyderabad': 'SRH',
        'Delhi Capitals': 'DC', 
        'Delhi Daredevils': 'DC',
        'Gujarat Titans': 'GT', 
        'Gujarat Lions': 'GT',
        'Lucknow Super Giants': 'LSG', 
        'Kochi Tuskers Kerala': 'KTK',
        'Rising Pune Supergiants': 'RPS', 
        'Rising Pune Supergiant': 'RPS',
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
        'New PCA Stadium': 'Mullanpur Stadium',
        'ACA-VDCA Cricket Stadium': 'Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium',
        'ACA-VDCA Cricket Stadium, Visakhapatnam': 'Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium, Visakhapatnam',
        'ACA Stadium': 'Barsapara Cricket Stadium'
    }
    
    # Initialize results DataFrame
    results_df = schedule_df.copy()
    
    # Print column names for debugging
    print("Available columns:", results_df.columns.tolist())
    
    # Clean and standardize venue names
    results_df['venue'] = results_df['venue'].str.replace('â€"', '-')  # Replace special dash
    results_df['venue'] = results_df['venue'].str.replace('–', '-')    # Replace en dash
    results_df['venue'] = results_df['venue'].str.replace('—', '-')    # Replace em dash
    
    # Map venue names
    if 'venue' in results_df.columns:
        results_df['venue'] = results_df['venue'].replace(venue_mapping)
    
    # Remove rows with missing or invalid team/venue data first
    initial_count = len(results_df)
    results_df = results_df.dropna(subset=['team1', 'team2', 'venue'])
    
    # Convert to string and strip whitespace, then filter out empty strings
    if 'team1' in results_df.columns:
        results_df['team1'] = results_df['team1'].astype(str).str.strip()
    if 'team2' in results_df.columns:
        results_df['team2'] = results_df['team2'].astype(str).str.strip()
    if 'venue' in results_df.columns:
        results_df['venue'] = results_df['venue'].astype(str).str.strip()
    
    # Filter out empty strings and 'nan' strings
    results_df = results_df[results_df['team1'] != '']
    results_df = results_df[results_df['team1'] != 'nan']
    results_df = results_df[results_df['team2'] != '']
    results_df = results_df[results_df['team2'] != 'nan']
    results_df = results_df[results_df['venue'] != '']
    results_df = results_df[results_df['venue'] != 'nan']
    
    # Map team names to abbreviations (after cleaning)
    if 'team1' in results_df.columns:
        results_df['team1'] = results_df['team1'].replace(team_mapping)
    if 'team2' in results_df.columns:
        results_df['team2'] = results_df['team2'].replace(team_mapping)
    
    removed_count = initial_count - len(results_df)
    if removed_count > 0:
        print(f"\nWarning: Removed {removed_count} row(s) with missing or invalid team/venue data")
    
    if len(results_df) == 0:
        raise ValueError("No valid matches found in the uploaded file. Please ensure all rows have valid team1, team2, and venue values.")
    
    try:
        # Print unique values for debugging
        print("\nUnique teams in data:")
        print("Team1:", results_df['team1'].unique())
        print("Team2:", results_df['team2'].unique())
        print("\nUnique venues in data:", results_df['venue'].unique())
        
        # Check for unmapped team names
        all_teams = pd.concat([results_df['team1'], results_df['team2']]).unique()
        unmapped_teams = [t for t in all_teams if t not in team_le.classes_]
        if unmapped_teams:
            raise ValueError(f"Unmapped team names found: {unmapped_teams}. Available teams: {list(team_le.classes_)}")
        
        # Check for unmapped venues
        unmapped_venues = [v for v in results_df['venue'].unique() if v not in venue_le.classes_]
        if unmapped_venues:
            raise ValueError(f"Unmapped venue names found: {unmapped_venues}. Available venues: {list(venue_le.classes_)}")
        
        # Transform team names and venue using label encoders
        results_df['team1_encoded'] = team_le.transform(results_df['team1'])
        results_df['team2_encoded'] = team_le.transform(results_df['team2'])
        results_df['venue_encoded'] = venue_le.transform(results_df['venue'])
        
        # Prepare features for prediction
        X = results_df[['team1_encoded', 'team2_encoded', 'venue_encoded']]
        
        # Get predictions
        predictions = model.predict(X)
        
        # Convert predictions back to team names
        results_df['predicted_winner'] = winner_le.inverse_transform(predictions)
        
        # Calculate points table
        points_table = {}
        for team in team_le.classes_:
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
        # If there's an encoding error, print helpful information
        print(f"\nError during encoding: {str(e)}")
        print("\nAvailable teams in model:", team_le.classes_)
        print("\nAvailable venues in model:", venue_le.classes_)
        print("\nDataFrame columns:", results_df.columns)
        print("\nFirst few rows of data:")
        print(results_df.head())
        raise 