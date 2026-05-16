from model_ji import load_data, preprocess_data, prepare_features, train_model, predict_match
import pandas as pd

def fix_season(val):
    if isinstance(val, str) and '/' in val:
        return int(val.split('/')[-1]) + 2000 if len(val.split('/')[-1]) == 2 else int(val.split('/')[-1])
    try:
        return int(val)
    except:
        return 0

# Load all matches
df_all = load_data()
df_all['season'] = df_all['season'].apply(fix_season)

# Split into train (not 2018) and test (2018)
df_train = df_all[df_all['season'] != 2018].copy()
df_test = df_all[df_all['season'] == 2018].copy()

# Print teams and winners for debugging
teams_2018 = pd.unique(df_test[['team1','team2']].values.ravel())
print('Teams in 2018:', repr(teams_2018))
print('Unique winners in 2018 test set:', repr(df_test['winner'].unique()))

# Preprocess
df_train, venue_le, city_le, winner_le = preprocess_data(df_train)
X_train, y_train = prepare_features(df_train)

# Train model
model, feature_columns = train_model(X_train, y_train)

# Simulate 2018 season using model predictions
points = {team: 0 for team in teams_2018}
results = []

for idx, row in df_test.iterrows():
    team1 = row['team1']
    team2 = row['team2']
    venue = row['venue']
    city = row['city']
    toss_winner = row['toss_winner']
    season = row['season']
    # Use model to predict winner
    pred_winner, _ = predict_match(
        model, feature_columns, venue_le, city_le, winner_le,
        team1, team2, venue, city, season, toss_winner
    )
    results.append({
        'team1': team1,
        'team2': team2,
        'venue': venue,
        'predicted_winner': pred_winner,
        'actual_winner': row['winner']
    })
    # Assign points
    if pred_winner == team1:
        points[team1] += 2
    elif pred_winner == team2:
        points[team2] += 2
    # (No points for tie/no result in this simple sim)

print('Points after simulation:', points)
# Sort teams by points
standings = sorted(points.items(), key=lambda x: -x[1])

print("\nPredicted 2018 IPL Standings:")
if not standings:
    print('No standings calculated!')
for i, (team, pts) in enumerate(standings):
    if i == 0:
        label = 'Winner'
    elif i == 1:
        label = 'Runner-up'
    elif i == 2:
        label = 'Second Runner-up'
    elif i == 3:
        label = 'Eliminator'
    else:
        label = f'#{i+1}'
    print(f"{label}: {team} ({pts} pts)")

# Actual 2018 standings from the test data
actual_points = {team: 0 for team in teams_2018}
for idx, row in df_test.iterrows():
    winner = row['winner']
    if winner in actual_points:
        actual_points[winner] += 2
print('Actual points:', actual_points)
actual_standings = sorted(actual_points.items(), key=lambda x: -x[1])

print("\nActual 2018 IPL Standings:")
if not actual_standings:
    print('No actual standings calculated!')
for i, (team, pts) in enumerate(actual_standings):
    if i == 0:
        label = 'Winner'
    elif i == 1:
        label = 'Runner-up'
    elif i == 2:
        label = 'Second Runner-up'
    elif i == 3:
        label = 'Eliminator'
    else:
        label = f'#{i+1}'
    print(f"{label}: {team} ({pts} pts)") 