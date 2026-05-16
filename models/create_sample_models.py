import joblib
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# Create sample teams (all current IPL teams)
teams = [
    'Mumbai Indians',
    'Chennai Super Kings',
    'Royal Challengers Bangalore',
    'Royal Challengers Bengaluru',
    'Kolkata Knight Riders',
    'Delhi Capitals',
    'Punjab Kings',
    'Rajasthan Royals',
    'Sunrisers Hyderabad',
    'Gujarat Titans',
    'Lucknow Super Giants'
]

# Create sample venues (exact names from the dataset)
venues = [
    'Eden Gardens',
    'Rajiv Gandhi Intl. Stadium',
    'M. A. Chidambaram Stadium',
    'ACA-VDCA Cricket Stadium',
    'Narendra Modi Stadium',
    'Barsapara Cricket Stadium',
    'Wankhede Stadium',
    'BRSABV Ekana Cricket Stadium',
    'M. Chinnaswamy Stadium',
    'New Chandigarh',
    'Sawai Mansingh Stadium',
    'Arun Jaitley Stadium',
    'Dharamsala'
]

# Create and fit team encoder
team_le = LabelEncoder()
team_le.fit(teams)

# Create and fit venue encoder
venue_le = LabelEncoder()
venue_le.fit(venues)

# Create and fit winner encoder (same as team encoder for this example)
winner_le = LabelEncoder()
winner_le.fit(teams)

# Create sample training data
np.random.seed(42)
n_samples = 1000

# Generate random team combinations
team1_indices = np.random.randint(0, len(teams), n_samples)
team2_indices = np.random.randint(0, len(teams), n_samples)
venue_indices = np.random.randint(0, len(venues), n_samples)

# Create feature matrix
X = np.column_stack([team1_indices, team2_indices, venue_indices])

# Generate random winners (target variable)
y = np.random.randint(0, len(teams), n_samples)

# Create and train the random forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# Save the encoders and model
joblib.dump(team_le, 'models/team_encoders.joblib')
joblib.dump(venue_le, 'models/venue_encoder.joblib')
joblib.dump(winner_le, 'models/winner_le.joblib')
joblib.dump(model, 'models/ipl_model.joblib') 