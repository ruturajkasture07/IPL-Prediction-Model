from model_ji import load_data, preprocess_data, prepare_features, train_model, predict_match
import pandas as pd

def test_model():
    print("Loading data...")
    matches = load_data()
    
    print("\nPreprocessing data...")
    df, venue_le, city_le, winner_le = preprocess_data(matches)
    
    print("\nPreparing features...")
    X, y = prepare_features(df)
    
    print("\nTraining model...")
    model, feature_columns = train_model(X, y)
    
    print("\nTesting predictions with sample matches:")
    
    # Test case 1: CSK vs MI at Chennai
    print("\nTest Case 1: CSK vs MI at Chennai")
    winner, probs = predict_match(
        model, feature_columns, venue_le, city_le, winner_le,
        'CSK', 'MI', 'MA Chidambaram Stadium', 'Chennai', 2024, 'CSK'
    )
    print(f"Predicted Winner: {winner}")
    print(f"Win Probabilities: {probs}")
    
    # Test case 2: RCB vs KKR at Bangalore
    print("\nTest Case 2: RCB vs KKR at Bangalore")
    winner, probs = predict_match(
        model, feature_columns, venue_le, city_le, winner_le,
        'RCB', 'KKR', 'M Chinnaswamy Stadium', 'Bangalore', 2024, 'RCB'
    )
    print(f"Predicted Winner: {winner}")
    print(f"Win Probabilities: {probs}")
    
    # Test case 3: DC vs PBKS at Delhi
    print("\nTest Case 3: DC vs PBKS at Delhi")
    winner, probs = predict_match(
        model, feature_columns, venue_le, city_le, winner_le,
        'DC', 'PBKS', 'Arun Jaitley Stadium', 'Delhi', 2024, 'DC'
    )
    print(f"Predicted Winner: {winner}")
    print(f"Win Probabilities: {probs}")

if __name__ == "__main__":
    test_model() 