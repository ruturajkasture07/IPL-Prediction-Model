import streamlit as st
import pandas as pd
import joblib
try:
    from utils.simulator_enhanced import simulate_season
except:
    from utils.simulator import simulate_season

st.set_page_config(page_title="IPL 2025 Tournament Simulation", layout="wide")
st.title("🏆 IPL 2025 Tournament Predictor")

st.markdown("Upload the upcoming season's schedule with team matchups and let the model predict the final outcomes including **Winner, Runner-Up, 2nd Runner-Up, and Eliminator**.")

# Load model and encoders
model = joblib.load("models/ipl_model.joblib")
team_le = joblib.load("models/team_encoders.joblib")
venue_le = joblib.load("models/venue_encoder.joblib")
winner_le = joblib.load("models/winner_le.joblib")

# Upload schedule CSV
uploaded_file = st.file_uploader("Upload IPL 2025 Schedule CSV", type=["csv"])

if uploaded_file:
    try:
        schedule_df = pd.read_csv(uploaded_file)
        
        # Display information about the uploaded file
        st.write("### Uploaded Schedule Information")
        st.write("Number of matches:", len(schedule_df))
        st.write("Columns in the file:", schedule_df.columns.tolist())
        st.write("Sample data:", schedule_df.head())
        
        # Check for required columns
        required_columns = ['team1', 'team2', 'venue']
        missing_columns = [col for col in required_columns if col not in schedule_df.columns]
        
        if missing_columns:
            st.error(f"Missing required columns: {', '.join(missing_columns)}")
            st.write("Please ensure your CSV file has the following columns:", required_columns)
        else:
            # Simulate full season
            with st.spinner("Simulating full season..."):
                results_df, final_4 = simulate_season(schedule_df, model, team_le, venue_le, winner_le)

            st.success("Simulation complete!")

            st.write("### Match-by-Match Predictions")
            st.dataframe(results_df)

            st.write("### Predicted Top 4 Teams")
            st.markdown(f"""
            - 🥇 **Winner**: `{final_4['winner']}`
            - 🥈 **Runner-Up**: `{final_4['runner_up']}`
            - 🥉 **2nd Runner-Up**: `{final_4['second_runner_up']}`
            - 🚪 **Eliminator**: `{final_4['eliminator']}`
            """)

            # Option to export
            csv = results_df.to_csv(index=False).encode('utf-8')
            st.download_button("📥 Download Predictions CSV", csv, "ipl2025_predictions.csv", "text/csv")
            
    except Exception as e:
        st.error(f"An error occurred: {str(e)}")
        st.write("Please check that your CSV file is properly formatted and contains the required columns.") 