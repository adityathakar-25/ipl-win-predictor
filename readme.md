IPL WIN PROBABILITY PREDICTOR

This project predicts the win probability of the chasing team in an IPL match using a machine learning model trained on real IPL ball-by-ball data. The user enters the current match situation, and the app returns the estimated winning chances.

FEATURES
- Predicts win probability for the chasing team.
- Simple Streamlit interface for user input.
- Uses match context such as batting team, bowling team, venue, target, current score, overs, and wickets.
- Calculates runs left, balls left, current run rate, and required run rate.
- Outputs win and loss probabilities.

PROJECT STRUCTURE
app.py                  - Streamlit prediction app
ml-operations.ipynb     - Model training notebook
pipe.pkl                - Trained model
requirements.txt        - Dependencies
data/matches.csv        - Match-level dataset
data/deliveries.csv     - Ball-by-ball dataset

HOW TO RUN
1. Install dependencies:
   pip install -r requirements.txt

2. Run the app:
   streamlit run app.py

3. Open the URL shown in the terminal (usually http://localhost:8501).

MODEL OVERVIEW
The model is trained using IPL deliveries data. It generates features such as runs_left, balls_left, wickets, current run rate, required run rate, and uses team and venue information. The final trained pipeline is stored in pipe.pkl.

NOTES
- Works only for second innings (chasing).
- Predictions are estimates based on the trained model.
- The notebook contains the original work and manual steps used during model development.
