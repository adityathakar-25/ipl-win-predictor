import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


def load_model():
    path = Path("pipe.pkl")
    if not path.exists():
        st.error("Model file 'pipe.pkl' not found. Run the training notebook first.")
        st.stop()
    return pickle.load(open(path, "rb"))


def load_meta():
    teams = [
        "Chennai Super Kings",
        "Delhi Capitals",
        "Kings XI Punjab",
        "Kolkata Knight Riders",
        "Mumbai Indians",
        "Rajasthan Royals",
        "Royal Challengers Bangalore",
        "Sunrisers Hyderabad",
    ]

    path = Path("matches.csv")
    if not path.exists():
        cities = [
            "Ahmedabad",
            "Bangalore",
            "Chandigarh",
            "Chennai",
            "Delhi",
            "Dubai",
            "Hyderabad",
            "Jaipur",
            "Kolkata",
            "Mumbai",
            "Pune",
            "Sharjah",
            "Visakhapatnam",
        ]
        return teams, sorted(cities)

    df = pd.read_csv(path)
    mask = df["team1"].isin(teams) & df["team2"].isin(teams)
    cities = (
        df.loc[mask, "city"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )
    return teams, sorted(cities)


def parse_overs(x):
    o = int(x)
    b = int(round((x - o) * 10))
    if b > 5:
        return None, None
    balls = o * 6 + b
    return o, balls


pipe = load_model()
teams, cities = load_meta()

st.set_page_config(page_title="IPL Win Probability")
st.title("IPL Win Probability Predictor")
st.write("Estimate the chasing team's win chance from the current match situation.")

c1, c2 = st.columns(2)

with c1:
    batting = st.selectbox("Batting team (chasing)", teams)
    bowling = st.selectbox(
        "Bowling team",
        [t for t in teams if t != batting],
    )
    city = st.selectbox("Venue city", cities)

with c2:
    target = st.number_input("Target score", 1, 400, 160)
    score = st.number_input("Current score", 0, 400, 80)
    overs = st.number_input("Overs completed (e.g. 14.2)", 0.0, 20.0, 10.0, 0.1, format="%.1f")
    wkts = st.number_input("Wickets fallen", 0, 9, 2)

st.markdown("---")

if st.button("Predict win probability"):
    if score > target:
        st.warning("Current score is already higher than the target.")
        st.stop()

    over_int, balls_bowled = parse_overs(overs)
    if over_int is None:
        st.error("Invalid overs. Decimal part must be between 0 and 5 (e.g. 14.2 is valid, 14.7 is not).")
        st.stop()

    total_balls = 20 * 6
    balls_left = total_balls - balls_bowled

    if balls_left <= 0:
        st.error("No balls left. Overs must be less than 20.0.")
        st.stop()

    runs_left = target - score
    if runs_left < 0:
        st.warning("Runs required is negative. Check target and current score.")
        st.stop()

    wkts_left = 10 - wkts
    if wkts_left <= 0:
        st.error("All wickets down. Wickets fallen must be between 0 and 9.")
        st.stop()

    crr = (score * 6 / balls_bowled) if balls_bowled > 0 else 0.0
    rrr = (runs_left * 6 / balls_left) if balls_left > 0 else 0.0

    df = pd.DataFrame(
        {
            "batting_team": [batting],
            "bowling_team": [bowling],
            "city": [city],
            "runs_left": [runs_left],
            "balls_left": [balls_left],
            "wickets": [wkts_left],
            "total_runs_x": [target],
            "crr": [crr],
            "rrr": [rrr],
        }
    )

    probs = pipe.predict_proba(df)[0]
    loss = float(probs[0]) * 100
    win = float(probs[1]) * 100

    st.subheader("Match situation")
    s1, s2, s3 = st.columns(3)
    s1.metric("Runs needed", runs_left)
    s2.metric("Balls left", balls_left)
    s3.metric("Wickets in hand", wkts_left)

    r1, r2 = st.columns(2)
    r1.metric("Current run rate", f"{crr:.2f}")
    r2.metric("Required run rate", f"{rrr:.2f}")

    st.markdown("---")
    st.subheader("Win probability")

    p1, p2 = st.columns(2)
    p1.metric(f"{batting} win chance", f"{win:.1f}%")
    p2.metric(f"{bowling} win chance", f"{loss:.1f}%")

    st.progress(win / 100)
    st.caption("These are model-based estimates and should be treated as approximations.")