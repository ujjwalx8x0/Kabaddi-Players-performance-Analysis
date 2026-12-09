# KabaddiIQ — UPKL Season 3 Analytics

A professional, Streamlit-based kabaddi player analytics dashboard built for exploring verified player-match statistics. It includes performance summaries, player profiles, raid/defence analysis, player-style clustering, a baseline next-match points model, and CSV exports.

> **Important data note:** the included demo dataset is synthetic and exists only to demonstrate the software. It is not official UPKL Season 3 data. Replace it with verified statistics before drawing conclusions or presenting real player rankings.

## Features
- League/team overview and player leaderboard
- Individual player profile and match-by-match trend
- Raid and tackle success analysis
- K-Means player-style grouping
- Random Forest baseline for next-match points (only when sufficient match-level history exists)
- CSV/Excel upload, data validation, and report exports

## Tech stack
Python · Streamlit · Pandas · NumPy · Plotly · Scikit-learn

## Run locally (Windows)
1. Install Python 3.10 or newer.
2. Extract this ZIP and open the extracted `KabaddiIQ_UPKL_Season3` folder in VS Code.
3. Open the VS Code terminal and run:

```bash
python -m venv venv
venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py
```

The dashboard opens in your browser. If it does not, open the local URL printed in the terminal (usually `http://localhost:8501`).

## Upload real data
Use the sidebar uploader to import a CSV or Excel workbook. One row must represent one player's performance in one match.

Required columns:

| Column | Meaning |
|---|---|
| match_id, match_date | Match identifier and date |
| team, opponent | Player's team and opponent |
| player_id, player_name, role | Stable player ID, name, playing role |
| minutes_played | Playing time |
| raid_attempts, successful_raids | Raid attempts and successful raids |
| touch_points, bonus_points | Raid point components |
| tackle_attempts, successful_tackles | Tackle attempts and successful tackles |
| tackle_points | Tackle points |
| super_raids, super_tackles | Count of these events |

A blank import template is in `data/upkl_player_match_template.csv`.

## Important modelling notes
- The app computes total points as `touch_points + bonus_points + tackle_points`. Verify this formula against the official scoring definitions in the data source before formal use.
- Raid/tackle success percentages are aggregate successes divided by aggregate attempts.
- Clustering is exploratory and should not be interpreted as an official player grade.
- The prediction model is a teaching/baseline model, not a validated scouting or selection system. It needs sufficient, accurate, chronological player-match records. Its displayed MAE is only a held-out baseline estimate.
- Do not use the synthetic demo data for player selection, contracts, medical decisions, or claims about actual UPKL performance.

## GitHub upload
1. Create a new empty repository on GitHub, for example `KabaddiIQ-UPKL-Analytics`.
2. Extract the ZIP.
3. In the extracted folder, open terminal and run:

```bash
git init
git add .
git commit -m "Initial KabaddiIQ UPKL analytics dashboard"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/KabaddiIQ-UPKL-Analytics.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username.

## Suggested interview explanation
"I built a kabaddi analytics dashboard that converts player-match records into performance indicators. It uses Pandas for data processing, Plotly for interactive visualisation, and Scikit-learn for exploratory player clustering and a baseline points prediction model. I also added input validation and CSV exports. The current demo data is synthetic; the next step is integrating verified UPKL match-level statistics and validating the model on unseen matches."

## Project structure
```text
KabaddiIQ_UPKL_Season3/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   ├── demo_player_match_stats.csv
│   └── upkl_player_match_template.csv
├── src/
│   ├── __init__.py
│   ├── analytics.py
│   └── ml.py
├── models/
└── reports/
```
