import streamlit as st
import pandas as pd
import plotly.express as px
from src.analytics import prepare_data, leaderboard, player_summary
from src.ml import train_baseline_model, cluster_players

st.set_page_config(page_title="KabaddiIQ | UPKL Season 3", page_icon="🏆", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {background: linear-gradient(135deg,#172554,#1e3a8a); padding: 16px; border-radius: 14px; color: white;}
[data-testid="stMetricLabel"], [data-testid="stMetricValue"] {color: white;}
.hero {padding: 24px 28px; border-radius: 18px; background: linear-gradient(110deg,#101827,#1d4ed8); color: white; margin-bottom: 18px;}
.hero h1 {font-size: 2.15rem; margin: 0;}
.hero p {color: #dbeafe; margin: 7px 0 0;}
.small-note {color:#64748b; font-size:0.88rem;}
</style>
<div class="hero">
<h1>🏆 KABADDI IQ</h1>
<p>UPKL Season 3 · Player Performance & Scouting Intelligence</p>
</div>
""", unsafe_allow_html=True)

REQUIRED = [
    "match_id","match_date","team","opponent","player_id","player_name","role",
    "minutes_played","raid_attempts","successful_raids","touch_points","bonus_points",
    "tackle_attempts","successful_tackles","tackle_points","super_raids","super_tackles"
]

with st.sidebar:
    st.title("Control Centre")
    st.caption("Upload verified match-level statistics to analyse real player performance.")
    uploaded = st.file_uploader("Upload CSV or Excel", type=["csv","xlsx"])
    demo = st.toggle("Use clearly labelled demo data", value=uploaded is None)
    st.divider()
    st.caption("Data source status")
    st.info("Demo data is synthetic and is not official UPKL statistics." if demo and uploaded is None else "Uploaded data will be analysed as provided.")

@st.cache_data
def load_demo():
    return pd.read_csv("data/demo_player_match_stats.csv")

raw = None
if uploaded is not None:
    try:
        raw = pd.read_excel(uploaded) if uploaded.name.lower().endswith(".xlsx") else pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Could not read file: {e}")
        st.stop()
elif demo:
    raw = load_demo()
else:
    st.info("Upload a CSV/Excel file or enable demo data in the sidebar.")
    st.download_button("Download CSV template", pd.DataFrame(columns=REQUIRED).to_csv(index=False), "upkl_player_match_template.csv", "text/csv")
    st.stop()

missing = [c for c in REQUIRED if c not in raw.columns]
if missing:
    st.error("Missing required columns: " + ", ".join(missing))
    st.download_button("Download required CSV template", pd.DataFrame(columns=REQUIRED).to_csv(index=False), "upkl_player_match_template.csv", "text/csv")
    st.stop()

try:
    df = prepare_data(raw)
except ValueError as e:
    st.error(str(e))
    st.stop()

if uploaded is None:
    st.warning("DEMO MODE — all displayed records are synthetic examples. Do not present them as actual UPKL Season 3 results.")

teams = ["All teams"] + sorted(df["team"].dropna().astype(str).unique().tolist())
selected_team = st.sidebar.selectbox("Team filter", teams)
if selected_team != "All teams":
    df = df[df.team.astype(str) == selected_team]

players = leaderboard(df)
total_players = df.player_id.nunique()
total_matches = df.match_id.nunique()
points = int(df.total_points.sum())
raid_rate = round(df.successful_raids.sum() / max(df.raid_attempts.sum(), 1) * 100, 1)

c1,c2,c3,c4 = st.columns(4)
c1.metric("Players analysed", f"{total_players:,}")
c2.metric("Matches in dataset", f"{total_matches:,}")
c3.metric("Total points", f"{points:,}")
c4.metric("Raid success rate", f"{raid_rate}%")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Overview","Player Intelligence","Raid & Defence","AI Lab","Data & Export"])

with tab1:
    st.subheader("Performance overview")
    left,right = st.columns([1.35,1])
    with left:
        st.markdown("**Top performers by total points**")
        top = players.head(10)
        fig = px.bar(top, x="player_name", y="total_points", color="team", text="total_points",
                     labels={"player_name":"Player","total_points":"Points","team":"Team"})
        fig.update_layout(template="plotly_dark", height=380, xaxis_tickangle=-25, legend_title="Team")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("**Team points distribution**")
        team_pts = df.groupby("team", as_index=False).total_points.sum().sort_values("total_points", ascending=False)
        fig = px.pie(team_pts, names="team", values="total_points", hole=.55)
        fig.update_layout(template="plotly_dark", height=380)
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("**Leaderboard**")
    st.dataframe(players[["rank","player_name","team","role","matches","total_points","raid_success_pct","tackle_success_pct","points_per_match"]], use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Player intelligence profile")
    options = players.player_name.dropna().sort_values().unique().tolist()
    chosen = st.selectbox("Select player", options)
    row = df[df.player_name == chosen]
    summary = player_summary(row)
    a,b,c,d = st.columns(4)
    a.metric("Total points", int(summary["total_points"]))
    b.metric("Points / match", round(summary["points_per_match"],2))
    c.metric("Raid success", f'{summary["raid_success_pct"]}%')
    d.metric("Tackle success", f'{summary["tackle_success_pct"]}%')
    st.write(f"**Team:** {row.team.iloc[0]}  ·  **Role:** {row.role.iloc[0]}  ·  **Matches:** {row.match_id.nunique()}")
    trend = row.groupby("match_date", as_index=False).total_points.sum().sort_values("match_date")
    fig = px.line(trend, x="match_date", y="total_points", markers=True, title="Match-by-match points")
    fig.update_layout(template="plotly_dark", height=330)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(row[["match_id","match_date","opponent","minutes_played","total_points","raid_success_pct","tackle_success_pct"]], use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Raid & defence analysis")
    a,b = st.columns(2)
    with a:
        raid = df.groupby("player_name", as_index=False).agg(raid_attempts=("raid_attempts","sum"), successful_raids=("successful_raids","sum"), touch_points=("touch_points","sum"), bonus_points=("bonus_points","sum"))
        raid["raid_success_pct"] = (raid.successful_raids / raid.raid_attempts.replace(0, pd.NA) * 100).fillna(0)
        st.markdown("**Raid success rate**")
        fig = px.scatter(raid, x="raid_attempts", y="raid_success_pct", size="touch_points", color="bonus_points", hover_name="player_name", title="Raid volume vs success")
        fig.update_layout(template="plotly_dark", height=380)
        st.plotly_chart(fig, use_container_width=True)
    with b:
        defence = df.groupby("player_name", as_index=False).agg(tackle_attempts=("tackle_attempts","sum"), successful_tackles=("successful_tackles","sum"), tackle_points=("tackle_points","sum"))
        defence["tackle_success_pct"] = (defence.successful_tackles / defence.tackle_attempts.replace(0, pd.NA) * 100).fillna(0)
        st.markdown("**Tackle success rate**")
        fig = px.scatter(defence, x="tackle_attempts", y="tackle_success_pct", size="tackle_points", hover_name="player_name", title="Tackle volume vs success")
        fig.update_layout(template="plotly_dark", height=380)
        st.plotly_chart(fig, use_container_width=True)

with tab4:
    st.subheader("AI Lab")
    st.caption("Models are baseline demonstrations. Reliable forecasts require enough verified historical player-match records.")
    try:
        clustered = cluster_players(df)
        st.markdown("**Player style groups (K-Means)**")
        st.dataframe(clustered, use_container_width=True, hide_index=True)
        st.caption("Clusters are statistical profiles, not quality grades or selection decisions.")
    except Exception as e:
        st.info(f"Clustering unavailable for this dataset: {e}")
    st.markdown("**Next-match points baseline**")
    if len(df) >= 12 and df.player_id.nunique() >= 3:
        try:
            result = train_baseline_model(df)
            st.metric("Baseline validation MAE", f'{result["mae"]:.2f} points')
            st.caption("MAE is an average absolute error on a held-out split; it is not a guarantee of future performance.")
            st.dataframe(result["predictions"], use_container_width=True, hide_index=True)
        except Exception as e:
            st.info(f"Prediction model not available: {e}")
    else:
        st.info("Need at least 12 player-match rows and 3 distinct players for the baseline demo model.")

with tab5:
    st.subheader("Dataset quality & export")
    st.write(f"Rows: **{len(df)}** · Columns: **{len(df.columns)}**")
    st.dataframe(df.head(30), use_container_width=True, hide_index=True)
    st.download_button("Download filtered match data", df.to_csv(index=False), "kabaddiiq_filtered_data.csv", "text/csv")
    st.download_button("Download player leaderboard", players.to_csv(index=False), "kabaddiiq_player_leaderboard.csv", "text/csv")
    st.caption("Confirm the official UPKL definitions and data provenance before using metrics in a formal report.")
