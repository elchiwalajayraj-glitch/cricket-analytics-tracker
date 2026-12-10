import os
import sys
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SRC_DIR)
if SRC_DIR not in sys.path:
  sys.path.insert(0, SRC_DIR)

from ingest_api import fetch_live_matches
from train_model import train_win_probability_model

DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_PATH = os.path.join(BASE_DIR, "models", "win_prob_model.joblib")

st.set_page_config(
    page_title="CricPulse | Live & IPL Analytics",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Dynamic Dark Broadcast Glassmorphism Theme ---
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at 15% 15%, #131b2e 0%, #0b0f19 55%, #070a12 100%);
        color: #f1f5f9;
    }
    section[data-testid="stSidebar"] {
        background-color: #0e1422;
        border-right: 1px solid rgba(255, 255, 255, 0.07);
    }
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(24, 32, 50, 0.88), rgba(14, 19, 31, 0.95));
        border: 1px solid rgba(0, 212, 170, 0.18);
        border-radius: 14px;
        padding: 15px 18px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
        transition: all 0.25s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        border-color: #00d4aa;
        box-shadow: 0 10px 28px rgba(0, 212, 170, 0.18);
    }
    .match-card {
        background: linear-gradient(135deg, rgba(22, 30, 46, 0.92) 0%, rgba(15, 21, 34, 0.96) 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-left: 4px solid #00d4aa;
        border-radius: 12px;
        padding: 16px 18px;
        margin-bottom: 14px;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.28);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .match-card:hover {
        transform: translateY(-2px);
        border-color: rgba(0, 212, 170, 0.45);
    }
    .match-title {
        font-size: 1.04rem;
        font-weight: 700;
        color: #f8fafc;
        margin-bottom: 4px;
    }
    .match-meta {
        font-size: 0.82rem;
        color: #94a3b8;
        margin-bottom: 10px;
    }
    .match-score {
        font-size: 0.93rem;
        font-weight: 600;
        color: #e2e8f0;
        background: rgba(9, 13, 22, 0.75);
        border: 1px solid rgba(255, 255, 255, 0.05);
        padding: 8px 12px;
        border-radius: 8px;
        margin-bottom: 10px;
    }
    .status-badge {
        display: inline-block;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.3px;
        padding: 3px 10px;
        border-radius: 999px;
        background: rgba(0, 212, 170, 0.14);
        color: #00d4aa;
        border: 1px solid rgba(0, 212, 170, 0.3);
    }
    button[data-baseweb="tab"] {
        font-weight: 600;
        font-size: 0.95rem;
        padding: 10px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_analytics_data():
  deliveries = pd.read_parquet(os.path.join(DATA_DIR, "deliveries_enriched.parquet"))
  batter_phase = pd.read_parquet(os.path.join(DATA_DIR, "batter_phase.parquet"))
  bowler_phase = pd.read_parquet(os.path.join(DATA_DIR, "bowler_phase.parquet"))
  matchups = pd.read_parquet(os.path.join(DATA_DIR, "matchups.parquet"))
  return deliveries, batter_phase, bowler_phase, matchups


def get_win_model_weights():
  if not os.path.exists(MODEL_PATH):
    train_win_probability_model(
        input_path=os.path.join(DATA_DIR, "deliveries_enriched.parquet"),
        model_path=MODEL_PATH,
    )
  artifact = joblib.load(MODEL_PATH)
  # Support both new version-safe dict and legacy sklearn object
  if "coef" in artifact and "intercept" in artifact:
    return np.asarray(artifact["coef"], dtype=float), float(artifact["intercept"])
  clf = artifact["model"]
  return np.asarray(clf.coef_[0], dtype=float), float(clf.intercept_[0])


def predict_chase_win_pct(coef, intercept, runs_left, balls_left, wickets_left, crr, rrr, target):
  if runs_left <= 0:
    return 100.0
  x = np.array([runs_left, balls_left, wickets_left, crr, rrr, target], dtype=float)
  logit = float(np.dot(coef, x) + intercept)
  logit = np.clip(logit, -500.0, 500.0)
  prob = 1.0 / (1.0 + np.exp(-logit))
  return float(prob * 100.0)


def load_live_data():
  csv_path = os.path.join(DATA_DIR, "live_matches.csv")
  if os.path.exists(csv_path):
    return pd.read_csv(csv_path)
  return pd.DataFrame()


deliveries, batter_phase, bowler_phase, matchups = load_analytics_data()

# --- Sidebar Dynamic Controls ---
st.sidebar.markdown("## 🏏 CricPulse Controls")
st.sidebar.caption("Slice 295K+ ball-by-ball deliveries across seasons & franchises.")

all_seasons = sorted(deliveries["season"].unique().tolist(), reverse=True)
selected_seasons = st.sidebar.multiselect(
    "📅 Select Seasons",
    options=all_seasons,
    default=all_seasons[:3],
)
if not selected_seasons:
  selected_seasons = all_seasons

all_teams = sorted(deliveries["batting_team"].dropna().unique().tolist())
selected_team = st.sidebar.selectbox(
    "🛡️ Focus Franchise",
    options=["All Teams"] + all_teams,
    index=0,
)

# Apply dynamic filters
filtered_deliveries = deliveries[deliveries["season"].isin(selected_seasons)]
if selected_team != "All Teams":
  filtered_deliveries = filtered_deliveries[
      (filtered_deliveries["batting_team"] == selected_team)
      | (filtered_deliveries["bowling_team"] == selected_team)
  ]

filtered_batter = batter_phase[batter_phase["season"].isin(selected_seasons)]
filtered_bowler = bowler_phase[bowler_phase["season"].isin(selected_seasons)]

# --- Hero Header & KPI Strip ---
st.markdown("# 🏏 CricPulse — Live & IPL Analytics Engine")
team_tag = f" • **{selected_team}**" if selected_team != "All Teams" else ""
st.markdown(
    f"Analyzing **{len(selected_seasons)}** season(s){team_tag} with interactive phase telemetry and ML chase prediction."
)

total_runs = int(filtered_deliveries["runs_total"].sum())
legal_balls = int(filtered_deliveries["is_legal_ball"].sum())
overall_rr = (total_runs / (legal_balls / 6.0)) if legal_balls > 0 else 0.0

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Matches", f"{filtered_deliveries['match_id'].nunique():,}")
k2.metric("Deliveries", f"{len(filtered_deliveries):,}")
k3.metric("Total Runs", f"{total_runs:,}")
k4.metric("Sixes Hit", f"{int(filtered_deliveries['is_six'].sum()):,}")
k5.metric("Avg Run Rate", f"{overall_rr:.2f}")

st.markdown("---")

# --- 5 Dynamic Navigation Tabs ---
tab_live, tab_phase, tab_h2h, tab_venue, tab_ml = st.tabs([
    "📡 Live Match Center",
    "⚡ Phase & Player Analytics",
    "⚔️ Batter vs Bowler",
    "🏟️ Venue & Chase Bias",
    "🤖 Win Probability Simulator",
])

# === TAB 1: LIVE MATCH CENTER ===
with tab_live:
  c_head, c_search, c_fmt, c_btn = st.columns([2.4, 2, 1.3, 1.3])
  with c_head:
    st.subheader("Live & Recent Match Feed")
  with c_btn:
    st.write("")
    if st.button("🔄 Refresh API", use_container_width=True):
      try:
        fetch_live_matches(
            raw_output=os.path.join(BASE_DIR, "data", "raw", "live_scores.json"),
            csv_output=os.path.join(DATA_DIR, "live_matches.csv"),
        )
        st.toast("Live scores refreshed from CricAPI!", icon="✅")
      except Exception as e:
        st.error(f"API Refresh failed: {e}")

  df_live = load_live_data()
  if not df_live.empty:
    with c_search:
      search_query = st.text_input(
          "Search Team or Series", placeholder="e.g. India, T20, Qualifier..."
      )
    with c_fmt:
      formats = ["All"] + sorted(df_live["format"].dropna().unique().tolist())
      chosen_fmt = st.selectbox("Format", formats)

    if chosen_fmt != "All":
      df_live = df_live[df_live["format"] == chosen_fmt]
    if search_query:
      df_live = df_live[
          df_live["name"].str.contains(search_query, case=False, na=False)
          | df_live["venue"].str.contains(search_query, case=False, na=False)
      ]

    st.caption(
        f"Showing {len(df_live)} matches • Last synced: {df_live['fetched_at'].iloc[0]}"
    )

    card_cols = st.columns(2)
    for idx, row in df_live.reset_index(drop=True).iterrows():
      with card_cols[idx % 2]:
        st.markdown(
            f"""
            <div class="match-card">
                <div class="match-title">{row['name']}</div>
                <div class="match-meta">📍 {row['venue']} • 📅 {row['date']} • <b>{row['format']}</b></div>
                <div class="match-score">{row['score_summary']}</div>
                <span class="status-badge">{row['status']}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
  else:
    st.info("No cached live matches found. Click **Refresh API** to pull live fixtures.")

# === TAB 2: PHASE & PLAYER ANALYTICS ===
with tab_phase:
  st.subheader("T20 Phase Acceleration & Bowling Control")
  phase_order = ["Powerplay (1-6)", "Middle (7-15)", "Death (16-20)"]

  col_bat, col_bowl = st.columns(2)

  with col_bat:
    st.markdown("#### 🏏 Batter Phase Strike Rate")
    bat_agg = (
        filtered_batter.groupby(["batter", "phase"], as_index=False)
        .agg(runs=("runs", "sum"), balls=("balls", "sum"), sixes=("sixes", "sum"))
    )
    bat_totals = bat_agg.groupby("batter")["balls"].sum()
    qualified_batters = sorted(bat_totals[bat_totals >= 100].index.tolist())

    if qualified_batters:
      default_bat = (
          qualified_batters.index("V Kohli")
          if "V Kohli" in qualified_batters
          else 0
      )
      selected_batter = st.selectbox(
          "Select Batter (Min. 100 balls)",
          qualified_batters,
          index=default_bat,
      )
      b_df = bat_agg[bat_agg["batter"] == selected_batter].copy()
      b_df["strike_rate"] = (b_df["runs"] / b_df["balls"] * 100).round(2)

      fig_bat = px.bar(
          b_df,
          x="phase",
          y="strike_rate",
          text="strike_rate",
          color="strike_rate",
          color_continuous_scale="Tealgrn",
          category_orders={"phase": phase_order},
          hover_data={"runs": True, "balls": True, "sixes": True},
          title=f"{selected_batter} — Strike Rate Progression",
      )
      fig_bat.update_traces(textposition="outside")
      fig_bat.update_layout(
          template="plotly_dark",
          paper_bgcolor="rgba(0,0,0,0)",
          plot_bgcolor="rgba(0,0,0,0)",
          coloraxis_showscale=False,
          yaxis_title="Strike Rate",
          xaxis_title="",
      )
      st.plotly_chart(fig_bat, use_container_width=True)
    else:
      st.warning("Select additional seasons to view batters with 100+ balls.")

  with col_bowl:
    st.markdown("#### 🎯 Bowler Phase Economy")
    bowl_agg = (
        filtered_bowler.groupby(["bowler", "phase"], as_index=False)
        .agg(
            runs_conceded=("runs_conceded", "sum"),
            balls=("balls", "sum"),
            wickets=("wickets", "sum"),
        )
    )
    bowl_totals = bowl_agg.groupby("bowler")["balls"].sum()
    qualified_bowlers = sorted(bowl_totals[bowl_totals >= 90].index.tolist())

    if qualified_bowlers:
      default_bowl = (
          qualified_bowlers.index("JJ Bumrah")
          if "JJ Bumrah" in qualified_bowlers
          else 0
      )
      selected_bowler = st.selectbox(
          "Select Bowler (Min. 90 balls)",
          qualified_bowlers,
          index=default_bowl,
      )
      bw_df = bowl_agg[bowl_agg["bowler"] == selected_bowler].copy()
      bw_df["economy"] = (bw_df["runs_conceded"] / (bw_df["balls"] / 6.0)).round(2)

      fig_bowl = px.bar(
          bw_df,
          x="phase",
          y="economy",
          text="economy",
          color="economy",
          color_continuous_scale="Sunsetdark",
          category_orders={"phase": phase_order},
          hover_data={"runs_conceded": True, "balls": True, "wickets": True},
          title=f"{selected_bowler} — Economy Rate by Phase",
      )
      fig_bowl.update_traces(textposition="outside")
      fig_bowl.update_layout(
          template="plotly_dark",
          paper_bgcolor="rgba(0,0,0,0)",
          plot_bgcolor="rgba(0,0,0,0)",
          coloraxis_showscale=False,
          yaxis_title="Economy Rate",
          xaxis_title="",
      )
      st.plotly_chart(fig_bowl, use_container_width=True)
    else:
      st.warning("Select additional seasons to view bowlers with 90+ balls.")

# === TAB 3: HEAD-TO-HEAD MATCHUPS ===
with tab_h2h:
  st.subheader("All-Time Batter vs. Bowler Duel Explorer")
  c1, c2 = st.columns(2)
  with c1:
    batter_list = sorted(matchups["batter"].unique().tolist())
    h2h_batter = st.selectbox(
        "Select Batter",
        batter_list,
        index=batter_list.index("V Kohli") if "V Kohli" in batter_list else 0,
    )
  with c2:
    batter_opponents = matchups[matchups["batter"] == h2h_batter].sort_values(
        by="balls", ascending=False
    )
    h2h_bowler = st.selectbox(
        "Select Bowler (Ordered by Balls Faced)",
        batter_opponents["bowler"].tolist(),
    )

  pair = batter_opponents[batter_opponents["bowler"] == h2h_bowler].iloc[0]
  m1, m2, m3, m4, m5 = st.columns(5)
  m1.metric("Runs Scored", int(pair["runs"]))
  m2.metric("Balls Faced", int(pair["balls"]))
  m3.metric("Dismissals", int(pair["dismissals"]))
  m4.metric("Strike Rate", f"{pair['strike_rate']:.1f}")
  m5.metric("Dot Ball %", f"{pair['dot_pct']:.1f}%")

  col_tbl, col_chart = st.columns([1.4, 1])
  with col_tbl:
    st.markdown(f"**Top 10 Most-Faced Bowlers by {h2h_batter}**")
    st.dataframe(
        batter_opponents.head(10)[
            ["bowler", "balls", "runs", "dismissals", "strike_rate", "dot_pct"]
        ],
        use_container_width=True,
        hide_index=True,
    )
  with col_chart:
    top6 = batter_opponents.head(6)
    fig_h2h = px.bar(
        top6,
        x="runs",
        y="bowler",
        orientation="h",
        color="strike_rate",
        color_continuous_scale="Viridis",
        title=f"{h2h_batter} — Runs vs Top Bowlers",
    )
    fig_h2h.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis={"categoryorder": "total ascending"},
    )
    st.plotly_chart(fig_h2h, use_container_width=True)

# === TAB 4: VENUE & CHASE TRENDS ===
with tab_venue:
  st.subheader("Stadium Par Scores & Chasing Advantage")
  inning_totals = (
      filtered_deliveries.groupby(
          ["match_id", "venue", "inning", "batting_team", "winner"], as_index=False
      )
      .agg(total_runs=("runs_total", "sum"))
  )
  first_innings = inning_totals[inning_totals["inning"] == 1].copy()
  first_innings["chased_successfully"] = (
      first_innings["batting_team"] != first_innings["winner"]
  )

  venue_stats = (
      first_innings.groupby("venue", as_index=False)
      .agg(
          matches=("match_id", "count"),
          avg_1st_innings=("total_runs", "mean"),
          chase_win_pct=("chased_successfully", "mean"),
      )
  )
  venue_stats = venue_stats[venue_stats["matches"] >= 3].sort_values(
      by="matches", ascending=False
  )
  venue_stats["avg_1st_innings"] = venue_stats["avg_1st_innings"].round(1)
  venue_stats["chase_win_pct"] = (venue_stats["chase_win_pct"] * 100).round(1)

  fig_venue = px.scatter(
      venue_stats,
      x="avg_1st_innings",
      y="chase_win_pct",
      size="matches",
      color="chase_win_pct",
      color_continuous_scale="RdYlGn",
      hover_name="venue",
      title="Average 1st Innings Score vs. Chasing Win % (Bubble Size = Matches)",
      labels={
          "avg_1st_innings": "Average 1st Innings Total",
          "chase_win_pct": "Chasing Win %",
      },
  )
  fig_venue.add_hline(
      y=50,
      line_dash="dash",
      line_color="#94a3b8",
      annotation_text="50% Neutral Chase Line",
  )
  fig_venue.update_layout(
      template="plotly_dark",
      paper_bgcolor="rgba(0,0,0,0)",
      plot_bgcolor="rgba(0,0,0,0)",
  )
  st.plotly_chart(fig_venue, use_container_width=True)

# === TAB 5: DYNAMIC WIN PROBABILITY SIMULATOR ===
with tab_ml:
  st.subheader("🤖 Real-Time 2nd-Innings Win Probability Simulator")

  try:
    coef, intercept = get_win_model_weights()

    c1, c2, c3, c4 = st.columns(4)
    target = c1.number_input(
        "🎯 1st Innings Target", min_value=50, max_value=300, value=185, step=1
    )
    current_score = c2.number_input(
        "🏏 Current Chase Score",
        min_value=0,
        max_value=int(target),
        value=min(112, int(target) - 1),
        step=1,
    )
    overs_done = c3.slider(
        "⏱️ Overs Completed", min_value=1.0, max_value=19.5, value=12.0, step=0.5
    )
    wickets_lost = c4.slider("☝️ Wickets Lost", min_value=0, max_value=9, value=3)

    whole_overs = int(overs_done)
    extra_balls = int(round((overs_done - whole_overs) * 10))
    balls_bowled = whole_overs * 6 + min(extra_balls, 5)

    runs_left = max(int(target) - int(current_score), 0)
    balls_left = max(120 - balls_bowled, 1)
    wickets_left = 10 - int(wickets_lost)
    crr = (float(current_score) * 6.0) / max(balls_bowled, 1)
    rrr = (float(runs_left) * 6.0) / balls_left

    chase_prob = predict_chase_win_pct(
        coef, intercept, runs_left, balls_left, wickets_left, crr, rrr, int(target)
    )
    defend_prob = 100.0 - chase_prob

    p1, p2, p3 = st.columns(3)
    p1.metric("Chasing Team Win %", f"{chase_prob:.1f}%", delta=f"CRR {crr:.2f}")
    p2.metric(
        "Defending Team Win %",
        f"{defend_prob:.1f}%",
        delta=f"RRR {rrr:.2f}",
        delta_color="inverse",
    )
    p3.metric("Chase Equation", f"{runs_left} off {balls_left} balls")

    g_col, sim_col = st.columns([1, 1.35])

    with g_col:
      fig_gauge = go.Figure(
          go.Indicator(
              mode="gauge+number",
              value=chase_prob,
              number={"suffix": "%", "font": {"size": 42, "color": "#f8fafc"}},
              title={"text": "Chasing Win Probability", "font": {"color": "#cbd5e1"}},
              gauge={
                  "axis": {"range": [0, 100], "tickcolor": "#94a3b8"},
                  "bar": {"color": "#00d4aa"},
                  "bgcolor": "rgba(255,255,255,0.05)",
                  "steps": [
                      {"range": [0, 35], "color": "rgba(239, 68, 68, 0.25)"},
                      {"range": [35, 65], "color": "rgba(234, 179, 8, 0.25)"},
                      {"range": [65, 100], "color": "rgba(16, 185, 129, 0.25)"},
                  ],
              },
          )
      )
      fig_gauge.update_layout(
          height=320,
          template="plotly_dark",
          paper_bgcolor="rgba(0,0,0,0)",
          margin=dict(l=20, r=20, t=50, b=20),
      )
      st.plotly_chart(fig_gauge, use_container_width=True)

    with sim_col:
      sim_rows = []
      for future_balls in range(balls_bowled, 121, 6):
        elapsed = future_balls - balls_bowled
        proj_score = current_score + (crr * (elapsed / 6.0))
        proj_runs_left = max(target - proj_score, 0)
        proj_balls_left = max(120 - future_balls, 1)
        proj_rrr = (proj_runs_left * 6.0) / proj_balls_left

        sim_prob = predict_chase_win_pct(
            coef,
            intercept,
            proj_runs_left,
            proj_balls_left,
            wickets_left,
            crr,
            proj_rrr,
            int(target),
        )
        sim_rows.append({
            "Over": round(future_balls / 6.0, 1),
            "Win Probability %": round(sim_prob, 1),
        })

      df_sim = pd.DataFrame(sim_rows)
      fig_worm = px.area(
          df_sim,
          x="Over",
          y="Win Probability %",
          title="Projected Win % Trajectory (at Current Run Rate)",
          markers=True,
      )
      fig_worm.update_traces(
          line_color="#00d4aa", fillcolor="rgba(0, 212, 170, 0.2)"
      )
      fig_worm.update_layout(
          height=320,
          template="plotly_dark",
          paper_bgcolor="rgba(0,0,0,0)",
          plot_bgcolor="rgba(0,0,0,0)",
          yaxis_range=[0, 100],
      )
      st.plotly_chart(fig_worm, use_container_width=True)

  except Exception as e:
    st.error(f"Win Probability Predictor error: {e}")