# 🏏 CricPulse — Cricket Analytics & Live Match Tracker

An end-to-end data engineering, analytics, and machine learning web application combining **295,557+ ball-by-ball IPL deliveries (Cricsheet)** with **live international/franchise match feeds (CricketData API)** and a **Real-Time 2nd-Innings Win Probability Simulator**.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML%20Model-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75?style=flat&logo=plotly&logoColor=white)

---

## 📸 Dashboard Preview
*(Optional: Save screenshots of your local dashboard inside an `assets/` folder and uncomment the lines below)*
<!--
![Live Match Center & KPIs](assets/dashboard_overview.png)
![Win Probability Simulator](assets/win_simulator.png)
-->

---

## 🚀 Key Features
* **📡 Live Match Center:** Fetches active and recent match scores from CricketData API with local JSON caching, format/team search filters, and automated daily refreshes via GitHub Actions.
* **⚡ T20 Phase Analytics:** Breaks down batter Strike Rates and bowler Economy Rates across **Powerplay (Overs 1–6)**, **Middle (Overs 7–15)**, and **Death (Overs 16–20)** phases, with franchise name standardization across IPL eras.
* **⚔️ Head-to-Head Matchup Explorer:** Evaluates **31,370+ batter-vs-bowler pairs** on total runs, balls faced, dismissals, strike rate, and dot-ball percentage.
* **🏟️ Venue & Chase Bias Analyzer:** Maps average 1st-innings totals against 2nd-innings chasing win percentages across stadiums to highlight batting-first vs. chasing venues.
* **🤖 Real-Time Win Probability Simulator:** Predicts live chasing win probability from `runs_left`, `balls_left`, `wickets_left`, `CRR`, `RRR`, and `target`, paired with a speedometer gauge and forward win-probability trajectory curve.

---

## 🏗️ System Architecture & Data Pipeline

```text
Cricsheet JSONs (1,243 Matches) ──► parse_history.py ──► deliveries.parquet
                                                              │
                                                        features.py
                                                              ▼
                                             deliveries_enriched / phase / matchups (.parquet)
                                                              │
                                                       train_model.py ──► win_prob_model.joblib
                                                              │
CricketData API ──► ingest_api.py ──► live_matches.csv ───────┴──► src/app.py (Streamlit UI)