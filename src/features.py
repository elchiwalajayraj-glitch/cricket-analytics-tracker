import os
import numpy as np
import pandas as pd


def assign_phase(over_num):
  """Map 0-indexed T20 overs into standard match phases."""
  if over_num <= 5:
    return "Powerplay (1-6)"
  elif over_num <= 14:
    return "Middle (7-15)"
  else:
    return "Death (16-20)"


def build_analytics_tables(
    input_path="data/processed/deliveries.parquet",
    output_dir="data/processed",
):
  df = pd.read_parquet(input_path)

  # 1. Enrich delivery-level columns
  df["phase"] = df["over"].apply(assign_phase)
  df["is_dot"] = np.where((df["is_legal_ball"] == 1) & (df["runs_total"] == 0), 1, 0)
  df["is_boundary"] = np.where((df["is_four"] == 1) | (df["is_six"] == 1), 1, 0)

  # Standardize legacy IPL team names so multi-season queries stay accurate
  team_map = {
      "Delhi Daredevils": "Delhi Capitals",
      "Kings XI Punjab": "Punjab Kings",
      "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
      "Rising Pune Supergiants": "Rising Pune Supergiant",
  }
  df["batting_team"] = df["batting_team"].replace(team_map)
  df["bowling_team"] = df["bowling_team"].replace(team_map)
  df["winner"] = df["winner"].replace(team_map)

  # Save enriched deliveries
  enriched_path = os.path.join(output_dir, "deliveries_enriched.parquet")
  df.to_parquet(enriched_path, index=False)

  # 2. Batter Phase Summary (aggregated across seasons and phases)
  batter_phase = (
      df.groupby(["season", "batter", "phase"], as_index=False)
      .agg(
          runs=("runs_batter", "sum"),
          balls=("is_legal_ball", "sum"),
          fours=("is_four", "sum"),
          sixes=("is_six", "sum"),
          dots=("is_dot", "sum"),
          dismissals=("player_out", lambda x: x.notna().sum()),
      )
  )
  batter_phase["strike_rate"] = np.where(
      batter_phase["balls"] > 0,
      (batter_phase["runs"] / batter_phase["balls"]) * 100,
      0.0,
  ).round(2)
  batter_phase["boundary_pct"] = np.where(
      batter_phase["balls"] > 0,
      ((batter_phase["fours"] + batter_phase["sixes"]) / batter_phase["balls"]) * 100,
      0.0,
  ).round(2)
  batter_phase.to_parquet(os.path.join(output_dir, "batter_phase.parquet"), index=False)

  # 3. Bowler Phase Summary
  bowler_phase = (
      df.groupby(["season", "bowler", "phase"], as_index=False)
      .agg(
          runs_conceded=("runs_bowler", "sum"),
          balls=("is_legal_ball", "sum"),
          wickets=("is_wicket", "sum"),
          dots=("is_dot", "sum"),
      )
  )
  bowler_phase["economy"] = np.where(
      bowler_phase["balls"] > 0,
      (bowler_phase["runs_conceded"] / (bowler_phase["balls"] / 6.0)),
      0.0,
  ).round(2)
  bowler_phase["dot_pct"] = np.where(
      bowler_phase["balls"] > 0,
      (bowler_phase["dots"] / bowler_phase["balls"]) * 100,
      0.0,
  ).round(2)
  bowler_phase.to_parquet(os.path.join(output_dir, "bowler_phase.parquet"), index=False)

  # 4. Head-to-Head (Batter vs Bowler)
  matchups = (
      df.groupby(["batter", "bowler"], as_index=False)
      .agg(
          runs=("runs_batter", "sum"),
          balls=("is_legal_ball", "sum"),
          fours=("is_four", "sum"),
          sixes=("is_six", "sum"),
          dots=("is_dot", "sum"),
          dismissals=("is_wicket", "sum"),
      )
  )
  matchups["strike_rate"] = np.where(
      matchups["balls"] > 0,
      (matchups["runs"] / matchups["balls"]) * 100,
      0.0,
  ).round(2)
  matchups["dot_pct"] = np.where(
      matchups["balls"] > 0,
      (matchups["dots"] / matchups["balls"]) * 100,
      0.0,
  ).round(2)
  matchups.to_parquet(os.path.join(output_dir, "matchups.parquet"), index=False)

  print("Feature engineering complete:")
  print(f" - Enriched deliveries: {len(df):,} rows")
  print(f" - Batter phase stats:  {len(batter_phase):,} rows")
  print(f" - Bowler phase stats:  {len(bowler_phase):,} rows")
  print(f" - Head-to-head pairs:  {len(matchups):,} rows")


if __name__ == "__main__":
  build_analytics_tables()