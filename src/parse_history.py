from glob import glob
import json
import os
import pandas as pd


def parse_all_matches(
    raw_dir="data/raw/cricsheet", output_path="data/processed/deliveries.parquet"
):
  json_files = glob(os.path.join(raw_dir, "*.json"))
  if not json_files:
    raise FileNotFoundError(
        f"No JSON files found in {raw_dir}. Extract Cricsheet JSONs there"
        " first."
    )

  all_deliveries = []

  for file_path in json_files:
    match_id = os.path.splitext(os.path.basename(file_path))[0]
    with open(file_path, "r", encoding="utf-8") as f:
      match = json.load(f)

    info = match.get("info", {})
    match_date = info.get("dates", [None])[0]
    season = str(info.get("season", "Unknown"))
    venue = info.get("venue", "Unknown")
    city = info.get("city", "Unknown")
    event_name = info.get("event", {}).get("name", "Unknown")
    winner = info.get("outcome", {}).get("winner", "No Result")
    teams = info.get("teams", [])

    for inning_idx, inning in enumerate(match.get("innings", []), start=1):
      # Skip super overs to keep standard phase analytics clean
      if inning.get("super_over", False):
        continue

      batting_team = inning.get("team")
      bowling_team = next(
          (t for t in teams if t != batting_team), "Unknown"
      )

      for over_data in inning.get("overs", []):
        over_num = over_data.get("over")
        legal_ball_count = 0

        for delivery in over_data.get("deliveries", []):
          extras = delivery.get("extras", {})
          wides = extras.get("wides", 0)
          noballs = extras.get("noballs", 0)
          byes = extras.get("byes", 0)
          legbyes = extras.get("legbyes", 0)
          penalty = extras.get("penalty", 0)

          is_wide = 1 if wides > 0 else 0
          is_noball = 1 if noballs > 0 else 0
          is_legal_ball = 1 if (is_wide == 0 and is_noball == 0) else 0

          if is_legal_ball:
            legal_ball_count += 1

          runs = delivery.get("runs", {})
          runs_batter = runs.get("batter", 0)
          runs_extras = runs.get("extras", 0)
          runs_total = runs.get("total", 0)
          non_boundary = runs.get("non_boundary", False)

          # Bowler concedes batter runs + wides + no-balls (excludes byes/legbyes)
          runs_bowler = runs_batter + wides + noballs

          wickets = delivery.get("wickets", [])
          is_wicket = 1 if len(wickets) > 0 else 0
          wicket_kind = wickets[0].get("kind") if is_wicket else None
          player_out = wickets[0].get("player_out") if is_wicket else None

          all_deliveries.append({
              "match_id": match_id,
              "date": match_date,
              "season": season,
              "event": event_name,
              "venue": venue,
              "city": city,
              "winner": winner,
              "inning": inning_idx,
              "batting_team": batting_team,
              "bowling_team": bowling_team,
              "over": over_num,
              "ball": legal_ball_count if is_legal_ball else legal_ball_count + 1,
              "batter": delivery.get("batter"),
              "non_striker": delivery.get("non_striker"),
              "bowler": delivery.get("bowler"),
              "runs_batter": runs_batter,
              "runs_extras": runs_extras,
              "runs_total": runs_total,
              "runs_bowler": runs_bowler,
              "is_legal_ball": is_legal_ball,
              "is_wide": is_wide,
              "is_noball": is_noball,
              "is_four": 1 if (runs_batter == 4 and not non_boundary) else 0,
              "is_six": 1 if (runs_batter == 6 and not non_boundary) else 0,
              "is_wicket": is_wicket,
              "wicket_kind": wicket_kind,
              "player_out": player_out,
          })

  df = pd.DataFrame(all_deliveries)
  df["date"] = pd.to_datetime(df["date"])
  df = df.sort_values(by=["date", "match_id", "inning", "over", "ball"]).reset_index(drop=True)

  os.makedirs(os.path.dirname(output_path), exist_ok=True)
  df.to_parquet(output_path, index=False)
  print(f"Parsed {len(json_files)} matches ({len(df):,} deliveries) -> {output_path}")


if __name__ == "__main__":
  parse_all_matches()