from datetime import datetime
import json
import os
from dotenv import load_dotenv
import pandas as pd
import requests

load_dotenv()


def fetch_live_matches(
    raw_output="data/raw/live_scores.json",
    csv_output="data/processed/live_matches.csv",
):
  api_key = os.getenv("CRICAPI_KEY")
  if not api_key:
    raise ValueError("CRICAPI_KEY not found in .env file.")

  url = f"https://api.cricapi.com/v1/currentMatches?apikey={api_key}&offset=0"
  response = requests.get(url, timeout=15)
  response.raise_for_status()
  payload = response.json()

  if payload.get("status") != "success":
    raise RuntimeError(f"API error: {payload.get('reason', 'Unknown error')}")

  os.makedirs(os.path.dirname(raw_output), exist_ok=True)
  with open(raw_output, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)

  rows = []
  for m in payload.get("data", []):
    scores = m.get("score", [])
    score_summary = " | ".join(
        f"{s.get('inning')}: {s.get('r')}/{s.get('w')} ({s.get('o')} ov)"
        for s in scores
    )
    rows.append({
        "match_id": m.get("id"),
        "name": m.get("name"),
        "format": m.get("matchType", "").upper(),
        "status": m.get("status"),
        "venue": m.get("venue"),
        "date": m.get("date"),
        "score_summary": score_summary if score_summary else "Yet to start",
        "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })

  df_live = pd.DataFrame(rows)
  os.makedirs(os.path.dirname(csv_output), exist_ok=True)
  df_live.to_csv(csv_output, index=False)
  print(f"Saved {len(df_live)} live/recent matches -> {csv_output}")


if __name__ == "__main__":
  fetch_live_matches()