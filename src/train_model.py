import os
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split


def train_win_probability_model(
    input_path="data/processed/deliveries_enriched.parquet",
    model_path="models/win_prob_model.joblib",
):
  df = pd.read_parquet(input_path)
  df = df[df["winner"] != "No Result"].copy()

  # Calculate 1st innings target for each match
  first_inn = (
      df[df["inning"] == 1]
      .groupby("match_id", as_index=False)["runs_total"]
      .sum()
      .rename(columns={"runs_total": "target"})
  )
  first_inn["target"] += 1

  # Keep only 2nd innings (chasing) deliveries
  chase_df = df[df["inning"] == 2].merge(first_inn, on="match_id", how="inner")

  # Cumulative runs, wickets, and legal balls per match
  chase_df["current_score"] = chase_df.groupby("match_id")["runs_total"].cumsum()
  chase_df["wickets_fallen"] = chase_df.groupby("match_id")["is_wicket"].cumsum()
  chase_df["balls_bowled"] = chase_df.groupby("match_id")["is_legal_ball"].cumsum()

  # Core chasing features
  chase_df["runs_left"] = (chase_df["target"] - chase_df["current_score"]).clip(lower=0)
  chase_df["balls_left"] = (120 - chase_df["balls_bowled"]).clip(lower=0)
  chase_df["wickets_left"] = (10 - chase_df["wickets_fallen"]).clip(lower=0)

  chase_df["crr"] = np.where(
      chase_df["balls_bowled"] > 0,
      (chase_df["current_score"] * 6.0) / chase_df["balls_bowled"],
      0.0,
  )
  chase_df["rrr"] = np.where(
      chase_df["balls_left"] > 0,
      (chase_df["runs_left"] * 6.0) / chase_df["balls_left"],
      0.0,
  )

  chase_df["chasing_won"] = (chase_df["batting_team"] == chase_df["winner"]).astype(int)
  model_df = chase_df[chase_df["balls_left"] > 0].copy()

  features = ["runs_left", "balls_left", "wickets_left", "crr", "rrr", "target"]
  X = model_df[features]
  y = model_df["chasing_won"]

  unique_matches = model_df["match_id"].unique().to_numpy()
  train_matches, test_matches = train_test_split(
      unique_matches, test_size=0.2, random_state=42
  )

  train_mask = model_df["match_id"].isin(train_matches)
  test_mask = model_df["match_id"].isin(test_matches)

  X_train, y_train = X[train_mask], y[train_mask]
  X_test, y_test = X[test_mask], y[test_mask]

  clf = LogisticRegression(max_iter=1000)
  clf.fit(X_train, y_train)

  preds = clf.predict(X_test)
  probs = clf.predict_proba(X_test)[:, 1]

  print(f"Model trained on {len(train_matches)} matches, tested on {len(test_matches)} matches:")
  print(f" - Test Accuracy: {accuracy_score(y_test, preds):.4f}")
  print(f" - Test ROC-AUC:  {roc_auc_score(y_test, probs):.4f}")

  os.makedirs(os.path.dirname(model_path), exist_ok=True)
  # Store version-safe NumPy weights alongside the estimator
  joblib.dump(
      {
          "coef": clf.coef_[0].astype(float),
          "intercept": float(clf.intercept_[0]),
          "features": features,
      },
      model_path,
  )
  print(f"Saved version-safe model weights -> {model_path}")


if __name__ == "__main__":
  train_win_probability_model()