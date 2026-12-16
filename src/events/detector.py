"""Rule-based event detector operating on engineered frame features."""

from pathlib import Path
from typing import List

import pandas as pd

from src.config import DATA_DIR
from src.events.evaluate import evaluate, format_report
from src.events.schema import Event


def _merge_intervals(
    df: pd.DataFrame, mask: pd.Series, min_duration_s: float = 0.4, gap_s: float = 0.8
) -> List[tuple[float, float, str]]:
    """Merge contiguous/nearby True frames into (start_s, end_s, dominant_team) intervals."""
    active = df.loc[mask, ["time_s", "possession_team"]].sort_values("time_s")
    if active.empty:
        return []

    intervals: List[tuple[float, float, str]] = []
    start_s = float(active.iloc[0]["time_s"])
    end_s = start_s
    teams = [str(active.iloc[0]["possession_team"])]

    for _, row in active.iloc[1:].iterrows():
        t = float(row["time_s"])
        if t - end_s <= gap_s:
            end_s = t
            teams.append(str(row["possession_team"]))
        else:
            if end_s - start_s >= min_duration_s:
                dom_team = max(set(teams), key=teams.count)
                intervals.append((start_s, end_s, dom_team))
            start_s = end_s = t
            teams = [str(row["possession_team"])]

    if end_s - start_s >= min_duration_s:
        dom_team = max(set(teams), key=teams.count)
        intervals.append((start_s, end_s, dom_team))
    return intervals


def detect_events(features_df: pd.DataFrame, match_id: str) -> List[Event]:
    """Detect shot, attack, and key_passage events from engineered frame features."""
    events: List[Event] = []

    # 1. Shots: high ball speed in either attacking third
    shot_mask = (features_df["ball_speed"] >= 14.0) & (
        (features_df["ball_in_away_final_third"] == 1)
        | (features_df["ball_in_home_final_third"] == 1)
    )
    for start_s, end_s, team in _merge_intervals(features_df, shot_mask, min_duration_s=0.3, gap_s=0.6):
        events.append(
            Event(
                match_id=match_id,
                type="shot",
                team=team,
                start_s=round(start_s, 2),
                end_s=round(end_s, 2),
                confidence=0.85,
                source="rules",
                status="suggested",
                note="High ball speed in attacking third",
            )
        )

    # 2. Attacks: sustained ball presence in final third with attacking players
    attack_home = (features_df["ball_in_away_final_third"] == 1) & (
        features_df["home_players_in_final_third"] >= 2
    )
    attack_away = (features_df["ball_in_home_final_third"] == 1) & (
        features_df["away_players_in_final_third"] >= 2
    )
    for start_s, end_s, _ in _merge_intervals(features_df, attack_home, min_duration_s=3.0, gap_s=1.5):
        events.append(
            Event(
                match_id=match_id,
                type="attack",
                team="home",
                start_s=round(start_s, 2),
                end_s=round(end_s, 2),
                confidence=0.80,
                source="rules",
                status="suggested",
                note="Sustained home presence in final third",
            )
        )
    for start_s, end_s, _ in _merge_intervals(features_df, attack_away, min_duration_s=3.0, gap_s=1.5):
        events.append(
            Event(
                match_id=match_id,
                type="attack",
                team="away",
                start_s=round(start_s, 2),
                end_s=round(end_s, 2),
                confidence=0.80,
                source="rules",
                status="suggested",
                note="Sustained away presence in final third",
            )
        )

    # 3. Key passages: fast forward ball progression in midfield
    kp_mask = (features_df["ball_speed"] >= 6.0) & (features_df["ball_speed"] < 14.0) & (
        features_df["ball_x"].abs() < 25.0
    )
    for start_s, end_s, team in _merge_intervals(features_df, kp_mask, min_duration_s=2.5, gap_s=1.5):
        events.append(
            Event(
                match_id=match_id,
                type="key_passage",
                team=team,
                start_s=round(start_s, 2),
                end_s=round(end_s, 2),
                confidence=0.70,
                source="rules",
                status="suggested",
                note="Fast midfield ball progression",
            )
        )

    return sorted(events, key=lambda e: e.start_s)


def evaluate_all_matches(matches_dir: Path = DATA_DIR / "matches") -> None:
    """Run detector on all matches with features.csv and truth.csv and print evaluation."""
    all_pred: List[Event] = []
    all_truth: List[Event] = []

    for match_dir in sorted(matches_dir.iterdir()):
        feat_path = match_dir / "features.csv"
        truth_path = match_dir / "truth.csv"
        if not (match_dir.is_dir() and feat_path.exists() and truth_path.exists()):
            continue

        feats = pd.read_csv(feat_path)
        preds = detect_events(feats, match_id=match_dir.name)
        truth_df = pd.read_csv(truth_path)
        truths = [
            Event(
                match_id=str(r["match_id"]),
                type=str(r["type"]),
                team=str(r["team"]),
                start_s=float(r["start_s"]),
                end_s=float(r["end_s"]),
                confidence=float(r.get("confidence", 1.0)),
                source=str(r.get("source", "ground_truth")),
                status=str(r.get("status", "confirmed")),
                note=str(r.get("note", "")),
            )
            for _, r in truth_df.iterrows()
        ]
        all_pred.extend(preds)
        all_truth.extend(truths)
        print(f"{match_dir.name}: predicted={len(preds)}, truth={len(truths)}")

    print("\n--- Overall Evaluation (tol_s=2.0s) ---")
    print(format_report(evaluate(all_pred, all_truth, tol_s=2.0)))


if __name__ == "__main__":
    evaluate_all_matches()
