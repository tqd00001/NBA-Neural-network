"""Data preparation for the NBA home-win prediction experiments.

Every feature built here describes a team *before* the game being predicted:
box scores are shifted by one game, so a game's own result is never an input.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

# Folder holding the Kaggle CSVs. Override with the NBA_DATA_DIR environment
# variable, otherwise a "data" folder next to this file is used.
DATA_DIR = Path(os.environ.get("NBA_DATA_DIR", r"F:\nba_project\NBA-Neural-network\NBA Datasets\historical-nba-data-and-player-box-scores"))
TEAM_FILE = DATA_DIR / "TeamStatisticsExtended.csv"
PLAYER_FILE = DATA_DIR / "PlayerStatistics.csv"

# Train through 2023-24; validate on 2024-25; test on 2025-26 (season_end = year the season ends).
TRAIN_END_SEASON = 2024
VAL_SEASON = 2025
TEST_SEASON = 2026

TEAM_STATS = [
    "offensiveRating", "defensiveRating", "netRating", "effectiveFieldGoalPercentage",
    "trueShootingPercentage", "assistToTurnoverRatio", "offensiveReboundPercentage",
    "defensiveReboundPercentage", "teamTurnoverPercentage", "freeThrowAttemptRate",
    "pace", "pointsFastBreak", "pointsInThePaint", "steals", "blocks",
    "reboundsDefensive", "assists", "turnovers", "teamScore"
]


def season_end_year(date_series):
    dates = pd.to_datetime(date_series, errors="coerce")
    return np.where(dates.dt.month >= 10, dates.dt.year + 1, dates.dt.year)


def load_team_games():
    df = pd.read_csv(TEAM_FILE, low_memory=False)
    df["gameDateTimeEst"] = pd.to_datetime(df["gameDateTimeEst"], errors="coerce")
    df = df.dropna(subset=["gameDateTimeEst", "teamId", "opponentTeamId", "win"])
    df = df[df["gameType"].eq("Regular Season")].copy()
    df["teamId"] = pd.to_numeric(df["teamId"], errors="coerce")
    df["opponentTeamId"] = pd.to_numeric(df["opponentTeamId"], errors="coerce")
    df["win"] = pd.to_numeric(df["win"], errors="coerce")
    df["home"] = pd.to_numeric(df["home"], errors="coerce")
    df = df.dropna(subset=["teamId", "opponentTeamId", "win", "home"])
    df["season_end"] = season_end_year(df["gameDateTimeEst"])
    # Drop duplicate team/game rows if the source contains any.
    df = df.sort_values(["gameDateTimeEst", "gameId"]).drop_duplicates(["gameId", "teamId"])
    return df.reset_index(drop=True)


def build_team_features(df, windows=(3, 5, 10, 15, 20), weighted_alpha=0.3):
    """Add pre-game team features.

    * season_*  : expanding mean of the team's earlier games IN THE SAME SEASON
                  (resets every season; NaN for a team's first game of a season).
    * roll{k}_* : mean of the team's previous k games. These deliberately carry over
                  across seasons, so early-season values use late games of last season.
    * ewm_*     : exponentially weighted mean of previous games (also carries over).
    * prior_net_rating / opponent_prior_net_rating : season-to-date net rating of the
                  team / its opponent before the game.

    Every feature uses shift(1), so a game's own box score is never used to predict it.
    """
    df = df.sort_values(["gameDateTimeEst", "gameId"]).reset_index(drop=True)
    n_before = len(df)
    numeric_stats = [c for c in TEAM_STATS if c in df.columns]
    by_team = df.groupby("teamId", sort=False)
    by_team_season = df.groupby(["teamId", "season_end"], sort=False)
    new_cols = {}  # collected and attached in one go (avoids fragmenting the DataFrame)
    for col in numeric_stats:
        new_cols[f"season_{col}"] = by_team_season[col].transform(
            lambda s: s.shift(1).expanding(min_periods=1).mean()
        )
        for k in windows:
            new_cols[f"roll{k}_{col}"] = by_team[col].transform(
                lambda s, k=k: s.shift(1).rolling(k, min_periods=1).mean()
            )
        new_cols[f"ewm_{col}"] = by_team[col].transform(
            lambda s: s.shift(1).ewm(alpha=weighted_alpha, adjust=False, min_periods=1).mean()
        )
    # Pre-game opponent-strength measure: season-to-date net rating of the opponent.
    if "netRating" in df.columns:
        new_cols["prior_net_rating"] = by_team_season["netRating"].transform(
            lambda s: s.shift(1).expanding(min_periods=1).mean()
        )
    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    if "prior_net_rating" in df.columns:
        opp_strength = df[["gameId", "teamId", "prior_net_rating"]].rename(
            columns={"teamId": "opponentTeamId", "prior_net_rating": "opponent_prior_net_rating"}
        )
        df = df.merge(opp_strength, on=["gameId", "opponentTeamId"], how="left")
        assert len(df) == n_before, "opponent merge changed the number of rows"
    return df


def make_matchups(df, feature_cols):
    """One row per game: home-minus-away differences of each pre-game feature."""
    constant_cols = [c for c in feature_cols if c in ("home", "home_indicator")]
    if constant_cols:
        # Home minus away of a 1/0 home flag is always 1, so it carries no information.
        # Home-court advantage is learned through the model's bias term instead.
        raise ValueError(f"Remove {constant_cols} from feature_cols: its home-minus-away "
                         "difference is constant.")
    home = df[df["home"].eq(1)].copy()
    away = df[df["home"].eq(0)].copy()
    hcols = ["gameId", "gameDateTimeEst", "season_end", "win"] + feature_cols
    acols = ["gameId", "win"] + feature_cols
    home = home[hcols].rename(columns={
        "season_end": "home_season_end",
        "win": "target",
        **{c: f"home_{c}" for c in feature_cols}
    })
    away = away[acols].rename(columns={
        "win": "away_win",
        **{c: f"away_{c}" for c in feature_cols}
    })
    games = home.merge(away, on="gameId", how="inner")
    games["target"] = games["target"].astype(float)
    # Difference features compare the home team's pre-game value with the away team's.
    for c in feature_cols:
        games[f"diff_{c}"] = games[f"home_{c}"] - games[f"away_{c}"]
    games = games.replace([np.inf, -np.inf], np.nan)
    return games


def restrict_to_common(games_by_name, cols_by_name):
    """Keep only games where EVERY model's features are available.

    Different feature sets lose different rows to missing values; comparing models on
    different games confounds the comparison. This puts all of them on the same games.
    """
    keep = None
    for name, games in games_by_name.items():
        diff_cols = [f"diff_{c}" for c in cols_by_name[name]]
        ok = games[diff_cols + ["target"]].notna().all(axis=1)
        ids = set(games.loc[ok, "gameId"])
        keep = ids if keep is None else keep & ids
    return {name: g[g["gameId"].isin(keep)].copy() for name, g in games_by_name.items()}


def split_by_season(games):
    train = games[games["home_season_end"] <= TRAIN_END_SEASON].copy()
    val = games[games["home_season_end"] == VAL_SEASON].copy()
    test = games[games["home_season_end"] == TEST_SEASON].copy()
    return train, val, test