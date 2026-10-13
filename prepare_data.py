
from pathlib import Path
import pandas as pd
import numpy as np

DATA_DIR = Path(
    "F:/nba_project/NBA-Neural-network/NBA Datasets/historical-nba-data-and-player-box-scores"
)

TEAM_FILE = DATA_DIR / "TeamStatisticsExtended.csv"

TEAM_FILE = DATA_DIR / "TeamStatisticsExtended.csv"
PLAYER_FILE = DATA_DIR / "PlayerStatistics.csv"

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
    return df

def build_team_features(df, windows=(3, 5, 10, 15, 20), weighted_alpha=0.3):
    df = df.copy()
    numeric_stats = [c for c in TEAM_STATS if c in df.columns]
    # Important: shift(1) ensures a game's final box score is never used to predict that game.
    grouped = df.groupby("teamId", sort=False)
    for col in numeric_stats:
        prior = grouped[col].shift(1)
        df[f"season_{col}"] = prior.groupby(df["teamId"]).transform(
            lambda s: s.expanding(min_periods=1).mean()
        )
        for k in windows:
            df[f"roll{k}_{col}"] = prior.groupby(df["teamId"]).transform(
                lambda s: s.rolling(k, min_periods=1).mean()
            )
        df[f"ewm_{col}"] = prior.groupby(df["teamId"]).transform(
            lambda s: s.ewm(alpha=weighted_alpha, adjust=False, min_periods=1).mean()
        )
    # A simple pre-game opponent-strength measure, based on opponent's prior net rating.
    if "netRating" in df.columns:
        net_prior = df.groupby("teamId")["netRating"].shift(1)
        df["prior_net_rating"] = net_prior.groupby(df["teamId"]).transform(
            lambda s: s.expanding(min_periods=1).mean()
        )
        opp_strength = df[["gameId", "teamId", "prior_net_rating"]].rename(
            columns={"teamId": "opponentTeamId", "prior_net_rating": "opponent_prior_net_rating"}
        )
        df = df.merge(opp_strength, on=["gameId", "opponentTeamId"], how="left")
    return df

def make_matchups(df, feature_cols):
    # One row per game, using the home team's pre-game features and the away team's.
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

def split_by_season(games):
    # Train through 2023-24; validate on 2024-25; test on 2025-26.
    train = games[games["home_season_end"] <= 2024].copy()
    val = games[games["home_season_end"] == 2025].copy()
    test = games[games["home_season_end"] == 2026].copy()
    return train, val, test
