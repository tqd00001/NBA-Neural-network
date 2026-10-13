import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from prepare_data import load_team_games, build_team_features, make_matchups, split_by_season, TEAM_STATS
from models import train_and_evaluate

DATA_DIR = "F:/nba_project/NBA-Neural-network/NBA Datasets/historical-nba-data-and-player-box-scores"
PLAYER_FILE = f"{DATA_DIR}/PlayerStatistics.csv"

def build_star_features(team_df):
    players = pd.read_csv(PLAYER_FILE, low_memory=False)
    players["gameDateTimeEst"] = pd.to_datetime(players["gameDateTimeEst"], errors="coerce")
    players = players[players["gameType"].eq("Regular Season")].copy()
    players["playerteamId"] = pd.to_numeric(players["playerteamId"], errors="coerce")
    players["numMinutes"] = pd.to_numeric(players["numMinutes"], errors="coerce")
    players["personId"] = pd.to_numeric(players["personId"], errors="coerce")
    for c in ["fieldGoalsAttempted", "freeThrowsAttempted", "turnovers", "points", "fieldGoalsMade",
              "threePointersMade", "freeThrowsMade", "gameId"]:
        players[c] = pd.to_numeric(players[c], errors="coerce")
    players = players.dropna(subset=["gameId", "playerteamId", "personId", "numMinutes"])
    # Join team totals so usage rate can be estimated from each player's game box score.
    team_totals = team_df[["gameId", "teamId", "fieldGoalsAttempted", "freeThrowsAttempted", "turnovers",
                           "numMinutes"]].copy()
    team_totals = team_totals.rename(columns={
        "teamId":"playerteamId", "fieldGoalsAttempted":"teamFGA",
        "freeThrowsAttempted":"teamFTA", "turnovers":"teamTOV", "numMinutes":"teamMinutes"
    })
    players = players.merge(team_totals, on=["gameId", "playerteamId"], how="inner")
    denom = players["numMinutes"] * (
        players["teamFGA"] + 0.44 * players["teamFTA"] + players["teamTOV"]
    )
    numer = (players["fieldGoalsAttempted"] + 0.44 * players["freeThrowsAttempted"] +
             players["turnovers"]) * (players["teamMinutes"] / 5.0)
    players["usage_rate"] = 100 * numer / denom.replace(0, np.nan)
    # Efficiency proxy: true-shooting percentage from box-score components.
    ts_denom = 2 * (players["fieldGoalsAttempted"] + 0.44 * players["freeThrowsAttempted"])
    players["efficiency"] = players["points"] / ts_denom.replace(0, np.nan)
    players = players.sort_values(["playerteamId", "gameDateTimeEst", "gameId"])
    # Select the player with highest mean minutes in the previous 10 appearances, not this game.
    g = players.groupby(["playerteamId", "personId"], sort=False)
    players["prior_minutes10"] = g["numMinutes"].transform(lambda s: s.shift(1).rolling(10, min_periods=3).mean())
    players["prior_usage10"] = g["usage_rate"].transform(lambda s: s.shift(1).rolling(10, min_periods=3).mean())
    players["prior_efficiency10"] = g["efficiency"].transform(lambda s: s.shift(1).rolling(10, min_periods=3).mean())
    # Rank candidates within team-game using only their prior minutes. Current game box score is not used.
    players["star_rank"] = players.groupby(["gameId", "playerteamId"])["prior_minutes10"].rank(
        method="first", ascending=False
    )
    star = players[players["star_rank"].eq(1)][
        ["gameId", "playerteamId", "prior_usage10", "prior_efficiency10"]
    ].rename(columns={"playerteamId":"teamId", "prior_usage10":"star_usage",
                      "prior_efficiency10":"star_efficiency"})
    return star

def main():
    team = load_team_games()
    team = team[team["gameType"].eq("Regular Season")].copy()
    star = build_star_features(team)
    team = team.merge(star, on=["gameId", "teamId"], how="left")
    team = build_team_features(team)
    # Use previous 10-game rolling team stats as the shared baseline.
    base_cols = [f"roll10_{c}" for c in TEAM_STATS if f"roll10_{c}" in team.columns]
    # Opponent strength and home/away are explicit features.
    base_cols += [c for c in ["opponent_prior_net_rating"] if c in team.columns]
    team["home_indicator"] = team["home"].astype(float)
    base_cols += ["home_indicator"]
    models = {
        "A_team_only": base_cols,
        "B_plus_star_usage": base_cols + ["star_usage"],
        "C_usage_and_efficiency": base_cols + ["star_usage", "star_efficiency"]
    }
    results = []
    test_predictions = {}
    for name, cols in models.items():
        games = make_matchups(team, cols)
        train, val, test = split_by_season(games)
        # Make target from home team's win indicator; each game appears once.
        metrics, probs, test_rows = train_and_evaluate(train, val, test, [f"diff_{c}" for c in cols])
        metrics["model"] = name
        results.append(metrics)
        test_predictions[name] = (test_rows["target"].to_numpy(), probs)
        print(name, metrics)
    result_df = pd.DataFrame(results)
    result_df.to_csv("experiment1_results.csv", index=False)
    result_df.set_index("model")[["log_loss", "accuracy", "roc_auc"]].plot(kind="bar", figsize=(9,5))
    plt.title("Experiment 1: Star usage feature ablation")
    plt.ylabel("Metric value (lower log loss is better)")
    plt.tight_layout()
    plt.savefig("experiment1_metrics.png", dpi=160)
    # Predicted home win probability vs star usage, using model C's test rows.
    games = make_matchups(team, models["C_usage_and_efficiency"])
    _, _, test = split_by_season(games)
    test = test.dropna(subset=["diff_star_usage", "target"]).copy()
    # The x-axis uses the home-minus-away prior star usage difference.
    plt.figure(figsize=(8,5))
    plt.scatter(test["diff_star_usage"], test["target"], alpha=0.12, s=10)
    plt.xlabel("Home minus away star usage rate (prior 10 games)")
    plt.ylabel("Home team win (0/1)")
    plt.title("Experiment 1: Star usage difference vs outcome")
    plt.tight_layout()
    plt.savefig("experiment1_usage_vs_outcome.png", dpi=160)
    print("Saved experiment1_results.csv and PNG plots.")

if __name__ == "__main__":
    main()
