import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from prepare_data import (
    PLAYER_FILE, TEAM_STATS, load_team_games, build_team_features,
    make_matchups, restrict_to_common, split_by_season,
)
from models import train_and_evaluate, train_baselines, paired_logloss_diff


def build_star_features(team_df):
    """Describe each team's "star" as of the END of each of its games.

    Star definition: among rotation players (trailing-10 average minutes >= 15), the star is
    the player with the highest

        score10 = (trailing-10 average points per game) * (trailing-10 average usage rate)

    so he must be both a high scorer AND the focal point of the offense. Minutes are used only
    as an eligibility filter. His trailing-10 usage rate and efficiency (true shooting %) are
    returned as the features. Note: points feed into true shooting %, so selecting on points
    means star_efficiency is not independent of how the star was chosen.

    These rows still contain that game's own box score, so they must be lagged by one team
    game before use (see lag_star_features).
    """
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
        "teamId": "playerteamId", "fieldGoalsAttempted": "teamFGA",
        "freeThrowsAttempted": "teamFTA", "turnovers": "teamTOV", "numMinutes": "teamMinutes"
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

    players = players.sort_values(["playerteamId", "personId", "gameDateTimeEst", "gameId"])
    g = players.groupby(["playerteamId", "personId"], sort=False)
    # Trailing 10-appearance averages INCLUDING the current game: the player as of game end.
    players["minutes10"] = g["numMinutes"].transform(lambda s: s.rolling(10, min_periods=3).mean())
    players["usage10"] = g["usage_rate"].transform(lambda s: s.rolling(10, min_periods=3).mean())
    players["efficiency10"] = g["efficiency"].transform(lambda s: s.rolling(10, min_periods=3).mean())
    players["points10"] = g["points"].transform(lambda s: s.rolling(10, min_periods=3).mean())
    players["score10"] = players["points10"] * players["usage10"]

    # Rotation filter: ignore players averaging under 15 minutes so garbage-time or
    # tiny-sample usage spikes cannot be picked as the star.
    eligible = players.dropna(subset=["score10", "usage10"])
    eligible = eligible[eligible["minutes10"] >= 15]
    after = (eligible.sort_values("score10", ascending=False)
             .drop_duplicates(["gameId", "playerteamId"]))
    after = after[["gameId", "playerteamId", "usage10", "efficiency10"]].rename(columns={
        "playerteamId": "teamId", "usage10": "star_usage", "efficiency10": "star_efficiency"})
    for c in ("gameId", "teamId"):
        after[c] = after[c].astype(team_df[c].dtype)
    return after


def lag_star_features(team):
    """Shift star features by one team game (within a season) so game t only sees data through t-1.

    The star is chosen from the previous game's players, not from whoever happens to play in
    the game being predicted, so the choice cannot depend on that game's lineup or box score.
    A team's first game of each season gets NaN (rosters change in the offseason).
    """
    team = team.sort_values(["gameDateTimeEst", "gameId"]).reset_index(drop=True)
    by_team_season = team.groupby(["teamId", "season_end"], sort=False)
    for c in ("star_usage", "star_efficiency"):
        team[c] = by_team_season[c].shift(1)
    return team


def exp1_metrics_plot(result_df):
    nn_df = result_df[result_df["kind"] == "NeuralNet"].set_index("model")
    lr_df = result_df[result_df["kind"] == "LogReg"].set_index("model")
    base = result_df[result_df["kind"] == "HomeRate"].iloc[0]
    labels = list(nn_df.index)
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Log loss: neural net (error bars = std over seeds), logistic regression, baseline line.
    ax = axes[0]
    ax.bar(x - 0.2, nn_df["log_loss"], 0.4, yerr=nn_df["log_loss_std"], capsize=4, label="Neural net")
    ax.bar(x + 0.2, lr_df.loc[labels, "log_loss"], 0.4, label="Logistic regression")
    ax.axhline(base["log_loss"], color="gray", linestyle="--", label="Home-rate baseline")
    lo = min(nn_df["log_loss"].min(), lr_df["log_loss"].min()) - 0.02
    ax.set_ylim(lo, base["log_loss"] + 0.01)
    ax.set_title("Test log loss (lower is better)")
    ax.set_ylabel("log loss")

    # Accuracy
    ax = axes[1]
    ax.bar(x - 0.2, nn_df["accuracy"], 0.4, yerr=nn_df["accuracy_std"], capsize=4, label="Neural net")
    ax.bar(x + 0.2, lr_df.loc[labels, "accuracy"], 0.4, label="Logistic regression")
    ax.axhline(base["accuracy"], color="gray", linestyle="--", label="Home-rate baseline")
    ax.set_ylim(base["accuracy"] - 0.05, nn_df["accuracy"].max() + 0.04)
    ax.set_title("Test accuracy")
    ax.set_ylabel("accuracy")

    # ROC-AUC (baseline is always 0.5: a constant prediction cannot rank games)
    ax = axes[2]
    ax.bar(x - 0.2, nn_df["roc_auc"], 0.4, yerr=nn_df["roc_auc_std"], capsize=4, label="Neural net")
    ax.bar(x + 0.2, lr_df.loc[labels, "roc_auc"], 0.4, label="Logistic regression")
    ax.axhline(base["roc_auc"], color="gray", linestyle="--", label="Home-rate baseline")
    ax.set_ylim(0.45, nn_df["roc_auc"].max() + 0.04)
    ax.set_title("Test ROC-AUC")
    ax.set_ylabel("AUC")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
    axes[0].legend(fontsize=8)
    fig.suptitle("Experiment 1: Star usage feature")
    fig.tight_layout()
    fig.savefig("experiment1_metrics.png", dpi=160)


def main(n_seeds):
    seeds = tuple(range(42, 42 + n_seeds))
    team = load_team_games()
    star = build_star_features(team)
    team = team.merge(star, on=["gameId", "teamId"], how="left")
    team = lag_star_features(team)
    team = build_team_features(team)

    # Previous-10-game rolling team stats are the shared baseline. Home advantage is learned
    # through the model's bias term (a home/away flag would be constant in difference form).
    base_cols = [f"roll10_{c}" for c in TEAM_STATS if f"roll10_{c}" in team.columns]
    base_cols += [c for c in ["opponent_prior_net_rating"] if c in team.columns]
    models = {
        "A_team_only": base_cols,
        "B_plus_star_usage": base_cols + ["star_usage"],
        "C_usage_and_efficiency": base_cols + ["star_usage", "star_efficiency"],
    }
    # Put all three models on exactly the same games so the comparison is fair.
    games = restrict_to_common({n: make_matchups(team, c) for n, c in models.items()}, models)
    first = next(iter(models))
    print(f"Common games across models: {len(games[first])}")

    rows, test_probs, y_ref = [], {}, None
    for name, cols in models.items():
        diff_cols = [f"diff_{c}" for c in cols]
        train, val, test = split_by_season(games[name])
        metrics, probs, test_rows = train_and_evaluate(train, val, test, diff_cols, seeds=seeds)
        y = test_rows["target"].to_numpy()
        if y_ref is None:
            y_ref = y
        elif not np.array_equal(y, y_ref):
            raise RuntimeError("Test games differ between models; paired comparison is invalid.")
        test_probs[name] = probs
        rows.append({"model": name, "kind": "NeuralNet", **metrics})
        baselines = train_baselines(train, val, test, diff_cols)
        rows.append({"model": name, "kind": "LogReg", **baselines["logistic_regression"][0]})
        if name == first:
            rows.append({"model": "home_rate_baseline", "kind": "HomeRate", **baselines["home_rate"][0]})
        print(name, metrics)

    result_df = pd.DataFrame(rows)
    result_df.to_csv("experiment1_results.csv", index=False)

    # Paired bootstrap over test games: does adding star features beat team-only?
    diff_rows = []
    for name in list(models)[1:]:
        d = paired_logloss_diff(y_ref, test_probs[name], test_probs[first])
        diff_rows.append({"comparison": f"{name} minus {first}", **d})
        print(f"{name} - {first}: log-loss diff {d['mean_diff']:+.4f} "
              f"(95% CI {d['ci_low']:+.4f} to {d['ci_high']:+.4f}; negative = star features help)")
    pd.DataFrame(diff_rows).to_csv("experiment1_paired_diffs.csv", index=False)

    exp1_metrics_plot(result_df)

    # Actual home win rate by bins of the home-minus-away star usage difference (test season).
    _, _, test = split_by_season(games["C_usage_and_efficiency"])
    test = test.dropna(subset=["diff_star_usage", "target"]).copy()
    test["bin"] = pd.qcut(test["diff_star_usage"], 8, duplicates="drop")
    agg = test.groupby("bin", observed=True).agg(
        x=("diff_star_usage", "mean"), rate=("target", "mean"), n=("target", "size"))
    se = np.sqrt(agg["rate"] * (1 - agg["rate"]) / agg["n"])
    plt.figure(figsize=(8, 5))
    plt.errorbar(agg["x"], agg["rate"], yerr=1.96 * se, fmt="o-", capsize=4)
    plt.axhline(test["target"].mean(), color="gray", linestyle="--", label="overall home win rate")
    plt.xlabel("Home minus away star usage rate (trailing 10 games), binned")
    plt.ylabel("Actual home win rate (95% CI)")
    plt.title("Experiment 1: Star usage difference vs home win rate (test season)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("experiment1_usage_vs_outcome.png", dpi=160)
    print("Saved experiment1_results.csv, experiment1_paired_diffs.csv and PNG plots.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5, help="networks trained per configuration")
    main(parser.parse_args().seeds)