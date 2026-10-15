import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from prepare_data import (
    TEAM_STATS, load_team_games, build_team_features,
    make_matchups, restrict_to_common, split_by_season,
)
from models import train_and_evaluate, train_baselines, paired_logloss_diff

REFERENCE = "Rolling_10"


def exp2_other_metrics_plot(result_df):
    nn_df = result_df[result_df["kind"] == "NeuralNet"].set_index("feature_method")
    lr_df = result_df[result_df["kind"] == "LogReg"].set_index("feature_method")
    base = result_df[result_df["kind"] == "HomeRate"].iloc[0]
    labels = list(nn_df.index)
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, col, title in ((axes[0], "accuracy", "Test accuracy"), (axes[1], "roc_auc", "Test ROC-AUC")):
        ax.bar(x - 0.2, nn_df[col], 0.4, yerr=nn_df[f"{col}_std"], capsize=3, label="Neural net")
        ax.bar(x + 0.2, lr_df.loc[labels, col], 0.4, label="Logistic regression")
        ax.axhline(base[col], color="gray", linestyle="--", label="Home-rate baseline")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_title(title)
        ax.set_ylabel(col)
    axes[0].set_ylim(base["accuracy"] - 0.05, nn_df["accuracy"].max() + 0.04)
    axes[1].set_ylim(0.45, nn_df["roc_auc"].max() + 0.04)
    axes[0].legend(fontsize=8)
    fig.suptitle("Experiment 2: Accuracy and ROC-AUC by feature method (error bars = std over seeds)")
    fig.tight_layout()
    fig.savefig("experiment2_other_metrics.png", dpi=160)


def main(n_seeds):
    seeds = tuple(range(42, 42 + n_seeds))
    team = build_team_features(load_team_games())
    base = [c for c in TEAM_STATS if c in team.columns]
    # Compare identical underlying statistics across season-to-date, rolling, and EWM summaries.
    feature_sets = {
        "Season_to_date": [f"season_{c}" for c in base],
        "Rolling_3": [f"roll3_{c}" for c in base],
        "Rolling_5": [f"roll5_{c}" for c in base],
        "Rolling_10": [f"roll10_{c}" for c in base],
        "Rolling_15": [f"roll15_{c}" for c in base],
        "Rolling_20": [f"roll20_{c}" for c in base],
        "Exponentially_weighted": [f"ewm_{c}" for c in base],
    }
    # Opponent strength is included for every approach. Home advantage is learned through the
    # model's bias term (a home/away flag would be constant in difference form).
    cols_by_name = {}
    for name, cols in feature_sets.items():
        cols = [c for c in cols if c in team.columns]
        cols += [c for c in ["opponent_prior_net_rating"] if c in team.columns]
        cols_by_name[name] = cols

    # Same games for every feature set (Season_to_date is NaN on each team's first game of a
    # season and short windows hit missing stats, so rows would otherwise differ per arm).
    games = restrict_to_common({n: make_matchups(team, c) for n, c in cols_by_name.items()}, cols_by_name)
    print(f"Common games across feature sets: {len(next(iter(games.values())))}")

    rows, test_probs, y_ref = [], {}, None
    for name, cols in cols_by_name.items():
        diff_cols = [f"diff_{c}" for c in cols]
        train, val, test = split_by_season(games[name])
        metrics, probs, test_rows = train_and_evaluate(train, val, test, diff_cols, seeds=seeds)
        y = test_rows["target"].to_numpy()
        if y_ref is None:
            y_ref = y
        elif not np.array_equal(y, y_ref):
            raise RuntimeError("Test games differ between feature sets; paired comparison is invalid.")
        test_probs[name] = probs
        rows.append({"feature_method": name, "kind": "NeuralNet", **metrics})
        baselines = train_baselines(train, val, test, diff_cols)
        rows.append({"feature_method": name, "kind": "LogReg", **baselines["logistic_regression"][0]})
        if len(rows) == 2:
            rows.append({"feature_method": "home_rate_baseline", "kind": "HomeRate",
                         **baselines["home_rate"][0]})
        print(name, metrics)

    result_df = pd.DataFrame(rows)
    result_df.to_csv("experiment2_results.csv", index=False)

    # Paired bootstrap over test games, each feature set against the Rolling_10 reference.
    diff_rows = []
    for name in cols_by_name:
        if name == REFERENCE:
            continue
        d = paired_logloss_diff(y_ref, test_probs[name], test_probs[REFERENCE])
        diff_rows.append({"comparison": f"{name} minus {REFERENCE}", **d})
        print(f"{name} - {REFERENCE}: log-loss diff {d['mean_diff']:+.4f} "
              f"(95% CI {d['ci_low']:+.4f} to {d['ci_high']:+.4f}; positive = worse than {REFERENCE})")
    pd.DataFrame(diff_rows).to_csv("experiment2_paired_diffs.csv", index=False)

    nn_df = result_df[result_df["kind"] == "NeuralNet"].set_index("feature_method")
    lr_df = result_df[result_df["kind"] == "LogReg"].set_index("feature_method")
    home_ll = result_df.loc[result_df["kind"] == "HomeRate", "log_loss"].iloc[0]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(nn_df))
    ax.bar(x - 0.2, nn_df["log_loss"], 0.4, yerr=nn_df["log_loss_std"], capsize=3, label="Neural net")
    ax.bar(x + 0.2, lr_df.loc[nn_df.index, "log_loss"], 0.4, label="Logistic regression")
    ax.axhline(home_ll, color="gray", linestyle="--", label="Always predict home win rate")
    ax.set_xticks(x)
    ax.set_xticklabels(nn_df.index, rotation=30, ha="right")
    top = max(home_ll, (nn_df["log_loss"] + nn_df["log_loss_std"].fillna(0)).max(), lr_df["log_loss"].max())
    ax.set_ylim(min(nn_df["log_loss"].min(), lr_df["log_loss"].min()) - 0.02, top + 0.005)
    ax.set_ylabel("Test log loss (lower is better)")
    ax.set_title("Experiment 2: Recent-form window comparison (error bars = std over seeds)", pad=28)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig("experiment2_log_loss.png", dpi=160)

    exp2_other_metrics_plot(result_df)
    print("Saved experiment2_results.csv, experiment2_paired_diffs.csv and PNG plots.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5, help="networks trained per configuration")
    main(parser.parse_args().seeds)