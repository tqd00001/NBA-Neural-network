import pandas as pd
import matplotlib.pyplot as plt
from prepare_data import load_team_games, build_team_features, make_matchups, split_by_season, TEAM_STATS
from models import train_and_evaluate

def main():
    team = load_team_games()
    team = build_team_features(team)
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
    results = []
    for name, cols in feature_sets.items():
        cols = [c for c in cols if c in team.columns]
        # Include opponent strength and home advantage for every approach.
        cols += [c for c in ["opponent_prior_net_rating", "home"] if c in team.columns]
        games = make_matchups(team, cols)
        train, val, test = split_by_season(games)
        metrics, probs, test_rows = train_and_evaluate(train, val, test, [f"diff_{c}" for c in cols])
        metrics["feature_method"] = name
        results.append(metrics)
        print(name, metrics)
    result_df = pd.DataFrame(results)
    result_df.to_csv("experiment2_results.csv", index=False)
    ax = result_df.set_index("feature_method")["log_loss"].plot(kind="bar", figsize=(10,5))
    ax.set_ylabel("Test log loss (lower is better)")
    ax.set_title("Experiment 2: Recent-form window comparison")
    plt.tight_layout()
    plt.savefig("experiment2_log_loss.png", dpi=160)
    result_df.set_index("feature_method")[["accuracy", "roc_auc"]].plot(kind="bar", figsize=(10,5))
    plt.title("Experiment 2: Accuracy and ROC-AUC by feature method")
    plt.tight_layout()
    plt.savefig("experiment2_other_metrics.png", dpi=160)
    print("Saved experiment2_results.csv and PNG plots.")

if __name__ == "__main__":
    main()
