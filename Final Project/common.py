import numpy as np, pandas as pd
import prepare_data as pdm


def build_game_table(team_df):
    """One row per game from the repo's one-row-per-team table."""
    hm, aw = team_df[team_df["home"] == 1], team_df[team_df["home"] == 0]
    g = hm[["gameId", "gameDateTimeEst", "season_end", "teamId", "teamScore", "win"]].merge(
        aw[["gameId", "teamId", "teamScore"]], on="gameId", suffixes=("_h", "_a"))
    g = g.rename(columns={"gameDateTimeEst": "date", "teamId_h": "home_team", "teamId_a": "away_team", "win": "home_win"})
    g["margin"] = g["teamScore_h"] - g["teamScore_a"]; g["home_win"] = g["home_win"].astype(float)
    g = g.sort_values(["date", "gameId"]).reset_index(drop=True)
    ids = {t: i for i, t in enumerate(sorted(set(g.home_team) | set(g.away_team)))}
    g["home_idx"] = g.home_team.map(ids); g["away_idx"] = g.away_team.map(ids)
    long = pd.concat([g[["gameId", "season_end", "date", "home_idx"]].rename(columns={"home_idx": "t"}).assign(side="h"),
                      g[["gameId", "season_end", "date", "away_idx"]].rename(columns={"away_idx": "t"}).assign(side="a")]).sort_values(["date", "gameId"])
    long["gp"] = long.groupby(["season_end", "t"]).cumcount()
    gp = long.pivot_table(index="gameId", columns="side", values="gp")
    g["min_gp"] = g["gameId"].map(gp.min(axis=1)); return g.drop(columns=["teamScore_h", "teamScore_a"])


def load():
    team = pdm.load_team_games(); return team, build_game_table(team)


def masks(g):
    s = g["season_end"]; return {"train": s <= pdm.TRAIN_END_SEASON, "val": s == pdm.VAL_SEASON, "test": s == pdm.TEST_SEASON}


def season_start(g, season): return g.loc[g.season_end == season, "date"].min()
def season_end_date(g, season): return g.loc[g.season_end == season, "date"].max() + pd.Timedelta(days=1)
