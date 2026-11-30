# Final project experiments

Put these files in your repo folder next to models.py (prepare_data.py replaces yours; it now reads NBA_DATA_DIR).

    set NBA_DATA_DIR=F:\nba_project\NBA-Neural-network\NBA Datasets\historical-nba-data-and-player-box-scores
    python final_exp1.py          # add --quick for a fast smoke test
    python final_exp2.py          # reads best_config.json from Exp 1
    python final_exp3.py          # reads best_config_exp2.json; --first-season 2015 by default

Every run writes CSVs and PNGs named final_expN_*. Settings are chosen on 2024-25 and the 2025-26 test season is scored once.
