
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# ── Pull from upstream ────────────────────────────────────────────────────────
REPUTATION = {
    "Brazil": 88, "France": 90, "England": 84, "Spain": 86, "Germany": 85,
    "Argentina": 91, "Portugal": 84, "Netherlands": 83, "Belgium": 82, "Italy": 83,
    "Croatia": 79, "Uruguay": 78, "Mexico": 75, "USA": 72, "Canada": 70,
    "Japan": 74, "South Korea": 73, "Australia": 68, "Senegal": 76, "Morocco": 75,
    "Nigeria": 74, "Ghana": 70, "Ecuador": 69, "Colombia": 77, "Switzerland": 76,
    "Denmark": 78, "Poland": 76, "Serbia": 77, "Tunisia": 67, "Saudi Arabia": 65,
    "Iran": 66, "Wales": 74,
}

# ── Minutes-weighted aggregation per team/position group ─────────────────────
def _weighted_mean(grp, col):
    w = grp["minutes"].clip(lower=1)
    return (grp[col] * w).sum() / w.sum()

def aggregate_team(grp):
    fwd = grp[grp["position"] == "FW"]
    mid = grp[grp["position"] == "MF"]
    def_ = grp[grp["position"].isin(["CB","LB","RB"])]

    # Attack: xG, xA, key passes, prog carries — forwards + mids
    att_players = pd.concat([fwd, mid])
    atk_xg      = _weighted_mean(att_players, "xg_p90") if len(att_players) else 0
    atk_xa      = _weighted_mean(att_players, "xa_p90") if len(att_players) else 0
    atk_kp      = _weighted_mean(att_players, "key_passes_p90") if len(att_players) else 0
    atk_pc      = _weighted_mean(fwd, "prog_carries_p90") if len(fwd) else 0

    # Midfield: key passes + prog carries + tackles — midfielders
    mid_kp      = _weighted_mean(mid, "key_passes_p90") if len(mid) else 0
    mid_pc      = _weighted_mean(mid, "prog_carries_p90") if len(mid) else 0
    mid_tkl     = _weighted_mean(mid, "tackles_p90") if len(mid) else 0
    mid_xg      = _weighted_mean(mid, "xg_p90") if len(mid) else 0

    # Defense: tackles + interceptions — defenders
    def_tkl     = _weighted_mean(def_, "tackles_p90") if len(def_) else 0
    def_int     = _weighted_mean(def_, "interceptions_p90") if len(def_) else 0
    def_xga     = _weighted_mean(def_, "goals_p90") if len(def_) else 0  # proxy: lower is better

    # Average minutes (squad fitness signal)
    avg_mins    = grp["minutes"].mean()
    # Depth: how many players have > 1200 mins (reliable starters)
    depth_score = (grp["minutes"] > 1200).sum() / len(grp)

    return pd.Series({
        "atk_xg": atk_xg, "atk_xa": atk_xa, "atk_kp": atk_kp, "atk_pc": atk_pc,
        "mid_kp": mid_kp, "mid_pc": mid_pc, "mid_tkl": mid_tkl, "mid_xg": mid_xg,
        "def_tkl": def_tkl, "def_int": def_int,
        "avg_mins": avg_mins, "depth_score": depth_score,
    })

raw_team = players_df.groupby("team").apply(aggregate_team).reset_index()

# ── Scale each component to 0–100 using MinMaxScaler ─────────────────────────
scaler = MinMaxScaler((0, 100))

atk_cols = ["atk_xg", "atk_xa", "atk_kp", "atk_pc"]
mid_cols = ["mid_kp", "mid_pc", "mid_tkl", "mid_xg"]
def_cols = ["def_tkl", "def_int"]

raw_team[atk_cols] = scaler.fit_transform(raw_team[atk_cols])
raw_team[mid_cols] = scaler.fit_transform(raw_team[mid_cols])
raw_team[def_cols] = scaler.fit_transform(raw_team[def_cols])

raw_team["attack_score"]   = raw_team[atk_cols].mean(axis=1)
raw_team["midfield_score"] = raw_team[mid_cols].mean(axis=1)
raw_team["defense_score"]  = raw_team[def_cols].mean(axis=1)

# Depth bonus: scale depth_score 0-100 too
raw_team["depth_score"] = raw_team["depth_score"] * 100

# Overall form score: weighted combination
raw_team["form_score"] = (
    0.40 * raw_team["attack_score"] +
    0.30 * raw_team["midfield_score"] +
    0.25 * raw_team["defense_score"] +
    0.05 * raw_team["depth_score"]
)

# Re-scale overall form to 0–100
mn, mx = raw_team["form_score"].min(), raw_team["form_score"].max()
raw_team["form_score"] = (raw_team["form_score"] - mn) / (mx - mn) * 100

# ── Add reputation ────────────────────────────────────────────────────────────
raw_team["reputation"] = raw_team["team"].map(REPUTATION)

team_features = raw_team[["team","form_score","attack_score","midfield_score",
                            "defense_score","depth_score","reputation"]].copy()
team_features = team_features.sort_values("form_score", ascending=False).reset_index(drop=True)

print("✅ Team form scores (top 10):")
print(team_features.head(10)[["team","form_score","attack_score","midfield_score","defense_score","reputation"]].to_string(index=False))
print(f"\n   Min form: {team_features['form_score'].min():.1f}  Max: {team_features['form_score'].max():.1f}")
