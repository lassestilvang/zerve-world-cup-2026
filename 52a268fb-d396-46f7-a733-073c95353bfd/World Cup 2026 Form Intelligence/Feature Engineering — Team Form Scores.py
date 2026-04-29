
"""
Step 3: Feature Engineering — Team Form Scores

Methodology:
  • Split players by role: FW (attack), MF (midfield), DF+GK (defense)
  • Compute minutes-weighted average of relevant stats per role
  • Normalize each sub-score to 0-100 across all teams
  • Key player concentration: HHI of minutes within a team → dependency risk

Attack metrics:   goals_p90, xG_p90, assists_p90, xA_p90, key_passes_p90, prog_carries_p90
Midfield metrics: xA_p90, key_passes_p90, prog_carries_p90, goals_p90, tackles_p90
Defense metrics:  tackles_p90, interceptions_p90  (inverted — higher = better defensively)
"""

import pandas as pd
import numpy as np

# ── Weighted stat aggregation helper ─────────────────────────────────────────
def weighted_mean(group, stat, weight_col="minutes_weight"):
    w = group[weight_col]
    return (group[stat] * w).sum() / w.sum() if w.sum() > 0 else 0.0

def minmax_norm(series, lo=0, hi=100):
    s_min, s_max = series.min(), series.max()
    if s_max == s_min:
        return pd.Series([50.0] * len(series), index=series.index)
    return ((series - s_min) / (s_max - s_min) * (hi - lo) + lo).round(2)

# ── Role-based stats ──────────────────────────────────────────────────────────
_attack_stats   = ["goals_p90","xG_p90","assists_p90","xA_p90","key_passes_p90","prog_carries_p90"]
_midfield_stats = ["xA_p90","key_passes_p90","prog_carries_p90","goals_p90","tackles_p90"]
_defense_stats  = ["tackles_p90","interceptions_p90"]

teams = player_stats_df["nationality"].unique()
records = []

for team in teams:
    _tm = player_stats_df[player_stats_df["nationality"] == team]
    _fw = _tm[_tm["pos"] == "FW"]
    _mf = _tm[_tm["pos"] == "MF"]
    _df = _tm[_tm["pos"].isin(["DF","GK"])]

    # Raw weighted composites
    atk_raw  = np.mean([weighted_mean(_fw,  s) for s in _attack_stats])   if len(_fw) else 0
    mid_raw  = np.mean([weighted_mean(_mf,  s) for s in _midfield_stats]) if len(_mf) else 0
    def_raw  = np.mean([weighted_mean(_df,  s) for s in _defense_stats])  if len(_df) else 0

    # Key player concentration (HHI of minutes — higher = more dependent on 1-2 players)
    _mins = _tm["minutes"].values
    _shares = _mins / _mins.sum()
    hhi = (_shares ** 2).sum()  # Herfindahl–Hirschman Index

    # Top scorer's share of team goals
    _gls = (_tm["goals_p90"] * _tm["minutes_weight"]).values
    _top_scorer_share = _gls.max() / _gls.sum() if _gls.sum() > 0 else 0

    records.append({
        "team_code": team,
        "attack_raw":    round(atk_raw, 5),
        "midfield_raw":  round(mid_raw, 5),
        "defense_raw":   round(def_raw, 5),
        "hhi":           round(hhi, 4),
        "top_scorer_share": round(_top_scorer_share, 4),
        "n_players":     len(_tm),
    })

team_form_raw = pd.DataFrame(records)

# ── Normalise to 0-100 ────────────────────────────────────────────────────────
team_form_raw["attack_score"]   = minmax_norm(team_form_raw["attack_raw"])
team_form_raw["midfield_score"] = minmax_norm(team_form_raw["midfield_raw"])
team_form_raw["defense_score"]  = minmax_norm(team_form_raw["defense_raw"])

# Overall: weighted blend (attack 35%, midfield 35%, defense 30%)
team_form_raw["overall_form_score"] = (
    0.35 * team_form_raw["attack_score"] +
    0.35 * team_form_raw["midfield_score"] +
    0.30 * team_form_raw["defense_score"]
).round(2)

# ── Merge with reputation ─────────────────────────────────────────────────────
team_form_df = team_form_raw.merge(
    team_reputation_df[["team_code","team_name","fifa_rank","elo_rating","elo_norm","reputation_score"]],
    on="team_code", how="left"
)

# Form vs Reputation gap (positive = under-rated, negative = over-rated)
team_form_df["form_vs_reputation"] = (
    team_form_df["overall_form_score"] - team_form_df["reputation_score"]
).round(2)

team_form_df = team_form_df.sort_values("overall_form_score", ascending=False).reset_index(drop=True)

# ── Summary ───────────────────────────────────────────────────────────────────
_display_cols = ["team_code","team_name","attack_score","midfield_score","defense_score",
                 "overall_form_score","reputation_score","form_vs_reputation"]
print("=== Team Form Scores (2024-25 Club Form) ===\n")
print(team_form_df[_display_cols].to_string(index=False))

print("\n=== Top 3 OVERRATED (reputation >> form) ===")
print(team_form_df.nsmallest(3,"form_vs_reputation")[["team_name","overall_form_score","reputation_score","form_vs_reputation"]].to_string(index=False))

print("\n=== Top 3 UNDERRATED (form >> reputation) ===")
print(team_form_df.nlargest(3,"form_vs_reputation")[["team_name","overall_form_score","reputation_score","form_vs_reputation"]].to_string(index=False))
