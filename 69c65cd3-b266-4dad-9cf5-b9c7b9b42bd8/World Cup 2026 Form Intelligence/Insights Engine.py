
import pandas as pd
import numpy as np

# ─── Overrated / Underrated Analysis ─────────────────────────────────────────
tf_local = team_features.copy()

# Normalise reputation to 0-100 range matching form_score
rep_min, rep_max = tf_local["reputation"].min(), tf_local["reputation"].max()
tf_local["rep_norm"] = (tf_local["reputation"] - rep_min) / (rep_max - rep_min) * 100

tf_local["form_vs_rep"] = tf_local["form_score"] - tf_local["rep_norm"]

# Overrated: high reputation, low form relative to rep
# Underrated: low reputation, high form relative to rep
tf_local = tf_local.sort_values("form_vs_rep", ascending=False).reset_index(drop=True)

overrated_df  = tf_local[tf_local["form_vs_rep"] < 0].sort_values("form_vs_rep").head(8).copy()
underrated_df = tf_local[tf_local["form_vs_rep"] > 0].sort_values("form_vs_rep", ascending=False).head(8).copy()

overrated_df["label"]  = overrated_df["form_vs_rep"].apply(lambda x: f"{x:+.1f}")
underrated_df["label"] = underrated_df["form_vs_rep"].apply(lambda x: f"{x:+.1f}")

print("📉 Most OVERRATED (form lags reputation):")
print(overrated_df[["team","form_score","reputation","form_vs_rep"]].to_string(index=False))
print("\n📈 Most UNDERRATED (form exceeds reputation):")
print(underrated_df[["team","form_score","reputation","form_vs_rep"]].to_string(index=False))

# ─── Natural Language Explanation Generator ───────────────────────────────────
FEATURE_DESCRIPTIONS = {
    "atk_diff":   ("attack form",    "+{d:.0f} pts stronger in attack",     "weaker in attack ({d:.0f} pts)"),
    "mid_diff":   ("midfield form",  "+{d:.0f} pts midfield dominance",     "midfield gap ({d:.0f} pts)"),
    "def_diff":   ("defensive form", "+{d:.0f} pts defensive solidity",     "defensive vulnerability ({d:.0f} pts)"),
    "form_diff":  ("overall form",   "+{d:.0f} pts overall form edge",      "overall form deficit ({d:.0f} pts)"),
    "depth_diff": ("squad depth",    "deeper squad by {d:.0f} pts",         "shallower squad ({d:.0f} pts)"),
    "rep_diff":   ("reputation",     "+{d:.0f} pts reputation advantage",   "reputation deficit ({d:.0f} pts)"),
}

def generate_explanation(team_a, team_b):
    fa = tf.loc[team_a]
    fb = tf.loc[team_b]

    diffs = {
        "form_diff":  fa["form_score"]    - fb["form_score"],
        "atk_diff":   fa["attack_score"]  - fb["attack_score"],
        "mid_diff":   fa["midfield_score"]- fb["midfield_score"],
        "def_diff":   fa["defense_score"] - fb["defense_score"],
        "depth_diff": fa["depth_score"]   - fb["depth_score"],
        "rep_diff":   fa["reputation"]    - fb["reputation"],
    }

    factors = sorted(diffs.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
    positives = [(k, v) for k, v in factors if v > 0][:3]
    negatives = [(k, v) for k, v in factors if v < 0][:3]

    lines = []
    for k, v in positives:
        desc = FEATURE_DESCRIPTIONS[k]
        lines.append(f"✅ {team_a} favored: {desc[1].format(d=v)}")
    for k, v in negatives:
        desc = FEATURE_DESCRIPTIONS[k]
        lines.append(f"⚠️  {team_a} disadvantaged: {desc[2].format(d=abs(v))}")

    return lines

# ─── What-If Player Removal ───────────────────────────────────────────────────
def whatif_remove_player(team, player_name):
    """Remove a player and recompute the team's form score delta."""
    subset = players_df[players_df["team"] == team].copy()
    if player_name not in subset["player"].values:
        return None, None, "Player not found"

    from sklearn.preprocessing import MinMaxScaler as MMS

    def _weighted_mean(grp, col):
        w = grp["minutes"].clip(lower=1)
        return (grp[col] * w).sum() / w.sum()

    def _team_form(df):
        fwd = df[df["position"] == "FW"]
        mid = df[df["position"] == "MF"]
        def_ = df[df["position"].isin(["CB","LB","RB"])]
        att = pd.concat([fwd, mid])

        atk_xg  = _weighted_mean(att, "xg_p90") if len(att) else 0
        atk_xa  = _weighted_mean(att, "xa_p90") if len(att) else 0
        atk_kp  = _weighted_mean(att, "key_passes_p90") if len(att) else 0
        atk_pc  = _weighted_mean(fwd, "prog_carries_p90") if len(fwd) else 0
        mid_kp  = _weighted_mean(mid, "key_passes_p90") if len(mid) else 0
        mid_pc  = _weighted_mean(mid, "prog_carries_p90") if len(mid) else 0
        mid_tkl = _weighted_mean(mid, "tackles_p90") if len(mid) else 0
        mid_xg  = _weighted_mean(mid, "xg_p90") if len(mid) else 0
        def_tkl = _weighted_mean(def_, "tackles_p90") if len(def_) else 0
        def_int = _weighted_mean(def_, "interceptions_p90") if len(def_) else 0
        return {
            "attack":   (atk_xg + atk_xa + atk_kp + atk_pc) / 4,
            "midfield": (mid_kp + mid_pc + mid_tkl + mid_xg) / 4,
            "defense":  (def_tkl + def_int) / 2,
        }

    before = _team_form(subset)
    after  = _team_form(subset[subset["player"] != player_name])
    delta = {k: round(after[k] - before[k], 4) for k in before}

    # Express as % drop relative to team overall
    original_form = team_features.set_index("team").loc[team, "form_score"]
    weighted_impact = (delta["attack"] * 0.4 + delta["midfield"] * 0.3 + delta["defense"] * 0.3)
    # Rough scaling: 1 raw unit ≈ 2 form pts
    form_delta = round(weighted_impact * 100, 1)

    return original_form, form_delta, None

# Quick demo
orig, delta, err = whatif_remove_player("France", "Mbappé")
print(f"\n🔬 What-if: Remove Mbappé from France")
print(f"   Original form score: {orig:.1f}")
print(f"   Estimated form delta: {delta:+.1f} pts")

print("\n💬 Sample explanation: France vs Argentina")
for line in generate_explanation("France", "Argentina"):
    print("   ", line)

# Export insight helpers
insights_data = {
    "overrated":  overrated_df,
    "underrated": underrated_df,
    "tf_ranked":  tf_local,
}
