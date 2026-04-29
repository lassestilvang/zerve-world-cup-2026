
"""
Step 5: Insight Engine

Generates for any matchup:
  1. Explainability — top 3 positive & negative contributing factors
  2. Natural language summary of prediction
  3. Overrated / underrated label per team
  4. Key player dependency score + top dependency players
"""

import pandas as pd
import numpy as np

# ── Re-build feature lookup (private vars don't flow between blocks) ──────────
team_feats = team_form_df.set_index("team_code")[
    ["attack_score","midfield_score","defense_score","overall_form_score","elo_norm","reputation_score"]
].to_dict("index")

FEAT_NAMES = {
    "d_attack":    "Attack strength",
    "d_midfield":  "Midfield creativity",
    "d_defense":   "Defensive solidity",
    "d_form":      "Overall form",
    "d_elo":       "Reputation/ELO",
    "home":        "Home advantage",
}

WIN_COEFS = dict(zip(FEATURE_COLS, model.coef_[list(model.classes_).index(2)]))
team_rep_idx = team_reputation_df.set_index("team_code")["team_name"].to_dict()

def get_feats_insight(team_a, team_b, home_team=None):
    fa  = team_feats[team_a]
    fb  = team_feats[team_b]
    home_val = 1.0 if home_team == team_a else (-1.0 if home_team == team_b else 0.0)
    return {
        "d_attack":    fa["attack_score"]      - fb["attack_score"],
        "d_midfield":  fa["midfield_score"]    - fb["midfield_score"],
        "d_defense":   fa["defense_score"]     - fb["defense_score"],
        "d_form":      fa["overall_form_score"]- fb["overall_form_score"],
        "d_elo":       fa["elo_norm"]          - fb["elo_norm"],
        "home":        home_val,
    }

def predict_insight(team_a, team_b, home_team=None):
    raw = get_feats_insight(team_a, team_b, home_team)
    x   = np.array([[raw[c] for c in FEATURE_COLS]])
    xs  = scaler.transform(x)
    proba = model.predict_proba(xs)[0]
    cls   = list(model.classes_)
    return {
        "P_teamA_win": round(float(proba[cls.index(2)]), 4),
        "P_draw":      round(float(proba[cls.index(1)]), 4),
        "P_teamB_win": round(float(proba[cls.index(0)]), 4),
    }

def explain_match(team_a, team_b, home_team=None):
    fa    = team_feats[team_a]
    fb    = team_feats[team_b]
    raw   = get_feats_insight(team_a, team_b, home_team)
    proba = predict_insight(team_a, team_b, home_team)

    p_win, p_draw, p_loss = proba["P_teamA_win"], proba["P_draw"], proba["P_teamB_win"]
    winner = f"{team_a} win" if p_win > 0.45 else (f"{team_b} win" if p_loss > 0.45 else "Draw")

    # Feature contributions
    contribs = {}
    for feat in FEATURE_COLS:
        fi     = FEATURE_COLS.index(feat)
        scaled = (raw[feat] - scaler.mean_[fi]) / scaler.scale_[fi]
        contribs[feat] = round(scaled * WIN_COEFS[feat], 4)

    sorted_c = sorted(contribs.items(), key=lambda x: x[1], reverse=True)
    top_pos  = [(k, v) for k, v in sorted_c if v > 0][:3]
    top_neg  = [(k, v) for k, v in sorted_c if v < 0][:3]
    factors  = [("positive", FEAT_NAMES[k], round(v*100,1)) for k, v in top_pos] + \
               [("negative", FEAT_NAMES[k], round(v*100,1)) for k, v in top_neg]

    name_a = team_rep_idx.get(team_a, team_a)
    name_b = team_rep_idx.get(team_b, team_b)
    favored = name_a if p_win >= p_loss else name_b
    top_feat = FEAT_NAMES[top_pos[0][0]] if top_pos else "Overall form"
    summary  = (f"{favored} favored ({winner}, {max(p_win, p_loss):.0%}). "
                f"Primary driver: {top_feat}.")

    sub_scores = {
        "attack":   {"team_a": round(fa["attack_score"],1),      "team_b": round(fb["attack_score"],1)},
        "midfield": {"team_a": round(fa["midfield_score"],1),    "team_b": round(fb["midfield_score"],1)},
        "defense":  {"team_a": round(fa["defense_score"],1),     "team_b": round(fb["defense_score"],1)},
        "form":     {"team_a": round(fa["overall_form_score"],1),"team_b": round(fb["overall_form_score"],1)},
        "elo":      {"team_a": round(fa["elo_norm"],1),           "team_b": round(fb["elo_norm"],1)},
    }
    return {
        "team_a": team_a, "team_b": team_b, "home_team": home_team,
        "probabilities": proba, "prediction": winner,
        "summary": summary, "factors": factors, "sub_scores": sub_scores,
    }

# ── Overrated / Underrated ────────────────────────────────────────────────────
def rate_team(team_code):
    row = team_form_df.set_index("team_code").loc[team_code]
    gap = row["form_vs_reputation"]
    status = "UNDERRATED" if gap > 15 else ("OVERRATED" if gap < -15 else "ALIGNED")
    return {
        "team": team_code, "team_name": row["team_name"],
        "form_score": round(row["overall_form_score"], 1),
        "reputation_score": round(row["reputation_score"], 1),
        "gap": round(gap, 1), "status": status,
    }

overrated_df = pd.DataFrame([rate_team(t) for t in team_form_df["team_code"]])
overrated_df = overrated_df.sort_values("gap", ascending=False).reset_index(drop=True)

# ── Key Player Dependency ─────────────────────────────────────────────────────
def player_dependency(team_code):
    tm = player_stats_df[player_stats_df["nationality"] == team_code].copy()
    tm["impact_score"] = tm["minutes_weight"] * (
        tm["xG_p90"] + tm["xA_p90"] +
        0.5 * tm["key_passes_p90"] + 0.3 * tm["prog_carries_p90"] +
        0.3 * tm["tackles_p90"]
    )
    total = tm["impact_score"].sum()
    tm["impact_share"] = (tm["impact_score"] / total * 100).round(1)
    top3  = tm.nlargest(3,"impact_score")[["player","pos","impact_share","minutes"]].to_dict("records")
    hhi   = ((tm["impact_score"] / total) ** 2).sum()
    return {"team": team_code, "hhi": round(hhi, 4), "top_players": top3}

# ── Pre-compute featured matchups ─────────────────────────────────────────────
featured_matchups = [
    ("ESP","ARG"), ("ENG","FRA"), ("GER","BRA"), ("POR","NED"),
    ("ESP","ENG"), ("ARG","BRA"), ("FRA","GER"), ("ITA","CRO"),
    ("USA","MEX"), ("MAR","SEN"),
]
insights_list = [explain_match(a, b) for a, b in featured_matchups]
insights_df = pd.DataFrame([{
    "matchup":     f"{r['team_a']} vs {r['team_b']}",
    "prediction":  r["prediction"],
    "p_teamA_win": r["probabilities"]["P_teamA_win"],
    "p_draw":      r["probabilities"]["P_draw"],
    "p_teamB_win": r["probabilities"]["P_teamB_win"],
    "summary":     r["summary"],
    "top_factors": "; ".join(f"{d} {n} ({v:+.1f}%)" for d, n, v in r["factors"][:3]),
} for r in insights_list])

# ── Print ─────────────────────────────────────────────────────────────────────
print("=== Featured Match Predictions ===\n")
for r in insights_list[:5]:
    print(f"  [{r['team_a']} vs {r['team_b']}]  → {r['prediction']}")
    print(f"  {r['summary']}")
    print(f"  Win={r['probabilities']['P_teamA_win']:.0%}  Draw={r['probabilities']['P_draw']:.0%}  Loss={r['probabilities']['P_teamB_win']:.0%}")
    print()

print("=== Over/Under-Rated Table ===\n")
print(overrated_df[["team_name","form_score","reputation_score","gap","status"]].to_string(index=False))

print("\n=== Key Player Dependency ===")
for t in ["ARG","FRA","BRA","ESP","ENG"]:
    dep = player_dependency(t)
    name = team_rep_idx.get(t, t)
    top_p = dep["top_players"][0]
    print(f"  {name:15s}  HHI={dep['hhi']:.3f}  Key player: {top_p['player']} ({top_p['impact_share']:.1f}% impact)")
