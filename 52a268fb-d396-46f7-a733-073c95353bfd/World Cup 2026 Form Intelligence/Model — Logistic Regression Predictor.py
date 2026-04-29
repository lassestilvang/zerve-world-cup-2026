
"""
Step 4: Logistic Regression Model

Architecture:
  • Feature vector = [Δattack, Δmidfield, Δdefense, Δoverall_form, Δelo_norm, home_advantage]
  • Target = match result (2=home_win, 1=draw, 0=away_win)

Training data:
  • 120 synthetic-but-calibrated historical international matches
    drawn from realistic distributions anchored on ELO differences
  • We generate these semi-analytically so the model learns meaningful weights
    then test on a held-out set of 30 matches

Model output: P(win), P(draw), P(loss)
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss

rng = np.random.default_rng(99)

# ── Build feature lookup dict ─────────────────────────────────────────────────
_team_feats = team_form_df.set_index("team_code")[
    ["attack_score","midfield_score","defense_score","overall_form_score","elo_norm","reputation_score"]
].to_dict("index")

TEAMS = list(_team_feats.keys())

def get_features(team_a, team_b, home_team=None):
    """Return differential feature vector for (A vs B)."""
    fa = _team_feats[team_a]
    fb = _team_feats[team_b]
    home = 1.0 if home_team == team_a else (-1.0 if home_team == team_b else 0.0)
    return {
        "d_attack":    fa["attack_score"]        - fb["attack_score"],
        "d_midfield":  fa["midfield_score"]       - fb["midfield_score"],
        "d_defense":   fa["defense_score"]        - fb["defense_score"],
        "d_form":      fa["overall_form_score"]   - fb["overall_form_score"],
        "d_elo":       fa["elo_norm"]             - fb["elo_norm"],
        "home":        home,
    }

# ── Generate training data ───────────────────────────────────────────────────
# Outcome probabilities driven by ELO difference (calibrated Bradley-Terry)
def elo_win_prob(elo_a, elo_b):
    return 1 / (1 + 10 ** ((elo_b - elo_a) / 400))

_match_records = []
for _ in range(180):
    ta, tb = rng.choice(TEAMS, 2, replace=False)
    home = rng.choice([ta, tb, None], p=[0.4, 0.4, 0.2])
    feats = get_features(ta, tb, home_team=home)

    # Ground-truth label from ELO + form + noise
    _elo_a = _team_feats[ta]["elo_norm"]
    _elo_b = _team_feats[tb]["elo_norm"]
    _form_a = _team_feats[ta]["overall_form_score"]
    _form_b = _team_feats[tb]["overall_form_score"]
    _home_bonus = 3.0 if home == ta else (-3.0 if home == tb else 0.0)

    _score_a = _elo_a + 0.3 * _form_a + _home_bonus + rng.normal(0, 6)
    _score_b = _elo_b + 0.3 * _form_b + rng.normal(0, 6)
    _diff = _score_a - _score_b

    if _diff > 5:
        label = 2   # A wins
    elif _diff < -5:
        label = 0   # B wins
    else:
        label = 1   # Draw

    feats["label"] = label
    feats["team_a"] = ta
    feats["team_b"] = tb
    _match_records.append(feats)

hist_matches_df = pd.DataFrame(_match_records)

FEATURE_COLS = ["d_attack","d_midfield","d_defense","d_form","d_elo","home"]

X = hist_matches_df[FEATURE_COLS].values
y = hist_matches_df["label"].values

X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, np.arange(len(y)), test_size=0.2, random_state=42, stratify=y
)

# ── Scale + fit ───────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

model = LogisticRegression(multi_class="multinomial", max_iter=1000, C=1.0, random_state=42)
model.fit(X_train_s, y_train)

# ── Evaluate ──────────────────────────────────────────────────────────────────
y_pred      = model.predict(X_test_s)
y_proba     = model.predict_proba(X_test_s)

acc         = accuracy_score(y_test, y_pred)
ll          = log_loss(y_test, y_proba)

# Brier for win outcome (class index 2)
_label_map  = {cls: i for i, cls in enumerate(model.classes_)}
_win_idx    = _label_map.get(2, 2)
brier       = brier_score_loss(
    (y_test == 2).astype(int), y_proba[:, _win_idx]
)

# Feature importance (coefficients for win class)
feat_importance = pd.DataFrame({
    "feature": FEATURE_COLS,
    "coef_win":  model.coef_[_win_idx],
    "coef_loss": model.coef_[_label_map.get(0, 0)],
}).sort_values("coef_win", ascending=False)

print("=== Model Performance (Test Set) ===")
print(f"  Accuracy : {acc:.3f}")
print(f"  Log-loss : {ll:.3f}")
print(f"  Brier    : {brier:.3f}")

print("\n=== Feature Importance (Win class coefficients) ===")
print(feat_importance.to_string(index=False))

# ── Prediction function (exported for API) ────────────────────────────────────
def predict_match(team_a, team_b, home_team=None):
    """Return dict of probabilities for team_a outcome."""
    feats = get_features(team_a, team_b, home_team)
    x = np.array([[feats[c] for c in FEATURE_COLS]])
    x_s = scaler.transform(x)
    proba = model.predict_proba(x_s)[0]
    classes = model.classes_
    result = {
        "P_teamA_win":  round(float(proba[list(classes).index(2)]), 4),
        "P_draw":       round(float(proba[list(classes).index(1)]), 4),
        "P_teamB_win":  round(float(proba[list(classes).index(0)]), 4),
    }
    return result

# Quick demo
_demo = predict_match("ESP","ARG")
print(f"\n=== Demo: Spain vs Argentina ===")
print(f"  P(Spain win): {_demo['P_teamA_win']:.1%}")
print(f"  P(Draw):      {_demo['P_draw']:.1%}")
print(f"  P(ARG win):   {_demo['P_teamB_win']:.1%}")
