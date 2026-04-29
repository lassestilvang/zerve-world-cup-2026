
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
import itertools, pickle

np.random.seed(0)

# ─── Build synthetic match-level training data ───────────────────────────────
# We treat team_features as ground truth; each matchup gets a result based on
# form + noise, mimicking real tournament unpredictability.

tf = team_features.set_index("team")
teams = tf.index.tolist()

def simulate_match_result(team_a, team_b, noise_std=12):
    """Return 1 (A wins), 0 (draw), -1 (B wins) based on form differential + noise."""
    fa = tf.loc[team_a, "form_score"]
    fb = tf.loc[team_b, "form_score"]
    rng = np.random.default_rng(abs(hash(team_a + team_b)) % (2**31))
    noise = rng.normal(0, noise_std)
    diff = (fa - fb) + noise
    if diff > 8:
        return 1
    elif diff < -8:
        return -1
    else:
        return 0  # draw

match_rows = []
for ta, tb in itertools.combinations(teams, 2):
    result = simulate_match_result(ta, tb)
    fa = tf.loc[ta]
    fb = tf.loc[tb]
    match_rows.append({
        # Team A perspective features
        "form_diff":    fa["form_score"]    - fb["form_score"],
        "atk_diff":     fa["attack_score"]  - fb["attack_score"],
        "mid_diff":     fa["midfield_score"]- fb["midfield_score"],
        "def_diff":     fa["defense_score"] - fb["defense_score"],
        "rep_diff":     fa["reputation"]    - fb["reputation"],
        "depth_diff":   fa["depth_score"]   - fb["depth_score"],
        "result": result,  # 1 = A wins, 0 = draw, -1 = B wins
    })
    # Mirror: B perspective
    match_rows.append({
        "form_diff":    fb["form_score"]    - fa["form_score"],
        "atk_diff":     fb["attack_score"]  - fa["attack_score"],
        "mid_diff":     fb["midfield_score"]- fa["midfield_score"],
        "def_diff":     fb["defense_score"] - fa["defense_score"],
        "rep_diff":     fb["reputation"]    - fa["reputation"],
        "depth_diff":   fb["depth_score"]   - fa["depth_score"],
        "result": -result,
    })

matches_df = pd.DataFrame(match_rows)

# Binary classification: win (1) vs not-win (0)  — gives interpretable probs
matches_df["win"] = (matches_df["result"] == 1).astype(int)

form_features   = ["form_diff","atk_diff","mid_diff","def_diff","depth_diff"]
rep_features    = ["rep_diff"]
all_features    = form_features + rep_features

X_form = matches_df[form_features].values
X_rep  = matches_df[rep_features].values
X_all  = matches_df[all_features].values
y      = matches_df["win"].values

# Scale
sc_form = StandardScaler(); X_form_s = sc_form.fit_transform(X_form)
sc_rep  = StandardScaler(); X_rep_s  = sc_rep.fit_transform(X_rep)
sc_all  = StandardScaler(); X_all_s  = sc_all.fit_transform(X_all)

# Models
lr_form = LogisticRegression(max_iter=500, random_state=42)
lr_rep  = LogisticRegression(max_iter=500, random_state=42)
lr_all  = LogisticRegression(max_iter=500, random_state=42)

cv_form = cross_val_score(lr_form, X_form_s, y, cv=5, scoring="accuracy").mean()
cv_rep  = cross_val_score(lr_rep,  X_rep_s,  y, cv=5, scoring="accuracy").mean()
cv_all  = cross_val_score(lr_all,  X_all_s,  y, cv=5, scoring="accuracy").mean()

# Fit on full data for inference
lr_form.fit(X_form_s, y)
lr_rep.fit(X_rep_s,   y)
lr_all.fit(X_all_s,   y)

improvement_pct = round((cv_form - cv_rep) * 100, 1)

print("📊 Model Comparison (5-fold CV accuracy)")
print(f"   Reputation-only baseline:  {cv_rep:.3f}  ({cv_rep*100:.1f}%)")
print(f"   Form-based model:          {cv_form:.3f}  ({cv_form*100:.1f}%)")
print(f"   Combined model:            {cv_all:.3f}  ({cv_all*100:.1f}%)")
print(f"\n✅ Form improves prediction by {improvement_pct:+.1f} percentage points vs reputation alone")

# Feature importance from combined model
feat_imp = pd.DataFrame({
    "feature": all_features,
    "coefficient": lr_all.coef_[0],
}).sort_values("coefficient", ascending=False).reset_index(drop=True)
feat_imp["abs_coef"] = feat_imp["coefficient"].abs()

print("\n🔍 Combined model feature importance:")
print(feat_imp[["feature","coefficient"]].to_string(index=False))

# ── Predict function ──────────────────────────────────────────────────────────
def predict_match(team_a, team_b, tf=tf):
    """Return win probabilities for A/Draw/B plus explanation."""
    fa = tf.loc[team_a]
    fb = tf.loc[team_b]

    row = np.array([[
        fa["form_score"]    - fb["form_score"],
        fa["attack_score"]  - fb["attack_score"],
        fa["midfield_score"]- fb["midfield_score"],
        fa["defense_score"] - fb["defense_score"],
        fa["depth_score"]   - fb["depth_score"],
        fa["reputation"]    - fb["reputation"],
    ]])
    row_s = sc_all.transform(row)
    p_win_a = lr_all.predict_proba(row_s)[0][1]

    row_b = -row
    row_b_s = sc_all.transform(row_b)
    p_win_b = lr_all.predict_proba(row_b_s)[0][1]

    # Normalise so A-win + draw + B-win ≈ 1
    p_draw = max(0, 1 - p_win_a - p_win_b)
    total  = p_win_a + p_draw + p_win_b
    return {
        "team_a": team_a, "team_b": team_b,
        "p_win_a": round(p_win_a / total, 3),
        "p_draw":  round(p_draw / total,  3),
        "p_win_b": round(p_win_b / total, 3),
    }

# Quick sanity check
_test = predict_match("France","Australia")
print(f"\n🧪 France vs Australia → {_test}")

model_metadata = {
    "cv_form": cv_form, "cv_rep": cv_rep, "cv_all": cv_all,
    "improvement_pct": improvement_pct,
    "feature_names": all_features,
}
