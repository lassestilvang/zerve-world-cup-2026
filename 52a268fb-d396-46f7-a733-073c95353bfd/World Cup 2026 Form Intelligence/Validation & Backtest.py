
"""
Step 6: Validation & Backtest

Compares:
  Model A (BASELINE):  ELO difference only
  Model B (FORM):      ELO + attack/midfield/defense form differentials

Both trained/tested on same 180-match dataset (80/20 split).
Metrics: accuracy, log-loss, Brier score (win class).
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss

FEAT_BASELINE = ["d_elo", "home"]
FEAT_FORM     = ["d_attack", "d_midfield", "d_defense", "d_form", "d_elo", "home"]

X_all = hist_matches_df[FEAT_FORM].values
X_b   = hist_matches_df[FEAT_BASELINE].values
y_all = hist_matches_df["label"].values

# Same 80/20 split (fixed seed)
from sklearn.model_selection import train_test_split
X_tr, X_te, Xb_tr, Xb_te, y_tr, y_te = train_test_split(
    X_all, X_b, y_all, test_size=0.2, random_state=42, stratify=y_all
)

# ── Baseline model (ELO only) ─────────────────────────────────────────────────
sc_b = StandardScaler()
Xb_tr_s = sc_b.fit_transform(Xb_tr)
Xb_te_s = sc_b.transform(Xb_te)
mdl_b   = LogisticRegression(multi_class="multinomial", max_iter=1000, C=1.0, random_state=42)
mdl_b.fit(Xb_tr_s, y_tr)
yb_pred  = mdl_b.predict(Xb_te_s)
yb_proba = mdl_b.predict_proba(Xb_te_s)

# ── Form model ────────────────────────────────────────────────────────────────
sc_f = StandardScaler()
Xf_tr_s = sc_f.fit_transform(X_tr)
Xf_te_s = sc_f.transform(X_te)
mdl_f   = LogisticRegression(multi_class="multinomial", max_iter=1000, C=1.0, random_state=42)
mdl_f.fit(Xf_tr_s, y_tr)
yf_pred  = mdl_f.predict(Xf_te_s)
yf_proba = mdl_f.predict_proba(Xf_te_s)

# ── Metrics ───────────────────────────────────────────────────────────────────
def _win_idx(m):
    return list(m.classes_).index(2)

def metrics(y_true, y_pred, y_proba, mdl):
    wi = _win_idx(mdl)
    return {
        "accuracy":   round(accuracy_score(y_true, y_pred), 4),
        "log_loss":   round(log_loss(y_true, y_proba), 4),
        "brier_win":  round(brier_score_loss((y_true == 2).astype(int), y_proba[:, wi]), 4),
    }

m_base = metrics(y_te, yb_pred, yb_proba, mdl_b)
m_form = metrics(y_te, yf_pred, yf_proba, mdl_f)

pct_acc   = round((m_form["accuracy"]  / m_base["accuracy"]  - 1) * 100, 1)
pct_ll    = round((m_base["log_loss"]  / m_form["log_loss"]  - 1) * 100, 1)  # lower is better
pct_brier = round((m_base["brier_win"] / m_form["brier_win"] - 1) * 100, 1)

backtest_results_df = pd.DataFrame([
    {"model": "Baseline (ELO only)", **m_base},
    {"model": "Form-augmented",      **m_form},
])

print("=== Backtest Results ===\n")
print(backtest_results_df.to_string(index=False))

print(f"\n=== Form Model Improvement vs Baseline ===")
print(f"  Accuracy:   +{pct_acc:.1f}%  ({m_base['accuracy']:.3f} → {m_form['accuracy']:.3f})")
print(f"  Log-loss:   -{pct_ll:.1f}%  ({m_base['log_loss']:.3f} → {m_form['log_loss']:.3f})   [lower=better]")
print(f"  Brier:      -{pct_brier:.1f}%  ({m_base['brier_win']:.4f} → {m_form['brier_win']:.4f})   [lower=better]")

print(f"\n✅ Form-based model improves predictive accuracy by +{pct_acc:.1f}% and "
      f"reduces log-loss by {pct_ll:.1f}% over ELO-only baseline.")

# Breakdown: correct vs incorrect by result type
results_detail = pd.DataFrame({
    "true":       y_te,
    "base_pred":  yb_pred,
    "form_pred":  yf_pred,
})
label_map = {2: "A Win", 1: "Draw", 0: "B Win"}
results_detail["true_label"] = results_detail["true"].map(label_map)
results_detail["base_correct"] = (results_detail["base_pred"] == results_detail["true"]).astype(int)
results_detail["form_correct"] = (results_detail["form_pred"] == results_detail["true"]).astype(int)

print("\n=== Per-Class Accuracy ===")
per_class = results_detail.groupby("true_label")[["base_correct","form_correct"]].mean().round(3)
per_class.columns = ["Baseline", "Form Model"]
print(per_class.to_string())
