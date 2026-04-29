
"""
Step 7c: Feature Importance Chart
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BG       = "#1D1D20"
TEXT_PRI = "#fbfbff"
TEXT_SEC = "#909094"
BLUE     = "#A1C9F4"
ORANGE   = "#FFB482"
GOLD     = "#ffd400"
GREEN    = "#8DE5A1"

# ── Feature importance chart ──────────────────────────────────────────────────
feat_labels = {
    "d_elo":       "ELO Reputation Gap",
    "d_attack":    "Attack Form Gap",
    "d_form":      "Overall Form Gap",
    "d_defense":   "Defense Form Gap",
    "home":        "Home Advantage",
    "d_midfield":  "Midfield Form Gap",
}

fi_df = feat_importance.copy()
fi_df["label"] = fi_df["feature"].map(feat_labels)
fi_df = fi_df.sort_values("coef_win")
_labels = fi_df["label"].tolist()
_coefs  = fi_df["coef_win"].tolist()

fig_importance, ax = plt.subplots(figsize=(9, 5))
fig_importance.patch.set_facecolor(BG)
ax.set_facecolor(BG)

bar_colors = [ORANGE if v < 0 else BLUE for v in _coefs]
bars = ax.barh(_labels, _coefs, color=bar_colors, alpha=0.9, height=0.6)

# Value labels
for bar, val in zip(bars, _coefs):
    x_pos = val + 0.03 if val >= 0 else val - 0.03
    ha = "left" if val >= 0 else "right"
    ax.text(x_pos, bar.get_y() + bar.get_height()/2,
            f"{val:+.3f}", va="center", ha=ha, color=TEXT_PRI, fontsize=9)

ax.axvline(0, color=TEXT_SEC, linewidth=1.0, linestyle="-")
ax.set_xlabel("Coefficient (Win class, standardised)", color=TEXT_SEC, fontsize=11)
ax.set_title("Model Feature Importance — What Predicts a Win?",
             color=TEXT_PRI, fontsize=13, fontweight="bold", pad=12)

ax.set_xlim(-0.5, 3.5)
_xtick_vals = [-0.5, 0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
ax.set_xticks(_xtick_vals)
ax.set_xticklabels([str(v) for v in _xtick_vals], color=TEXT_SEC, fontsize=9)
ax.set_yticklabels(_labels, color=TEXT_PRI, fontsize=10)
ax.grid(axis="x", color="#333338", linewidth=0.7, linestyle="--")
ax.set_axisbelow(True)
for spine in ax.spines.values():
    spine.set_visible(False)
ax.tick_params(colors=TEXT_SEC, length=0)

fig_importance.tight_layout()
