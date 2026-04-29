
"""
Step 7b: Form vs Reputation Scatter — Over/Under-Rated Analysis
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BG       = "#1D1D20"
TEXT_PRI = "#fbfbff"
TEXT_SEC = "#909094"
GREEN    = "#8DE5A1"
CORAL    = "#FF9F9B"
LAVENDER = "#D0BBFF"
GOLD     = "#ffd400"

_df = team_form_df.copy()

fig_scatter, ax = plt.subplots(figsize=(11, 8))
fig_scatter.patch.set_facecolor(BG)
ax.set_facecolor(BG)

# Colour by status
colors = []
for _, row in _df.iterrows():
    gap = row["form_vs_reputation"]
    if gap > 15:   colors.append(GREEN)   # Underrated
    elif gap < -15: colors.append(CORAL)   # Overrated
    else:           colors.append(LAVENDER)  # Aligned

ax.scatter(_df["reputation_score"], _df["overall_form_score"],
           c=colors, s=160, zorder=5, edgecolors="#555", linewidths=0.8)

# Diagonal y=x reference line
_lim = [0, 105]
ax.plot(_lim, _lim, color="#555566", linestyle="--", linewidth=1.2, alpha=0.7, zorder=1)
ax.fill_between(_lim, _lim, 105, alpha=0.06, color=GREEN)   # Above line = underrated zone
ax.fill_between(_lim, 0, _lim,  alpha=0.06, color=CORAL)    # Below line = overrated zone

# Team labels
_offsets = {"ARG": (2, -4), "FRA": (2, -4), "ENG": (2, -4),
            "BRA": (-12, 3), "ESP": (2, 1), "GER": (2, 1)}
for _, row in _df.iterrows():
    ox, oy = _offsets.get(row["team_code"], (2, 2))
    ax.annotate(row["team_name"],
                xy=(row["reputation_score"], row["overall_form_score"]),
                xytext=(row["reputation_score"] + ox, row["overall_form_score"] + oy),
                color=TEXT_PRI, fontsize=8.5, ha="left")

# Quadrant labels
ax.text(80, 90, "UNDERRATED\n(high form, low rep)", color=GREEN, fontsize=9.5,
        ha="center", style="italic", alpha=0.8)
ax.text(78, 10, "OVERRATED\n(low form, high rep)", color=CORAL, fontsize=9.5,
        ha="center", style="italic", alpha=0.8)

ax.set_xlabel("Reputation Score (FIFA rank + ELO, 0–100)", color=TEXT_SEC, fontsize=11)
ax.set_ylabel("Current Form Score (Club stats 2024–25, 0–100)", color=TEXT_SEC, fontsize=11)
ax.set_title("Form vs Reputation — Who's Over/Under-Rated for WC 2026?",
             color=TEXT_PRI, fontsize=13, fontweight="bold", pad=14)

ax.set_xlim(-5, 108); ax.set_ylim(-5, 100)
ax.set_xticks([0, 20, 40, 60, 80, 100])
ax.set_xticklabels(["0","20","40","60","80","100"], color=TEXT_SEC, fontsize=9)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.set_yticklabels(["0","20","40","60","80","100"], color=TEXT_SEC, fontsize=9)
ax.grid(color="#333338", linewidth=0.7, linestyle="--", alpha=0.7)
ax.set_axisbelow(True)
for spine in ax.spines.values():
    spine.set_visible(False)
ax.tick_params(colors=TEXT_SEC, length=0)

# Legend
import matplotlib.patches as mpatches
legend_handles = [
    mpatches.Patch(color=GREEN,    label="Underrated (form > rep)"),
    mpatches.Patch(color=CORAL,    label="Overrated (rep > form)"),
    mpatches.Patch(color=LAVENDER, label="Aligned"),
]
ax.legend(handles=legend_handles, loc="upper left", fontsize=9.5,
          facecolor="#28282e", edgecolor="#444", labelcolor=TEXT_PRI)

fig_scatter.tight_layout()
