
"""
Step 7a: Team Form Sub-Scores — Grouped Bar Chart

Shows attack / midfield / defense scores for all 16 nations,
sorted by overall form score descending.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

# ── Zerve design system ───────────────────────────────────────────────────────
BG       = "#1D1D20"
TEXT_PRI = "#fbfbff"
TEXT_SEC = "#909094"
BLUE     = "#A1C9F4"
ORANGE   = "#FFB482"
GREEN    = "#8DE5A1"
CORAL    = "#FF9F9B"
LAVENDER = "#D0BBFF"
GOLD     = "#ffd400"

# ── Data ─────────────────────────────────────────────────────────────────────
_plot_df = team_form_df.sort_values("overall_form_score", ascending=True).copy()
teams_sorted   = _plot_df["team_name"].tolist()
atk_vals       = _plot_df["attack_score"].tolist()
mid_vals       = _plot_df["midfield_score"].tolist()
def_vals       = _plot_df["defense_score"].tolist()
overall_vals   = _plot_df["overall_form_score"].tolist()
n = len(teams_sorted)

y     = np.arange(n)
h     = 0.22
fig_form, ax = plt.subplots(figsize=(13, 8))
fig_form.patch.set_facecolor(BG)
ax.set_facecolor(BG)

bars_a = ax.barh(y + h,   atk_vals, h, color=CORAL,    label="Attack",   alpha=0.9)
bars_m = ax.barh(y,       mid_vals, h, color=BLUE,     label="Midfield", alpha=0.9)
bars_d = ax.barh(y - h,   def_vals, h, color=GREEN,    label="Defense",  alpha=0.9)

# Overall form score marker
ax.scatter(overall_vals, y, color=GOLD, s=60, zorder=5, label="Overall Form", marker="D")

# Labels
ax.set_yticks(y)
ax.set_yticklabels(teams_sorted, color=TEXT_PRI, fontsize=10)
ax.set_xlabel("Score (0–100)", color=TEXT_SEC, fontsize=11)
ax.set_title("World Cup 2026 — Team Form Scores\n(2024–25 Club Season)", 
             color=TEXT_PRI, fontsize=14, fontweight="bold", pad=14)
ax.set_xlim(0, 115)

# Grid
ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(20))
ax.set_xticks([0, 20, 40, 60, 80, 100])
ax.set_xticklabels(["0", "20", "40", "60", "80", "100"], color=TEXT_SEC, fontsize=9)
ax.grid(axis="x", color="#333338", linewidth=0.8, linestyle="--")
ax.set_axisbelow(True)

for spine in ax.spines.values():
    spine.set_visible(False)
ax.tick_params(colors=TEXT_SEC, length=0)

legend = ax.legend(
    loc="lower right", fontsize=10,
    facecolor="#28282e", edgecolor="#444", labelcolor=TEXT_PRI
)
fig_form.tight_layout()
