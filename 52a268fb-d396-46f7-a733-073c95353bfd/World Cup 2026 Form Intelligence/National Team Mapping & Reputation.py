
"""
Step 2: National Team Mapping & Reputation Baseline

FIFA rankings (March 2025) + ELO ratings (worldfootballelo.com approx.)
These serve as the "reputation" signal we compare form against.
"""

import pandas as pd

# ── Roster: pulled directly from player_stats_df ─────────────────────────────
roster_df = player_stats_df[["player", "nationality", "pos", "squad", "minutes"]].copy()
roster_df.columns = ["player", "national_team", "position", "club", "club_minutes"]
roster_df = roster_df.sort_values(["national_team", "club_minutes"], ascending=[True, False])

# ── Team Reputation: FIFA rank + ELO rating ───────────────────────────────────
# FIFA ranking (March 2025): https://www.fifa.com/fifa-world-ranking
# ELO ratings: approximate from worldfootballelo.com / public data
_reputation = {
    #  code    full_name             FIFA_rank  ELO     confederation
    "ARG": ("Argentina",              1,       2083,   "CONMEBOL"),
    "FRA": ("France",                 2,       2006,   "UEFA"),
    "ENG": ("England",                3,       1989,   "UEFA"),
    "BRA": ("Brazil",                 4,       1972,   "CONMEBOL"),
    "BEL": ("Belgium",                5,       1940,   "UEFA"),  # not in our dataset — included for ELO reference
    "POR": ("Portugal",               6,       1935,   "UEFA"),
    "NED": ("Netherlands",            7,       1924,   "UEFA"),
    "ESP": ("Spain",                  8,       1918,   "UEFA"),
    "GER": ("Germany",                16,      1874,   "UEFA"),
    "ITA": ("Italy",                  9,       1910,   "UEFA"),
    "CRO": ("Croatia",                10,      1876,   "UEFA"),
    "COL": ("Colombia",               11,      1850,   "CONMEBOL"),
    "MAR": ("Morocco",                14,      1804,   "CAF"),
    "USA": ("United States",          13,      1755,   "CONCACAF"),
    "SEN": ("Senegal",                19,      1782,   "CAF"),
    "JPN": ("Japan",                  18,      1799,   "AFC"),
    "MEX": ("Mexico",                 15,      1788,   "CONCACAF"),
}

team_reputation_df = pd.DataFrame.from_dict(
    _reputation, orient="index",
    columns=["team_name", "fifa_rank", "elo_rating", "confederation"]
)
team_reputation_df.index.name = "team_code"
team_reputation_df = team_reputation_df.reset_index()

# Normalise ELO to 0-100 scale for comparison with form score
_elo_min, _elo_max = team_reputation_df["elo_rating"].min(), team_reputation_df["elo_rating"].max()
team_reputation_df["elo_norm"] = (
    (team_reputation_df["elo_rating"] - _elo_min) / (_elo_max - _elo_min) * 100
).round(1)

# Normalise FIFA rank → score (lower rank = better → invert)
_rank_max = team_reputation_df["fifa_rank"].max()
team_reputation_df["fifa_score"] = (
    (1 - (team_reputation_df["fifa_rank"] - 1) / (_rank_max - 1)) * 100
).round(1)

# Composite reputation score (blend ELO + FIFA rank score)
team_reputation_df["reputation_score"] = (
    0.6 * team_reputation_df["elo_norm"] + 0.4 * team_reputation_df["fifa_score"]
).round(1)

# Filter to teams in our dataset
_teams_in_data = player_stats_df["nationality"].unique()
team_reputation_df = team_reputation_df[team_reputation_df["team_code"].isin(_teams_in_data)].reset_index(drop=True)

print("=== Team Reputation Baseline ===")
print(team_reputation_df.sort_values("reputation_score", ascending=False)
      .to_string(index=False))

print(f"\n=== Roster Summary ===")
print(f"Total players: {len(roster_df)}")
print(f"Teams: {roster_df['national_team'].nunique()}")
print("\nPlayers per team:")
print(roster_df.groupby("national_team")["player"].count().sort_values(ascending=False).to_string())
