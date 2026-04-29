# ⚽ World Cup 2026 Form Intelligence Engine

> Predict World Cup matches using **real player form**, not outdated national team reputation.

🌐 **Live App:** [https://wc.hub.zerve.cloud/](https://wc.hub.zerve.cloud/)
📦 **Built with:** Zerve + Streamlit + Python

---

## 🧠 The Idea

Most match prediction systems rely on:

* FIFA rankings
* Historical national team performance

These are often **slow to reflect reality**.

This project answers a better question:

> **Does current club-level player form predict match outcomes better than reputation?**

---

## 🚀 What This App Does

### 🔮 Match Prediction

* Select two national teams
* Get:

  * Win probability
  * Team Form Scores
  * Position-level breakdowns

---

### 🧪 Explainable AI (Key Feature)

Every prediction includes:

* Top contributing factors
* Clear reasoning (not a black box)

Example:

> “France favored due to stronger midfield form and consistent defensive performances”

---

### 📊 Team Form Score (0–100)

Each team is evaluated based on:

* Real player performance (recent club matches)
* Weighted by:

  * Minutes played
  * Expected starting XI

Breakdown:

* ⚔️ Attack
* 🎯 Midfield
* 🛡️ Defense

---

### 📉 Overrated vs Underrated Teams

We compare:

* **Reputation (ELO / rankings)**
  vs
* **Actual player form**

Output:

* 📉 Overrated teams (high reputation, poor form)
* 📈 Underrated teams (low reputation, strong form)

---

### 🔬 (Optional) What-if Analysis

Simulate:

* Removing key players
* Impact on match outcomes

---

## 🏗️ How It Works

### 1. Data Pipeline

* Player stats (FBref-style data)
* National team mapping
* Optional reputation baseline (ELO/FIFA)

---

### 2. Feature Engineering

* Aggregate player stats → team-level features
* Weight by:

  * Recent minutes
  * Positional roles

---

### 3. Model

* Simple, interpretable approach:

  * Logistic Regression / ELO hybrid

Inputs:

* Team A vs Team B features

Outputs:

* Win probability

---

### 4. Insight Layer (the real value)

* Feature contribution analysis
* Natural language explanations
* Team-level narratives

---

### 5. UI

* Built with **Streamlit**
* Fully interactive:

  * Team selection
  * Instant predictions
  * Visual comparisons

---

## 🧪 Key Insight

> **Current player form is a stronger predictor than national team reputation.**

This challenges how fans, analysts, and bettors evaluate matches.

---

## ⚙️ Tech Stack

* Python
* pandas / numpy
* scikit-learn
* Streamlit
* Zerve (agentic data workflows & deployment)

---

## 📦 Run Locally

```bash
git clone https://github.com/lassestilvang/zerve-world-cup-2026.git
cd zerve-world-cup-2026

pip install -r requirements.txt
streamlit run app.py
```

---

## 🏁 Hackathon Context

Built for **Zerve Hackathon**
Focus:

* End-to-end data workflow
* Explainable AI
* Decision-focused insights

---

## 🎯 Future Improvements

* Real-time data ingestion
* Better starting XI prediction
* More advanced models (while preserving explainability)
* Live tournament simulation

---

## 🤝 Contributing

PRs welcome — especially around:

* Data quality improvements
* UI polish
* Additional insights

---

## 📜 License

MIT

---

## 💡 Final Thought

> Stop predicting teams.
> Start analyzing players.
