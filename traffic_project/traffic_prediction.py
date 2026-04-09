"""
=============================================================
  Traffic Volume Prediction using Data Science
  Tools  : pandas, numpy, matplotlib, seaborn, sklearn
=============================================================
"""

# ── 0. Imports ────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import warnings, os

from sklearn.preprocessing    import LabelEncoder
from sklearn.model_selection  import train_test_split
from sklearn.tree             import DecisionTreeClassifier
from sklearn.metrics          import (accuracy_score, confusion_matrix,
                                       classification_report)

warnings.filterwarnings("ignore")
np.random.seed(42)

PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

# ── 1. Generate / Load Dataset ────────────────────────────
print("\n" + "="*60)
print("  STEP 1 : Generating Dataset")
print("="*60)

n = 1200
hours   = np.random.randint(0, 24, n)
days    = np.random.choice(["Mon","Tue","Wed","Thu","Fri","Sat","Sun"], n)
weather = np.random.choice(["Clear","Rainy","Foggy","Snowy"], n,
                            p=[0.50, 0.25, 0.15, 0.10])
holiday = np.random.choice([0, 1], n, p=[0.85, 0.15])

def assign_traffic(hour, day, weather, holiday):
    score = 0
    if   7  <= hour <= 9:  score += 3
    elif 17 <= hour <= 19: score += 3
    elif 11 <= hour <= 13: score += 1
    elif 0  <= hour <= 5:  score -= 2
    if day in ["Sat","Sun"] or holiday == 1:
        score -= 2
    if   weather == "Snowy":  score -= 2
    elif weather == "Rainy":  score -= 1
    elif weather == "Foggy":  score -= 1
    if score >= 3:  return "High"
    elif score >= 1: return "Medium"
    else:            return "Low"

traffic = [assign_traffic(h, d, w, hol)
           for h, d, w, hol in zip(hours, days, weather, holiday)]

df = pd.DataFrame({
    "Hour":    hours,
    "Day":     days,
    "Weather": weather,
    "Holiday": holiday,
    "Traffic": traffic
})

df.to_csv("traffic_dataset.csv", index=False)
print(f"  Dataset shape : {df.shape}")
print(f"  Columns       : {list(df.columns)}")
print(f"\n  First 5 rows :\n{df.head()}")
print(f"\n  Traffic distribution :\n{df['Traffic'].value_counts()}")

# ── 2. Pre-processing ─────────────────────────────────────
print("\n" + "="*60)
print("  STEP 2 : Pre-processing")
print("="*60)

print(f"\n  Missing values :\n{df.isnull().sum()}")
df.fillna(df.mode().iloc[0], inplace=True)

le_day     = LabelEncoder()
le_weather = LabelEncoder()
le_traffic = LabelEncoder()

df["Day_enc"]     = le_day.fit_transform(df["Day"])
df["Weather_enc"] = le_weather.fit_transform(df["Weather"])
df["Traffic_enc"] = le_traffic.fit_transform(df["Traffic"])

print(f"\n  Day classes     : {list(le_day.classes_)}")
print(f"  Weather classes : {list(le_weather.classes_)}")
print(f"  Traffic classes : {list(le_traffic.classes_)}")

# ── 3. EDA (5 plots) ──────────────────────────────────────
print("\n" + "="*60)
print("  STEP 3 : Exploratory Data Analysis (EDA)")
print("="*60)

sns.set_style("whitegrid")
palette = {"High": "#e74c3c", "Medium": "#f39c12", "Low": "#2ecc71"}

T_SIZE = 14
T_PAD  = 15

# ── Plot 1 – Traffic count by hour ────────────────────────
fig, ax = plt.subplots(figsize=(12, 5))
hour_traffic = df.groupby(["Hour","Traffic"]).size().unstack(fill_value=0)
hour_traffic.plot(kind="bar", stacked=True,
                  color=[palette[c] for c in hour_traffic.columns],
                  ax=ax, width=0.8)
ax.set_title("Plot 1 – Traffic Volume by Hour of Day",
             fontsize=T_SIZE, fontweight="bold", loc="center", pad=T_PAD)
ax.set_xlabel("Hour (0–23)", labelpad=8)
ax.set_ylabel("Number of Records", labelpad=8)
ax.legend(title="Traffic Level")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/plot1_traffic_by_hour.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved plot1_traffic_by_hour.png")

# ── Plot 2 – Traffic distribution ─────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))
order = ["Low", "Medium", "High"]
counts = df["Traffic"].value_counts().reindex(order)
bars = ax.bar(order, counts.values,
              color=[palette[l] for l in order], edgecolor="white", width=0.5)
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 8,
            str(val), ha="center", va="bottom", fontweight="bold")
ax.set_title("Plot 2 – Traffic Level Distribution",
             fontsize=T_SIZE, fontweight="bold", loc="center", pad=T_PAD)
ax.set_xlabel("Traffic Level", labelpad=8)
ax.set_ylabel("Count", labelpad=8)
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/plot2_traffic_distribution.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved plot2_traffic_distribution.png")

# ── Plot 3 – Weather vs Traffic ───────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
weather_traffic = df.groupby(["Weather","Traffic"]).size().unstack(fill_value=0)
weather_traffic = weather_traffic[["Low","Medium","High"]]
weather_traffic.plot(kind="bar",
                     color=[palette[c] for c in ["Low","Medium","High"]],
                     ax=ax, width=0.7)
ax.set_title("Plot 3 – Weather Condition vs Traffic Volume",
             fontsize=T_SIZE, fontweight="bold", loc="center", pad=T_PAD)
ax.set_xlabel("Weather", labelpad=8)
ax.set_ylabel("Count", labelpad=8)
ax.legend(title="Traffic Level")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/plot3_weather_vs_traffic.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved plot3_weather_vs_traffic.png")

# ── Plot 4 – Correlation heatmap ──────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))
num_cols = ["Hour","Holiday","Day_enc","Weather_enc","Traffic_enc"]
corr = df[num_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.5, ax=ax, square=True)
ax.set_title("Plot 4 – Feature Correlation Heatmap",
             fontsize=T_SIZE, fontweight="bold", loc="center", pad=T_PAD)
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/plot4_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved plot4_correlation_heatmap.png")

# ── Plot 5 – Day of week vs Traffic ───────────────────────
day_order = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
fig, ax = plt.subplots(figsize=(9, 4))
day_traffic = df.groupby(["Day","Traffic"]).size().unstack(fill_value=0)
day_traffic = day_traffic.reindex(day_order)[["Low","Medium","High"]]
sns.heatmap(day_traffic.T, annot=True, fmt="d", cmap="YlOrRd",
            linewidths=0.5, ax=ax)
ax.set_title("Plot 5 – Day of Week vs Traffic Level",
             fontsize=T_SIZE, fontweight="bold", loc="center", pad=T_PAD)
ax.set_xlabel("Day", labelpad=8)
ax.set_ylabel("Traffic Level", labelpad=8)
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/plot5_day_vs_traffic.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved plot5_day_vs_traffic.png")

# ── 4. Feature Selection ──────────────────────────────────
print("\n" + "="*60)
print("  STEP 4 : Feature Selection")
print("="*60)

FEATURES = ["Hour", "Day_enc", "Weather_enc", "Holiday"]
TARGET   = "Traffic_enc"

X = df[FEATURES]
y = df[TARGET]

print(f"  Selected features : {FEATURES}")
print(f"  Target            : Traffic (encoded)")
print(f"\n  Feature stats :\n{X.describe().round(2)}")

# ── 5. Model – Decision Tree ──────────────────────────────
print("\n" + "="*60)
print("  STEP 5 : Model Training – Decision Tree")
print("="*60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

print(f"  Training samples : {len(X_train)}")
print(f"  Testing  samples : {len(X_test)}")

model = DecisionTreeClassifier(max_depth=5, random_state=42)
model.fit(X_train, y_train)
print("  Model trained successfully.")

# ── 6. Evaluation ─────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 6 : Model Evaluation")
print("="*60)

y_pred = model.predict(X_test)
acc    = accuracy_score(y_test, y_pred)
labels = le_traffic.classes_

print(f"\n  Accuracy : {acc*100:.2f}%\n")
print("  Classification Report:")
print(classification_report(y_test, y_pred, target_names=labels))

# ── Plot 6 – Confusion Matrix ─────────────────────────────
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels, yticklabels=labels, ax=ax)
ax.set_title(f"Plot 6 – Confusion Matrix  (Accuracy = {acc*100:.1f}%)",
             fontsize=T_SIZE, fontweight="bold", loc="center", pad=T_PAD)
ax.set_xlabel("Predicted", labelpad=8)
ax.set_ylabel("Actual", labelpad=8)
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/plot6_confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved plot6_confusion_matrix.png")

# ── Plot 7 – Feature Importances ─────────────────────────
importances = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(7, 4))
importances.plot(kind="barh", color="#3498db", edgecolor="white", ax=ax)
ax.set_title("Plot 7 – Feature Importances (Decision Tree)",
             fontsize=T_SIZE, fontweight="bold", loc="center", pad=T_PAD)
ax.set_xlabel("Importance Score", labelpad=8)
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/plot7_feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved plot7_feature_importance.png")

# ── 7. Sample Predictions ─────────────────────────────────
print("\n" + "="*60)
print("  STEP 7 : Sample Predictions")
print("="*60)

samples = pd.DataFrame({
    "Hour":        [8,   14,  2,   18,  10],
    "Day_enc":     [le_day.transform(["Mon"])[0],
                    le_day.transform(["Wed"])[0],
                    le_day.transform(["Sat"])[0],
                    le_day.transform(["Fri"])[0],
                    le_day.transform(["Sun"])[0]],
    "Weather_enc": [le_weather.transform(["Clear"])[0],
                    le_weather.transform(["Rainy"])[0],
                    le_weather.transform(["Clear"])[0],
                    le_weather.transform(["Foggy"])[0],
                    le_weather.transform(["Snowy"])[0]],
    "Holiday":     [0, 0, 1, 0, 1]
})

preds = le_traffic.inverse_transform(model.predict(samples))
samples["Predicted_Traffic"] = preds
samples["Day"]     = le_day.inverse_transform(samples["Day_enc"])
samples["Weather"] = le_weather.inverse_transform(samples["Weather_enc"])
display_cols = ["Hour","Day","Weather","Holiday","Predicted_Traffic"]
print(f"\n{samples[display_cols].to_string(index=False)}")

print("\n" + "="*60)
print("  PROJECT COMPLETE – All plots saved in /plots/")
print("="*60)
