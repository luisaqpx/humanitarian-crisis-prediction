
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Load experimental results
results = pd.read_csv("results/multi_month/adaptive_results.csv")
monthly = pd.read_csv("results/multi_month/monthly_results.csv")
df = pd.read_csv("data/processed/prediction_dataset.csv")

# Create folder for final figures
output_path = Path("results/final_figures")
output_path.mkdir(parents=True, exist_ok=True)

# Colors used in the figures
colors = ["#2878B5", "#E69F45", "#459B76"]

# 1. Target severity distribution
severity_counts = df["target_severity"].value_counts()
severity_counts = severity_counts.reindex(range(1, 6), fill_value=0)

labels = ["Very Low", "Low", "Medium", "High", "Very High"]

plt.figure(figsize=(9, 5))

bars = plt.bar(labels, severity_counts, color=colors[0])

plt.bar_label(bars, padding=4)
plt.title("Target Severity Distribution")
plt.xlabel("Severity Category")
plt.ylabel("Number of Observations")
plt.ylim(0, severity_counts.max() * 1.15)
plt.grid(axis="y", alpha=0.2)

plt.tight_layout()
plt.savefig(output_path / "severity_distribution.png", dpi=300)
plt.close()


# 2. Compare model performance
ax = results.set_index("Model").plot(
    kind="bar",
    figsize=(12, 6),
    color=colors,
    width=0.75
)

# Display the metric values
for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", fontsize=8, padding=3)

plt.title("Multi-Month Model Performance Comparison")
plt.ylabel("Performance Score")
plt.xlabel("")
plt.ylim(0, 1.10)
plt.xticks(rotation=20, ha="right")
plt.legend(loc="lower right")
plt.grid(axis="y", alpha=0.2)

plt.tight_layout()
plt.savefig(output_path / "model_comparison.png", dpi=300)
plt.close()


# 3. Compare contextual bandit model selection
models = ["Decision Tree", "Random Forest", "MLP"]

# Selection counts from both experiments
initial_counts = np.array([96, 3, 1])
multi_counts = np.array([73, 110, 99])

# Convert counts to percentages
initial_pct = initial_counts / initial_counts.sum() * 100
multi_pct = multi_counts / multi_counts.sum() * 100

x = np.arange(len(models))
width = 0.35

plt.figure(figsize=(9, 5))

bars1 = plt.bar(
    x - width / 2, initial_pct, width,
    label="Initial Evaluation (n=100)",
    color=colors[0]
)

bars2 = plt.bar(
    x + width / 2, multi_pct, width,
    label="Multi-Month Evaluation (n=282)",
    color=colors[1]
)

plt.bar_label(bars1, fmt="%.1f%%", padding=3)
plt.bar_label(bars2, fmt="%.1f%%", padding=3)

plt.xticks(x, models)
plt.title("Contextual Bandit Model Selection")
plt.ylabel("Model Selection (%)")
plt.xlabel("Machine Learning Model")
plt.ylim(0, 115)
plt.legend()
plt.grid(axis="y", alpha=0.2)

plt.tight_layout()
plt.savefig(output_path / "model_selection_comparison.png", dpi=300)
plt.close()


# 4. Performance on observations that changed severity
methods = [
    "Persistence",
    "Best Fixed Model",
    "Adaptive Model",
    "Adaptive with Retraining"
]

# Correct predictions from the multi-month experiment
correct_predictions = [0, 1, 1, 1]
total_changed = 13

plt.figure(figsize=(10, 5))

bars = plt.bar(
    methods,
    correct_predictions,
    color=colors[0]
)

# Display correct predictions and percentages
for bar, count in zip(bars, correct_predictions):
    percentage = count / total_changed * 100

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        count + 0.2,
        f"{count}/13 ({percentage:.2f}%)",
        ha="center"
    )

plt.title("Prediction Performance on Severity Changes")
plt.ylabel("Number of Correct Predictions")
plt.ylim(0, total_changed)
plt.xticks(rotation=15, ha="right")
plt.grid(axis="y", alpha=0.2)

plt.tight_layout()
plt.savefig(output_path / "severity_change_performance.png", dpi=300)
plt.close()


# 5. Monthly adaptive model performance
plt.figure(figsize=(9, 5))

metrics = ["Accuracy", "Macro F1", "Average Reward"]

for metric, color in zip(metrics, colors):
    plt.plot(
        monthly["Month"],
        monthly[metric],
        marker="o",
        color=color,
        label=metric
    )

plt.title("Adaptive Model Performance Over Time")
plt.xlabel("Testing Month")
plt.ylabel("Performance Score")
plt.ylim(0.90, 1.01)
plt.legend(loc="lower right")
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(output_path / "monthly_performance.png", dpi=300)
plt.close()

print("Final figures saved successfully.")
