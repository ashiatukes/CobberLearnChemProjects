
from pathlib import Path
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

folder = Path(__file__).resolve().parent

# Load dataset
df = pd.read_csv(folder / "CaliforniaHousing.csv")

X = df.drop(columns=["MedHouseVal"])
y = df["MedHouseVal"]

print(df.head())
print(df.describe())

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Histograms
df.hist(figsize=(12, 10), bins=30)
plt.tight_layout()
plt.savefig(folder / "Housing_Histograms.png")
plt.close()

# Correlation heatmap
corr = df.corr()

fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)

ax.set_xticks(range(len(corr.columns)))
ax.set_yticks(range(len(corr.columns)))
ax.set_xticklabels(corr.columns, rotation=45, ha="right")
ax.set_yticklabels(corr.columns)

for i in range(len(corr.columns)):
    for j in range(len(corr.columns)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}",
                ha="center", va="center", fontsize=8)

fig.colorbar(im)
plt.title("California Housing Correlation Heatmap")
plt.tight_layout()
plt.savefig(folder / "Correlation_Heatmap.png")
plt.close()

# Regression models
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, random_state=42, n_jobs=-1
    ),
    "SVR": make_pipeline(StandardScaler(), SVR())
}

results = []
best_score = -np.inf
best_model = None
best_name = None

for name, model in models.items():

    print(f"\nTraining {name}...", flush=True)

    start = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start

    predictions = model.predict(X_test)

    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)

    results.append({
        "Model": name,
        "R2": r2,
        "MAE": mae,
        "MSE": mse,
        "Training_Time_Seconds": training_time
    })

    print(f"R2: {r2:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"MSE: {mse:.4f}")
    print(f"Training time: {training_time:.2f} seconds")

    if r2 > best_score:
        best_score = r2
        best_model = model
        best_name = name

    # Predicted vs. actual values
    plt.figure(figsize=(7, 6))
    plt.scatter(y_test, predictions, alpha=0.3)

    minimum = min(y_test.min(), predictions.min())
    maximum = max(y_test.max(), predictions.max())

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        "r--"
    )

    plt.xlabel("Actual Housing Value ($100,000)")
    plt.ylabel("Predicted Housing Value ($100,000)")
    plt.title(f"{name}: Predicted vs Actual")
    plt.tight_layout()

    filename = name.replace(" ", "_")
    plt.savefig(folder / f"{filename}_Predictions.png")
    plt.close()

    # Feature importance for tree-based models
    if hasattr(model, "feature_importances_"):

        importance = pd.Series(
            model.feature_importances_,
            index=X.columns
        ).sort_values()

        importance.plot(kind="barh", figsize=(8, 5))
        plt.title(f"{name} Feature Importance")
        plt.xlabel("Importance")
        plt.tight_layout()
        plt.savefig(folder / f"{filename}_Importance.png")
        plt.close()

# Save results
results_df = pd.DataFrame(results)
results_df.to_csv(folder / "Model_Results.csv", index=False)

print("\nFinal Model Comparison")
print(results_df.to_string(index=False))

# Compare model performance
results_df.plot(
    x="Model", y="R2", kind="bar",
    legend=False, figsize=(8, 5)
)

plt.ylabel("R² Score")
plt.title("Regression Model Comparison")
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig(folder / "Model_Comparison.png")
plt.close()

# Save best model for GUI
joblib.dump(best_model, folder / "best_housing_model.pkl")

print(f"\nBest Model: {best_name}")
print(f"Best R2: {best_score:.4f}")
print("Regression analysis completed.")
