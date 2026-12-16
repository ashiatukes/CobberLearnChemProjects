
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

output = Path(__file__).resolve().parent

# Load original and new datasets
data = pd.read_csv(output / "KernelData.csv")
new_data = pd.read_csv(output / "NewKernelData.csv")

print("Original dataset:")
print(data.head())
print("\nDataset dimensions:", data.shape)

# Define independent and dependent variables
features = ["EARitability", "aMAIZEingness"]
target = "STOCKiness"

X = data[features]
y = data[target]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Define five regression models
models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ),

    "Support Vector Regression": make_pipeline(
        StandardScaler(),
        SVR(kernel="rbf")
    ),

    "K-Nearest Neighbors": make_pipeline(
        StandardScaler(),
        KNeighborsRegressor(n_neighbors=5)
    )
}

results = []
trained_models = {}

# Train and evaluate each model
for name, model in models.items():

    start = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "R2": r2,
        "MAE": mae,
        "MSE": mse,
        "Training_Time_Seconds": training_time
    })

    trained_models[name] = model

    print("\nModel:", name)
    print("R2:", round(r2, 4))
    print("MAE:", round(mae, 4))
    print("MSE:", round(mse, 4))
    print("Training time:", round(training_time, 6))

    filename = name.replace(" ", "_")

    # Predicted versus actual plot
    plt.figure(figsize=(7, 6))

    plt.scatter(
        y_test,
        predictions,
        alpha=0.7
    )

    lower = min(y_test.min(), predictions.min())
    upper = max(y_test.max(), predictions.max())

    plt.plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
        color="red"
    )

    plt.xlabel("Actual STOCKiness")
    plt.ylabel("Predicted STOCKiness")
    plt.title(name + ": Predicted vs Actual")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output / f"{filename}_Predictions.png",
        dpi=300
    )

    plt.close()

    # Residual plot
    residuals = y_test.to_numpy() - predictions

    plt.figure(figsize=(7, 6))
    plt.scatter(predictions, residuals, alpha=0.7)
    plt.axhline(0, color="red", linestyle="--")
    plt.xlabel("Predicted STOCKiness")
    plt.ylabel("Residual")
    plt.title(name + ": Residual Plot")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output / f"{filename}_Residuals.png",
        dpi=300
    )

    plt.close()

# Save model comparison results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "R2", ascending=False
)

results_df.to_csv(
    output / "Cobberland_Model_Results.csv",
    index=False
)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

# Select best model using test R2
best_name = results_df.iloc[0]["Model"]

print("\nBest performing model:", best_name)

# Generate model comparison graph
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

for ax, metric in zip(axes, ["R2", "MAE", "MSE"]):

    ax.barh(results_df["Model"], results_df[metric])
    ax.set_title(metric)
    ax.set_xlabel(metric)
    ax.invert_yaxis()

fig.tight_layout()

fig.savefig(
    output / "Cobberland_Model_Comparison.png",
    dpi=300
)

plt.close(fig)

# Predict STOCKiness for the new kernels
new_X = new_data[features]
actual = new_data[target].to_numpy()

new_results = new_data.copy()

# Generate predictions from all five models
for name, model in trained_models.items():

    predicted = model.predict(new_X)

    relative_error = np.divide(
        np.abs(predicted - actual) * 100,
        np.abs(actual),
        out=np.full(len(actual), np.nan),
        where=actual != 0
    )

    new_results[name + "_Prediction"] = predicted

    new_results[name + "_Percent_Error"] = (
        relative_error
    )

# Save all new kernel predictions
new_results.to_csv(
    output / "New_Kernel_Predictions.csv",
    index=False
)

# Display predictions from best model
best_predictions = new_results[
    best_name + "_Prediction"
]

best_errors = new_results[
    best_name + "_Percent_Error"
]

summary = pd.DataFrame({
    "Kernel": new_data["Kernel"],
    "Actual": actual,
    "Predicted": best_predictions,
    "Relative_Percent_Error": best_errors
})

print("\nNEW KERNEL PREDICTIONS")
print(summary.round(4).to_string(index=False))

print(
    "\nMean Relative Percent Error:",
    round(best_errors.mean(), 4)
)

summary.to_csv(
    output / "Best_Model_Kernel_Predictions.csv",
    index=False
)

# Plot new kernel predictions
plt.figure(figsize=(10, 6))

plt.plot(
    new_data["Kernel"],
    actual,
    marker="o",
    label="Actual"
)

plt.plot(
    new_data["Kernel"],
    best_predictions,
    marker="s",
    label="Predicted"
)

plt.xlabel("Kernel")
plt.ylabel("STOCKiness")
plt.title("New Kernel Predictions: " + best_name)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    output / "New_Kernel_Predictions.png",
    dpi=300
)

plt.close()

# Plot relative percent errors
plt.figure(figsize=(10, 6))

plt.bar(
    new_data["Kernel"],
    best_errors
)

plt.xlabel("Kernel")
plt.ylabel("Relative Percent Error (%)")
plt.title("New Kernel Prediction Errors")
plt.tight_layout()

plt.savefig(
    output / "Relative_Percent_Errors.png",
    dpi=300
)

plt.close()

print("\nCobberland regression complete.")
print("All results saved in:", output)
