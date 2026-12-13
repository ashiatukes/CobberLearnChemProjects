
import pandas as pd

# Create the chemistry dataset
data = {
    "Compound": [
        "Methane", "Water", "Propane", "Ethanol",
        "Formic Acid", "Acetic Acid", "Butane",
        "Acetone", "Benzene", "Toluene", "Octane"
    ],
    "MW": [16, 18, 44, 46, 46, 60, 58, 58, 78, 92, 114],
    "BoilingPoint": [
        -161, 100, -42, 78, 101, 118,
        -1, 56, 80, 111, 125
    ]
}

df = pd.DataFrame(data)

# Define input and target variables
X = df[["MW"]]
y = df["BoilingPoint"]

print(df)

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
from pathlib import Path

output_dir = Path(__file__).resolve().parent

# Train the linear regression model
linear_model = LinearRegression()
linear_model.fit(X, y)

# Generate predictions
linear_predictions = linear_model.predict(X)

# Calculate performance metrics
print("\nLinear Regression Results")
print("MAE:", mean_absolute_error(y, linear_predictions))
print("MSE:", mean_squared_error(y, linear_predictions))
print("R²:", r2_score(y, linear_predictions))

# Plot actual data and regression line
plt.figure(figsize=(8, 6))
plt.scatter(X["MW"], y, color="blue", label="Actual Data")
plt.plot(X["MW"], linear_predictions, color="red",
         label="Linear Regression")
plt.xlabel("Molecular Weight (g/mol)")
plt.ylabel("Boiling Point (°C)")
plt.title("Linear Regression: Boiling Point Prediction")
plt.legend()
plt.tight_layout()
plt.savefig(output_dir / "Linear_Regression_Fit.png", dpi=300)
plt.show()

# Calculate and plot residuals
residuals = y - linear_predictions

plt.figure(figsize=(8, 6))
plt.scatter(X["MW"], residuals, color="purple")
plt.axhline(0, color="black", linestyle="--")
plt.xlabel("Molecular Weight (g/mol)")
plt.ylabel("Residual (°C)")
plt.title("Linear Regression Residuals")
plt.tight_layout()
plt.savefig(output_dir / "Linear_Regression_Residuals.png", dpi=300)
plt.show()

from sklearn.neural_network import MLPRegressor

# Build the artificial neural network
nn_model = MLPRegressor(
    hidden_layer_sizes=(10, 10),
    activation="relu",
    max_iter=5000,
    random_state=42,
    early_stopping=False,
    tol=0.0,
    n_iter_no_change=5000
)

# Train the neural network
nn_model.fit(X, y)

# Generate predictions
nn_predictions = nn_model.predict(X)

# Calculate performance metrics
print("\nNeural Network Results")
print("MAE:", mean_absolute_error(y, nn_predictions))
print("MSE:", mean_squared_error(y, nn_predictions))
print("R²:", r2_score(y, nn_predictions))
print("Training epochs:", nn_model.n_iter_)

# Plot neural network training loss
plt.figure(figsize=(8, 6))
plt.plot(nn_model.loss_curve_, color="teal")
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("Neural Network Training Progress")
plt.tight_layout()
plt.savefig(output_dir / "Neural_Network_Training_Loss.png", dpi=300)
plt.show()
# Step 4: Predict boiling point of an unseen compound

from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
import matplotlib.pyplot as plt

# Remove butane from training data
training_data = df[df["Compound"] != "Butane"]

X_train = training_data[["MW"]]
y_train = training_data["BoilingPoint"]

X_test = df.loc[df["Compound"] == "Butane", ["MW"]]
actual_bp = -1

# Retrain linear regression
linear_test = LinearRegression()
linear_test.fit(X_train, y_train)

# Retrain neural network
nn_test = MLPRegressor(
    hidden_layer_sizes=(10, 10),
    activation="relu",
    max_iter=5000,
    random_state=42,
    tol=0,
    n_iter_no_change=5001
)

nn_test.fit(X_train, y_train)

# Generate predictions
linear_prediction = linear_test.predict(X_test)[0]
nn_prediction = nn_test.predict(X_test)[0]

print("\nButane Prediction Results")
print("Actual boiling point:", actual_bp)
print("Linear regression prediction:", linear_prediction)
print("Neural network prediction:", nn_prediction)

print("Linear regression absolute error:",
      abs(linear_prediction - actual_bp))

print("Neural network absolute error:",
      abs(nn_prediction - actual_bp))

# Visualize prediction comparison
plt.figure(figsize=(8, 6))

plt.bar(
    ["Actual", "Linear Regression", "Neural Network"],
    [actual_bp, linear_prediction, nn_prediction],
    color=["gray", "blue", "green"]
)

plt.ylabel("Boiling Point (°C)")
plt.title("Butane Boiling Point Prediction")
plt.tight_layout()
plt.savefig("Butane_Prediction_Comparison.png", dpi=300)
plt.show()
# Step 5: Compare both models

import numpy as np

X = df[["MW"]]
y = df["BoilingPoint"]

# Train both models on the full dataset
linear_comparison = LinearRegression()
linear_comparison.fit(X, y)

nn_comparison = MLPRegressor(
    hidden_layer_sizes=(10, 10),
    activation="relu",
    max_iter=5000,
    random_state=42,
    tol=0,
    n_iter_no_change=5001
)

nn_comparison.fit(X, y)

# Generate smooth prediction curves
import pandas as pd

X_range = pd.DataFrame({
    "MW": np.linspace(16, 114, 300)
})

plt.figure(figsize=(9, 6))

plt.scatter(X["MW"], y, color="blue",
            label="Actual Data")

plt.plot(X_range["MW"],
         linear_comparison.predict(X_range),
         color="red", label="Linear Regression")

plt.plot(X_range["MW"],
         nn_comparison.predict(X_range),
         color="green", label="Neural Network")

plt.xlabel("Molecular Weight (g/mol)")
plt.ylabel("Boiling Point (°C)")
plt.title("Linear Regression vs Neural Network")
plt.legend()
plt.tight_layout()
plt.savefig("Model_Comparison.png", dpi=300)
plt.show()

# ReLU activation function
relu_input = X["MW"].to_numpy()
relu_output = np.maximum(0, relu_input)

plt.figure(figsize=(8, 5))
plt.plot(relu_input[np.argsort(relu_input)],
         relu_output[np.argsort(relu_input)],
         color="purple", marker="o")

plt.xlabel("Input")
plt.ylabel("ReLU Output")
plt.title("ReLU Activation Function")
plt.grid(True)
plt.tight_layout()
plt.savefig("ReLU_Activation.png", dpi=300)
plt.show()


# Step 6: Compare neural network architectures

architectures = [(5,), (10,), (10, 10), (20, 20)]

architecture_results = []

for architecture in architectures:

    model = MLPRegressor(
        hidden_layer_sizes=architecture,
        activation="relu",
        max_iter=5000,
        random_state=42,
        tol=0,
        n_iter_no_change=5001
    )

    model.fit(X, y)
    predictions = model.predict(X)

    mae = mean_absolute_error(y, predictions)
    mse = mean_squared_error(y, predictions)
    r2 = r2_score(y, predictions)

    architecture_results.append({
        "Architecture": str(architecture),
        "MAE": mae,
        "MSE": mse,
        "R2": r2
    })

architecture_df = pd.DataFrame(architecture_results)

print("\nNeural Network Architecture Comparison")
print(architecture_df.to_string(index=False))

# Graph architecture performance

plt.figure(figsize=(8, 5))

plt.bar(
    architecture_df["Architecture"],
    architecture_df["MAE"],
    color="teal"
)

plt.xlabel("Hidden Layer Architecture")
plt.ylabel("Mean Absolute Error (°C)")
plt.title("Neural Network Architecture Comparison")
plt.tight_layout()
plt.savefig("Architecture_Comparison.png", dpi=300)
plt.show()
# Step 7: Final model performance comparison

final_results = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "ANN (10, 10)",
        "ANN (20, 20)"
    ],
    "MAE": [
        53.671209540034084,
        architecture_df.loc[2, "MAE"],
        architecture_df.loc[3, "MAE"]
    ],
    "MSE": [
        4787.6376180888965,
        architecture_df.loc[2, "MSE"],
        architecture_df.loc[3, "MSE"]
    ],
    "R2": [
        0.31028815558021283,
        architecture_df.loc[2, "R2"],
        architecture_df.loc[3, "R2"]
    ]
})

print("\nFinal Model Comparison")
print(final_results.to_string(index=False))

final_results.to_csv(
    "Final_Model_Results.csv", index=False
)

plt.figure(figsize=(9, 5))
plt.bar(
    final_results["Model"],
    final_results["MAE"],
    color=["blue", "orange", "green"]
)

plt.ylabel("Mean Absolute Error (°C)")
plt.title("Final Boiling Point Model Comparison")
plt.tight_layout()
plt.savefig("Final_Model_Comparison.png", dpi=300)
plt.show()