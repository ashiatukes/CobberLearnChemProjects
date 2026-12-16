
import tkinter as tk
from tkinter import messagebox
from pathlib import Path
import pandas as pd
import joblib

folder = Path(__file__).resolve().parent

model = joblib.load(folder / "best_housing_model.pkl")

features = {
    "MedInc": ("Median Income ($10,000)", 4.0),
    "HouseAge": ("House Age (Years)", 25),
    "AveRooms": ("Average Rooms", 5),
    "AveBedrms": ("Average Bedrooms", 1),
    "Population": ("Population", 1000),
    "AveOccup": ("Average Occupancy", 3),
    "Latitude": ("Latitude", 34.05),
    "Longitude": ("Longitude", -118.25)
}

root = tk.Tk()
root.title("California Housing Price Predictor")
root.geometry("520x580")

tk.Label(
    root,
    text="California Housing Price Predictor",
    font=("Arial", 18, "bold")
).pack(pady=15)

entries = {}

for feature, (label, default) in features.items():

    frame = tk.Frame(root)
    frame.pack(pady=5)

    tk.Label(
        frame, text=label,
        width=25, anchor="w"
    ).pack(side="left")

    entry = tk.Entry(frame, width=15)
    entry.insert(0, str(default))
    entry.pack(side="left")

    entries[feature] = entry


def predict_price():

    try:
        values = {
            feature: [float(entries[feature].get())]
            for feature in features
        }

        input_data = pd.DataFrame(values)

        prediction = model.predict(input_data)[0]
        price = prediction * 100000

        result_label.config(
            text=f"Estimated Median Value: ${price:,.2f}"
        )

    except ValueError:
        messagebox.showerror(
            "Invalid Input",
            "Please enter valid numerical values."
        )


tk.Button(
    root,
    text="Predict Housing Price",
    command=predict_price
).pack(pady=20)

result_label = tk.Label(
    root,
    text="Estimated Median Value: --",
    font=("Arial", 15, "bold")
)

result_label.pack(pady=10)

root.mainloop()

