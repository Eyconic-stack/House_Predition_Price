import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from flask import Flask, request, jsonify

# -------------------
# FLASK APP
# -------------------
app = Flask(__name__)

# -------------------
# DATA
# -------------------
size = np.array([
    500, 700, 900, 1000, 1200,
    1300, 1500, 1600, 1700, 1800,
    1900, 2000, 2100, 2200, 2300,
    2400, 2500, 800, 1100, 1400
])

no_of_rooms = np.array([
    1, 1, 2, 2, 2,
    3, 3, 3, 3, 4,
    4, 4, 4, 5, 5,
    5, 5, 2, 2, 3
])

Location = np.array([
    "Suburb", "Suburb", "Main City", "Suburb", "Main City",
    "Main City", "Main City", "Suburb", "Main City", "Suburb",
    "Main City", "Luxury Area", "Suburb", "Luxury Area", "Luxury Area",
    "Luxury Area", "Luxury Area", "Suburb", "Main City", "Suburb"
])

Garage = np.array([
    0, 0, 1, 1, 1,
    1, 1, 2, 1, 2,
    2, 2, 2, 2, 2,
    2, 2, 1, 1, 1
])

House_Age = np.array([
    5, 6, 5, 4, 4,
    3, 3, 2, 3, 2,
    2, 1, 3, 1, 2,
    1, 1, 4, 3, 2
])

Swimming_Pool = np.array([
    "No", "No", "No", "No", "Yes",
    "Yes", "No", "Yes", "Yes", "Yes",
    "Yes", "Yes", "No", "Yes", "Yes",
    "Yes", "Yes", "No", "No", "Yes"
])

Price = np.array([
    5000, 6500, 9000, 11000, 15000,
    18000, 20000, 22000, 24000, 26000,
    28000, 32000, 27000, 35000, 36000,
    38000, 40000, 12000, 14000, 20000
])

data = {
    "Size": size,
    "No of rooms": no_of_rooms,
    "Location": Location,
    "Garage": Garage,
    "House Age": House_Age,
    "Price": Price,
    "Swimming Pool": Swimming_Pool
}

df = pd.DataFrame(data)

# -------------------
# FEATURE ENGINEERING
# -------------------

df["Swimming Pool"] = df["Swimming Pool"].map({
    "Yes": 1,
    "No": 0
})

df["Size per room"] = df["Size"] / df["No of rooms"]

df["Luxury"] = (
    (df["Location"] == "Luxury Area") &
    (df["Garage"] >= 2) &
    (df["Swimming Pool"] == 1) &
    (df["House Age"] <= 3)
).astype(int)

# One-hot encoding
df = pd.get_dummies(df, columns=["Location"], drop_first=True)

# -------------------
# MODEL TRAINING
# -------------------

X = df.drop("Price", axis=1)
y = df["Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

score = model.score(X_test, y_test) * 100
print("Model Score:", score)

# -------------------
# HOME ROUTE
# -------------------

@app.route("/")
def home():
    return "House Price Prediction API is running!"

# -------------------
# PREDICTION ROUTE
# -------------------

@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    location = data["Location"]

    new_house = pd.DataFrame([{
        "Size": data["Size"],
        "No of rooms": data["No of rooms"],
        "Garage": data["Garage"],
        "House Age": data["House Age"],
        "Swimming Pool": 1 if data["Swimming Pool"] == "Yes" else 0,
        "Size per room": data["Size"] / data["No of rooms"],
        "Luxury": 1 if (
            location == "Luxury Area" and
            data["Garage"] >= 2 and
            data["Swimming Pool"] == "Yes" and
            data["House Age"] <= 3
        ) else 0,
        "Location": location
    }])

    # One-hot encode prediction data
    new_house = pd.get_dummies(
        new_house,
        columns=["Location"],
        drop_first=True
    )

    # Match training columns
    new_house = new_house.reindex(
        columns=X.columns,
        fill_value=0
    )

    # Predict
    prediction = model.predict(new_house)

    return jsonify({
        "Predicted Price": round(float(prediction[0]), 2)
    })

# RUN APP

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)