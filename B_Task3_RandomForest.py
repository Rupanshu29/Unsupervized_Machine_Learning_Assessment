# Section B - Task 3: Order Cancellation Classifier with Evaluation
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# Reproducible sample data: 200 orders, with 20% cancellations.
rng = np.random.default_rng(42)
n = 200

df = pd.DataFrame({
    "order_value": rng.uniform(100, 1200, n).round(2),
    "delivery_distance_km": rng.uniform(1, 18, n).round(2),
    "hour_of_day": rng.integers(0, 24, n),
    "restaurant_rating": rng.uniform(2.5, 5.0, n).round(2)
})

# Create a target with exactly 40 cancelled orders (20%).
# Risk score adds realistic patterns to the sample.
risk_score = (
    (df["delivery_distance_km"] > 12).astype(int) * 2
    + (df["hour_of_day"].between(20, 23)).astype(int)
    + (df["restaurant_rating"] < 3.5).astype(int) * 2
    + (df["order_value"] < 250).astype(int)
    + rng.normal(0, 0.7, n)
)
cancelled_indices = np.argsort(risk_score.to_numpy())[-40:]
df["cancelled"] = 0
df.loc[cancelled_indices, "cancelled"] = 1

X = df[["order_value", "delivery_distance_km", "hour_of_day", "restaurant_rating"]]
y = df["cancelled"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

model = RandomForestClassifier(random_state=42, n_estimators=150)
model.fit(X_train, y_train)
predictions = model.predict(X_test)

print("CLASSIFICATION REPORT")
print(classification_report(y_test, predictions, target_names=["Not Cancelled (0)", "Cancelled (1)"]))

cm = confusion_matrix(y_test, predictions, labels=[0, 1])
tn, fp, fn, tp = cm.ravel()

print("CONFUSION MATRIX (rows = actual, columns = predicted)")
print(pd.DataFrame(
    [[tn, fp], [fn, tp]],
    index=["Actual 0", "Actual 1"],
    columns=["Predicted 0", "Predicted 1"]
).to_string())
print(f"\nTN (correctly predicted not cancelled): {tn}")
print(f"FP (false cancellation alert):          {fp}")
print(f"FN (missed cancellation):               {fn}")
print(f"TP (correctly predicted cancelled):     {tp}")
