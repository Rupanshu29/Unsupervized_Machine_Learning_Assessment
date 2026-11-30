# Section B - Task 2: Order Dataset Preprocessor
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

data = {
    "order_id": list(range(1001, 1013)),
    "restaurant_rating": [4.5, 4.2, None, 3.8, 4.7, 4.0, None, 3.5, 4.1, 4.8, 3.9, 4.3],
    "payment_method": ["Cash", "Card", "Wallet", "Cash", "Card", "Wallet",
                       "Cash", "Card", "Wallet", "Cash", "Card", "Wallet"],
    "cuisine_type": ["Indian", "Chinese", "Italian", "Fast Food", "Indian", "Chinese",
                     "Italian", "Fast Food", "Indian", "Chinese", "Italian", "Fast Food"],
    "order_value": [250.0, 420.5, 310.0, 180.0, 560.0, 275.5,
                    390.0, 150.0, 620.0, 340.0, 225.0, 480.0]
}

df = pd.DataFrame(data)
print("Original dataset:")
print(df.to_string(index=False))

df["restaurant_rating"] = df["restaurant_rating"].fillna(
    df["restaurant_rating"].mean()
)

print("\nMissing values after filling:")
print(df.isnull().sum())

df = pd.get_dummies(
    df,
    columns=["payment_method", "cuisine_type"],
    dtype=int
)

scaler = MinMaxScaler()
numeric_columns = ["restaurant_rating", "order_value"]
df[numeric_columns] = scaler.fit_transform(df[numeric_columns])

print("\nFinal preprocessed dataset:")
print(df.to_string(index=False))
