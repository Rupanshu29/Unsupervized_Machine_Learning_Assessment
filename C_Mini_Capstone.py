# Section C - Mini Capstone: Food Delivery Customer Intelligence System
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(42)

# Sample order data loaded in memory at startup.
n_orders = 240
orders = pd.DataFrame({
    "order_value": rng.uniform(100, 1200, n_orders),
    "delivery_distance_km": rng.uniform(1, 18, n_orders),
    "hour_of_day": rng.integers(0, 24, n_orders),
    "restaurant_rating": rng.uniform(2.5, 5.0, n_orders)
})
risk_score = (
    (orders["delivery_distance_km"] > 12).astype(int) * 2
    + orders["hour_of_day"].between(20, 23).astype(int)
    + (orders["restaurant_rating"] < 3.5).astype(int) * 2
    + (orders["order_value"] < 250).astype(int)
    + rng.normal(0, 0.7, n_orders)
)
cancelled_indices = np.argsort(risk_score.to_numpy())[-48:]  # 20% cancelled
orders["cancelled"] = 0
orders.loc[cancelled_indices, "cancelled"] = 1

feature_columns = [
    "order_value", "delivery_distance_km", "hour_of_day", "restaurant_rating"
]
classifier = RandomForestClassifier(n_estimators=150, random_state=42)
classifier.fit(orders[feature_columns], orders["cancelled"])

# Sample customer data loaded in memory at startup.
n_customers = 180
customer_groups = [(5, 220, 4.6), (18, 480, 4.2), (35, 850, 4.7)]
customer_rows = []
for centre in customer_groups:
    monthly = rng.normal(centre[0], 3, n_customers // 3).clip(1, 60).round().astype(int)
    spend = rng.normal(centre[1], 65, n_customers // 3).clip(80, 1500)
    rating = rng.normal(centre[2], 0.25, n_customers // 3).clip(1, 5)
    customer_rows.extend(zip(monthly, spend, rating))

customers = pd.DataFrame(customer_rows, columns=[
    "monthly_orders", "avg_order_value", "avg_delivery_rating"
])
customer_scaler = StandardScaler()
customer_scaled = customer_scaler.fit_transform(customers)
customer_kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
customers["cluster"] = customer_kmeans.fit_predict(customer_scaled)

def show_statistics():
    print("\nSTATISTICAL SUMMARY")
    for column in ["order_value", "delivery_distance_km"]:
        values = orders[column]
        mean_value = values.mean()
        median_value = values.median()
        std_value = values.std()
        skew_value = values.skew()
        if skew_value > 0.5:
            direction = "right-skewed"
            meaning = "A small number of high values pull the average upward."
        elif skew_value < -0.5:
            direction = "left-skewed"
            meaning = "A small number of low values pull the average downward."
        else:
            direction = "approximately symmetrical"
            meaning = "Values are fairly balanced around the centre."
        print(f"\n{column}")
        print(f"Mean: {mean_value:.2f}")
        print(f"Median: {median_value:.2f}")
        print(f"Standard deviation: {std_value:.2f}")
        print(f"Skewness: {direction} (skew value = {skew_value:.2f})")
        print(f"Interpretation: {meaning}")

def predict_cancellation():
    print("\nPREDICT CANCELLATION RISK")
    try:
        order_value = float(input("Enter order value (₹, greater than 0): "))
        distance = float(input("Enter delivery distance in km (0 to 100): "))
        rating = float(input("Enter restaurant rating (1 to 5): "))

        if order_value <= 0:
            raise ValueError("Order value must be greater than 0.")
        if not 0 < distance <= 100:
            raise ValueError("Delivery distance must be greater than 0 and at most 100 km.")
        if not 1 <= rating <= 5:
            raise ValueError("Restaurant rating must be between 1 and 5.")

        # The assignment requests these three typed inputs. Hour is set to a
        # reasonable default because it is a model feature but not requested input.
        hour = 19
        new_order = pd.DataFrame([{
            "order_value": order_value,
            "delivery_distance_km": distance,
            "hour_of_day": hour,
            "restaurant_rating": rating
        }], columns=feature_columns)

        probability = classifier.predict_proba(new_order)[0][1]
        result = "High Cancellation Risk" if probability >= 0.5 else "Low Cancellation Risk"
        print(f"Result: {result}")
        print(f"Predicted cancellation probability: {probability:.2%}")
    except ValueError as error:
        print(f"Invalid input: {error}")
        print("Please enter valid numeric values. Returning to the main menu.")

def run_segmentation():
    print("\nCUSTOMER SEGMENTATION (K-Means, k=3)")
    counts = customers["cluster"].value_counts().sort_index()
    for cluster_id, count in counts.items():
        print(f"Cluster {cluster_id}: {count} customers")

    centroids = customer_scaler.inverse_transform(customer_kmeans.cluster_centers_)
    centroid_table = pd.DataFrame(centroids, columns=[
        "monthly_orders", "avg_order_value", "avg_delivery_rating"
    ])
    print("\nCluster centroids (original units):")
    print(centroid_table.round(2).to_string(index=True))

def main():
    while True:
        print("\n" + "=" * 48)
        print(" FOOD DELIVERY CUSTOMER INTELLIGENCE SYSTEM")
        print("=" * 48)
        print("1. View Statistical Summary")
        print("2. Predict Cancellation Risk for a New Order")
        print("3. Run Customer Segmentation")
        print("4. Exit")
        choice = input("Select an option (1-4): ").strip()

        if choice == "1":
            show_statistics()
        elif choice == "2":
            predict_cancellation()
        elif choice == "3":
            run_segmentation()
        elif choice == "4":
            print("Thank you. Exiting the program.")
            break
        else:
            print("Invalid choice. Please select 1, 2, 3, or 4.")

if __name__ == "__main__":
    main()
