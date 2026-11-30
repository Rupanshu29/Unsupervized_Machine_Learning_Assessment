# Section B - Task 1: Delivery Time Statistical Profiler
import statistics

delivery_times = [
    22, 24, 25, 26, 27, 28, 29, 30, 31, 32,
    24, 26, 28, 30, 35, 82, 95, 108
]

mean_value = statistics.mean(delivery_times)
median_value = statistics.median(delivery_times)
mode_value = statistics.multimode(delivery_times)
variance_value = statistics.variance(delivery_times)
std_value = statistics.stdev(delivery_times)

if mean_value > median_value:
    skew_direction = "Right-skewed (positive skew)"
    explanation = "A few unusually long deliveries pull the mean above the median."
elif mean_value < median_value:
    skew_direction = "Left-skewed (negative skew)"
    explanation = "A few unusually short deliveries pull the mean below the median."
else:
    skew_direction = "Approximately symmetrical"
    explanation = "The mean and median are nearly equal."

print("=" * 48)
print("       DELIVERY TIME STATISTICAL REPORT")
print("=" * 48)
print(f"{'Number of deliveries':<28}: {len(delivery_times)}")
print(f"{'Mean (minutes)':<28}: {mean_value:.2f}")
print(f"{'Median (minutes)':<28}: {median_value:.2f}")
print(f"{'Mode (minutes)':<28}: {mode_value}")
print(f"{'Variance':<28}: {variance_value:.2f}")
print(f"{'Standard deviation':<28}: {std_value:.2f}")
print(f"{'Distribution':<28}: {skew_direction}")
print(f"Conclusion: {explanation}")
print("=" * 48)
