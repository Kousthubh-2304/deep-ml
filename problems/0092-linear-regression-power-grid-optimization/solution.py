import math

PI = 3.14159

def power_grid_forecast(consumption_data):
    n = len(consumption_data)
    days = list(range(1, n + 1))

    # 1. Remove the daily fluctuation
    detrended = [consumption_data[i] - 10 * math.sin(2*PI*(i+1)/10)for i in range(n)]
    # 2. Fit linear regression: y = slope * day + intercept
    mean_x = sum(days) / n
    mean_y = sum(detrended) / n
    numerator = sum((days[i] - mean_x) * (detrended[i] - mean_y) for i in range(n))
    denominator = sum((x - mean_x) ** 2 for x in days)
    slope = numerator / denominator
    intercept = mean_y - slope * mean_x

    # 3. Predict day 15's base consumption
    base = slope * 15 + intercept

    # 4. Add day 15's fluctuation
    forecast = base + 10 * math.sin(2 * PI * 15 / 10)

    # 5. Round, then add a 5% safety margin rounded up
    rounded_forecast = round(forecast)
    return math.ceil(rounded_forecast * 1.05)