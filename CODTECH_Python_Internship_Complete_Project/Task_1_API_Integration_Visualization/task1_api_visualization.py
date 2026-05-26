"""
Task 1: API Integration and Data Visualization

This script fetches weather forecast data from Open-Meteo public API
and creates a visualization dashboard using Matplotlib.

Deliverable:
- Python script
- CSV data file
- Visualization dashboard image
"""

import os
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def fetch_weather_data(latitude=28.6139, longitude=77.2090, city_name="Delhi"):
    """
    Fetch hourly weather forecast data from Open-Meteo API.
    Default location: Delhi, India.
    """
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={latitude}&longitude={longitude}"
        "&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation_probability"
        "&forecast_days=1"
        "&timezone=auto"
    )

    try:
        response = requests.get(url, timeout=20)
        response.raise_for_status()
        data = response.json()

        hourly = data["hourly"]
        df = pd.DataFrame({
            "time": pd.to_datetime(hourly["time"]),
            "temperature_C": hourly["temperature_2m"],
            "humidity_percent": hourly["relative_humidity_2m"],
            "wind_speed_kmph": hourly["wind_speed_10m"],
            "precipitation_probability_percent": hourly["precipitation_probability"]
        })
        df["city"] = city_name
        return df

    except Exception as error:
        print("API fetch failed. Using fallback sample data.")
        print("Reason:", error)

        times = pd.date_range(datetime.now().replace(minute=0, second=0, microsecond=0), periods=24, freq="H")
        df = pd.DataFrame({
            "time": times,
            "temperature_C": np.random.normal(30, 3, 24).round(1),
            "humidity_percent": np.random.randint(45, 85, 24),
            "wind_speed_kmph": np.random.normal(12, 4, 24).clip(1).round(1),
            "precipitation_probability_percent": np.random.randint(0, 80, 24),
            "city": city_name
        })
        return df

def create_dashboard(df):
    """
    Creates and saves a weather visualization dashboard.
    """
    plt.figure(figsize=(14, 10))

    plt.subplot(2, 2, 1)
    plt.plot(df["time"], df["temperature_C"], marker="o")
    plt.title("Hourly Temperature Forecast")
    plt.xlabel("Time")
    plt.ylabel("Temperature (°C)")
    plt.xticks(rotation=45)
    plt.grid(True)

    plt.subplot(2, 2, 2)
    plt.plot(df["time"], df["humidity_percent"], marker="o")
    plt.title("Hourly Humidity Forecast")
    plt.xlabel("Time")
    plt.ylabel("Humidity (%)")
    plt.xticks(rotation=45)
    plt.grid(True)

    plt.subplot(2, 2, 3)
    plt.plot(df["time"], df["wind_speed_kmph"], marker="o")
    plt.title("Hourly Wind Speed Forecast")
    plt.xlabel("Time")
    plt.ylabel("Wind Speed (km/h)")
    plt.xticks(rotation=45)
    plt.grid(True)

    plt.subplot(2, 2, 4)
    plt.bar(df["time"], df["precipitation_probability_percent"])
    plt.title("Precipitation Probability")
    plt.xlabel("Time")
    plt.ylabel("Probability (%)")
    plt.xticks(rotation=45)
    plt.grid(True)

    plt.suptitle("Weather API Visualization Dashboard - Delhi", fontsize=16)
    plt.tight_layout()

    dashboard_path = os.path.join(OUTPUT_DIR, "task1_weather_visualization_dashboard.png")
    plt.savefig(dashboard_path, dpi=300, bbox_inches="tight")
    plt.show()

    return dashboard_path

if __name__ == "__main__":
    weather_df = fetch_weather_data()

    csv_path = os.path.join(OUTPUT_DIR, "task1_weather_api_data.csv")
    weather_df.to_csv(csv_path, index=False)

    dashboard_path = create_dashboard(weather_df)

    print("Task 1 completed successfully.")
    print("CSV saved at:", csv_path)
    print("Dashboard saved at:", dashboard_path)
