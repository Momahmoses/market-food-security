import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import yaml


def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


STATES = [
    "Kano", "Borno", "Sokoto", "Zamfara", "Kebbi", "Adamawa",
    "Yobe", "Gombe", "Bauchi", "Niger", "Jigawa", "Katsina"
]
COMMODITIES = ["maize", "sorghum", "millet", "beans", "rice"]


def generate_market_data(n_markets=120, n_periods=24, seed=42):
    np.random.seed(seed)
    records = []
    for i in range(n_markets):
        base_prices = {c: np.random.uniform(200, 800) for c in COMMODITIES}
        lat = np.random.uniform(10.0, 14.0)
        lon = np.random.uniform(4.0, 14.0)
        state = np.random.choice(STATES)
        road_quality = np.random.uniform(0, 1)
        market_size = np.random.choice(["small", "medium", "large"], p=[0.4, 0.4, 0.2])

        for t in range(n_periods):
            drought_idx = np.random.beta(2, 3)
            conflict_proximity_km = np.random.exponential(scale=80)
            rainfall_anomaly = np.random.normal(0, 0.3)
            prev_spike = 1 if (t > 0 and records and records[-1]["price_spike"] == 1) else 0

            price_multiplier = (
                1
                + 0.4 * drought_idx
                - 0.2 * rainfall_anomaly
                + 0.3 * (1 / (conflict_proximity_km / 50 + 1))
                + 0.1 * prev_spike
                + np.random.normal(0, 0.05)
            )
            price_multiplier = max(0.7, price_multiplier)
            period_prices = {c: base_prices[c] * price_multiplier for c in COMMODITIES}

            spike_score = (
                0.5 * drought_idx
                + 0.3 * (50 / max(conflict_proximity_km, 10))
                - 0.2 * rainfall_anomaly
                + 0.1 * prev_spike
                + np.random.normal(0, 0.08)
            )
            price_spike = int(spike_score > 0.5)

            records.append({
                "market_id": f"MKT_{i:04d}",
                "period": t,
                "state": state,
                "latitude": lat,
                "longitude": lon,
                "road_quality_score": road_quality,
                "market_size": market_size,
                "market_size_code": ["small", "medium", "large"].index(market_size),
                "drought_index": drought_idx,
                "conflict_proximity_km": conflict_proximity_km,
                "rainfall_anomaly": rainfall_anomaly,
                "prev_spike": prev_spike,
                "maize_price": period_prices["maize"],
                "sorghum_price": period_prices["sorghum"],
                "millet_price": period_prices["millet"],
                "beans_price": period_prices["beans"],
                "rice_price": period_prices["rice"],
                "avg_commodity_price": np.mean(list(period_prices.values())),
                "price_multiplier": price_multiplier,
                "food_insecurity_score": spike_score,
                "price_spike": price_spike,
            })

    df = pd.DataFrame(records)
    df["price_cv"] = df[["maize_price", "sorghum_price", "millet_price",
                          "beans_price", "rice_price"]].std(axis=1) / df["avg_commodity_price"]
    return df


def classify_food_security(df, config):
    df = df.copy()
    t = config["thresholds"]
    df["ipc_phase"] = pd.cut(
        df["food_insecurity_score"],
        bins=[-np.inf, t["stable"], t["stress"], t["crisis"], np.inf],
        labels=["Minimal", "Stress", "Crisis", "Emergency"]
    )
    return df


def latest_snapshot(df):
    return df[df["period"] == df["period"].max()].copy()


def to_geodataframe(df):
    return gpd.GeoDataFrame(
        df,
        geometry=[Point(lon, lat) for lon, lat in zip(df["longitude"], df["latitude"])],
        crs="EPSG:4326"
    )
