import folium
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from folium.plugins import HeatMap, MarkerCluster
from sklearn.metrics import roc_curve


STATUS_COLORS = {
    "Stable": "#1a9850",
    "Stress": "#fee08b",
    "Crisis": "#fc8d59",
    "Emergency": "#d73027"
}


def plot_food_security_map(gdf, output_path):
    center = [gdf["latitude"].mean(), gdf["longitude"].mean()]
    m = folium.Map(location=center, zoom_start=6, tiles="CartoDB positron")

    heat_data = [
        [row["latitude"], row["longitude"], row["spike_probability"]]
        for _, row in gdf[gdf["spike_probability"] > 0.3].iterrows()
    ]
    if heat_data:
        HeatMap(heat_data, radius=18, blur=12, name="Food Insecurity Risk").add_to(m)

    cluster = MarkerCluster(name="Markets").add_to(m)
    for _, row in gdf.iterrows():
        status = str(row.get("food_security_status", "Stable"))
        color = STATUS_COLORS.get(status, "#1a9850")
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=7,
            color=color,
            fill=True,
            fill_opacity=0.8,
            popup=folium.Popup(
                f"<b>Market:</b> {row['market_id']}<br>"
                f"<b>State:</b> {row['state']}<br>"
                f"<b>Status:</b> {status}<br>"
                f"<b>Spike Prob:</b> {row['spike_probability']:.2%}<br>"
                f"<b>Drought Index:</b> {row['drought_index']:.3f}<br>"
                f"<b>Conflict Dist:</b> {row['conflict_proximity_km']:.1f} km<br>"
                f"<b>Avg Price:</b> ₦{row['avg_commodity_price']:.0f}",
                max_width=260
            )
        ).add_to(cluster)

    folium.LayerControl().add_to(m)
    m.save(output_path)
    print(f"Food security map saved: {output_path}")


def plot_price_trends(df, output_path):
    commodities = ["maize_price", "sorghum_price", "millet_price", "beans_price", "rice_price"]
    labels = ["Maize", "Sorghum", "Millet", "Beans", "Rice"]

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    period_prices = df.groupby("period")[commodities].mean()
    for col, label in zip(commodities, labels):
        axes[0, 0].plot(period_prices.index, period_prices[col], label=label, linewidth=2)
    axes[0, 0].set_title("Average Commodity Prices Over Time", fontsize=13, fontweight="bold")
    axes[0, 0].set_xlabel("Period (Month)")
    axes[0, 0].set_ylabel("Price (₦/kg)")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    state_spikes = df.groupby("state")["price_spike"].mean().sort_values(ascending=False)
    state_spikes.plot(kind="barh", color="#d73027", ax=axes[0, 1])
    axes[0, 1].set_title("Price Spike Rate by State", fontsize=13, fontweight="bold")
    axes[0, 1].set_xlabel("Spike Frequency")

    status_counts = df["food_security_status"].value_counts()
    colors = [STATUS_COLORS.get(str(k), "#ccc") for k in status_counts.index]
    axes[1, 0].pie(status_counts.values, labels=status_counts.index,
                   colors=colors, autopct="%1.1f%%", startangle=90)
    axes[1, 0].set_title("IPC Phase Distribution", fontsize=13, fontweight="bold")

    axes[1, 1].scatter(df["drought_index"], df["avg_commodity_price"],
                       c=df["price_spike"], cmap="RdYlGn_r", alpha=0.4, s=10)
    axes[1, 1].set_xlabel("Drought Index")
    axes[1, 1].set_ylabel("Avg Commodity Price (₦)")
    axes[1, 1].set_title("Price vs Drought Index", fontsize=13, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Price trend chart saved: {output_path}")


def plot_feature_importance(fi_df, output_path):
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=fi_df, x="importance", y="feature", palette="RdYlGn_r", ax=ax)
    ax.set_title("Feature Importance — Food Security Model", fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance Score")
    ax.set_ylabel("Feature")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_roc_curve(y_test, y_prob, output_path):
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color="#d73027", lw=2, label="ROC Curve")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Food Security Spike Prediction")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
