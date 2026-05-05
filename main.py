import os
from src.data_loader import load_config, generate_market_data, classify_food_security, latest_snapshot, to_geodataframe
from src.model import train, predict_risk, feature_importance, save_model
from src.visualize import plot_food_security_map, plot_price_trends, plot_feature_importance, plot_roc_curve


def main():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    config = load_config("config.yaml")
    print(f"[1/5] Config loaded — Targets: {', '.join(config['targets'])}")

    df = generate_market_data(n_markets=120, n_periods=24)
    df = classify_food_security(df, config)
    spike_pct = df["price_spike"].mean()
    print(f"[2/5] {len(df):,} market-period records — {spike_pct:.1%} price spike events")

    pipeline, metrics, (X_test, y_test, y_prob) = train(df, config)
    print(f"[3/5] Model trained — AUC: {metrics['roc_auc']:.4f}")
    print(f"      CV AUC scores: {[round(s, 3) for s in metrics['cv_scores']]}")
    print(metrics["classification_report"])

    save_model(pipeline, config["output"]["model_path"])

    result_df = predict_risk(pipeline, df, config)
    result_df.to_csv(config["output"]["report"], index=False)
    print(f"[4/5] Predictions saved to {config['output']['report']}")

    snapshot = latest_snapshot(result_df)
    crisis_pct = (snapshot["food_security_status"].isin(["Crisis", "Emergency"])).mean()
    print(f"      Latest snapshot: {len(snapshot)} markets — {crisis_pct:.1%} in Crisis/Emergency")

    fi_df = feature_importance(pipeline)
    plot_feature_importance(fi_df, "outputs/feature_importance.png")
    plot_roc_curve(y_test, y_prob, "outputs/roc_curve.png")
    plot_price_trends(result_df, config["output"]["price_chart"])

    gdf = to_geodataframe(snapshot)
    plot_food_security_map(gdf, config["output"]["risk_map"])
    print("[5/5] All outputs saved to /outputs/")
    print("\nDone.")


if __name__ == "__main__":
    main()
