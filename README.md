# Market Price Volatility & Food Security Dashboard

A GIS + machine learning pipeline that predicts food price spikes and maps food insecurity risk across Northern Nigeria, the Sahel, and Horn of Africa — integrating market GPS data, commodity prices, conflict proximity, and drought indices.

## Features
- Synthetic multi-period market price time series (120 markets × 24 periods)
- Gradient Boosting classifier for price spike prediction
- IPC phase classification (Stable / Stress / Crisis / Emergency)
- Interactive food security risk map with per-market details
- Price trend charts, drought-price correlation, and state-level spike rates

## Project Structure
```
market-food-security/
├── src/
│   ├── data_loader.py    # Market + commodity data generation, IPC classification
│   ├── model.py          # GBM spike predictor, food security status scoring
│   └── visualize.py      # Interactive map, price charts, ROC curve
├── data/raw/             # Market locations, commodity prices, conflict events
├── models/               # Saved model artifacts
├── outputs/              # Maps, reports, charts
├── config.yaml
├── main.py
└── requirements.txt
```

## Setup
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python main.py
```

## Data Sources
| Layer | Source |
|-------|--------|
| Market prices | WFP VAM Food Security |
| Conflict events | ACLED Nigeria/Sahel |
| Drought index | FEWS NET / CHIRPS |
| Market locations | OpenStreetMap + WFP |

## Output
- `outputs/food_security_map.html` — interactive market risk map
- `outputs/food_security_report.csv` — per-market spike probabilities
- `outputs/price_trends.png` — commodity price and IPC charts
- `outputs/feature_importance.png` — top predictors
- `outputs/roc_curve.png` — model performance

## Author
MOMAH MOSES .C.
