# PROSPERA

PROSPERA is a beginner-friendly Streamlit app for stock price prediction (India-ready).
It uses an ensemble of models (RandomForest, HistGradientBoosting, and XGBoost/LightGBM when available)
and a rich set of technical indicators to predict future prices for multiple horizons.

## Files
- `app.py` - Streamlit application.
- `requirements.txt` - Python-3.13 ready dependencies.
- `.gitignore` - recommended files to ignore.

## Quick start (local)
1. Clone or unzip this repo.
2. Create a virtual environment (Python 3.13 recommended).
3. `pip install -r requirements.txt`
4. `streamlit run app.py`

## Deploy to Streamlit Cloud
1. Push the repo to GitHub.
2. Deploy on Streamlit Cloud (Python 3.13+ supported).
3. If LightGBM fails to install, leave it commented in `requirements.txt`. The app will still run using RandomForest + HistGradientBoosting + XGBoost.

## Notes
- Enter ticker without exchange suffix (e.g., `RELIANCE` or `TCS`). The app will try `.NS` and `.BO` automatically.
- FinancialModelingPrep API key is optional (used for fundamentals).
- Predictions are statistical estimates and NOT financial advice.
