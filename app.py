"""
PROSPERA - Ensemble stock prediction Streamlit app (India-ready)
Single-file Streamlit app: app.py

This app:
- Accepts a ticker (without exchange suffix) and optional FinancialModelingPrep API key.
- Automatically uses RandomForest + HistGradientBoosting + XGBoost (if available) + LightGBM (if available)
  to produce a weighted ensemble prediction for multiple horizons.
- Uses many technical indicators to improve accuracy.
- Robust live price fetch with retries and Yahoo fallback.
- UI does NOT echo input values in outputs.

Run:
  pip install -r requirements.txt
  streamlit run app.py
"""

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import requests
import time
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler

# Optional advanced boosters
HAS_XGBOOST = False
HAS_LIGHTGBM = False
try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False

try:
    from lightgbm import LGBMRegressor
    HAS_LIGHTGBM = True
except Exception:
    HAS_LIGHTGBM = False

st.set_page_config(page_title="PROSPERA — Ensemble (India-ready)", layout="wide")

# ---------------------- Robust live price fetch ----------------------
@st.cache_data(ttl=60)
def fetch_history(ticker, period="5y", interval="1d"):
    t = ticker.strip().upper()
    candidates = [t, t + ".NS", t + ".BO"]
    for symbol in candidates:
        try:
            tk = yf.Ticker(symbol)
            hist = tk.history(period=period, interval=interval, auto_adjust=False)
            if hist is not None and not hist.empty:
                hist.index = pd.to_datetime(hist.index)
                return hist
        except Exception:
            continue
    raise ValueError(f"Could not fetch historical data for candidates: {candidates}")

@st.cache_data(ttl=60)
def fetch_live_price_robust(ticker, max_retries=3):
    t = ticker.strip().upper()
    candidates = [t, t + ".NS", t + ".BO"]

    # 1) Quick yfinance history
    for symbol in candidates:
        for attempt in range(max_retries):
            try:
                tk = yf.Ticker(symbol)
                hist = tk.history(period="7d", interval="1d", auto_adjust=False)
                if hist is not None and not hist.empty:
                    last_row = hist.dropna().iloc[-1]
                    price = float(last_row['Close'])
                    ts = str(last_row.name)
                    return price, ts, f"yfinance_history:{symbol}", None
            except Exception:
                time.sleep(0.5 * (2 ** attempt))
                continue

    # 2) yfinance fast_info
    for symbol in candidates:
        try:
            tk = yf.Ticker(symbol)
            if hasattr(tk, 'fast_info'):
                fi = tk.fast_info
                price = fi.get('last_price') or fi.get('previous_close')
                if price:
                    return float(price), 'fast_info', f'yfinance_fast_info:{symbol}', None
        except Exception:
            continue

    # 3) Yahoo quote API
    for symbol in candidates:
        try:
            url = f"https://query1.finance.yahoo.com/v7/finance/quote?symbols={symbol}"
            r = requests.get(url, timeout=6)
            if r.status_code == 200:
                j = r.json()
                q = j.get('quoteResponse', {}).get('result', [])
                if q:
                    q0 = q[0]
                    price = q0.get('regularMarketPrice') or q0.get('regularMarketPreviousClose')
                    ts = q0.get('regularMarketTime')
                    if price is not None:
                        return float(price), str(ts), f'yahoo_quote_api:{symbol}', None
        except Exception:
            continue

    # 4) yfinance info fallback
    for symbol in candidates:
        try:
            tk = yf.Ticker(symbol)
            info = getattr(tk, 'info', {}) or {}
            price = info.get('regularMarketPrice') or info.get('previousClose')
            if price:
                return float(price), 'info', f'yfinance_info:{symbol}', None
        except Exception:
            continue

    # 5) final fallback: return last historical close if possible
    for symbol in candidates:
        try:
            tk = yf.Ticker(symbol)
            hist = tk.history(period='60d', interval='1d', auto_adjust=False)
            if hist is not None and not hist.empty:
                last_row = hist.dropna().iloc[-1]
                price = float(last_row['Close'])
                ts = str(last_row.name)
                return price, ts, f'yfinance_hist_fallback:{symbol}', 'Used historical close fallback — live fetch failed'
        except Exception:
            continue

    return None, None, None, f"Failed to fetch price for candidates: {candidates}"

# ---------------------- Indicators ----------------------
def compute_technical_indicators(df):
    df = df.copy()
    close = df['Close']
    high = df['High'] if 'High' in df.columns else close
    low = df['Low'] if 'Low' in df.columns else close
    vol = df['Volume'] if 'Volume' in df.columns else pd.Series(0, index=df.index)

    df['return_1d'] = close.pct_change()
    df['ma_7'] = close.rolling(7).mean()
    df['ma_21'] = close.rolling(21).mean()
    df['ma_50'] = close.rolling(50).mean()
    df['std_20'] = close.rolling(20).std()
    df['ema_12'] = close.ewm(span=12, adjust=False).mean()
    df['ema_26'] = close.ewm(span=26, adjust=False).mean()
    df['macd'] = df['ema_12'] - df['ema_26']

    delta = close.diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    roll_up = up.rolling(14).mean()
    roll_down = down.rolling(14).mean()
    rs = roll_up / (roll_down + 1e-9)
    df['rsi'] = 100.0 - (100.0 / (1.0 + rs))

    df['bb_middle'] = close.rolling(20).mean()
    df['bb_upper'] = df['bb_middle'] + 2 * close.rolling(20).std()
    df['bb_lower'] = df['bb_middle'] - 2 * close.rolling(20).std()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df['atr_14'] = tr.rolling(14).mean()

    df['obv'] = (np.sign(close.diff().fillna(0)) * vol).cumsum()

    low_14 = low.rolling(14).min()
    high_14 = high.rolling(14).max()
    denom = (high_14 - low_14).replace(0, np.nan)
    df['stoch_k'] = ((close - low_14) / denom) * 100
    df['stoch_d'] = df['stoch_k'].rolling(3).mean()
    df['willr'] = -100 * (high_14 - close) / denom

    typical_price = (high + low + close) / 3.0
    money_flow = typical_price * vol
    positive_flow = money_flow.where(typical_price > typical_price.shift(1), 0).rolling(14).sum()
    negative_flow = money_flow.where(typical_price < typical_price.shift(1), 0).rolling(14).sum()
    mf_ratio = (positive_flow / (negative_flow + 1e-9)).replace([np.inf, -np.inf], np.nan)
    df['mfi_14'] = 100 - (100 / (1 + mf_ratio))

    df = df.fillna(method='ffill').fillna(method='bfill').fillna(0)
    return df

# ---------------------- Features & target ----------------------
def make_features_targets(df, horizon):
    df = df.copy()
    df['target'] = df['Close'].shift(-horizon) / df['Close'] - 1.0
    df['lag_1'] = df['return_1d'].shift(1)
    df['lag_2'] = df['return_1d'].shift(2)
    df['lag_3'] = df['return_1d'].shift(3)
    df['rolling_mean_7'] = df['return_1d'].rolling(7).mean().shift(1)
    df['rolling_std_14'] = df['return_1d'].rolling(14).std().shift(1)
    df['ma_diff'] = (df['ma_7'] - df['ma_21']) / (df['ma_21'] + 1e-9)

    features = [
        'lag_1','lag_2','lag_3','rolling_mean_7','rolling_std_14','ma_diff',
        'macd','rsi','bb_upper','bb_lower','atr_14','obv','stoch_k','stoch_d','willr','mfi_14'
    ]
    df = df.dropna()
    X = df[features]
    y = df['target']
    return X, y, df

# ---------------------- Ensemble training & predict ----------------------
def train_and_predict_ensemble(df, horizon):
    X, y, full = make_features_targets(df, horizon)
    if len(X) < 100:
        recent_return = df['Close'].pct_change(horizon).iloc[-1]
        return float(recent_return), {'method': 'momentum_fallback'}

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model_results = {}
    preds = []
    maes = {}

    # RandomForest
    try:
        rf = RandomForestRegressor(n_estimators=150, random_state=42, max_depth=8, n_jobs=1)
        rf.fit(X_train_s, y_train)
        p_test = rf.predict(X_test_s)
        mae_rf = mean_absolute_error(y_test, p_test)
        p_last = rf.predict(scaler.transform(X.iloc[[-1]]))[0]
        model_results['RandomForest'] = {'pred': float(p_last), 'mae': float(mae_rf)}
        preds.append(float(p_last))
        maes['RandomForest'] = float(mae_rf)
    except Exception as e:
        model_results['RandomForest'] = {'error': str(e)}

    # HistGradientBoosting (scikit-learn)
    try:
        histgb = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05)
        histgb.fit(X_train_s, y_train)
        p_test = histgb.predict(X_test_s)
        mae_h = mean_absolute_error(y_test, p_test)
        p_last = histgb.predict(scaler.transform(X.iloc[[-1]]))[0]
        model_results['HistGradientBoosting'] = {'pred': float(p_last), 'mae': float(mae_h)}
        preds.append(float(p_last))
        maes['HistGradientBoosting'] = float(mae_h)
    except Exception as e:
        model_results['HistGradientBoosting'] = {'error': str(e)}

    # XGBoost
    if HAS_XGBOOST:
        try:
            xmodel = XGBRegressor(objective='reg:squarederror', n_estimators=300, learning_rate=0.05, random_state=42, verbosity=0)
            try:
                xmodel.fit(X_train_s, y_train, eval_set=[(X_test_s, y_test)], early_stopping_rounds=25, verbose=False)
            except TypeError:
                xmodel.fit(X_train_s, y_train, eval_set=[(X_test_s, y_test)], early_stopping_rounds=25)
            p_test = xmodel.predict(X_test_s)
            mae_x = mean_absolute_error(y_test, p_test)
            p_last = xmodel.predict(scaler.transform(X.iloc[[-1]]))[0]
            model_results['XGBoost'] = {'pred': float(p_last), 'mae': float(mae_x)}
            preds.append(float(p_last))
            maes['XGBoost'] = float(mae_x)
        except Exception as e:
            model_results['XGBoost'] = {'error': str(e)}

    # LightGBM
    if HAS_LIGHTGBM:
        try:
            lmodel = LGBMRegressor(n_estimators=500, learning_rate=0.05, random_state=42)
            lmodel.fit(X_train_s, y_train, eval_set=[(X_test_s, y_test)], early_stopping_rounds=25, verbose=False)
            p_test = lmodel.predict(X_test_s)
            mae_l = mean_absolute_error(y_test, p_test)
            p_last = lmodel.predict(scaler.transform(X.iloc[[-1]]))[0]
            model_results['LightGBM'] = {'pred': float(p_last), 'mae': float(mae_l)}
            preds.append(float(p_last))
            maes['LightGBM'] = float(mae_l)
        except Exception as e:
            model_results['LightGBM'] = {'error': str(e)}

    if len(preds) == 0:
        recent_return = df['Close'].pct_change(horizon).iloc[-1]
        return float(recent_return), {'method': 'fallback_all_failed', 'details': model_results}

    # Weighted average by inverse MAE where available
    weight_vals = []
    for m, val in model_results.items():
        if 'mae' in val and isinstance(val['mae'], (int, float)) and val['mae'] > 0:
            weight_vals.append((m, 1.0 / (val['mae'] + 1e-9)))
    if weight_vals:
        total_w = sum(w for _, w in weight_vals)
        weighted_pred = sum(model_results[m]['pred'] * w for m, w in weight_vals) / total_w
        final_pred = float(weighted_pred)
    else:
        final_pred = float(np.mean(preds))

    diagnostics = {'models': model_results}
    return final_pred, diagnostics

# ---------------------- Fundamentals & scoring ----------------------
@st.cache_data(ttl=3600)
def fetch_fmp_profile(ticker, apikey):
    if not apikey:
        return {}
    base = "https://financialmodelingprep.com/api/v3/profile/{}?apikey={}"
    trials = [ticker.strip().upper(), ticker.strip().upper() + ".NS", ticker.strip().upper() + ".BO"]
    for s in trials:
        try:
            url = base.format(s, apikey)
            r = requests.get(url, timeout=8)
            if r.status_code == 200 and r.json():
                return r.json()[0] if isinstance(r.json(), list) and len(r.json())>0 else r.json()
        except Exception:
            continue
    return {}

@st.cache_data(ttl=3600)
def fetch_fmp_key_metrics(ticker, apikey):
    if not apikey:
        return {}
    url = f"https://financialmodelingprep.com/api/v3/key-metrics/{ticker}?limit=1&apikey={apikey}"
    try:
        r = requests.get(url, timeout=8)
        if r.status_code == 200:
            data = r.json()
            return data[0] if isinstance(data, list) and data else {}
    except Exception:
        pass
    return {}

def fundamentals_score(profile, metrics):
    scores = {}
    rev_growth = None
    try:
        if 'revenueGrowth' in metrics:
            rev_growth = float(metrics.get('revenueGrowth') or 0)
        elif 'revenueGrowth' in profile:
            rev_growth = float(profile.get('revenueGrowth') or 0)
    except Exception:
        rev_growth = None
    roe = None
    try:
        roe = float(metrics.get('roe') or 0)
    except Exception:
        roe = None
    debt_to_equity = None
    try:
        debt_to_equity = float(metrics.get('debtToEquity') or 0)
    except Exception:
        debt_to_equity = None
    pe = None
    try:
        pe = float(profile.get('priceEarningsRatio') or metrics.get('peRatio') or 0)
    except Exception:
        pe = None

    def score_positive(x, good=0.1, great=0.2):
        if x is None:
            return 50
        x = float(x)
        if x >= great:
            return 100
        if x <= good:
            return int(50 + 50 * (x - good) / (great - good)) if great!=good else 50
        return int(50 + 50 * (x - good) / (great - good))

    def score_inverse(x, bad=1.0, good=0.5):
        if x is None:
            return 50
        x = float(x)
        if x <= good:
            return 100
        if x >= bad:
            return 0
        return int(100 * (bad - x) / (bad - good))

    scores['revenue_growth'] = score_positive(rev_growth, good=0.05, great=0.2)
    scores['roe'] = score_positive(roe, good=0.08, great=0.18)
    scores['debt_equity'] = score_inverse(debt_to_equity, bad=2.0, good=0.5)
    scores['pe'] = 50 if pe is None or pe<=0 else int(max(0, min(100, 100 - (pe/30)*100)))
    weights = {'revenue_growth': 0.3, 'roe':0.3, 'debt_equity':0.2, 'pe':0.2}
    total = 0.0
    for k,w in weights.items():
        total += scores.get(k,50) * w
    return int(total), scores

def momentum_score(df):
    recent_7 = df['Close'].pct_change(7).iloc[-1]
    macd_now = df['macd'].iloc[-1]
    rsi_now = df['rsi'].iloc[-1]
    s1 = int(50 + 50 * np.tanh(recent_7 * 10))
    s2 = int(50 + 50 * np.tanh(macd_now / (df['Close'].std() + 1e-9)))
    s3 = int(100 - abs(rsi_now - 50))
    return int((s1*0.4 + s2*0.3 + s3*0.3))

# Recommendation
def make_recommendation(current_price, predictions, fund_score, mom_score):
    primary_h = '1 month' if '1 month' in predictions else next(iter(predictions.keys()))
    p_price = predictions[primary_h]
    implied = (p_price / current_price - 1) * 100
    if implied >= 20 and fund_score >= 60 and mom_score >= 55:
        verdict = 'Strong Buy'
    elif implied >= 8 and fund_score >= 50:
        verdict = 'Buy'
    elif -5 <= implied < 8 and fund_score >= 40:
        verdict = 'Hold'
    else:
        verdict = 'Avoid / Sell'
    if verdict in ['Strong Buy', 'Buy']:
        buy_level = round(current_price * 0.98, 2)
    elif verdict == 'Hold':
        buy_level = round(current_price * 0.95, 2)
    else:
        buy_level = round(current_price * 0.9, 2)
    target = round(p_price, 2)
    stop_loss = round(current_price * 0.9, 2)
    explanation = (
        f"Verdict: {verdict}. Expected {primary_h} return {implied:.1f}% (target {target}). "
        f"Fundamentals score: {fund_score}/100, Momentum: {mom_score}/100. "
        f"Suggested entry around ₹{buy_level} (or equivalent) and consider a stop-loss near ₹{stop_loss}. "
        "Hold until target is reached unless fundamentals significantly change."
    )
    return {'verdict': verdict, 'buy_level': buy_level, 'target': target, 'stop_loss': stop_loss, 'explanation': explanation}

# ---------------------- Streamlit UI ----------------------
st.title("PROSPERA — Ensemble (India-ready)")
st.caption("App uses multiple models automatically; predictions are educational, not financial advice.")

with st.sidebar:
    st.header("Inputs")
    ticker_in = st.text_input("Ticker (without exchange suffix)")
    fmp_key = st.text_input("FinancialModelingPrep API key (optional)", type="password")
    horizons = st.multiselect("Prediction horizons", options=["3 days","15 days","1 month","3 months","6 months","1 year"], default=["3 days","1 month","3 months","1 year"])
    run_btn = st.button("Run PROSPERA")

if run_btn:
    if not ticker_in:
        st.error("Please enter a ticker to proceed.")
    else:
        with st.spinner("Fetching data and training ensemble — this may take a few seconds..."):
            try:
                hist = fetch_history(ticker_in, period="5y")
            except Exception:
                st.error("Failed to fetch historical data. Try a different ticker or check internet connection.")
                st.stop()

            hist = compute_technical_indicators(hist)
            current_price, price_time, price_source, price_error = fetch_live_price_robust(ticker_in)
            if current_price is None:
                st.warning("Could not fetch live price; using most recent historical close. See diagnostics for details.")
                current_price = float(hist['Close'].iloc[-1])

            horizon_map = {'3 days': 3,'15 days': 15,'1 month': 22,'3 months': 66,'6 months': 132,'1 year': 260}
            preds = {}
            diagnostics = {'price_source': price_source, 'price_error': price_error, 'model_info': {}}
            for h in horizons:
                days = horizon_map.get(h, 22)
                pred_return, diag = train_and_predict_ensemble(hist, days)
                pred_price = current_price * (1 + pred_return)
                preds[h] = round(float(pred_price), 4)
                diagnostics['model_info'][h] = diag

            profile = fetch_fmp_profile(ticker_in, fmp_key)
            keym = fetch_fmp_key_metrics(ticker_in, fmp_key)
            fund_score, fund_parts = fundamentals_score(profile, keym)
            mom_score = momentum_score(hist)

        # Outputs (no input echoing)
        col1, col2 = st.columns([2, 3])
        with col1:
            st.metric(label="Current share price", value=f"{current_price:.4f}")
            st.subheader("Predicted Prices")
            for h in horizons:
                st.write(f"**{h}:** {preds[h]:.4f}")

        with col2:
            st.subheader("Fundamentals & Momentum")
            st.write(f"**Fundamentals score:** {fund_score}/100")
            st.write("Breakdown:")
            st.write(fund_parts)
            st.write(f"**Momentum score:** {mom_score}/100")
            st.subheader("Implied returns")
            for h in horizons:
                implied = (preds[h]/current_price - 1)*100
                st.write(f"{h}: {implied:.2f}%")

        st.subheader("Company description")
        desc = profile.get('description') or profile.get('biography') or profile.get('businessSummary') or "Not available via API."
        st.write(desc)

        st.subheader("Recommendation")
        rec = make_recommendation(current_price, preds, fund_score, mom_score)
        st.write(rec['explanation'])
        st.write(f"Suggested buy around: {rec['buy_level']}")
        st.write(f"Target price: {rec['target']}")
        st.write(f"Stop-loss suggestion: {rec['stop_loss']}")

        with st.expander("Diagnostics (for debugging, hidden by default)"):
            st.write(diagnostics)
            st.write({'XGBoost_available': HAS_XGBOOST, 'LightGBM_available': HAS_LIGHTGBM})
            st.write("Note: models that failed to train will appear with an 'error' entry in diagnostics.")

        st.caption("PROSPERA (ensemble) — uses multiple models and extended indicators. Not financial advice.")

st.markdown("---")
st.markdown("**Deploy tips:** Add this file as `app.py` to a GitHub repo and include `requirements.txt`. If xgboost/lightgbm are not installed by your host, the app will still function using RandomForest + HistGradientBoosting.")
