import time
import warnings
from datetime import datetime, timezone, timedelta, time as dt_time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")

# ================= IST TIME HELPER (NO PYTZ NEEDED) =================
IST = timezone(timedelta(hours=5, minutes=30))

def now_ist():
    return datetime.now(IST)

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="StoxPulse AI — Pro Algo & Chart Terminal",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ================= PRO MULTI-COLOR CSS =================
st.markdown("""
<style>
    .stApp {
        background: radial-gradient(circle at top right, #111827, #070b14 70%);
        color: #f8fafc;
    }
    .pro-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 55%, #3b0764 100%);
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 14px;
        padding: 16px 20px;
        margin-bottom: 14px;
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.45);
    }
    .pro-title {
        font-size: 24px;
        font-weight: 800;
        background: linear-gradient(90deg, #38bdf8, #c084fc, #fbbf24);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .pro-sub { color: #94a3b8; font-size: 13px; margin-top: 4px; }
    .kpi-box {
        border-radius: 12px;
        padding: 12px 10px;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.12);
        margin-bottom: 10px;
    }
    .kpi-blue { background: linear-gradient(145deg, #0c4a6e, #0f172a); border-color: #0284c7; }
    .kpi-purple { background: linear-gradient(145deg, #3b0764, #0f172a); border-color: #9333ea; }
    .kpi-green { background: linear-gradient(145deg, #064e3b, #0f172a); border-color: #10b981; }
    .kpi-red { background: linear-gradient(145deg, #4c0519, #0f172a); border-color: #f43f5e; }
    .kpi-amber { background: linear-gradient(145deg, #451a03, #0f172a); border-color: #f59e0b; }
    .kpi-lbl { font-size: 11px; color: #cbd5e1; text-transform: uppercase; letter-spacing: 0.8px; }
    .kpi-num { font-size: 18px; font-weight: 800; color: #fff; margin-top: 3px; }
    .sig-card {
        border-radius: 12px;
        padding: 14px;
        margin-bottom: 12px;
        border-left: 5px solid;
        box-shadow: 0 4px 14px rgba(0,0,0,0.35);
    }
    .c-buy { background: linear-gradient(135deg, rgba(16,185,129,0.16), #0f172a); border-color: #10b981; }
    .c-sell { background: linear-gradient(135deg, rgba(244,63,94,0.16), #0f172a); border-color: #f43f5e; }
    .c-wait { background: linear-gradient(135deg, rgba(245,158,11,0.10), #0f172a); border-color: #f59e0b; }
    .bdg-buy { background: #10b981; color: #022c22; padding: 2px 8px; border-radius: 12px; font-weight: 800; font-size: 11px; }
    .bdg-sell { background: #f43f5e; color: #fff; padding: 2px 8px; border-radius: 12px; font-weight: 800; font-size: 11px; }
    .bdg-wait { background: #f59e0b; color: #451a03; padding: 2px 8px; border-radius: 12px; font-weight: 800; font-size: 11px; }
</style>
""", unsafe_allow_html=True)

# ================= SESSION STATE =================
if "bot_running" not in st.session_state:
    st.session_state.bot_running = False
if "traded_today" not in st.session_state:
    st.session_state.traded_today = set()
if "positions" not in st.session_state:
    st.session_state.positions = []

# ================= WATCHLIST =================
STOCKS = {
    "RELIANCE.NS":   "RELIANCE-EQ",
    "TCS.NS":        "TCS-EQ",
    "HDFCBANK.NS":   "HDFCBANK-EQ",
    "ICICIBANK.NS":  "ICICIBANK-EQ",
    "INFY.NS":       "INFY-EQ",
    "SBIN.NS":       "SBIN-EQ",
    "BHARTIARTL.NS": "BHARTIARTL-EQ",
    "TATAMOTORS.NS": "TATAMOTORS-EQ",
    "AXISBANK.NS":   "AXISBANK-EQ",
    "LT.NS":         "LT-EQ"
}

# ================= SIDEBAR CONTROLS =================
st.sidebar.markdown("## ⚙️ StoxPulse AI Controls")
bypass_time = st.sidebar.toggle("🕒 24/7 Test Mode (Ignore Market Hours)", value=True)
capital = st.sidebar.number_input("💰 Paper Capital (₹)", 5000, 10000000, 50000, 5000)
risk_pct = st.sidebar.slider("🛡️ Max Risk Per Trade (%)", 0.5, 5.0, 1.0, 0.5)
min_conf = st.sidebar.slider("🧠 Min AI Confidence (%)", 55.0, 85.0, 62.0, 1.0)
min_adx = st.sidebar.slider("📈 Min Trend Strength (ADX)", 10.0, 35.0, 18.0, 1.0)
max_trades = st.sidebar.number_input("📊 Max Trades / Day", 1, 15, 4)
refresh_sec = st.sidebar.selectbox("⏱️ Auto-Scan Interval (Sec)", [30, 60, 120, 300], index=1)

selected_stocks = st.sidebar.multiselect(
    "📋 Active NSE Watchlist",
    options=list(STOCKS.keys()),
    default=["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "SBIN.NS", "BHARTIARTL.NS"]
)

# ================= BUILT-IN TECHNICAL INDICATORS (NO EXTERNAL TA LIB NEEDED) =================
def compute_indicators(df):
    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    vol = df["Volume"]

    # RSI (14)
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / (loss + 1e-9)
    df["RSI"] = 100 - (100 / (1 + rs))

    # StochRSI
    rsi_min = df["RSI"].rolling(14).min()
    rsi_max = df["RSI"].rolling(14).max()
    df["Stoch_RSI"] = (df["RSI"] - rsi_min) / (rsi_max - rsi_min + 1e-9)

    # EMA 9 & 21
    df["EMA_9"] = close.ewm(span=9, adjust=False).mean()
    df["EMA_21"] = close.ewm(span=21, adjust=False).mean()
    df["EMA_Cross"] = (df["EMA_9"] - df["EMA_21"]) / (close + 1e-9)

    # MACD Diff
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    df["MACD_Diff"] = macd - signal

    # Rolling VWAP (14)
    tp = (high + low + close) / 3.0
    df["VWAP"] = (tp * vol).rolling(14).sum() / (vol.rolling(14).sum() + 1e-9)
    df["Price_vs_VWAP"] = (close - df["VWAP"]) / (df["VWAP"] + 1e-9)

    # ATR (14)
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df["ATR"] = tr.ewm(alpha=1/14, adjust=False).mean()

    # ADX (14)
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / (df["ATR"] + 1e-9)
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / (df["ATR"] + 1e-9)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-9)
    df["ADX"] = dx.ewm(alpha=1/14, adjust=False).mean()

    # Bollinger Bands (20, 2)
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    df["BB_Upper"] = sma20 + 2 * std20
    df["BB_Lower"] = sma20 - 2 * std20
    df["BB_Position"] = (close - df["BB_Lower"]) / (df["BB_Upper"] - df["BB_Lower"] + 1e-9)

    # Volume & Returns
    df["Vol_Ratio"] = vol / (vol.rolling(20).mean() + 1.0)
    df["Hour"] = df.index.hour
    df["Minute"] = df.index.minute
    df["Return_1"] = close.pct_change(1)
    df["Return_3"] = close.pct_change(3)
    df["Target"] = (close.shift(-2) > close).astype(int)
    return df

@st.cache_data(ttl=45)
def analyze_stock(symbol):
    try:
        df = yf.download(symbol, period="60d", interval="15m", auto_adjust=True, progress=False)
        if df is None or df.empty or len(df) < 60:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if df.index.tz is not None:
            df.index = df.index.tz_convert(IST)

        df = compute_indicators(df)
        latest = df.iloc[-1:].copy()
        train = df.dropna().iloc[:-2]
        if len(train) < 30:
            return None

        features = [
            "RSI", "Stoch_RSI", "EMA_Cross", "MACD_Diff",
            "Price_vs_VWAP", "ADX", "Vol_Ratio", "BB_Position",
            "ATR", "Hour", "Minute", "Return_1", "Return_3"
        ]

        model = RandomForestClassifier(n_estimators=150, max_depth=10, min_samples_split=8, random_state=42, n_jobs=-1)
        model.fit(train[features], train["Target"])

        pred = int(model.predict(latest[features])[0])
        conf = float(model.predict_proba(latest[features])[0][pred] * 100)

        test_slice = train.iloc[-150:].copy()
        test_slice["Pred"] = model.predict(test_slice[features])
        test_slice["Conf"] = model.predict_proba(test_slice[features]).max(axis=1) * 100

        return {
            "df": df,
            "test_slice": test_slice,
            "price": float(latest["Close"].values[0]),
            "vwap": float(latest["VWAP"].values[0]),
            "rsi": float(latest["RSI"].values[0]),
            "atr": float(latest["ATR"].values[0]),
            "adx": float(latest["ADX"].values[0]),
            "pred": pred,
            "conf": conf
        }
    except Exception:
        return None

def is_market_open():
    if bypass_time:
        return True, "24/7 TEST MODE"
    now = now_ist()
    if now.weekday() >= 5:
        return False, "WEEKEND CLOSED"
    if dt_time(9, 20) <= now.time() <= dt_time(15, 5):
        return True, "NSE LIVE OPEN"
    return False, "OUTSIDE HOURS"

def place_paper_trade(sym, side, qty, price, sl_pts, tgt_pts):
    sl_price = round(price - sl_pts if side == "BUY" else price + sl_pts, 2)
    tgt_price = round(price + tgt_pts if side == "BUY" else price - tgt_pts, 2)
    st.session_state.traded_today.add(sym)
    st.session_state.positions.insert(0, {
        "sym_raw": sym,
        "Time": now_ist().strftime("%H:%M:%S"),
        "Stock": STOCKS[sym],
        "Side": side,
        "Qty": qty,
        "Entry": round(price, 2),
        "LTP": round(price, 2),
        "SL": sl_price,
        "Target": tgt_price,
        "PnL": 0.0,
        "Status": "🔵 OPEN"
    })

def update_positions_pnl(latest_prices):
    auto_sq_off = (not bypass_time) and (now_ist().time() >= dt_time(15, 15))
    for pos in st.session_state.positions:
        if pos["Status"] != "🔵 OPEN":
            continue
        ltp = latest_prices.get(pos["sym_raw"], pos["LTP"])
        pos["LTP"] = round(ltp, 2)
        if pos["Side"] == "BUY":
            pnl = (ltp - pos["Entry"]) * pos["Qty"]
            if ltp >= pos["Target"]:
                pos["Status"] = "✅ TARGET HIT"
            elif ltp <= pos["SL"]:
                pos["Status"] = "❌ SL HIT"
        else:
            pnl = (pos["Entry"] - ltp) * pos["Qty"]
            if ltp <= pos["Target"]:
                pos["Status"] = "✅ TARGET HIT"
            elif ltp >= pos["SL"]:
                pos["Status"] = "❌ SL HIT"
        if auto_sq_off and pos["Status"] == "🔵 OPEN":
            pos["Status"] = "⏰ 3:15 SQ-OFF"
        pos["PnL"] = round(pnl, 2)

# ================= HEADER & TOP KPIS =================
now_str = now_ist().strftime("%d %b %Y | %H:%M:%S IST")
mkt_ok, mkt_label = is_market_open()

st.markdown(f"""
<div class="pro-banner">
    <div class="pro-title">⚡ STOXPULSE AI — ALGO & CHART TERMINAL</div>
    <div class="pro-sub">15m Neural Intraday Screener • Live Candlesticks • Strategy Backtester • {mkt_label} • {now_str}</div>
</div>
""", unsafe_allow_html=True)

total_pnl = sum(p["PnL"] for p in st.session_state.positions)
pnl_cls = "kpi-green" if total_pnl >= 0 else "kpi-red"
pnl_sign = "+" if total_pnl > 0 else ""

k1, k2, k3, k4 = st.columns(4)
k1.markdown('<div class="kpi-box kpi-amber"><div class="kpi-lbl">Mode</div><div class="kpi-num">🟡 PAPER</div></div>', unsafe_allow_html=True)
k2.markdown(f'<div class="kpi-box {pnl_cls}"><div class="kpi-lbl">Today P&L</div><div class="kpi-num">{pnl_sign}₹{total_pnl:,.2f}</div></div>', unsafe_allow_html=True)
k3.markdown(f'<div class="kpi-box kpi-purple"><div class="kpi-lbl">Trades</div><div class="kpi-num">{len(st.session_state.traded_today)} / {max_trades}</div></div>', unsafe_allow_html=True)
k4.markdown(f'<div class="kpi-box {"kpi-green" if st.session_state.bot_running else "kpi-red"}"><div class="kpi-lbl">Status</div><div class="kpi-num">{"🟢 ACTIVE" if st.session_state.bot_running else "⏹️ OFF"}</div></div>', unsafe_allow_html=True)

b1, b2, b3 = st.columns([1.2, 1.2, 2])
if b1.button("▶️ START BOT", type="primary", use_container_width=True):
    st.session_state.bot_running = True
    st.rerun()
if b2.button("⏹️ STOP BOT", use_container_width=True):
    st.session_state.bot_running = False
    st.rerun()
if b3.button("🔄 Reset Day"):
    st.session_state.traded_today = set()
    st.session_state.positions = []
    st.rerun()

# ================= SCANNER EXECUTION =================
latest_prices = {}
cards_data = []
table_rows = []
stock_cache = {}
order_triggered = False

with st.spinner("⚡ StoxPulse AI market scan kar raha hai..."):
    for sym in selected_stocks:
        res = analyze_stock(sym)
        if not res:
            continue
        stock_cache[sym] = res

        price, vwap, rsi, atr, adx, pred, conf = (
            res["price"], res["vwap"], res["rsi"], res["atr"], res["adx"], res["pred"], res["conf"]
        )
        latest_prices[sym] = price
        sl_pts = max(0.5, 1.5 * atr)
        tgt_pts = max(1.0, 3.0 * atr)
        qty = max(1, int((capital * (risk_pct / 100.0)) / sl_pts))
        name = sym.replace(".NS", "")

        if sym in st.session_state.traded_today:
            action = "✔ TRADED"
            ctype = "wait"
        elif adx < min_adx:
            action = "🟡 WAIT (Sideway)"
            ctype = "wait"
        elif conf < min_conf:
            action = "🟡 WAIT (Low Conf)"
            ctype = "wait"
        elif pred == 1:
            action = "🟢 BUY"
            ctype = "buy"
            if st.session_state.bot_running and mkt_ok and len(st.session_state.traded_today) < max_trades:
                place_paper_trade(sym, "BUY", qty, price, sl_pts, tgt_pts)
                action = "🚀 BUY DONE"
                order_triggered = True
        else:
            action = "🔴 SELL"
            ctype = "sell"
            if st.session_state.bot_running and mkt_ok and len(st.session_state.traded_today) < max_trades:
                place_paper_trade(sym, "SELL", qty, price, sl_pts, tgt_pts)
                action = "🚀 SELL DONE"
                order_triggered = True

        cards_data.append({
            "name": name, "price": price, "rsi": rsi, "adx": adx,
            "conf": conf, "qty": qty, "sl": sl_pts, "tgt": tgt_pts,
            "action": action, "ctype": ctype
        })
        table_rows.append({
            "Stock": name,
            "Price": f"₹{price:.2f}",
            "VWAP": f"₹{vwap:.2f}",
            "RSI": f"{rsi:.1f}",
            "ADX": f"{adx:.1f}",
            "Conf": f"{conf:.1f}%",
            "Qty": qty,
            "SL / Tgt": f"₹{sl_pts:.1f} / ₹{tgt_pts:.1f}",
            "Action": action
        })

if st.session_state.positions:
    update_positions_pnl(latest_prices)

if order_triggered:
    st.rerun()

# ================= 3 PRO TABS =================
tab1, tab2, tab3 = st.tabs([
    "⚡ Live Algo & P&L",
    "🕯️ Candlestick Chart",
    "🧠 AI Backtest & Analysis"
])

with tab1:
    st.subheader("💰 Live Positions & Profit/Loss Ledger")
    if st.session_state.positions:
        df_pos = pd.DataFrame(st.session_state.positions).drop(columns=["sym_raw"])
        def color_pnl(val):
            if isinstance(val, (int, float)):
                return "color: #34d399; font-weight: bold;" if val > 0 else ("color: #fb7185; font-weight: bold;" if val < 0 else "")
            return ""
        st.dataframe(df_pos.style.map(color_pnl, subset=["PnL"]), use_container_width=True, hide_index=True)
    else:
        st.info("Bot Start karne par high-confidence trades aur unka Live ₹ P&L yahan dikhega.")

    st.subheader("🎯 Live Multi-Color AI Signal Cards")
    cols = st.columns(3)
    for i, item in enumerate(cards_data):
        with cols[i % 3]:
            st.markdown(f"""
            <div class="sig-card c-{item['ctype']}">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-size:17px; font-weight:800; color:#fff;">{item['name']}</span>
                    <span class="bdg-{item['ctype']}">{item['action']}</span>
                </div>
                <div style="font-size:21px; font-weight:700; color:#38bdf8; margin:5px 0;">₹{item['price']:.2f}</div>
                <div style="font-size:12px; color:#cbd5e1; display:flex; justify-content:space-between;">
                    <span>Conf: <b>{item['conf']:.1f}%</b></span>
                    <span>ADX: <b>{item['adx']:.1f}</b></span>
                    <span>RSI: <b>{item['rsi']:.1f}</b></span>
                </div>
                <hr style="border-color:rgba(255,255,255,0.1); margin:7px 0;">
                <div style="font-size:12px; color:#94a3b8; display:flex; justify-content:space-between;">
                    <span>Qty: <b style="color:#fff;">{item['qty']}</b></span>
                    <span>SL: <b style="color:#fb7185;">-₹{item['sl']:.1f}</b></span>
                    <span>Tgt: <b style="color:#34d399;">+₹{item['tgt']:.1f}</b></span>
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.subheader("📊 Complete Market Scanner Matrix")
    if table_rows:
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

with tab2:
    st.subheader("🕯️ Interactive 15m Candlestick Chart Terminal")
    if stock_cache:
        c1, c2, c3 = st.columns([2, 1, 2])
        chart_sym = c1.selectbox("Select Stock", list(stock_cache.keys()), format_func=lambda x: x.replace(".NS", ""))
        candle_count = c2.selectbox("Candles", [40, 75, 120, 200], index=1)
        overlays = c3.multiselect(
            "Overlays",
            ["EMA 9 & 21", "VWAP", "Bollinger Bands", "AI SL/Target Lines"],
            default=["EMA 9 & 21", "VWAP", "AI SL/Target Lines"]
        )

        cdata = stock_cache[chart_sym]
        df_c = cdata["df"].tail(candle_count).copy()
        df_c["TimeStr"] = df_c.index.strftime("%d %b %H:%M")

        fig = make_subplots(
            rows=3, cols=1, shared_xaxes=True,
            vertical_spacing=0.04,
            row_heights=[0.62, 0.18, 0.20],
            subplot_titles=(f"{chart_sym.replace('.NS', '')} — 15m Price Action", "Volume", "RSI (14)")
        )

        fig.add_trace(go.Candlestick(
            x=df_c["TimeStr"],
            open=df_c["Open"], high=df_c["High"], low=df_c["Low"], close=df_c["Close"],
            increasing_line_color="#10b981", decreasing_line_color="#f43f5e",
            name="Price"
        ), row=1, col=1)

        if "EMA 9 & 21" in overlays:
            fig.add_trace(go.Scatter(x=df_c["TimeStr"], y=df_c["EMA_9"], line=dict(color="#38bdf8", width=1.5), name="EMA 9"), row=1, col=1)
            fig.add_trace(go.Scatter(x=df_c["TimeStr"], y=df_c["EMA_21"], line=dict(color="#f59e0b", width=1.5), name="EMA 21"), row=1, col=1)

        if "VWAP" in overlays:
            fig.add_trace(go.Scatter(x=df_c["TimeStr"], y=df_c["VWAP"], line=dict(color="#c084fc", width=1.8, dash="dot"), name="VWAP"), row=1, col=1)

        if "Bollinger Bands" in overlays:
            fig.add_trace(go.Scatter(x=df_c["TimeStr"], y=df_c["BB_Upper"], line=dict(color="rgba(148,163,184,0.4)", width=1), name="BB Upper"), row=1, col=1)
            fig.add_trace(go.Scatter(x=df_c["TimeStr"], y=df_c["BB_Lower"], line=dict(color="rgba(148,163,184,0.4)", width=1), fill="tonexty", fillcolor="rgba(148,163,184,0.06)", name="BB Lower"), row=1, col=1)

        if "AI SL/Target Lines" in overlays:
            curr_p = cdata["price"]
            atr_v = cdata["atr"]
            if cdata["pred"] == 1:
                tgt_l = curr_p + 3.0 * atr_v
                sl_l = curr_p - 1.5 * atr_v
            else:
                tgt_l = curr_p - 3.0 * atr_v
                sl_l = curr_p + 1.5 * atr_v
            fig.add_hline(y=curr_p, line_dash="solid", line_color="#38bdf8", annotation_text=f"Entry ₹{curr_p:.1f}", row=1, col=1)
            fig.add_hline(y=tgt_l, line_dash="dash", line_color="#10b981", annotation_text=f"Target ₹{tgt_l:.1f}", row=1, col=1)
            fig.add_hline(y=sl_l, line_dash="dash", line_color="#f43f5e", annotation_text=f"SL ₹{sl_l:.1f}", row=1, col=1)

        vol_colors = ["#10b981" if c >= o else "#f43f5e" for c, o in zip(df_c["Close"], df_c["Open"])]
        fig.add_trace(go.Bar(x=df_c["TimeStr"], y=df_c["Volume"], marker_color=vol_colors, name="Volume"), row=2, col=1)

        fig.add_trace(go.Scatter(x=df_c["TimeStr"], y=df_c["RSI"], line=dict(color="#a855f7", width=1.8), name="RSI 14"), row=3, col=1)
        fig.add_hline(y=70, line_dash="dot", line_color="#f43f5e", row=3, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color="#10b981", row=3, col=1)

        fig.update_layout(
            height=650,
            template="plotly_dark",
            paper_bgcolor="#0b1120",
            plot_bgcolor="#0f172a",
            xaxis_rangeslider_visible=False,
            margin=dict(l=10, r=10, t=35, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.subheader("🧠 AI Strategy Backtest & Technical Breakdown")
    if stock_cache:
        ana_sym = st.selectbox("Select Stock for Analysis", list(stock_cache.keys()), format_func=lambda x: x.replace(".NS", ""), key="ana_sel")
        adata = stock_cache[ana_sym]
        ts = adata["test_slice"].copy()

        filtered = ts[(ts["Conf"] >= min_conf) & (ts["ADX"] >= min_adx)].copy()
        wins = 0
        losses = 0
        cum_pnl = 0.0
        eq_curve = []

        for idx, row in filtered.iterrows():
            actual_up = row["Target"] == 1
            pred_up = row["Pred"] == 1
            atr_val = max(0.5, row["ATR"])
            q = max(1, int((capital * (risk_pct / 100.0)) / (1.5 * atr_val)))
            if actual_up == pred_up:
                wins += 1
                cum_pnl += (2.0 * atr_val) * q
            else:
                losses += 1
                cum_pnl -= (1.5 * atr_val) * q
            eq_curve.append({"Time": idx.strftime("%d %b %H:%M"), "Cumulative_PnL": round(cum_pnl, 2)})

        tot_sig = wins + losses
        win_rate = (wins / tot_sig * 100) if tot_sig > 0 else 0.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Backtest Signals", f"{tot_sig}")
        m2.metric("AI Win Rate", f"{win_rate:.1f}%")
        m3.metric("Wins / Losses", f"{wins}W / {losses}L")
        m4.metric("Simulated P&L", f"₹{cum_pnl:,.2f}")

        if eq_curve:
            df_eq = pd.DataFrame(eq_curve)
            fig_eq = go.Figure()
            fig_eq.add_trace(go.Scatter(
                x=df_eq["Time"], y=df_eq["Cumulative_PnL"],
                mode="lines+markers",
                line=dict(color="#10b981" if cum_pnl >= 0 else "#f43f5e", width=3),
                fill="tozeroy",
                fillcolor="rgba(16, 185, 129, 0.12)" if cum_pnl >= 0 else "rgba(244, 63, 94, 0.12)",
                name="Equity Curve (₹)"
            ))
            fig_eq.update_layout(
                title=f"{ana_sym.replace('.NS', '')} — AI Strategy Profit Growth Curve",
                height=340,
                template="plotly_dark",
                paper_bgcolor="#0b1120",
                plot_bgcolor="#0f172a",
                margin=dict(l=10, r=10, t=40, b=10)
            )
            st.plotly_chart(fig_eq, use_container_width=True)
        else:
            st.warning("Is stock mein pichle 150 candles mein aapke filter ke mutabik signal nahi mila. Sidebar se Min Confidence thoda kam karke check karein.")

        st.markdown("#### 📌 Live Technical Indicator Scorecard")
        last_row = adata["df"].iloc[-1]
        tech_summary = pd.DataFrame([
            {"Indicator": "Trend (EMA 9 vs 21)", "Value": f"{last_row['EMA_9']:.2f} vs {last_row['EMA_21']:.2f}", "Signal": "🟢 Bullish" if last_row["EMA_9"] > last_row["EMA_21"] else "🔴 Bearish"},
            {"Indicator": "Institutional Level (VWAP)", "Value": f"₹{last_row['VWAP']:.2f}", "Signal": "🟢 Above VWAP" if last_row["Close"] > last_row["VWAP"] else "🔴 Below VWAP"},
            {"Indicator": "Momentum (RSI 14)", "Value": f"{last_row['RSI']:.1f}", "Signal": "⚠️ Overbought" if last_row["RSI"] > 70 else ("⚠️ Oversold" if last_row["RSI"] < 30 else "🟢 Neutral Zone")},
            {"Indicator": "Trend Power (ADX 14)", "Value": f"{last_row['ADX']:.1f}", "Signal": "🔥 Strong Trend" if last_row["ADX"] >= 20 else "🟡 Weak / Sideway"},
            {"Indicator": "Volatility (ATR 14)", "Value": f"₹{last_row['ATR']:.2f}", "Signal": f"SL: ₹{1.5*last_row['ATR']:.1f} | Tgt: ₹{3.0*last_row['ATR']:.1f}"}
        ])
        st.dataframe(tech_summary, use_container_width=True, hide_index=True)

# Auto-Refresh Loop
if st.session_state.bot_running:
    time.sleep(refresh_sec)
    st.rerun()
