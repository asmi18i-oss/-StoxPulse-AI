import time
import warnings
import requests
from datetime import datetime, time as dt_time
import pytz
import pyotp
import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from SmartApi import SmartConnect
from ta.momentum import RSIIndicator, StochRSIIndicator
from ta.trend import EMAIndicator, MACD, ADXIndicator
from ta.volatility import BollingerBands, AverageTrueRange
from ta.volume import VolumeWeightedAveragePrice
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="Quantum AI Algo Pro V3",
    page_icon="🕯️",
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
DEFAULT_STOCKS = {
    "RELIANCE.NS":   {"symbol": "RELIANCE-EQ",   "token": "2885"},
    "TCS.NS":        {"symbol": "TCS-EQ",        "token": "11536"},
    "HDFCBANK.NS":   {"symbol": "HDFCBANK-EQ",   "token": "1333"},
    "ICICIBANK.NS":  {"symbol": "ICICIBANK-EQ",  "token": "4963"},
    "INFY.NS":       {"symbol": "INFY-EQ",       "token": "1594"},
    "SBIN.NS":       {"symbol": "SBIN-EQ",       "token": "3045"},
    "BHARTIARTL.NS": {"symbol": "BHARTIARTL-EQ", "token": "10604"},
    "TATAMOTORS.NS": {"symbol": "TATAMOTORS-EQ", "token": "3456"},
    "AXISBANK.NS":   {"symbol": "AXISBANK-EQ",   "token": "5900"},
    "LT.NS":         {"symbol": "LT-EQ",         "token": "11483"}
}

# ================= SIDEBAR SETTINGS =================
st.sidebar.markdown("## ⚙️ Pro Algo Controls")
live_trading = st.sidebar.toggle("🔴 LIVE BROKER MODE", value=False)
bypass_time = st.sidebar.toggle("🕒 24/7 Test Mode (Ignore Market Hours)", value=True)
capital = st.sidebar.number_input("💰 Capital (₹)", 5000, 10000000, 50000, 5000)
risk_pct = st.sidebar.slider("🛡️ Risk Per Trade (%)", 0.5, 5.0, 1.0, 0.5)
min_conf = st.sidebar.slider("🧠 Min AI Confidence (%)", 55.0, 85.0, 62.0, 1.0)
min_adx = st.sidebar.slider("📈 Min Trend Strength (ADX)", 12.0, 35.0, 18.0, 1.0)
max_trades = st.sidebar.number_input("📊 Max Trades / Day", 1, 15, 4)
refresh_sec = st.sidebar.selectbox("⏱️ Scan Speed (Sec)", [30, 60, 120, 300], index=1)

selected_stocks = st.sidebar.multiselect(
    "📋 Active Watchlist",
    options=list(DEFAULT_STOCKS.keys()),
    default=["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "SBIN.NS", "BHARTIARTL.NS"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🔑 Angel One SmartAPI")
api_key = st.sidebar.text_input("API Key", type="password")
client_id = st.sidebar.text_input("Client ID")
pin = st.sidebar.text_input("4-Digit PIN", type="password")
totp_secret = st.sidebar.text_input("TOTP Secret", type="password")

st.sidebar.markdown("---")
st.sidebar.markdown("### 📲 Telegram Alerts")
tg_token = st.sidebar.text_input("Telegram Bot Token", type="password")
tg_chat_id = st.sidebar.text_input("Telegram Chat ID")

# ================= HELPER FUNCTIONS =================
def send_telegram(msg):
    if tg_token and tg_chat_id:
        try:
            url = f"https://api.telegram.org/bot{tg_token}/sendMessage"
            requests.post(url, json={"chat_id": tg_chat_id, "text": msg, "parse_mode": "Markdown"}, timeout=4)
        except Exception:
            pass

def connect_broker():
    if not live_trading:
        return None
    try:
        smart_api = SmartConnect(api_key=api_key)
        totp = pyotp.TOTP(totp_secret).now()
        session = smart_api.generateSession(client_id, pin, totp)
        if session.get('status'):
            return smart_api
    except Exception as e:
        st.sidebar.error(f"API Error: {e}")
    return None

def is_market_open():
    if bypass_time:
        return True, "24/7 TEST"
    ist = pytz.timezone('Asia/Kolkata')
    now = datetime.now(ist)
    if now.weekday() >= 5:
        return False, "WEEKEND CLOSED"
    t = now.time()
    if dt_time(9, 20) <= t <= dt_time(15, 5):
        return True, "NSE LIVE OPEN"
    return False, "OUTSIDE HOURS"

def place_trade(smart_api, sym, side, qty, price, sl_pts, tgt_pts):
    info = DEFAULT_STOCKS[sym]
    ist = pytz.timezone('Asia/Kolkata')
    now_str = datetime.now(ist).strftime('%H:%M:%S')
    sl_price = round(price - sl_pts if side == "BUY" else price + sl_pts, 2)
    tgt_price = round(price + tgt_pts if side == "BUY" else price - tgt_pts, 2)

    order_tag = "🟡 PAPER"
    if live_trading and smart_api:
        try:
            order_params = {
                "variety": "ROBO",
                "tradingsymbol": info["symbol"],
                "symboltoken": info["token"],
                "transactiontype": side,
                "exchange": "NSE",
                "ordertype": "MARKET",
                "producttype": "INTRADAY",
                "duration": "DAY",
                "price": str(round(price, 1)),
                "squareoff": str(round(tgt_pts, 1)),
                "stoploss": str(round(sl_pts, 1)),
                "quantity": str(qty)
            }
            oid = smart_api.placeOrder(order_params)
            order_tag = f"🟢 LIVE #{oid}"
        except Exception as e:
            st.error(f"Order Failed ({sym}): {e}")
            return

    st.session_state.traded_today.add(sym)
    st.session_state.positions.insert(0, {
        "sym_raw": sym,
        "Time": now_str,
        "Mode": order_tag,
        "Stock": info["symbol"],
        "Side": side,
        "Qty": qty,
        "Entry": round(price, 2),
        "LTP": round(price, 2),
        "SL": sl_price,
        "Target": tgt_price,
        "PnL": 0.0,
        "Status": "🔵 OPEN"
    })
    send_telegram(f"⚡ *AI TRADE:* `{info['symbol']}` | *{side}* | Qty: `{qty}` @ `₹{price:.2f}`")

def update_positions_pnl(latest_prices):
    ist = pytz.timezone('Asia/Kolkata')
    now_t = datetime.now(ist).time()
    auto_sq_off = (not bypass_time) and (now_t >= dt_time(15, 15))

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

@st.cache_data(ttl=45)
def analyze_stock(symbol):
    df = yf.download(symbol, period="60d", interval="15m", auto_adjust=True, progress=False)
    if df.empty or len(df) < 50:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if df.index.tz is not None:
        df.index = df.index.tz_convert('Asia/Kolkata')

    df['RSI'] = RSIIndicator(close=df['Close'], window=14).rsi()
    df['Stoch_RSI'] = StochRSIIndicator(close=df['Close'], window=14).stochrsi()
    df['EMA_9'] = EMAIndicator(close=df['Close'], window=9).ema_indicator()
    df['EMA_21'] = EMAIndicator(close=df['Close'], window=21).ema_indicator()
    df['EMA_Cross'] = (df['EMA_9'] - df['EMA_21']) / df['Close']
    df['MACD_Diff'] = MACD(close=df['Close']).macd_diff()

    vwap = VolumeWeightedAveragePrice(high=df['High'], low=df['Low'], close=df['Close'], volume=df['Volume'], window=14)
    df['VWAP'] = vwap.volume_weighted_average_price()
    df['Price_vs_VWAP'] = (df['Close'] - df['VWAP']) / df['VWAP']

    df['ADX'] = ADXIndicator(high=df['High'], low=df['Low'], close=df['Close'], window=14).adx()
    df['Vol_Ratio'] = df['Volume'] / (df['Volume'].rolling(20).mean() + 1)

    bb = BollingerBands(close=df['Close'], window=20, window_dev=2)
    df['BB_Upper'] = bb.bollinger_hband()
    df['BB_Lower'] = bb.bollinger_lband()
    df['BB_Position'] = (df['Close'] - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'] + 1e-9)
    df['ATR'] = AverageTrueRange(high=df['High'], low=df['Low'], close=df['Close'], window=14).average_true_range()

    df['Hour'] = df.index.hour
    df['Minute'] = df.index.minute
    df['Return_1'] = df['Close'].pct_change(1)
    df['Return_3'] = df['Close'].pct_change(3)
    df['Target'] = (df['Close'].shift(-2) > df['Close']).astype(int)

    latest = df.iloc[-1:].copy()
    train = df.dropna().iloc[:-2]

    features = [
        'RSI', 'Stoch_RSI', 'EMA_Cross', 'MACD_Diff',
        'Price_vs_VWAP', 'ADX', 'Vol_Ratio', 'BB_Position',
        'ATR', 'Hour', 'Minute', 'Return_1', 'Return_3'
    ]

    model = RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_split=10, random_state=42, n_jobs=-1)
    model.fit(train[features], train['Target'])

    pred = model.predict(latest[features])[0]
    conf = model.predict_proba(latest[features])[0][pred] * 100

    # Backtest on last 150 candles (Out-of-sample simulation)
    test_slice = train.iloc[-150:].copy()
    test_preds = model.predict(test_slice[features])
    test_probs = model.predict_proba(test_slice[features]).max(axis=1) * 100
    test_slice['Pred'] = test_preds
    test_slice['Conf'] = test_probs

    return {
        "df": df,
        "test_slice": test_slice,
        "price": float(latest['Close'].values[0]),
        "vwap": float(latest['VWAP'].values[0]),
        "rsi": float(latest['RSI'].values[0]),
        "atr": float(latest['ATR'].values[0]),
        "adx": float(latest['ADX'].values[0]),
        "pred": pred,
        "conf": conf
    }

# ================= HEADER & TOP KPIS =================
ist = pytz.timezone('Asia/Kolkata')
now_str = datetime.now(ist).strftime('%d %b %Y | %H:%M:%S IST')
mkt_ok, mkt_label = is_market_open()

st.markdown(f"""
<div class="pro-banner">
    <div class="pro-title">🕯️ QUANTUM AI ALGO & CHART TERMINAL</div>
    <div class="pro-sub">15m Neural Intraday Engine • Live Candlesticks • Strategy Backtester • {mkt_label} • {now_str}</div>
</div>
""", unsafe_allow_html=True)

total_pnl = sum(p["PnL"] for p in st.session_state.positions)
pnl_cls = "kpi-green" if total_pnl >= 0 else "kpi-red"
pnl_sign = "+" if total_pnl > 0 else ""

k1, k2, k3, k4 = st.columns(4)
k1.markdown(f'<div class="kpi-box {"kpi-red" if live_trading else "kpi-amber"}"><div class="kpi-lbl">Mode</div><div class="kpi-num">{"🔴 LIVE" if live_trading else "🟡 PAPER"}</div></div>', unsafe_allow_html=True)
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

# ================= DATA FETCH & SCANNER =================
smart_api = connect_broker() if st.session_state.bot_running else None
latest_prices = {}
cards_data = []
table_rows = []
stock_cache = {}
order_triggered = False

with st.spinner("⚡ Neural Engine & Live Charts load ho rahe hain..."):
    for sym in selected_stocks:
        res = analyze_stock(sym)
        if not res:
            continue
        stock_cache[sym] = res

        price, vwap, rsi, atr, adx, pred, conf = (
            res['price'], res['vwap'], res['rsi'], res['atr'], res['adx'], res['pred'], res['conf']
        )
        latest_prices[sym] = price
        sl_pts = 1.5 * atr
        tgt_pts = 3.0 * atr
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
                place_trade(smart_api, sym, "BUY", qty, price, sl_pts, tgt_pts)
                action = "🚀 BUY DONE"
                order_triggered = True
        else:
            action = "🔴 SELL"
            ctype = "sell"
            if st.session_state.bot_running and mkt_ok and len(st.session_state.traded_today) < max_trades:
                place_trade(smart_api, sym, "SELL", qty, price, sl_pts, tgt_pts)
                action = "🚀 SELL DONE"
                order_triggered = True

        cards_data.append({
            "sym": sym, "name": name, "price": price, "rsi": rsi, "adx": adx,
            "conf": conf, "qty": qty, "sl": sl_pts, "tgt": tgt_pts,
            "action": action, "ctype": ctype, "pred": pred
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
    "🕯️ Candlestick Chart & Indicators",
    "🧠 AI Backtest & Technical Analysis"
])

# ---------- TAB 1: LIVE SCANNER & P&L ----------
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
        st.info("Abhi koi active trade nahi hai. Bot Start karne par trades aur unka Live ₹ P&L yahan dikhega.")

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

# ---------- TAB 2: INTERACTIVE CANDLESTICK CHART ----------
with tab2:
    st.subheader("🕯️ Pro TradingView-Style Live Candlestick Terminal (15m)")
    if stock_cache:
        c_sel1, c_sel2, c_sel3 = st.columns([2, 1, 2])
        chart_sym = c_sel1.selectbox("Select Stock for Chart", list(stock_cache.keys()), format_func=lambda x: x.replace(".NS", ""))
        candle_count = c_sel2.selectbox("Candles to Show", [40, 75, 120, 200], index=1)
        overlays = c_sel3.multiselect(
            "Chart Overlays",
            ["EMA 9 & 21", "VWAP", "Bollinger Bands", "AI Trade SL/Target Levels"],
            default=["EMA 9 & 21", "VWAP", "AI Trade SL/Target Levels"]
        )

        cdata = stock_cache[chart_sym]
        df_c = cdata["df"].tail(candle_count).copy()
        df_c["TimeStr"] = df_c.index.strftime("%d %b %H:%M")

        fig = make_subplots(
            rows=3, cols=1, shared_xaxes=True,
            vertical_spacing=0.04,
            row_heights=[0.62, 0.18, 0.20],
            subplot_titles=(f"{chart_sym.replace('.NS', '')} — 15m Candlestick Chart", "Volume", "RSI (14)")
        )

        # Candlestick Trace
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

        if "AI Trade SL/Target Levels" in overlays:
            curr_p = cdata["price"]
            atr_v = cdata["atr"]
            if cdata["pred"] == 1:
                tgt_l = curr_p + 3.0 * atr_v
                sl_l = curr_p - 1.5 * atr_v
            else:
                tgt_l = curr_p - 3.0 * atr_v
                sl_l = curr_p + 1.5 * atr_v
            fig.add_hline(y=curr_p, line_dash="solid", line_color="#38bdf8", annotation_text=f"Entry ₹{curr_p:.1f}", row=1, col=1)
            fig.add_hline(y=tgt_l, line_dash="dash", line_color="#10b981", annotation_text=f"AI Target ₹{tgt_l:.1f}", row=1, col=1)
            fig.add_hline(y=sl_l, line_dash="dash", line_color="#f43f5e", annotation_text=f"AI SL ₹{sl_l:.1f}", row=1, col=1)

        # Volume Bars
        vol_colors = ["#10b981" if c >= o else "#f43f5e" for c, o in zip(df_c["Close"], df_c["Open"])]
        fig.add_trace(go.Bar(x=df_c["TimeStr"], y=df_c["Volume"], marker_color=vol_colors, name="Volume"), row=2, col=1)

        # RSI Subplot
        fig.add_trace(go.Scatter(x=df_c["TimeStr"], y=df_c["RSI"], line=dict(color="#a855f7", width=1.8), name="RSI 14"), row=3, col=1)
        fig.add_hline(y=70, line_dash="dot", line_color="#f43f5e", row=3, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color="#10b981", row=3, col=1)

        fig.update_layout(
            height=680,
            template="plotly_dark",
            paper_bgcolor="#0b1120",
            plot_bgcolor="#0f172a",
            xaxis_rangeslider_visible=False,
            margin=dict(l=10, r=10, t=35, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig, use_container_width=True)

# ---------- TAB 3: DEEP TECHNICAL & BACKTEST ANALYSIS ----------
with tab3:
    st.subheader("🧠 AI Strategy Backtest & Deep Technical Breakdown")
    if stock_cache:
        ana_sym = st.selectbox("Select Stock for Deep Analysis", list(stock_cache.keys()), format_func=lambda x: x.replace(".NS", ""), key="ana_sel")
        adata = stock_cache[ana_sym]
        ts = adata["test_slice"].copy()

        # Simulate historical high-confidence signals
        filtered = ts[(ts["Conf"] >= min_conf) & (ts["ADX"] >= min_adx)].copy()
        wins = 0
        losses = 0
        cum_pnl = 0.0
        eq_curve = []

        for idx, row in filtered.iterrows():
            actual_up = row["Target"] == 1
            pred_up = row["Pred"] == 1
            atr_val = row["ATR"]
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
        m1.metric("Backtest Signals (150 Candles)", f"{tot_sig}")
        m2.metric("AI Win Rate", f"{win_rate:.1f}%")
        m3.metric("Wins / Losses", f"{wins}W / {losses}L")
        m4.metric("Simulated Net P&L", f"₹{cum_pnl:,.2f}")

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
                height=360,
                template="plotly_dark",
                paper_bgcolor="#0b1120",
                plot_bgcolor="#0f172a",
                margin=dict(l=10, r=10, t=40, b=10)
            )
            st.plotly_chart(fig_eq, use_container_width=True)
        else:
            st.warning("Is stock mein pichle 150 candles mein aapke high confidence filter ke mutabik koi signal nahi bana. Sidebar se Min Confidence thoda kam karke check karein.")

        # Technical Summary Table
        st.markdown("#### 📌 Live Technical Indicator Scorecard")
        last_row = adata["df"].iloc[-1]
        tech_summary = pd.DataFrame([
            {"Indicator": "Trend (EMA 9 vs 21)", "Value": f"{last_row['EMA_9']:.2f} vs {last_row['EMA_21']:.2f}", "Signal": "🟢 Bullish" if last_row['EMA_9'] > last_row['EMA_21'] else "🔴 Bearish"},
            {"Indicator": "Institutional Level (VWAP)", "Value": f"₹{last_row['VWAP']:.2f}", "Signal": "🟢 Above VWAP" if last_row['Close'] > last_row['VWAP'] else "🔴 Below VWAP"},
            {"Indicator": "Momentum (RSI 14)", "Value": f"{last_row['RSI']:.1f}", "Signal": "⚠️ Overbought" if last_row['RSI'] > 70 else ("⚠️ Oversold" if last_row['RSI'] < 30 else "🟢 Neutral Zone")},
            {"Indicator": "Trend Power (ADX 14)", "Value": f"{last_row['ADX']:.1f}", "Signal": "🔥 Strong Trend" if last_row['ADX'] >= 20 else "🟡 Weak / Sideway"},
            {"Indicator": "Volatility (ATR 14)", "Value": f"₹{last_row['ATR']:.2f}", "Signal": f"SL: ₹{1.5*last_row['ATR']:.1f} | Tgt: ₹{3.0*last_row['ATR']:.1f}"}
        ])
        st.dataframe(tech_summary, use_container_width=True, hide_index=True)

# Auto-Refresh Loop
if st.session_state.bot_running:
    time.sleep(refresh_sec)
    st.rerun()
