import asyncio
import html
import io
import json
import os
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer

import matplotlib
matplotlib.use("Agg")
import mplfinance as mpf
import pandas as pd
import requests
import yfinance as yf
from cryptography.fernet import Fernet
from telegram import ReplyKeyboardMarkup, Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

# Secrets come from environment variables. Never write them in this file.
BOT_TOKEN = os.environ.get("BOT_TOKEN", "")
GEMINI_KEY = os.environ.get("GEMINI_KEY", "")
FERNET_KEY = os.environ.get("FERNET_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

# These providers speak the OpenAI chat format. Model names change over time:
# override one with an environment variable such as GROQ_MODEL.
PROVIDERS = {
    "openai": ("https://api.openai.com/v1", "gpt-4o-mini"),
    "groq": ("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
    "openrouter": ("https://openrouter.ai/api/v1", "openrouter/free"),
    "mistral": ("https://api.mistral.ai/v1", "mistral-small-latest"),
    "cerebras": ("https://api.cerebras.ai/v1", "llama-3.3-70b"),
    "nvidia": ("https://integrate.api.nvidia.com/v1", "meta/llama-3.3-70b-instruct"),
    "cohere": ("https://api.cohere.ai/compatibility/v1", "command-r7b-12-2024"),
    "sambanova": ("https://api.sambanova.ai/v1", "Meta-Llama-3.3-70B-Instruct"),
    "together": ("https://api.together.xyz/v1", "meta-llama/Llama-3.3-70B-Instruct-Turbo-Free"),
}
AI_NAMES = ["gemini"] + list(PROVIDERS)

FOREX = {
    "EUR/USD": "EURUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "USDJPY=X",
    "AUD/USD": "AUDUSD=X",
    "USD/CAD": "USDCAD=X",
    "USD/CHF": "USDCHF=X",
    "NZD/USD": "NZDUSD=X",
    "EUR/GBP": "EURGBP=X",
    "EUR/JPY": "EURJPY=X",
    "GBP/JPY": "GBPJPY=X",
    "AUD/JPY": "AUDJPY=X",
    "EUR/AUD": "EURAUD=X",
    "EUR/CAD": "EURCAD=X",
    "EUR/CHF": "EURCHF=X",
    "GBP/AUD": "GBPAUD=X",
    "GBP/CAD": "GBPCAD=X",
    "AUD/CAD": "AUDCAD=X",
    "CAD/JPY": "CADJPY=X",
    "CHF/JPY": "CHFJPY=X",
    "NZD/JPY": "NZDJPY=X",
}
CRYPTO = {
    "BTC/USD": "BTCUSDT",
    "ETH/USD": "ETHUSDT",
    "SOL/USD": "SOLUSDT",
    "BNB/USD": "BNBUSDT",
    "XRP/USD": "XRPUSDT",
    "ADA/USD": "ADAUSDT",
    "DOGE/USD": "DOGEUSDT",
    "LTC/USD": "LTCUSDT",
    "AVAX/USD": "AVAXUSDT",
    "LINK/USD": "LINKUSDT",
    "TRX/USD": "TRXUSDT",
    "DOT/USD": "DOTUSDT",
    "POL/USD": "POLUSDT",
    "SHIB/USD": "SHIBUSDT",
    "ATOM/USD": "ATOMUSDT",
    "NEAR/USD": "NEARUSDT",
}
TFS = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600}
YF_TF = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "60m"}
DHAKA = timezone(timedelta(hours=6))
DISCLAIMER = "AI signal only, not financial advice."
PAGE = 4
MENU = ReplyKeyboardMarkup([["Trading"], ["My AI", "Stop"]], resize_keyboard=True)
RUNNING = ReplyKeyboardMarkup([["Stop"]], resize_keyboard=True)
chart_lock = threading.Lock()

db = sqlite3.connect("bot.db")
db.execute("""CREATE TABLE IF NOT EXISTS users(
  id INTEGER PRIMARY KEY, market TEXT, tf TEXT DEFAULT '5m',
  active INTEGER DEFAULT 0, provider TEXT, enc_key TEXT)""")
last_sent = {}
last_error = {}


class MarketClosed(Exception):
    pass


# ---------- keep-alive web page (for Render + UptimeRobot) ----------
class Ping(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")

    def do_HEAD(self):
        self.send_response(200)
        self.end_headers()

    def log_message(self, *args):
        pass


def run_web():
    port = int(os.environ.get("PORT", "10000"))
    HTTPServer(("0.0.0.0", port), Ping).serve_forever()


# ---------- user settings ----------
def get_user(uid):
    db.execute("INSERT OR IGNORE INTO users(id) VALUES(?)", (uid,))
    db.commit()
    row = db.execute("SELECT market,tf,active,provider,enc_key FROM users WHERE id=?", (uid,)).fetchone()
    return dict(zip(["market", "tf", "active", "provider", "enc_key"], row))


def set_user(uid, **values):
    get_user(uid)
    for column, value in values.items():
        db.execute(f"UPDATE users SET {column}=? WHERE id=?", (value, uid))
    db.commit()


# ---------- market data ----------
def get_candles(symbol, tf):
    if symbol in CRYPTO:
        # public market-data host: no API key, also works from US servers
        r = requests.get("https://data-api.binance.vision/api/v3/klines",
                         params={"symbol": CRYPTO[symbol], "interval": tf, "limit": 60}, timeout=10)
        r.raise_for_status()
        df = pd.DataFrame(r.json()).iloc[:, :6]
        df.columns = ["t", "Open", "High", "Low", "Close", "Volume"]
        df.index = pd.to_datetime(df["t"], unit="ms", utc=True)
    else:
        df = yf.download(FOREX[symbol], period="5d", interval=YF_TF[tf], progress=False)
        if df.empty:
            raise MarketClosed()
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    df = df[["Open", "High", "Low", "Close", "Volume"]].astype(float).dropna().tail(60)
    if len(df) < 30:
        raise MarketClosed()
    newest = df.index[-1]
    newest = newest.tz_localize("UTC") if newest.tzinfo is None else newest.tz_convert("UTC")
    if time.time() - newest.timestamp() > max(TFS[tf] * 3, 900):
        raise MarketClosed()
    return df


def indicators(df):
    close = df["Close"]
    diff = close.diff()
    gain = diff.clip(lower=0).rolling(14).mean().iloc[-1]
    loss = -diff.clip(upper=0).rolling(14).mean().iloc[-1]
    if loss == 0:
        rsi = 100.0 if gain > 0 else 50.0
    else:
        rsi = 100 - 100 / (1 + gain / loss)
    macd = close.ewm(span=12).mean() - close.ewm(span=26).mean()
    return {"rsi": round(float(rsi), 1),
            "ema9": round(float(close.ewm(span=9).mean().iloc[-1]), 8),
            "ema21": round(float(close.ewm(span=21).mean().iloc[-1]), 8),
            "macd": round(float(macd.iloc[-1]), 8),
            "last": round(float(close.iloc[-1]), 8)}


# ---------- AI ----------
PROMPT = ("You are a trading analyst. Given the last candles and indicators, predict the NEXT candle. "
          'Reply ONLY as JSON: {{"direction":"UP" or "DOWN","confidence":"Low" or "Medium" or "High"}}.\n'
          "Market: {m}, timeframe: {tf}\nIndicators: {ind}\nLast 15 candles (OHLC): {c}")


def model_of(provider):
    if provider in PROVIDERS:
        return os.environ.get(provider.upper() + "_MODEL", PROVIDERS[provider][1])
    return GEMINI_MODEL


def ask_ai(provider, key, text):
    if provider in PROVIDERS:
        r = requests.post(PROVIDERS[provider][0] + "/chat/completions",
                          headers={"Authorization": f"Bearer {key}"}, timeout=30,
                          json={"model": model_of(provider),
                                "messages": [{"role": "user", "content": text}]})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    # key goes in a header so it can never show up in an error message
    r = requests.post(url, headers={"x-goog-api-key": key}, timeout=30,
                      json={"contents": [{"parts": [{"text": text}]}]})
    r.raise_for_status()
    parts = r.json()["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts if not p.get("thought"))


def parse_signal(raw):
    data = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
    direction = str(data["direction"]).upper()
    confidence = str(data["confidence"]).title()
    if direction not in ("UP", "DOWN") or confidence not in ("Low", "Medium", "High"):
        raise ValueError("unexpected AI answer")
    return direction, confidence


# ---------- signal ----------
PREMIUM = mpf.make_mpf_style(
    base_mpf_style="nightclouds",
    marketcolors=mpf.make_marketcolors(up="#26a69a", down="#ef5350", inherit=True),
    facecolor="#0f141a", figcolor="#0f141a", edgecolor="#2a3441", gridcolor="#1c2530")


def make_chart(df, title):
    buf = io.BytesIO()
    local = df.tail(30).copy()
    local.index = pd.DatetimeIndex(local.index).tz_convert(DHAKA) if local.index.tz else local.index
    with chart_lock:   # matplotlib is not thread-safe
        mpf.plot(local, type="candle", title=title, style=PREMIUM, mav=(9,), figsize=(8, 5),
                 savefig=dict(fname=buf, format="png", dpi=100))
    buf.seek(0)
    return buf


def build_signal(u, next_open):
    symbol, tf = u["market"], u["tf"]
    df = get_candles(symbol, tf)
    ind = indicators(df)
    text = PROMPT.format(m=symbol, tf=tf, ind=ind, c=df.tail(15)[["Open", "High", "Low", "Close"]]
                         .round(8).values.tolist())
    if u["enc_key"]:
        provider = u["provider"]
        key = Fernet(FERNET_KEY.encode()).decrypt(u["enc_key"].encode()).decode()
    else:
        provider, key = "gemini", GEMINI_KEY
    direction, confidence = parse_signal(ask_ai(provider, key, text))
    up = direction == "UP"
    at = datetime.fromtimestamp(next_open, DHAKA).strftime("%H:%M")
    bars = {"Low": "🟩⬜⬜", "Medium": "🟩🟩⬜", "High": "🟩🟩🟩"}[confidence]
    rsi = ind["rsi"]
    mood = "overbought" if rsi >= 70 else "oversold" if rsi <= 30 else "neutral"
    message = (
        f"💎 <b>{html.escape(symbol)}</b>  •  ⏱ {tf}\n"
        f"━━━━━━━━━━━━━━━\n"
        f"{'🟢 ▲ <b>BUY NOW</b>' if up else '🔴 ▼ <b>SELL NOW</b>'}\n"
        f"🎯 Next candle <b>{at}</b>  →  <b>{direction}</b>\n"
        f"━━━━━━━━━━━━━━━\n"
        f"📊 Confidence  {bars}  <b>{confidence}</b>\n"
        f"📈 RSI  <b>{rsi}</b>  ({mood})\n"
        f"🤖 AI  <b>{html.escape(provider)}</b>  <i>{html.escape(model_of(provider))}</i>\n"
        f"━━━━━━━━━━━━━━━\n"
        f"<i>{DISCLAIMER}</i>")
    return message, make_chart(df, symbol), direction


FRAMES = ["◐", "◓", "◑", "◒"]
STEPS = ["Reading candles", "Checking RSI and EMA", "Asking the AI", "Drawing the chart"]


async def spin(note, label, stop):
    i = 0
    while not stop.is_set():
        try:
            await note.edit_text(f"{FRAMES[i % 4]} Analyzing {label}\n{STEPS[(i // 2) % 4]}...")
        except Exception:
            pass
        i += 1
        await asyncio.sleep(2)


async def report_result(app, uid, symbol, tf, open_time, direction):
    # wait for the predicted candle to close, then compare its open and close
    await asyncio.sleep(max(0, open_time + TFS[tf] + 5 - time.time()))
    target = pd.Timestamp(open_time, unit="s", tz="UTC")
    at = datetime.fromtimestamp(open_time, DHAKA).strftime("%H:%M")
    text = f"{symbol} {tf} {at}: result not available."
    for _ in range(12):
        try:
            df = await asyncio.to_thread(get_candles, symbol, tf)
            index = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
            found = df[index == target]
            # crypto is final once the time has passed; forex data lags, so wait for a newer candle
            if len(found) and (symbol in CRYPTO or index[-1] > target):
                o, c = float(found["Open"].iloc[0]), float(found["Close"].iloc[0])
                if c == o:
                    head = "➖ <b>Trade draw</b>"
                elif (c > o) == (direction == "UP"):
                    head = "✅ <b>Trade win</b>  🏆"
                else:
                    head = "❌ <b>Trade loss</b>"
                text = (f"{head}\n━━━━━━━━━━━━━━━\n💎 {symbol}  •  ⏱ {tf}  •  {at} ({direction})\n"
                        f"Open <code>{o:.8g}</code>  →  Close <code>{c:.8g}</code>")
                break
        except Exception as e:
            print("result check:", type(e).__name__)
        await asyncio.sleep(15)
    try:
        await app.bot.send_message(uid, text, parse_mode="HTML")
    except Exception as e:
        print("send error:", type(e).__name__)


async def send_signal(app, uid, u, next_open):
    stop = asyncio.Event()
    note = spinner = direction = None
    text = None
    try:
        label = f"{u['market']} {u['tf']}"
        note = await app.bot.send_message(uid, f"◐ Analyzing {label}")
        spinner = asyncio.create_task(spin(note, label, stop))
        message, image, side = await asyncio.to_thread(build_signal, u, next_open)
        now = get_user(uid)
        same = now["active"] and (now["market"], now["tf"]) == (u["market"], u["tf"])
        if same and time.time() < next_open + 5:   # drop late or stopped signals
            await app.bot.send_photo(uid, image, caption=message, parse_mode="HTML")
            direction = side
        last_error.pop(uid, None)
    except MarketClosed:
        text = f"⛔ {u['market']} market is closed right now. No signal until it opens."
    except Exception as e:
        print("signal error:", type(e).__name__, e)
        text = "Signal failed. Check the AI key or its free limit. I will keep trying."
    finally:
        stop.set()
        if spinner:
            await spinner
        if note:
            try:
                await note.delete()
            except Exception:
                pass
    if text and last_error.get(uid) != text:   # do not repeat the same warning
        last_error[uid] = text
        try:
            await app.bot.send_message(uid, text)
        except Exception as e:
            print("send error:", type(e).__name__)
    if direction:
        await report_result(app, uid, u["market"], u["tf"], next_open, direction)


async def signal_loop(app):
    tasks = set()
    while True:
        await asyncio.sleep(1)
        now = time.time()
        rows = db.execute("SELECT id FROM users WHERE active=1 AND market IS NOT NULL").fetchall()
        for (uid,) in rows:
            u = get_user(uid)
            period = TFS[u["tf"]]
            next_open = (int(now // period) + 1) * period
            mark = (u["market"], u["tf"], next_open)
            if next_open - now <= 15 and last_sent.get(uid) != mark:
                last_sent[uid] = mark
                task = asyncio.create_task(send_signal(app, uid, u, next_open))
                tasks.add(task)
                task.add_done_callback(tasks.discard)


# ---------- menus ----------
async def show_pairs(update, ctx, kind, page):
    names = list(FOREX if kind == "Forex" else CRYPTO)
    pages = (len(names) + PAGE - 1) // PAGE
    page %= pages
    chunk = names[page * PAGE:(page + 1) * PAGE]
    rows = [r for r in (chunk[:2], chunk[2:]) if r] + [["More options"], ["Back"]]
    ctx.user_data.update(kind=kind, page=page, state=None)
    await update.message.reply_text(f"{kind}: choose a market (page {page + 1}/{pages})",
                                    reply_markup=ReplyKeyboardMarkup(rows, resize_keyboard=True))


# ---------- Telegram handlers ----------
async def start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    get_user(update.effective_user.id)
    ctx.user_data.clear()
    await update.message.reply_text(
        "Welcome! Tap Trading, pick a market, then a timeframe.\n" + DISCLAIMER, reply_markup=MENU)


async def on_text(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    uid, t = update.effective_user.id, update.message.text.strip()
    state = ctx.user_data.get("state")
    u = get_user(uid)
    reply = update.message.reply_text

    if state == "key" and t not in ("Back", "Stop", "Trading", "My AI"):
        ctx.user_data["state"] = None
        try:
            await update.message.delete()
        except Exception:
            pass
        provider = ctx.user_data["prov"]
        await ctx.bot.send_message(uid, "Testing your key...")
        try:
            await asyncio.to_thread(ask_ai, provider, t, "Reply with the word OK")
            enc = Fernet(FERNET_KEY.encode()).encrypt(t.encode()).decode()
            set_user(uid, provider=provider, enc_key=enc)
            await ctx.bot.send_message(uid, f"Test passed. {provider} is connected, only for you.",
                                       reply_markup=MENU)
        except Exception as e:
            print("key test failed:", type(e).__name__)
            await ctx.bot.send_message(uid, "Test failed (wrong key or limit reached). Tap My AI to retry.",
                                       reply_markup=MENU)
        return

    if t == "Trading":
        ctx.user_data["state"] = None
        await reply("Choose a market type:",
                    reply_markup=ReplyKeyboardMarkup([["Forex", "Crypto"], ["Back"]], resize_keyboard=True))
    elif t in ("Forex", "Crypto"):
        await show_pairs(update, ctx, t, 0)
    elif t == "More options" and ctx.user_data.get("kind"):
        await show_pairs(update, ctx, ctx.user_data["kind"], ctx.user_data.get("page", 0) + 1)
    elif t in FOREX or t in CRYPTO:
        try:
            await asyncio.to_thread(get_candles, t, "5m")
        except MarketClosed:
            await reply(f"⛔ {t} market is closed right now. Pick another market or try again later "
                        "(forex is closed on weekends).")
            return
        except Exception as e:
            print("market check:", type(e).__name__)
        set_user(uid, market=t, active=0)
        ctx.user_data["state"] = "tf"
        await reply(f"Market set: {t}. Choose a timeframe:",
                    reply_markup=ReplyKeyboardMarkup([list(TFS), ["Back"]], resize_keyboard=True))
    elif t in TFS and state == "tf" and u["market"]:
        ctx.user_data["state"] = None
        last_error.pop(uid, None)
        set_user(uid, tf=t, active=1)
        await reply(f"Signals started for {u['market']} {t}. Tap Stop to end.", reply_markup=RUNNING)
    elif t == "Stop":
        set_user(uid, active=0)
        await reply("Signals stopped.", reply_markup=MENU)
    elif t == "My AI":
        ctx.user_data["state"] = "prov"
        await reply("Which provider?",
                    reply_markup=ReplyKeyboardMarkup([AI_NAMES[i:i + 3] for i in range(0, len(AI_NAMES), 3)] + [["Back"]], resize_keyboard=True))
    elif state == "prov" and t in AI_NAMES:
        ctx.user_data.update(prov=t, state="key")
        await reply("Send your API key now. I will delete the message.")
    else:
        ctx.user_data["state"] = None
        await reply("Menu:", reply_markup=MENU)


async def post_init(app):
    app.bot_data["loop"] = asyncio.create_task(signal_loop(app))


def main():
    missing = [n for n in ("BOT_TOKEN", "GEMINI_KEY", "FERNET_KEY") if not os.environ.get(n)]
    if missing:
        raise SystemExit("Missing environment variables: " + ", ".join(missing))
    Fernet(FERNET_KEY.encode())   # fail early if the key is malformed
    threading.Thread(target=run_web, daemon=True).start()
    app = Application.builder().token(BOT_TOKEN).post_init(post_init).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    app.run_polling()


if __name__ == "__main__":
    main()
