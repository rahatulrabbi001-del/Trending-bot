import asyncio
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
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

CRYPTO = {"BTC/USD": "BTCUSDT", "ETH/USD": "ETHUSDT", "SOL/USD": "SOLUSDT"}
FOREX = {"EUR/USD": "EURUSD=X", "GBP/USD": "GBPUSD=X", "USD/JPY": "JPY=X"}
TFS = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600}
YF_TF = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "60m"}
DHAKA = timezone(timedelta(hours=6))
DISCLAIMER = "AI signal only, not financial advice."
MENU = ReplyKeyboardMarkup([["Forex", "Crypto"], ["Timeframe", "My AI"], ["Start", "Stop"]],
                           resize_keyboard=True)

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
            "ema9": round(float(close.ewm(span=9).mean().iloc[-1]), 5),
            "ema21": round(float(close.ewm(span=21).mean().iloc[-1]), 5),
            "macd": round(float(macd.iloc[-1]), 5),
            "last": round(float(close.iloc[-1]), 5)}


# ---------- AI ----------
PROMPT = ("You are a trading analyst. Given the last candles and indicators, predict the NEXT candle. "
          'Reply ONLY as JSON: {{"direction":"UP" or "DOWN","confidence":"Low" or "Medium" or "High"}}.\n'
          "Market: {m}, timeframe: {tf}\nIndicators: {ind}\nLast 15 candles (OHLC): {c}")


def ask_ai(provider, key, text):
    if provider == "openai":
        r = requests.post("https://api.openai.com/v1/chat/completions",
                          headers={"Authorization": f"Bearer {key}"}, timeout=30,
                          json={"model": OPENAI_MODEL, "messages": [{"role": "user", "content": text}]})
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
def make_chart(df, title):
    buf = io.BytesIO()
    local = df.tail(30).copy()
    local.index = pd.DatetimeIndex(local.index).tz_convert(DHAKA) if local.index.tz else local.index
    mpf.plot(local, type="candle", title=title, style="yahoo",
             savefig=dict(fname=buf, format="png", dpi=80))
    buf.seek(0)
    return buf


def build_signal(u, next_open):
    symbol, tf = u["market"], u["tf"]
    df = get_candles(symbol, tf)
    ind = indicators(df)
    text = PROMPT.format(m=symbol, tf=tf, ind=ind, c=df.tail(15)[["Open", "High", "Low", "Close"]]
                         .round(5).values.tolist())
    if u["enc_key"]:
        provider = u["provider"]
        key = Fernet(FERNET_KEY.encode()).decrypt(u["enc_key"].encode()).decode()
    else:
        provider, key = "gemini", GEMINI_KEY
    direction, confidence = parse_signal(ask_ai(provider, key, text))
    action = "BUY NOW" if direction == "UP" else "SELL NOW"
    at = datetime.fromtimestamp(next_open, DHAKA).strftime("%H:%M")
    message = (f"{symbol} | {tf}\nNext candle {at}: {direction} ({action})\n"
               f"Confidence: {confidence}\nRSI {ind['rsi']}\n{DISCLAIMER}")
    return message, make_chart(df, symbol)


async def send_signal(app, uid, u, next_open):
    try:
        message, image = await asyncio.to_thread(build_signal, u, next_open)
        if time.time() < next_open + 5:   # drop signals that arrive too late
            await app.bot.send_photo(uid, image, caption=message)
        last_error.pop(uid, None)
    except Exception as e:
        if isinstance(e, MarketClosed):
            text = "Market is closed or data is old. No signal now (forex is closed on weekends)."
        else:
            print("signal error:", type(e).__name__, e)
            text = "Signal failed. Check the AI key or its free limit. I will keep trying."
        if last_error.get(uid) != text:   # do not repeat the same warning every candle
            last_error[uid] = text
            try:
                await app.bot.send_message(uid, text)
            except Exception as send_problem:
                print("send error:", send_problem)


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


# ---------- Telegram handlers ----------
async def start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    get_user(update.effective_user.id)
    ctx.user_data.clear()
    await update.message.reply_text(
        "Welcome! Pick a market and timeframe, then press Start.\n" + DISCLAIMER, reply_markup=MENU)


async def on_text(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    uid, t = update.effective_user.id, update.message.text.strip()
    state = ctx.user_data.get("state")
    u = get_user(uid)
    reply = update.message.reply_text

    if state == "key" and t != "Back":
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
            await ctx.bot.send_message(uid, "Test passed. Your AI is connected, only for you.",
                                       reply_markup=MENU)
        except Exception as e:
            print("key test failed:", type(e).__name__)
            await ctx.bot.send_message(uid, "Test failed (wrong key or limit reached). Tap My AI to retry.",
                                       reply_markup=MENU)
        return

    if t in ("Forex", "Crypto"):
        ctx.user_data["state"] = None
        pairs = list(FOREX if t == "Forex" else CRYPTO)
        await reply("Choose a pair:", reply_markup=ReplyKeyboardMarkup([pairs, ["Back"]], resize_keyboard=True))
    elif t in FOREX or t in CRYPTO:
        set_user(uid, market=t)
        await reply(f"Market set: {t}", reply_markup=MENU)
    elif t == "Timeframe":
        ctx.user_data["state"] = None
        await reply("Choose a timeframe:",
                    reply_markup=ReplyKeyboardMarkup([list(TFS), ["Back"]], resize_keyboard=True))
    elif t in TFS:
        set_user(uid, tf=t)
        await reply(f"Timeframe set: {t}", reply_markup=MENU)
    elif t == "Start":
        if not u["market"]:
            await reply("Pick a market first.", reply_markup=MENU)
        else:
            set_user(uid, active=1)
            last_error.pop(uid, None)
            await reply(f"Signals started for {u['market']} {u['tf']}.", reply_markup=MENU)
    elif t == "Stop":
        set_user(uid, active=0)
        await reply("Signals stopped.", reply_markup=MENU)
    elif t == "My AI":
        ctx.user_data["state"] = "prov"
        await reply("Which provider?",
                    reply_markup=ReplyKeyboardMarkup([["gemini", "openai"], ["Back"]], resize_keyboard=True))
    elif state == "prov" and t in ("gemini", "openai"):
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
