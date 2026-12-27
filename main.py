import asyncio
import html
import io
import json
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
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
db.execute("""CREATE TABLE IF NOT EXISTS keys(
  id INTEGER PRIMARY KEY AUTOINCREMENT, uid INTEGER, provider TEXT, model TEXT,
  enc_key TEXT, cooldown REAL DEFAULT 0)""")
db.execute("""CREATE TABLE IF NOT EXISTS pending(
  uid INTEGER, symbol TEXT, tf TEXT, open_time INTEGER, direction TEXT,
  PRIMARY KEY(uid, symbol, tf, open_time))""")
# move a key saved by the old version into the new table
db.execute("INSERT INTO keys(uid,provider,enc_key) SELECT id,provider,enc_key FROM users WHERE enc_key IS NOT NULL")
db.execute("UPDATE users SET enc_key=NULL")
db.commit()
LEAD = 30          # seconds before the next candle when the analysis starts
MAX_VOTERS = 9     # most AI calls for one signal
OR_VOTERS = 3      # free models used from one OpenRouter key
PREFIXES = {"sk-or-": "openrouter", "gsk_": "groq", "AIza": "gemini", "AQ.": "gemini",
            "csk-": "cerebras", "nvapi-": "nvidia", "sk-proj-": "openai"}
SKIP = ("embed", "whisper", "tts", "audio", "image", "guard", "rerank", "moderation",
        "transcribe", "ocr", "safety", "realtime", "dall-e", "sora", "lyria", "veo")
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


GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta"


def default_model(provider):
    if provider in PROVIDERS:
        return os.environ.get(provider.upper() + "_MODEL", PROVIDERS[provider][1])
    return GEMINI_MODEL


def list_models(provider, key):
    """Ask the provider which models this key can use right now."""
    try:
        if provider == "gemini":
            r = requests.get(GEMINI_URL + "/models", headers={"x-goog-api-key": key},
                             params={"pageSize": 1000}, timeout=10)
            r.raise_for_status()
            names = [m["name"].split("/", 1)[1] for m in r.json()["models"]
                     if "generateContent" in m.get("supportedGenerationMethods", [])]
        else:
            r = requests.get(PROVIDERS[provider][0] + "/models",
                             headers={"Authorization": f"Bearer {key}"}, timeout=10)
            r.raise_for_status()
            data = r.json()
            names = [m["id"] for m in (data if isinstance(data, list) else data["data"])]
    except (requests.RequestException, KeyError, ValueError, TypeError) as e:
        print("model list failed:", provider, type(e).__name__)
        names = []
    names = [n for n in names if not any(word in n.lower() for word in SKIP)]
    if provider == "openrouter":
        names = [n for n in names if n.endswith(":free")]   # never pick a paid model
    # fast, small models first, because a signal has to arrive in seconds
    names.sort(key=lambda n: not any(w in n.lower() for w in ("flash", "instant", "mini", "small", "llama")))
    default = default_model(provider)
    if default in names or not names:
        names = [default] + [n for n in names if n != default]
    return names


def ask_ai(provider, model, key, text):
    if provider in PROVIDERS:
        r = requests.post(PROVIDERS[provider][0] + "/chat/completions",
                          headers={"Authorization": f"Bearer {key}"}, timeout=20,
                          json={"model": model, "messages": [{"role": "user", "content": text}]})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    # key goes in a header so it can never show up in an error message
    r = requests.post(f"{GEMINI_URL}/models/{model}:generateContent",
                      headers={"x-goog-api-key": key}, timeout=20,
                      json={"contents": [{"parts": [{"text": text}]}]})
    r.raise_for_status()
    parts = r.json()["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts if not p.get("thought"))


def status_of(error):
    response = getattr(error, "response", None)
    return response.status_code if response is not None else 0


def reason(error):
    code = status_of(error)
    return {401: "wrong API key", 403: "key has no permission", 402: "no credit on this account",
            404: "model not found", 429: "limit reached"}.get(
        code, f"provider error {code}" if code else type(error).__name__)


def find_model(provider, key):
    """Try models one by one. Returns (working model, None) or (None, why it failed)."""
    why = "no model found"
    for model in list_models(provider, key)[:8]:
        try:
            ask_ai(provider, model, key, "Reply with the word OK")
            return model, None
        except Exception as e:
            why = reason(e)
            print("test failed:", provider, model, why)
            text = getattr(getattr(e, "response", None), "text", "")
            if status_of(e) in (401, 403) or "API_KEY_INVALID" in text:
                return None, "wrong API key"
    return None, why


def parse_signal(raw):
    data = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
    direction = str(data["direction"]).upper()
    confidence = str(data["confidence"]).title()
    if direction not in ("UP", "DOWN") or confidence not in ("Low", "Medium", "High"):
        raise ValueError("unexpected AI answer")
    return direction, confidence


# ---------- voting ----------
def decrypt(value):
    return Fernet(FERNET_KEY.encode()).decrypt(value.encode()).decode()


def get_voters(uid):
    """One voter per ready key; an OpenRouter key gives several free models."""
    rows = db.execute("SELECT id,provider,model,enc_key FROM keys WHERE uid=? AND cooldown<?",
                      (uid, time.time())).fetchall()
    voters = [{"id": i, "provider": p, "model": m, "key": decrypt(k)} for i, p, m, k in rows]
    extra = [dict(v, id=None, model=None, slot=n) for v in voters
             if v["provider"] == "openrouter" for n in range(1, OR_VOTERS)]
    voters = (voters + extra)[:MAX_VOTERS]
    # the owner's Gemini key is used when the user has no ready key
    return voters or [{"id": None, "provider": "gemini", "model": GEMINI_MODEL, "key": GEMINI_KEY}]


def one_vote(voter, text):
    provider, key, model = voter["provider"], voter["key"], voter["model"]
    if "slot" in voter:
        names = list_models(provider, key)
        model = names[voter["slot"] % len(names)]
    try:
        if not model:
            model = list_models(provider, key)[0]
        try:
            raw = ask_ai(provider, model, key, text)
        except requests.HTTPError as e:
            if status_of(e) not in (400, 404):
                raise
            model, why = find_model(provider, key)   # old model name: pick a new one
            if not model:
                raise ValueError(why)
            raw = ask_ai(provider, model, key, text)
        return voter, model, parse_signal(raw), 0
    except Exception as e:
        print("vote failed:", provider, model, reason(e))
        return voter, model, None, status_of(e)


def collect_votes(voters, text, deadline):
    """Call every AI at the same time and ignore the ones that are too slow."""
    pool = ThreadPoolExecutor(max_workers=len(voters))
    jobs = [pool.submit(one_vote, v, text) for v in voters]
    done, _ = wait(jobs, timeout=max(1, deadline - time.time()))
    pool.shutdown(wait=False, cancel_futures=True)
    return [j.result() for j in done]


def decide(answers):
    """answers: list of (direction, confidence). Returns None on a tie."""
    up = sum(d == "UP" for d, _ in answers)
    down = len(answers) - up
    if up == down:
        return None
    direction = "UP" if up > down else "DOWN"
    if len(answers) == 1:
        return direction, answers[0][1], up, down
    share = max(up, down) / len(answers)
    confidence = "High" if share >= 0.8 and len(answers) >= 4 else "Medium" if share >= 0.65 else "Low"
    return direction, confidence, up, down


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


def build_signal(u, next_open, voters):
    symbol, tf = u["market"], u["tf"]
    df = get_candles(symbol, tf)
    ind = indicators(df)
    text = PROMPT.format(m=symbol, tf=tf, ind=ind, c=df.tail(15)[["Open", "High", "Low", "Close"]]
                         .round(8).values.tolist())
    results = collect_votes(voters, text, next_open - 3)
    answers = [r[2] for r in results if r[2]]
    if not answers:
        return None, None, None, results
    verdict = decide(answers)
    at = datetime.fromtimestamp(next_open, DHAKA).strftime("%H:%M")
    if not verdict:
        return f"⚖️ {symbol} {tf} {at}: the AI vote is tied. No signal.", None, None, results
    direction, confidence, up_votes, down_votes = verdict
    up = direction == "UP"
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
        f"🗳 AI vote  UP <b>{up_votes}</b>  |  DOWN <b>{down_votes}</b>\n"
        f"━━━━━━━━━━━━━━━\n"
        f"<i>{DISCLAIMER}</i>")
    return message, make_chart(df, symbol), direction, results


def save_vote_status(results):
    for voter, model, answer, code in results:
        if voter["id"] is None:
            continue
        if answer:
            db.execute("UPDATE keys SET model=? WHERE id=?", (model, voter["id"]))
        elif code in (401, 402, 403, 429):   # rest this key for a while
            db.execute("UPDATE keys SET cooldown=? WHERE id=?",
                       (time.time() + (600 if code == 429 else 3600), voter["id"]))
    db.commit()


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


live = {}   # uid -> (message, task): the always-spinning "Analyzing" message


async def live_spin(app, uid, note):
    i = 0
    while True:
        u = get_user(uid)
        left = max(0, int((int(time.time() // TFS[u["tf"]]) + 1) * TFS[u["tf"]] - time.time()))
        try:
            await note.edit_text(f"{FRAMES[i % 4]} AI is analyzing {u['market']} {u['tf']}\n"
                                 f"{STEPS[(i // 2) % 4]}...  next signal in {left}s")
        except Exception as e:
            if "not modified" not in str(e).lower():
                print("live spin:", type(e).__name__)
        i += 1
        await asyncio.sleep(3)


async def start_live(app, uid):
    await stop_live(app, uid)
    note = await app.bot.send_message(uid, "◐ AI is analyzing...")
    live[uid] = (note, asyncio.create_task(live_spin(app, uid, note)))


async def stop_live(app, uid):
    item = live.pop(uid, None)
    if item:
        item[1].cancel()
        try:
            await item[0].delete()
        except Exception:
            pass


def get_candle(symbol, tf, open_time):
    """Return (open, close) of one finished candle, or None if it is not ready."""
    if symbol in CRYPTO:
        r = requests.get("https://data-api.binance.vision/api/v3/klines",
                         params={"symbol": CRYPTO[symbol], "interval": tf,
                                 "startTime": open_time * 1000, "limit": 1}, timeout=10)
        r.raise_for_status()
        rows = r.json()
        if rows and rows[0][0] == open_time * 1000:
            return float(rows[0][1]), float(rows[0][4])
        return None
    df = yf.download(FOREX[symbol], period="5d", interval=YF_TF[tf], progress=False)
    if df.empty:
        return None
    df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    index = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    target = pd.Timestamp(open_time, unit="s", tz="UTC")
    found = df[index == target]
    # forex data is late: wait for a newer candle, or 10 minutes
    if len(found) and (index[-1] > target or time.time() > open_time + TFS[tf] + 600):
        return float(found["Open"].iloc[0]), float(found["Close"].iloc[0])
    return None


async def result_loop(app):
    """Check finished candles. No AI is used here. Pending results survive a restart."""
    while True:
        rows = db.execute("SELECT uid,symbol,tf,open_time,direction FROM pending").fetchall()
        for uid, symbol, tf, open_time, direction in rows:
            age = time.time() - (open_time + TFS[tf])
            if age < 3:
                continue
            candle = None
            try:
                candle = await asyncio.to_thread(get_candle, symbol, tf, open_time)
            except Exception as e:
                print("result check:", symbol, type(e).__name__, e)
            if candle is None and age < 3600:
                continue   # try again on the next round
            at = datetime.fromtimestamp(open_time, DHAKA).strftime("%H:%M")
            if candle is None:
                text = f"{symbol} {tf} {at}: result not available."
            else:
                o, c = candle
                if c == o:
                    head = "➖ <b>Trade draw</b>"
                elif (c > o) == (direction == "UP"):
                    head = "✅ <b>Trade win</b>  🏆"
                else:
                    head = "❌ <b>Trade loss</b>"
                text = (f"{head}\n━━━━━━━━━━━━━━━\n💎 {symbol}  •  ⏱ {tf}  •  {at} ({direction})\n"
                        f"Open <code>{o:.8g}</code>  →  Close <code>{c:.8g}</code>")
            db.execute("DELETE FROM pending WHERE uid=? AND symbol=? AND tf=? AND open_time=?",
                       (uid, symbol, tf, open_time))
            db.commit()
            try:
                await app.bot.send_message(uid, text, parse_mode="HTML")
            except Exception as e:
                print("send error:", type(e).__name__)
        await asyncio.sleep(5)


async def send_signal(app, uid, u, next_open):
    stop = asyncio.Event()
    note = spinner = None
    text = None
    try:
        label = f"{u['market']} {u['tf']}"
        if uid not in live:
            note = await app.bot.send_message(uid, f"◐ Analyzing {label}")
            spinner = asyncio.create_task(spin(note, label, stop))
        voters = get_voters(uid)
        message, image, side, results = await asyncio.to_thread(build_signal, u, next_open, voters)
        save_vote_status(results)
        now = get_user(uid)
        same = now["active"] and (now["market"], now["tf"]) == (u["market"], u["tf"])
        if same and time.time() < next_open + 5:   # drop late or stopped signals
            if side:
                await app.bot.send_photo(uid, image, caption=message, parse_mode="HTML")
                db.execute("INSERT OR IGNORE INTO pending VALUES(?,?,?,?,?)",
                           (uid, u["market"], u["tf"], next_open, side))
                db.commit()
            elif message:
                await app.bot.send_message(uid, message)
        if message:
            last_error.pop(uid, None)
        else:
            text = "No AI answered in time. Check My AI. I will keep trying."
    except MarketClosed:
        text = f"⛔ {u['market']} market is closed right now. No signal until it opens."
    except Exception as e:
        print("signal error:", type(e).__name__, e)
        text = f"Signal failed: {type(e).__name__}. I will keep trying."
    finally:
        stop.set()
        if spinner:
            await spinner
        if note:
            try:
                await note.delete()
            except Exception:
                pass
    if uid in live and get_user(uid)["active"]:
        try:
            await start_live(app, uid)   # move the spinning message below the new signal
        except Exception as e:
            print("live restart:", type(e).__name__)
    if text and last_error.get(uid) != text:   # do not repeat the same warning
        last_error[uid] = text
        try:
            await app.bot.send_message(uid, text)
        except Exception as e:
            print("send error:", type(e).__name__)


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
            if next_open - now <= LEAD and last_sent.get(uid) != mark:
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


async def show_keys(update, uid):
    rows = db.execute("SELECT provider,model,cooldown FROM keys WHERE uid=? ORDER BY id", (uid,)).fetchall()
    lines = [f"{n}. {p} - {m or 'auto'} - " + ("resting" if c > time.time() else "active")
             for n, (p, m, c) in enumerate(rows, 1)]
    await update.message.reply_text(
        "Your AI keys:\n" + ("\n".join(lines) if lines else "None yet."),
        reply_markup=ReplyKeyboardMarkup([["Add key", "Remove key"], ["Back"]], resize_keyboard=True))


async def add_key(ctx, uid, provider, key):
    await ctx.bot.send_message(uid, f"{provider} detected. Testing models...")
    model, why = await asyncio.to_thread(find_model, provider, key)
    if not model:
        await ctx.bot.send_message(uid, f"Test failed: {why}.", reply_markup=MENU)
        return
    enc = Fernet(FERNET_KEY.encode()).encrypt(key.encode()).decode()
    for row_id, old in db.execute("SELECT id,enc_key FROM keys WHERE uid=?", (uid,)).fetchall():
        if decrypt(old) == key:   # same key again: replace it
            db.execute("DELETE FROM keys WHERE id=?", (row_id,))
    db.execute("INSERT INTO keys(uid,provider,model,enc_key) VALUES(?,?,?,?)", (uid, provider, model, enc))
    db.commit()
    await ctx.bot.send_message(uid, f"Saved. {provider} is connected ({model}), only for you.",
                               reply_markup=MENU)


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

    if state in ("key", "prov", "remove") and t in ("Back", "Stop", "Trading", "My AI", "/start"):
        ctx.user_data.pop("new_key", None)
        ctx.user_data["state"] = state = None
    if state == "key":
        ctx.user_data["state"] = None
        try:
            await update.message.delete()
        except Exception:
            pass
        provider = next((p for start_, p in PREFIXES.items() if t.startswith(start_)), None)
        if provider:
            await add_key(ctx, uid, provider, t)
        else:
            ctx.user_data.update(new_key=t, state="prov")
            await ctx.bot.send_message(uid, "I cannot tell the provider from this key. Which one is it?",
                                       reply_markup=ReplyKeyboardMarkup(
                                           [AI_NAMES[i:i + 3] for i in range(0, len(AI_NAMES), 3)] + [["Back"]],
                                           resize_keyboard=True))
        return
    if state == "prov" and t in AI_NAMES:
        ctx.user_data["state"] = None
        await add_key(ctx, uid, t, ctx.user_data.pop("new_key"))
        return
    if state == "remove" and t.isdigit():
        ctx.user_data["state"] = None
        ids = [r[0] for r in db.execute("SELECT id FROM keys WHERE uid=? ORDER BY id", (uid,))]
        if 1 <= int(t) <= len(ids):
            db.execute("DELETE FROM keys WHERE id=?", (ids[int(t) - 1],))
            db.commit()
        await show_keys(update, uid)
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
        await stop_live(ctx.application, uid)
        ctx.user_data["state"] = "tf"
        await reply(f"Market set: {t}. Choose a timeframe:",
                    reply_markup=ReplyKeyboardMarkup([list(TFS), ["Back"]], resize_keyboard=True))
    elif t in TFS and state == "tf" and u["market"]:
        ctx.user_data["state"] = None
        last_error.pop(uid, None)
        set_user(uid, tf=t, active=1)
        await reply(f"Signals started for {u['market']} {t}. Tap Stop to end.", reply_markup=RUNNING)
        await start_live(ctx.application, uid)
    elif t == "Stop":
        set_user(uid, active=0)
        await stop_live(ctx.application, uid)
        await reply("Signals stopped.", reply_markup=MENU)
    elif t == "My AI":
        ctx.user_data["state"] = None
        await show_keys(update, uid)
    elif t == "Add key":
        ctx.user_data["state"] = "key"
        await reply("Send your API key now. I will delete the message.")
    elif t == "Remove key":
        ctx.user_data["state"] = "remove"
        await reply("Send the number of the key to remove.")
    else:
        ctx.user_data["state"] = None
        await reply("Menu:", reply_markup=MENU)


async def post_init(app):
    app.bot_data["loop"] = asyncio.create_task(signal_loop(app))
    app.bot_data["results"] = asyncio.create_task(result_loop(app))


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
