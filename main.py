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

# Every provider below speaks the OpenAI chat format, except gemini (handled separately).
# name: (base url, model). Models can be changed from environment variables, e.g. GROQ_MODEL.
PROVIDERS = {
    "gemini": (None, GEMINI_MODEL),
    "openai": ("https://api.openai.com/v1", os.environ.get("OPENAI_MODEL", "gpt-4o-mini")),
    "groq": ("https://api.groq.com/openai/v1", os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")),
    "cerebras": ("https://api.cerebras.ai/v1", os.environ.get("CEREBRAS_MODEL", "llama-3.3-70b")),
    "openrouter": ("https://openrouter.ai/api/v1",
                   os.environ.get("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free")),
    "mistral": ("https://api.mistral.ai/v1", os.environ.get("MISTRAL_MODEL", "mistral-small-latest")),
    "deepseek": ("https://api.deepseek.com/v1", os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")),
    "together": ("https://api.together.xyz/v1",
                 os.environ.get("TOGETHER_MODEL", "meta-llama/Llama-3.3-70B-Instruct-Turbo")),
    "nvidia": ("https://integrate.api.nvidia.com/v1",
               os.environ.get("NVIDIA_MODEL", "meta/llama-3.3-70b-instruct")),
}

# Own model on Google Colab (Ollama + Cloudflare tunnel). Set COLAB_URL on Render; empty = not used.
COLAB_URL = os.environ.get("COLAB_URL", "").strip().rstrip("/")
if COLAB_URL:
    PROVIDERS["colab"] = (COLAB_URL + "/v1", os.environ.get("COLAB_MODEL", "qwen2.5:7b-instruct-q4_K_M"))


def guess_providers(key):
    """Best guess of which company a key belongs to, most likely first. Many keys look alike, so we test them."""
    if key.startswith("AIza"):
        return ["gemini"]
    if key.startswith("gsk_"):
        return ["groq"]
    if key.startswith("sk-or-"):
        return ["openrouter"]
    if key.startswith("nvapi-"):
        return ["nvidia"]
    if key.startswith("csk-"):
        return ["cerebras"]
    if key.startswith("sk-"):
        return ["openai", "deepseek"]
    return ["mistral", "together", "cerebras", "openai", "deepseek", "groq", "openrouter", "nvidia"]


def detect_ai(key):
    """Try the likely providers one by one. Returns (provider, model) or None."""
    for name in guess_providers(key):
        try:
            ask_ai(name, key, "Reply with the word OK")
            return name, PROVIDERS[name][1]
        except Exception as e:
            print("detect:", name, type(e).__name__)
    return None


CRYPTO = {"BTC/USD": "BTCUSDT", "ETH/USD": "ETHUSDT", "SOL/USD": "SOLUSDT",
          "BNB/USD": "BNBUSDT", "XRP/USD": "XRPUSDT", "DOGE/USD": "DOGEUSDT",
          "ADA/USD": "ADAUSDT", "TRX/USD": "TRXUSDT", "AVAX/USD": "AVAXUSDT",
          "LINK/USD": "LINKUSDT", "LTC/USD": "LTCUSDT", "DOT/USD": "DOTUSDT"}
FOREX = {"EUR/USD": "EURUSD=X", "GBP/USD": "GBPUSD=X", "USD/JPY": "JPY=X",
         "AUD/USD": "AUDUSD=X", "USD/CAD": "CAD=X", "USD/CHF": "CHF=X",
         "NZD/USD": "NZDUSD=X", "EUR/GBP": "EURGBP=X", "EUR/JPY": "EURJPY=X",
         "GBP/JPY": "GBPJPY=X", "AUD/JPY": "AUDJPY=X", "EUR/CHF": "EURCHF=X",
         "EUR/AUD": "EURAUD=X", "EUR/CAD": "EURCAD=X", "GBP/AUD": "GBPAUD=X",
         "GBP/CAD": "GBPCAD=X", "GBP/CHF": "GBPCHF=X", "AUD/CAD": "AUDCAD=X",
         "AUD/NZD": "AUDNZD=X", "CAD/JPY": "CADJPY=X", "CHF/JPY": "CHFJPY=X",
         "NZD/JPY": "NZDJPY=X", "USD/SGD": "SGD=X", "USD/MXN": "MXN=X"}
TFS = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600}
YF_TF = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "60m"}
DHAKA = timezone(timedelta(hours=6))
DISCLAIMER = "AI signal only, not financial advice."
MENU = ReplyKeyboardMarkup([["Market", "My AI"]], resize_keyboard=True)
RUNNING = ReplyKeyboardMarkup([["Stop"], ["Market", "My AI"]], resize_keyboard=True)
AI_MENU = ReplyKeyboardMarkup([["Add API", "My APIs"], ["Back"]], resize_keyboard=True)


def home(uid):
    """Main keyboard: shows Stop only while signals are running."""
    return RUNNING if get_user(uid)["active"] else MENU

db = sqlite3.connect("bot.db", check_same_thread=False)
db.execute("""CREATE TABLE IF NOT EXISTS users(
  id INTEGER PRIMARY KEY, market TEXT, tf TEXT DEFAULT '5m',
  active INTEGER DEFAULT 0, provider TEXT, enc_key TEXT)""")
db.execute("""CREATE TABLE IF NOT EXISTS user_ai(
  uid INTEGER, provider TEXT, enc_key TEXT, added INTEGER, PRIMARY KEY(uid, provider))""")
# move the old single key (if any) into the new table, once
db.execute("""INSERT OR IGNORE INTO user_ai(uid, provider, enc_key, added)
  SELECT id, provider, enc_key, 0 FROM users WHERE enc_key IS NOT NULL AND provider IS NOT NULL""")
db.commit()
db.execute("""CREATE TABLE IF NOT EXISTS results(
  uid INTEGER, day TEXT, win INTEGER)""")
last_sent = {}
last_error = {}
spinners = {}   # uid -> (message_id, task) for the "Analyzing" animation
SPIN = ["|", "/", "-", "\\"]
colab_state = {"down": False}
colab_told = set()   # users already warned that Colab is offline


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


PAGE = 8   # pairs per page (4 rows of 2)


def is_open(kind):
    """Crypto never sleeps. Forex runs from Sunday 22:00 UTC to Friday 22:00 UTC."""
    if kind != "Forex":
        return True
    now = datetime.now(timezone.utc)
    day, hour = now.weekday(), now.hour    # Monday = 0 ... Sunday = 6
    if day == 5:
        return False
    if day == 4 and hour >= 22:
        return False
    if day == 6 and hour < 22:
        return False
    return True


def status_text(kind, pair=None):
    """A small status card in Telegram HTML: open or closed, and when it opens (Dhaka time)."""
    name = pair or kind
    if is_open(kind):
        return (f"\U0001F7E2 <b>{name} MARKET: OPEN</b>\n"
                "\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\n"
                "\u2705 Trading is live. Signals will come on every candle.")
    return (f"\U0001F534 <b>{name} MARKET: CLOSED</b>\n"
            "\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\n"
            "\U0001F6AB No trading right now.\n"
            "\U0001F553 Opens: <b>Monday 04:00</b> (Dhaka time)\n"
            "\U0001F4C5 Closes: Saturday 04:00 (Dhaka time)\n"
            "\U0001F4A1 <i>Crypto is open 24/7. Try it meanwhile.</i>")


def pair_keyboard(kind, page):
    pairs = list(FOREX if kind == "Forex" else CRYPTO)
    last = (len(pairs) - 1) // PAGE
    chunk = pairs[page * PAGE:(page + 1) * PAGE]
    rows = [chunk[i:i + 2] for i in range(0, len(chunk), 2)]
    nav = []
    if page > 0:
        nav.append("Prev")
    if page < last:
        nav.append("More")
    if nav:
        rows.append(nav)
    rows.append(["Back"])
    return ReplyKeyboardMarkup(rows, resize_keyboard=True)


# ---------- user settings ----------
def get_user(uid):
    db.execute("INSERT OR IGNORE INTO users(id) VALUES(?)", (uid,))
    db.commit()
    row = db.execute("SELECT market,tf,active,provider,enc_key FROM users WHERE id=?", (uid,)).fetchone()
    data = dict(zip(["market", "tf", "active", "provider", "enc_key"], row))
    data["uid"] = uid
    return data


def user_ais(uid):
    """The AIs this user added, oldest first: list of (provider, plain key)."""
    f = Fernet(FERNET_KEY.encode())
    rows = db.execute("SELECT provider, enc_key FROM user_ai WHERE uid=? ORDER BY added, rowid", (uid,)).fetchall()
    out = []
    for prov, enc in rows:
        try:
            out.append((prov, f.decrypt(enc.encode()).decode()))
        except Exception:
            print("bad saved key for", prov)
    return out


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
    base, model = PROVIDERS.get(provider, PROVIDERS["gemini"])
    if base:
        # Colab gets a short timeout so Gemini still has time to answer before the candle opens
        r = requests.post(base + "/chat/completions",
                          headers={"Authorization": f"Bearer {key}"}, timeout=8 if provider == "colab" else 30,
                          json={"model": model, "messages": [{"role": "user", "content": text}]})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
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
    # order to try: the bot's own Gemini first, then the AIs this user added, one after another
    tries = [("gemini", GEMINI_KEY)]
    for name, k in user_ais(u["uid"]):
        if name != "gemini":
            tries.append((name, k))
        else:
            tries[0] = ("gemini", k)   # the user's own Gemini key replaces the shared one
    if "colab" in PROVIDERS:
        tries.insert(0, ("colab", "ollama"))   # Colab first, the others are the backup
    direction = confidence = used = None
    for name, k in tries:
        try:
            direction, confidence = parse_signal(ask_ai(name, k, text))
            used = name
            if name == "colab":
                colab_state["down"] = False
            break
        except Exception as e:
            if name == "colab":
                colab_state["down"] = True
            # limit reached, wrong key, bad answer: log only the name and error type, then try the next AI
            print("ai failed:", name, type(e).__name__)
    if not used:
        raise RuntimeError("all AIs failed")
    action = "BUY NOW" if direction == "UP" else "SELL NOW"
    at = datetime.fromtimestamp(next_open, DHAKA).strftime("%H:%M")
    message = (f"{symbol} | {tf}\nNext candle {at}: {direction} ({action})\n"
               f"Confidence: {confidence}\nRSI {ind['rsi']}\n\U0001F9E0 Model: {PROVIDERS[used][1]}\n{DISCLAIMER}")
    return message, make_chart(df, symbol), direction, float(df["Close"].iloc[-1])


def get_close_after(symbol, tf, open_ts):
    """Close price of the candle that opened at open_ts (None if not ready yet)."""
    df = get_candles(symbol, tf)
    for ts, row in df.iterrows():
        t = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        if int(t.timestamp()) == int(open_ts):
            return float(row["Open"]), float(row["Close"])
    return None


def score_text(uid):
    today = datetime.now(DHAKA).strftime("%Y-%m-%d")
    w = db.execute("SELECT COUNT(*) FROM results WHERE uid=? AND day=? AND win=1", (uid, today)).fetchone()[0]
    l = db.execute("SELECT COUNT(*) FROM results WHERE uid=? AND day=? AND win=0", (uid, today)).fetchone()[0]
    return f"Today: {w} won, {l} lost"


async def check_result(app, uid, symbol, tf, direction, next_open):
    # wait until the signalled candle has closed, then compare
    await asyncio.sleep(max(0, next_open + TFS[tf] + 6 - time.time()))
    try:
        got = None
        for _ in range(4):   # data can be a few seconds late
            got = await asyncio.to_thread(get_close_after, symbol, tf, next_open)
            if got:
                break
            await asyncio.sleep(5)
        if not got:
            return
        o, c = got
        if o == c:
            await app.bot.send_message(uid, f"{symbol} {tf}: candle closed flat. No result.")
            return
        win = (c > o) == (direction == "UP")
        db.execute("INSERT INTO results(uid,day,win) VALUES(?,?,?)",
                   (uid, datetime.now(DHAKA).strftime("%Y-%m-%d"), 1 if win else 0))
        db.commit()
        word = "WIN" if win else "LOSS"
        await app.bot.send_message(
            uid, f"{word}: {symbol} {tf} signal was {direction}, candle closed "
                 f"{'UP' if c > o else 'DOWN'}.\n{score_text(uid)}")
    except Exception as e:
        print("result error:", type(e).__name__, e)


async def spin(app, uid, msg_id):
    i = 0
    while True:
        await asyncio.sleep(2)
        i += 1
        try:
            await app.bot.edit_message_text(f"{SPIN[i % 4]} Analyzing the market...", uid, msg_id)
        except Exception:
            pass


async def stop_spinner(app, uid):
    item = spinners.pop(uid, None)
    if item:
        item[1].cancel()
        try:
            await app.bot.delete_message(uid, item[0])
        except Exception:
            pass


async def colab_notice(app, uid):
    """Warn once when Colab goes offline; warn again only after it has come back."""
    if not colab_state["down"]:
        colab_told.discard(uid)
    elif uid not in colab_told:
        try:
            await app.bot.send_message(uid, "\u26A0\uFE0F Colab AI is offline. Switched to Gemini automatically.")
            colab_told.add(uid)
        except Exception as e:
            print("notice error:", type(e).__name__)


async def send_signal(app, uid, u, next_open):
    try:
        message, image, direction, _ = await asyncio.to_thread(build_signal, u, next_open)
        await stop_spinner(app, uid)
        if time.time() < next_open + 5:   # drop signals that arrive too late
            await app.bot.send_photo(uid, image, caption=message)
            asyncio.create_task(check_result(app, uid, u["market"], u["tf"], direction, next_open))
        await colab_notice(app, uid)
        last_error.pop(uid, None)
    except Exception as e:
        await stop_spinner(app, uid)
        if isinstance(e, MarketClosed):
            text = "Market is closed or data is old. No signal now (forex is closed on weekends)."
        else:
            print("signal error:", type(e).__name__, e)
            text = "Signal failed. All AIs are busy or out of free limit. I will keep trying."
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
        live = {r[0] for r in rows}
        for gone in [x for x in spinners if x not in live]:
            await stop_spinner(app, gone)
        for (uid,) in rows:
            u = get_user(uid)
            if uid not in spinners:
                try:
                    m = await app.bot.send_message(uid, "| Analyzing the market...")
                    spinners[uid] = (m.message_id, asyncio.create_task(spin(app, uid, m.message_id)))
                except Exception as e:
                    print("spinner error:", e)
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
        "Welcome! Tap Market, pick a pair and a timeframe, and signals start by themselves.\n" + DISCLAIMER,
        reply_markup=home(update.effective_user.id))


async def on_text(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    uid, t = update.effective_user.id, update.message.text.strip()
    state = ctx.user_data.get("state")
    u = get_user(uid)
    reply = update.message.reply_text

    if state == "key" and t not in ("Back", "Market", "My AI", "My APIs", "Add API", "Stop"):
        ctx.user_data["state"] = None
        try:
            await update.message.delete()    # remove the key from the chat
        except Exception:
            pass
        await ctx.bot.send_message(uid, "\U0001F50D Testing your API key...")
        try:
            found = await asyncio.to_thread(detect_ai, t)
        except Exception as e:
            print("detect failed:", type(e).__name__)
            found = None
        if not found:
            await ctx.bot.send_message(
                uid, "\u274C Test failed. The key is wrong, expired or out of free limit.\n"
                     "Tap Add API to try again.", reply_markup=AI_MENU)
            return
        provider, model = found
        enc = Fernet(FERNET_KEY.encode()).encrypt(t.encode()).decode()
        db.execute("INSERT OR REPLACE INTO user_ai(uid, provider, enc_key, added) VALUES(?,?,?,?)",
                   (uid, provider, enc, int(time.time())))
        db.commit()
        count = len(user_ais(uid))
        await ctx.bot.send_message(
            uid, f"\u2705 <b>API connected</b>\n"
                 f"\U0001F9E0 Model: <b>{model}</b>\n"
                 f"\U0001F4E6 APIs added: {count}\n"
                 "If one hits its limit, the next one is used automatically.",
            parse_mode="HTML", reply_markup=AI_MENU)
        return

    if t == "Back":
        ctx.user_data["state"] = None
        await reply("Menu:", reply_markup=home(uid))
    elif t == "Market":
        ctx.user_data["state"] = None
        await reply("Choose a market:",
                    reply_markup=ReplyKeyboardMarkup([["Forex", "Crypto"], ["Back"]], resize_keyboard=True))
    elif t in ("Forex", "Crypto"):
        ctx.user_data["state"] = None
        ctx.user_data.update(kind=t, page=0)
        await reply("\U0001F447 <b>Choose a pair:</b>", parse_mode="HTML", reply_markup=pair_keyboard(t, 0))
    elif t in ("More", "Prev") and ctx.user_data.get("kind"):
        page = max(0, ctx.user_data.get("page", 0) + (1 if t == "More" else -1))
        ctx.user_data["page"] = page
        await reply("Choose a pair:", reply_markup=pair_keyboard(ctx.user_data["kind"], page))
    elif t in FOREX or t in CRYPTO:
        kind = "Forex" if t in FOREX else "Crypto"
        if not is_open(kind):
            # closed: show only the card, no timeframe, nothing is saved. User can pick another pair.
            await reply(status_text(kind, t) + "\n\n\U0001F447 <b>Pick another pair:</b>", parse_mode="HTML",
                        reply_markup=pair_keyboard(kind, ctx.user_data.get("page", 0)))
            return
        set_user(uid, market=t)
        ctx.user_data["state"] = "tf"
        await reply(f"\u2705 <b>{t}</b> selected.\n\n\u23F1 <b>Which timeframe do you want signals for?</b>",
                    parse_mode="HTML",
                    reply_markup=ReplyKeyboardMarkup([list(TFS), ["Back"]], resize_keyboard=True))
    elif t in TFS and state == "tf":
        # last step: save the timeframe and start the automatic signals
        ctx.user_data["state"] = None
        set_user(uid, tf=t, active=1)
        last_error.pop(uid, None)
        last_sent.pop(uid, None)
        await reply(f"\u2705 <b>Signals started</b>\n{u['market']} | {t}\nTap Stop any time.",
                    parse_mode="HTML", reply_markup=RUNNING)
    elif t == "Stop":
        set_user(uid, active=0)
        await stop_spinner(ctx.application, uid)
        await reply("\u23F9 Signals stopped.\n" + score_text(uid), reply_markup=MENU)
    elif t == "My AI":
        ctx.user_data["state"] = None
        await reply(f"\U0001F9E0 <b>My AI</b>\nAPIs added: {len(user_ais(uid))}", parse_mode="HTML",
                    reply_markup=AI_MENU)
    elif t == "My APIs":
        rows = db.execute("SELECT provider FROM user_ai WHERE uid=? ORDER BY added, rowid", (uid,)).fetchall()
        if not rows:
            await reply("No API added yet. The bot's own AI is used.\nTap Add API to add yours.",
                        reply_markup=AI_MENU)
        else:
            lines = [f"{i}. {PROVIDERS[p][1]}" for i, (p,) in enumerate(rows, 1) if p in PROVIDERS]
            await reply("\U0001F4E6 <b>Your APIs</b> (used in this order after the bot's own AI)\n"
                        + "\n".join(lines), parse_mode="HTML",
                        reply_markup=ReplyKeyboardMarkup([["Add API", "Remove all my APIs"], ["Back"]],
                                                         resize_keyboard=True))
    elif t == "Add API":
        ctx.user_data["state"] = "key"
        count = len(user_ais(uid))
        await reply(f"\U0001F511 <b>Send your API key now.</b>\nI will delete the message and test the key.\n"
                    f"APIs added so far: {count}",
                    parse_mode="HTML",
                    reply_markup=ReplyKeyboardMarkup([["Back"]], resize_keyboard=True))
    elif t == "Remove all my APIs":
        db.execute("DELETE FROM user_ai WHERE uid=?", (uid,))
        db.commit()
        ctx.user_data["state"] = None
        await reply("All your APIs are removed. The bot's own AI is used.", reply_markup=AI_MENU)
    else:
        ctx.user_data["state"] = None
        await reply("Menu:", reply_markup=home(uid))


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
