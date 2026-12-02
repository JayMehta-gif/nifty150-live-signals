"""
Nifty150 Live Signal Notifier — SuperTrend + ADX DI/DI-
=========================================================
Standalone script — copy this single file to any machine with internet
access and Python 3.9+, install requirements, and run it. It polls
15-min bars during NSE market hours and pops a desktop notification the
moment either strategy's signal FIRES on any Nifty150 stock, or on the
NIFTY 50 / BANK NIFTY / NEXT 50 / MIDCAP 150 / SMALLCAP 250 / NIFTY 500 indices (not on every bar — only on the
state change).

Strategies (locked configs from prior backtests):
  - SuperTrend ATR(14) x 3.0                    -> BUY on trend flip -1 -> 1
                                                   SELL on trend flip 1 -> -1
  - ADX DI+/DI- [Gu5], skip-open-bar             -> BUY on condition -> 1 or 0.5
                                                   SELL on condition -> -1 or -0.5
The BUY side is the backtested long-only config. SELL alerts are short-entry
signals from the same indicators — they were NOT part of those backtests.

Install:
    pip install yfinance pandas numpy numba curl_cffi

Run (leave running in a terminal / as a background service):
    python nifty150_live_signals.py

Or a single scan, for a scheduler such as GitHub Actions
(.github/workflows/live-signals.yml runs it every 15 min in market hours):
    python nifty150_live_signals.py --once

Or one scan right now, ignoring market hours (for trying it out):
    python nifty150_live_signals.py --test

Notes:
  - Data source is yfinance (free, ~15-min delayed) — not for split-second
    execution, fine for swing/intraday signal alerts.
  - Market hours gate assumes IST (Asia/Kolkata) and NSE's 09:15-15:30
    session, Mon-Fri. It sleeps outside those hours and wakes near open.
  - State is kept in signal_state.json next to this script, so restarting
    the script does not re-fire already-seen signals.
  - Universe = Nifty 500, fetched from NSE's official
    constituent CSVs at the start of every scan, so index reshuffles (about
    every 6 months) are picked up automatically. If NSE can't be reached,
    the built-in NIFTY150 list below (snapshot as of 2026-10-07) is used;
    the scan log notes when the live list differs from it.
  - Popups are a custom always-on-top borderless window pinned to the
    TOP-RIGHT corner of the primary screen (tkinter, stdlib — no extra
    install needed). Requires a desktop/GUI session; if none is available
    (e.g. a headless server), it falls back to console-only output.
  - Telegram: signals are also sent to a Telegram chat when a bot token and
    chat id are configured — via env vars TELEGRAM_TOKEN and
    TELEGRAM_CHAT_ID, or a telegram_config.json next to this script:
        {"bot_token": "123456:ABC...", "chat_id": "123456789"}
    Create the bot with @BotFather, send it any message, then get your chat
    id from https://api.telegram.org/bot<TOKEN>/getUpdates. Verify with:
        python nifty150_live_signals.py --test-telegram
    If neither is configured, Telegram is skipped (popup + console only).
    Optional: TELEGRAM_MODE = all (default: every signal), gated (only
    signals whose 1-hour SuperTrend agrees — the stage gate), or confirmed (double
    confirmations + index signals); TELEGRAM_UNTIL=HH:MM stops alerts after
    that time. The dashboard always shows every signal, with gate badges.

Rate-limit avoidance (yfinance / Yahoo chart API is aggressive about 429s):
  1. One shared curl_cffi session impersonating a real browser TLS/HTTP
     fingerprint — plain `requests` (yfinance's default) gets flagged and
     429'd much faster than a browser-like client. Falls back to default
     yfinance session if curl_cffi isn't installed (just less robust).
  2. Requests are paced, not fired back-to-back: the 150-stock universe is
     spread evenly across the poll interval (~15 min / 150 ≈ 6s apart),
     plus random jitter — this alone avoids bursting.
  3. Per-symbol retry with exponential backoff + jitter on rate-limit /
     network errors (up to RETRY_MAX attempts), so a transient 429 doesn't
     drop that stock for the whole cycle.
  4. A global circuit breaker: if consecutive rate-limit hits cross
     CIRCUIT_BREAKER_THRESHOLD, the whole scan pauses for COOLDOWN_SECONDS
     before resuming, instead of hammering a block that won't clear.
  5. Watchlist prioritization: stocks within WATCHLIST_PCT of their
     SuperTrend flip line (per last cycle's close) are scanned first, so the
     stocks most likely to fire are checked before the rest of the sweep.
     Every stock is still scanned every cycle.
"""
import warnings; warnings.filterwarnings("ignore")

import base64
import gzip
import html as html_lib
import json
import os
import random
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf
from numba import njit

try:
    import tkinter as tk
    # CI runners (e.g. GitHub Actions sets CI=true) have no display to pop up on
    DESKTOP_NOTIFY = not os.environ.get("CI")
except ImportError:
    DESKTOP_NOTIFY = False
    print("[warn] tkinter not available — falling back to console-only alerts.")

try:
    from curl_cffi import requests as curl_requests

    # libcurl drops the colon from Windows drive-letter paths that reach it via
    # CURL_CA_BUNDLE ("C:\foo" -> "C\foo", error 77) — e.g. behind a corporate
    # proxy. Passing the bundle to `verify=` with forward slashes avoids that.
    ca_bundle = os.environ.get("CURL_CA_BUNDLE") or os.environ.get("REQUESTS_CA_BUNDLE")
    if ca_bundle:
        ca_bundle = ca_bundle.replace("\\", "/")
        SESSION = curl_requests.Session(impersonate="chrome", verify=ca_bundle)
        print(f"[info] using curl_cffi with explicit CA bundle: {ca_bundle}")
    else:
        SESSION = curl_requests.Session(impersonate="chrome")
        print("[info] using curl_cffi browser-impersonation session (rate-limit resistant)")
except ImportError:
    SESSION = None
    print("[warn] curl_cffi not installed — using yfinance's default session, "
          "more prone to 429s. Run: pip install curl_cffi")

def _load_telegram_config():
    token = os.environ.get("TELEGRAM_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    cfg_file = Path(__file__).parent / "telegram_config.json"
    if not (token and chat_id) and cfg_file.exists():
        cfg = json.loads(cfg_file.read_text())
        token = token or cfg.get("bot_token")
        chat_id = chat_id or cfg.get("chat_id")
    if token and chat_id:
        print("[info] Telegram alerts enabled")
        return token, str(chat_id)
    print("[info] Telegram not configured — set TELEGRAM_TOKEN/TELEGRAM_CHAT_ID "
          "or create telegram_config.json to enable")
    return None, None


TELEGRAM_TOKEN, TELEGRAM_CHAT_ID = _load_telegram_config()

TOAST_MARGIN = 20      # px from screen edge
TOAST_WIDTH = 340
TOAST_HEIGHT = 110
TOAST_DURATION_MS = 8000

RETRY_MAX = 4
RETRY_BASE_DELAY = 5        # seconds, doubles each retry + jitter
CIRCUIT_BREAKER_THRESHOLD = 8  # consecutive rate-limit errors across symbols
COOLDOWN_SECONDS = 180

# % distance from SuperTrend flip line to be scanned first. On 15-min bars the
# band hugs price: at 2% ~147/150 stocks qualified (no prioritization, and the
# tight spacing burst the whole universe); 0.5% picks the nearest ~30.
WATCHLIST_PCT = 0.5
WATCHLIST_DELAY = 2   # seconds between watchlist symbols (still paced, just tight)

IST = ZoneInfo("Asia/Kolkata")
STATE_FILE = Path(__file__).parent / "signal_state.json"
POLL_SECONDS = 15 * 60  # re-scan every 15 min, matching the bar size
FETCH_PERIOD = "40d"    # 15-min history per fetch: 10 sessions replayed + ~30 of warm-up (EMA200 settles; checked vs 60d)

ATR_PERIOD = 14
MULTIPLIER = 3.0
DI_LEN, SIG_LEN, HL_RANGE, HL_TREND = 14, 14, 20, 35

NIFTY150 = sorted(set([
    "ABB","ADANIENSOL","ADANIENT","ADANIGREEN","ADANIPORTS","ADANIPOWER",
    "AMBUJACEM","APLAPOLLO","APOLLOHOSP","ASHOKLEY","ASIANPAINT","AUBANK",
    "AUROPHARMA","AXISBANK","BAJAJ-AUTO","BAJAJFINSV","BAJAJHLDNG",
    "BAJFINANCE","BANKBARODA","BEL","BHARATFORG","BHARTIARTL","BHEL",
    "BOSCHLTD","BPCL","BRITANNIA","BSE","CANBK","CGPOWER","CHOLAFIN","CIPLA",
    "COALINDIA","CUMMINSIND","DABUR","DIVISLAB","DIXON","DLF","DMART",
    "DRREDDY","EICHERMOT","ENRIN","ETERNAL","FEDERALBNK","FORTIS","GAIL",
    "GLENMARK","GMRAIRPORT","GODREJCP","GODREJPROP","GRASIM","GVT&D","HAL",
    "HAVELLS","HCLTECH","HDFCAMC","HDFCBANK","HDFCLIFE","HEROMOTOCO",
    "HINDALCO","HINDPETRO","HINDUNILVR","HINDZINC","HYUNDAI","ICICIBANK",
    "ICICIGI","IDEA","IDFCFIRSTB","INDHOTEL","INDIGO","INDUSINDBK",
    "INDUSTOWER","INFY","IOC","IRFC","ITC","JINDALSTEL","JIOFIN","JSWENERGY",
    "JSWSTEEL","KOTAKBANK","LAURUSLABS","LT","LTM","LUPIN","M&M","MANKIND",
    "MARICO","MARUTI","MAXHEALTH","MAZDOCK","MCX","MFSL","MOTHERSON",
    "MUTHOOTFIN","NATIONALUM","NAUKRI","NESTLEIND","NHPC","NMDC","NTPC",
    "NYKAA","OIL","ONGC","PAYTM","PERSISTENT","PFC","PHOENIXLTD",
    "PIDILITIND","PNB","POLICYBZR","POLYCAB","POWERGRID","POWERINDIA",
    "PRESTIGE","RECLTD","RELIANCE","SBILIFE","SBIN","SHRIRAMFIN","SIEMENS",
    "SOLARINDS","SRF","SUNPHARMA","SUZLON","SWIGGY","TATACAP","TATACONSUM",
    "TATAPOWER","TATASTEEL","TCS","TECHM","TIINDIA","TITAN","TMCV","TMPV",
    "TORNTPHARM","TRENT","TVSMOTOR","ULTRACEMCO","UNIONBANK","UNITDSPR",
    "UPL","VAML","VBL","VEDL","VMM","WAAREEENER","WIPRO","YESBANK",
    "ZYDUSLIFE",
]))

# The universe is refreshed from NSE's published constituent CSVs (with
# NIFTY150 above as the fallback), so index reshuffles are picked up without
# editing this file. The universe is the Nifty 500.
NSE_INDEX_URLS = {
    "Nifty500": ("https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv", 500),
}
UNIVERSE_FALLBACK = Path(__file__).parent / "nifty500_list.csv"   # saved copy of the NSE list
NIFTY100_URL = "https://nsearchives.nseindia.com/content/indices/ind_nifty100list.csv"
NIFTY100_FALLBACK = Path(__file__).parent / "nifty100_list.csv"
FOCUS_FROM, FOCUS_TO = "09:45", "14:30"   # Focus filter: signal candles from 9:45 AM to before 2:30 PM

# The indices themselves, scanned with the same strategies after the stocks.
INDEX_TICKERS = {
    "NIFTY 50": "^NSEI",
    "BANK NIFTY": "^NSEBANK",
    "NIFTY NEXT 50": "^NSMIDCP",
    "NIFTY MIDCAP 150": "NIFTYMIDCAP150.NS",
    "NIFTY SMALLCAP 250": "NIFTYSMLCAP250.NS",
    "NIFTY 500": "^CRSLDX",
}


SECTORS = {}  # symbol -> NSE industry, filled by load_universe()


def load_nifty100():
    """Nifty 100 constituents (live from NSE, else the saved copy) — the
    dashboard's Focus filter shows only these stocks plus the indices."""
    from io import StringIO
    try:
        text = (SESSION.get(NIFTY100_URL, timeout=15).text if SESSION else
                urllib.request.urlopen(urllib.request.Request(NIFTY100_URL, headers={"User-Agent": "Mozilla/5.0"}),
                                       timeout=15).read().decode())
        got = sorted(pd.read_csv(StringIO(text))["Symbol"].str.strip())
        if abs(len(got) - 100) <= 5:
            return got
    except Exception as e:  # noqa: BLE001
        print(f"[warn] Nifty 100 list fetch failed ({e}); using the saved copy")
    if NIFTY100_FALLBACK.exists():
        return sorted(pd.read_csv(NIFTY100_FALLBACK)["Symbol"].str.strip())
    return []


def load_universe():
    """Live Nifty 500 constituents from NSE, else the saved copy
    (nifty500_list.csv), else the old NIFTY150 snapshot. The CSV must parse to
    roughly its expected size, so an error page or a half-loaded file can't
    silently shrink the universe. Also fills SECTORS from the Industry column.
    NSE placeholder rows (symbols starting "DUMMY") are skipped."""
    from io import StringIO
    try:
        symbols = set()
        for name, (url, expected) in NSE_INDEX_URLS.items():
            if SESSION:
                text = SESSION.get(url, timeout=15).text
            else:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                text = urllib.request.urlopen(req, timeout=15).read().decode()
            table = pd.read_csv(StringIO(text))
            table = table[~table["Symbol"].str.strip().str.startswith("DUMMY")]
            got = set(table["Symbol"].str.strip())
            if "Industry" in table:
                SECTORS.update(zip(table["Symbol"].str.strip(), table["Industry"].astype(str).str.strip()))
            if abs(len(got) - expected) > 5:
                raise ValueError(f"{name} list has {len(got)} symbols, expected ~{expected}")
            symbols |= got
        return sorted(symbols)
    except Exception as e:
        if UNIVERSE_FALLBACK.exists():
            table = pd.read_csv(UNIVERSE_FALLBACK)
            table = table[~table["Symbol"].str.strip().str.startswith("DUMMY")]
            SECTORS.update(zip(table["Symbol"].str.strip(), table["Industry"].astype(str).str.strip()))
            print(f"[warn] live NSE constituent fetch failed ({e}); using the saved Nifty 500 list")
            return sorted(table["Symbol"].str.strip())
        print(f"[warn] live NSE constituent fetch failed ({e}); using built-in list")
        return NIFTY150


# ─── Indicators ────────────────────────────────────────────────────────────

@njit
def _atr_rma(high, low, close, period):
    n = len(close)
    atr = np.empty(n)
    atr[0] = high[0] - low[0]
    alpha = 1.0 / period
    for i in range(1, n):
        tr = max(high[i] - low[i], abs(high[i] - close[i-1]), abs(low[i] - close[i-1]))
        atr[i] = alpha * tr + (1.0 - alpha) * atr[i-1]
    return atr


@njit
def _supertrend(close, high, low, atr, mult):
    n = len(close)
    trend = np.ones(n, dtype=np.int8)
    upper = np.empty(n)
    lower = np.empty(n)
    for i in range(n):
        mid = (high[i] + low[i]) * 0.5
        upper[i] = mid + mult * atr[i]
        lower[i] = mid - mult * atr[i]
    for i in range(1, n):
        upper[i] = upper[i] if close[i-1] > upper[i-1] else min(upper[i], upper[i-1])
        lower[i] = lower[i] if close[i-1] < lower[i-1] else max(lower[i], lower[i-1])
        if trend[i-1] == -1 and close[i] > upper[i-1]:
            trend[i] = 1
        elif trend[i-1] == 1 and close[i] < lower[i-1]:
            trend[i] = -1
        else:
            trend[i] = trend[i-1]
    return trend, upper, lower


@njit
def _calc_di_sig(high, low, close, di_len, sig_len):
    n = len(close)
    up = np.zeros(n); down = np.zeros(n); tr = np.zeros(n)
    for i in range(1, n):
        up[i] = high[i] - high[i-1]; down[i] = low[i-1] - low[i]
    plus_dm = np.zeros(n); minus_dm = np.zeros(n)
    for i in range(1, n):
        if up[i] > down[i] and up[i] > 0: plus_dm[i] = up[i]
        if down[i] > up[i] and down[i] > 0: minus_dm[i] = down[i]
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i-1]), abs(low[i] - close[i-1]))

    def rma(x, length):
        r = np.empty(len(x)); r[0] = x[0]; alpha = 1.0 / length
        for i in range(1, len(x)): r[i] = alpha * x[i] + (1 - alpha) * r[i-1]
        return r

    atr_di = rma(tr, di_len); plus_rma = rma(plus_dm, di_len); minus_rma = rma(minus_dm, di_len)
    di_plus = np.empty(n); di_minus = np.empty(n)
    last_p, last_m = 0.0, 0.0
    for i in range(n):
        if atr_di[i] != 0:
            p = 100.0 * plus_rma[i] / atr_di[i]; m = 100.0 * minus_rma[i] / atr_di[i]
            if not np.isnan(p): last_p = p
            if not np.isnan(m): last_m = m
        di_plus[i] = last_p; di_minus[i] = last_m
    dx = np.empty(n)
    for i in range(n):
        s = di_plus[i] + di_minus[i]
        dx[i] = abs(di_plus[i] - di_minus[i]) / (s if s != 0 else 1.0)
    sig = 100.0 * rma(dx, sig_len)
    return di_plus, di_minus, sig


@njit
def _build_condition(di_plus, di_minus, sig, hl_range_lvl, hl_trend_lvl, is_open_bar):
    n = len(sig); condition = np.zeros(n)
    for i in range(1, n):
        hlr = sig[i] <= hl_range_lvl; hlr_p = sig[i-1] <= hl_range_lvl
        di_up = di_plus[i] >= di_minus[i]; di_up_p = di_plus[i-1] >= di_minus[i-1]
        di_dn = di_minus[i] > di_plus[i]; di_dn_p = di_minus[i-1] > di_plus[i-1]
        di_upup = di_plus[i] >= hl_trend_lvl; di_dndn = di_minus[i] > hl_trend_lvl
        sig_up = sig[i] > sig[i-1]
        entry_long = (not hlr and di_up and sig_up and not di_up_p) or \
                     (not hlr and di_up and sig_up and sig[i] > hl_range_lvl and hlr_p)
        entry_short = (not hlr and di_dn and sig_up and not di_dn_p) or \
                      (not hlr and di_dn and sig_up and sig[i] > hl_range_lvl and hlr_p)
        entry_long_str = not hlr and di_up and sig_up and di_upup
        entry_short_str = not hlr and di_dn and sig_up and di_dndn
        if is_open_bar[i]:
            entry_long = False; entry_short = False; entry_long_str = False; entry_short_str = False
        cross = (di_plus[i-1] - di_minus[i-1]) * (di_plus[i] - di_minus[i]) < 0
        exit_long = (cross and di_up_p) or (hlr and not hlr_p)
        exit_short = (cross and di_dn_p) or (hlr and not hlr_p)
        prev = condition[i-1]
        if prev != 1 and entry_long_str: condition[i] = 1
        elif prev != -1 and entry_short_str: condition[i] = -1
        elif prev != 0.5 and entry_long: condition[i] = 0.5
        elif prev != -0.5 and entry_short: condition[i] = -0.5
        elif prev != 0 and exit_long: condition[i] = 0
        elif prev != 0 and exit_short: condition[i] = 0
        else: condition[i] = prev
    return condition


# ─── Data + state ──────────────────────────────────────────────────────────

class RateLimited(Exception):
    pass


BARS_CACHE_FILE = Path(__file__).parent / "bars_cache.pkl"
BARS_CACHE = None  # {yf_ticker: DataFrame}, loaded on first use, saved after each scan


def load_bars_cache():
    global BARS_CACHE
    if BARS_CACHE is None:
        BARS_CACHE = {}
        if BARS_CACHE_FILE.exists():
            try:
                BARS_CACHE = pd.read_pickle(BARS_CACHE_FILE)
            except Exception as e:
                print(f"[warn] bar cache unreadable ({e}); starting fresh")
    return BARS_CACHE


def save_bars_cache():
    if BARS_CACHE is not None:
        pd.to_pickle(BARS_CACHE, BARS_CACHE_FILE)


IND_BARS = {}               # yf_ticker -> 15-min DataFrame from INDmoney, filled by prefetch_15m for this run
FETCH_USED_NETWORK = True   # False when fetch_15m was served from the prefetch (no pacing needed)
IND_CODES_KEY = "__INDSTOCKS_CODES__"   # kept in the bar cache: {date, eq: {symbol: code}, idx_prefix, idx: {...}}


def _indstocks_codes(indstocks):
    """{yf_ticker: INDstocks scrip code} for NSE stocks and the indices, refreshed daily."""
    cache = load_bars_cache()
    today = str(datetime.now(IST).date())
    rec = cache.get(IND_CODES_KEY)
    if not isinstance(rec, dict) or rec.get("date") != today:
        rec = {"date": today, "eq": indstocks.equity_codes(indstocks.instruments("equity")),
               "idx": indstocks.index_ids(indstocks.instruments("index")),
               "idx_prefix": (rec or {}).get("idx_prefix") if isinstance(rec, dict) else None}
        cache[IND_CODES_KEY] = rec
    out = {f"{sym}.NS": code for sym, code in rec["eq"].items()}
    if rec.get("idx_prefix") is None:          # docs don't say which prefix index candles take: probe once
        now_ms = int(time.time() * 1000)
        nid = rec["idx"].get("NIFTY 50")
        for prefix in ("NIDX_", "NSE_", "IDX_"):
            try:
                got = indstocks.candles([f"{prefix}{nid}"], "15minute", now_ms - 5 * 86400000, now_ms) if nid else {}
            except Exception:  # noqa: BLE001
                got = {}
            if any(got.values()):
                rec["idx_prefix"] = prefix
                break
        else:
            rec["idx_prefix"] = ""             # none worked: indices stay on Yahoo
    if rec.get("idx_prefix"):
        for name, yt in INDEX_TICKERS.items():
            ix = rec["idx"].get(INDEX_NAMES_INDSTOCKS.get(name, name))
            if ix:
                out[yt] = f'{rec["idx_prefix"]}{ix}'
    return out


def prefetch_15m(names):
    """Download this run's 15-min candles from INDmoney in batches of 5: the full
    ~40 sessions for symbols not yet fully fetched today, just today's bars for
    the rest (the same rule fetch_15m uses). Fills IND_BARS; anything missing
    falls back to Yahoo inside fetch_15m. Returns a label for the page header."""
    import indstocks
    IND_BARS.clear()
    if not indstocks.available():
        return "Yahoo · ~15 min delayed"
    try:
        codes = _indstocks_codes(indstocks)
        cache = load_bars_cache()
        today = datetime.now(IST).date()
        full, inc = [], []
        for _, yt in names:
            code = codes.get(yt)
            if not code:
                continue
            c = cache.get(yt)
            (inc if c is not None and len(c) and c.attrs.get("full_fetch") == str(today) else full).append((yt, code))
        now_ms = int(time.time() * 1000)
        day_start = int(datetime.combine(today, datetime.min.time()).replace(tzinfo=IST).timestamp() * 1000)
        t0 = time.time()
        for group, start in ((inc, day_start), (full, now_ms - 60 * 86400000)):
            for i in range(0, len(group), 5):
                chunk = group[i:i + 5]
                try:
                    got = indstocks.candles([c for _, c in chunk], "15minute", start, now_ms)
                except Exception as e:  # noqa: BLE001
                    print(f"[warn] INDstocks candles {[y for y, _ in chunk]}: {e}")
                    continue
                for yt, code in chunk:
                    rows = got.get(code) or []
                    if not rows:
                        continue
                    df = pd.DataFrame(rows).rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
                    df.index = pd.to_datetime(df["ts"], unit="s", utc=True).dt.tz_convert(IST)
                    df = df[~df.index.duplicated(keep="last")].sort_index().between_time("09:15", "15:30")
                    IND_BARS[yt] = df[["open", "high", "low", "close", "volume"]].astype(float)
        print(f"[indstocks] 15-min candles for {len(IND_BARS)} symbols ({len(full)} full, {len(inc)} today only) "
              f"in {time.time() - t0:.0f}s")
        return f"INDmoney · {len(IND_BARS)} symbols" if IND_BARS else "Yahoo · ~15 min delayed (INDmoney returned no candles)"
    except Exception as e:  # noqa: BLE001
        print(f"[warn] INDstocks candles failed: {e}")
        IND_BARS.clear()
        return "Yahoo · ~15 min delayed (INDmoney unavailable)"


def fetch_15m(symbol, yf_ticker=None):
    """15-min bars for the last ~15 sessions. Downloads the full FETCH_PERIOD
    only on the first fetch of the day (which also picks up any split/bonus
    adjustment Yahoo made to older bars); later scans that day download just
    today's bars and merge them into the cached history. `yf_ticker`
    overrides the "<symbol>.NS" lookup (e.g. "^NSEI" for an index)."""
    yf_ticker = yf_ticker or f"{symbol}.NS"
    cache = load_bars_cache()
    cached = cache.get(yf_ticker)
    today = datetime.now(IST).date()
    fresh_today = cached is not None and len(cached) and cached.attrs.get("full_fetch") == str(today)
    global FETCH_USED_NETWORK
    pre = IND_BARS.pop(yf_ticker, None)     # INDmoney candles from prefetch_15m (same window rule)
    FETCH_USED_NETWORK = pre is None
    df = pre if pre is not None else _download(symbol, yf_ticker, "1d" if fresh_today else FETCH_PERIOD)
    if fresh_today:
        if df is None or df.empty:
            return cached
        df = pd.concat([cached, df])
        df = df[~df.index.duplicated(keep="last")].sort_index()
    elif df is None:
        return cached
    keep = sorted(set(df.index.date))[-40:]
    df = df[np.isin(df.index.date, keep)].copy()
    df.attrs["full_fetch"] = str(today)  # set last: attrs don't reliably survive concat/slicing
    cache[yf_ticker] = df
    return df


HTF_HISTORY = "60d"  # hourly history behind the 1-hour trend gate


def _bucket(index, minutes):
    """Session-aligned bucket start for each timestamp: NSE opens 9:15, so 2h
    candles are 9:15 / 11:15 / 13:15 / 15:15 and 1h candles start at :15."""
    mins = index.hour * 60 + index.minute - 555
    return index.normalize() + pd.to_timedelta(555 + (mins // minutes) * minutes, unit="m")


def _ohlc(df, key):
    g = df.groupby(key)
    out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(),
                        "low": g["low"].min(), "close": g["close"].last()})
    return out, g


def htf_trends(symbol, yf_ticker, df15):
    """SuperTrend direction on 1-hour candles, for the stage gate.
    Built from 60 days of hourly bars (downloaded once a day, cached) plus
    today's 15-min bars, so the gates update intraday without extra downloads.
    Returns {"1h": (close_ns, trend)} where close_ns
    is when each candle closed (epoch ns) — callers only use candles that had
    closed by the time in question, so nothing looks ahead."""
    cache = load_bars_cache()
    key = f"{yf_ticker}|1h"
    today = datetime.now(IST).date()
    hist = cache.get(key)
    if hist is None or hist.attrs.get("full_fetch") != str(today):
        got = _download(symbol, yf_ticker, HTF_HISTORY, interval="1h")
        if got is not None:
            hist = got.copy()
            hist.attrs["full_fetch"] = str(today)
            cache[key] = hist
    if hist is None or df15 is None or df15.empty:
        return None
    last_day = df15.index[-1].date()
    today15 = df15[df15.index.date == last_day]
    h1_today, _ = _ohlc(today15, _bucket(today15.index, 60))
    h1 = pd.concat([hist[hist.index.date < last_day][["open", "high", "low", "close"]], h1_today]).sort_index()
    out = {}
    for name, minutes in (("1h", 60),):
        key_ix = (_bucket(h1.index, minutes) if minutes else h1.index.normalize() + pd.Timedelta(minutes=555))
        bars, g = _ohlc(h1, key_ix)
        if len(bars) < 20:
            return None
        last_start = g.apply(lambda x: x.index[-1])
        session_end = last_start.dt.normalize() + pd.Timedelta(hours=15, minutes=30)
        closes = (last_start + pd.Timedelta(hours=1)).where(last_start + pd.Timedelta(hours=1) <= session_end, session_end)
        h, l, c = (bars[k].to_numpy(np.float64) for k in ("high", "low", "close"))
        tr, _, _ = _supertrend(c, h, l, _atr_rma(h, l, c, ATR_PERIOD), MULTIPLIER)
        out[name] = (closes.astype("int64").to_numpy(), tr.astype(np.int8))
    return out


DAILY_HISTORY = "5y"  # daily candles behind the golden-cross trend (long, so EMA200 has settled)
FRESH_CROSS_DAYS = 10
DAILY_CROSS_DAYS = 10   # sessions of daily EMA crosses listed on the Live tab


def daily_history(symbol, yf_ticker):
    """Daily candles (DAILY_HISTORY), downloaded once a day and cached."""
    cache = load_bars_cache()
    key = f"{yf_ticker}|1d"
    today = datetime.now(IST).date()
    hist = cache.get(key)
    if hist is None or hist.attrs.get("full_fetch") != str(today):
        got = _download(symbol, yf_ticker, DAILY_HISTORY, interval="1d")
        if got is not None:
            hist = got.copy()
            hist.attrs["full_fetch"] = str(today)
            cache[key] = hist
    return hist


def daily_ema_trend(symbol, yf_ticker, df15):
    """Daily EMA 50 / 100 / 200 trend, as on the TradingView "EMA 50, 100 and
    200" indicator: gc = +1 golden (EMA50 above EMA200) / -1 death, with the date
    of the last cross and sessions since; ec = early-cross state (EMA50 vs EMA100);
    ema200_dist = % price is above/below EMA200. Five years of daily candles are
    downloaded once a day (cached); today's close is the latest 15-min close."""
    hist = daily_history(symbol, yf_ticker)
    if hist is None or df15 is None or df15.empty:
        return {}
    last_day = df15.index[-1].date()
    closes = hist[hist.index.date < last_day]["close"]
    days = list(closes.index.date) + [last_day]
    c = pd.Series(list(closes.to_numpy()) + [float(df15["close"].iloc[-1])])
    if len(c) < 220:
        return {}
    e50, e100, e200 = (c.ewm(span=n, adjust=False).mean().to_numpy() for n in (50, 100, 200))

    def last_cross(fast, slow):
        side = np.sign(fast - slow)
        flips = np.nonzero(side[1:] != side[:-1])[0]
        k = int(flips[-1]) + 1 if len(flips) else 0
        return int(side[-1]), str(days[k]), int(len(side) - 1 - k)

    gc, gc_date, gc_days = last_cross(e50, e200)
    ec, ec_date, ec_days = last_cross(e50, e100)
    # Every daily cross since EMA200 settled (first 200 sessions skipped):
    # dx = the last DAILY_CROSS_DAYS sessions' crosses for the dashboard / alerts
    # ("f" = formed on today's still-open candle, so not final until 3:30 PM);
    # dxs = [kind 0 = 50×100 / 1 = 50×200, dir, % move in its favour until the
    # opposite cross (or to now), sessions held, still open] for the 5-year record.
    px = c.to_numpy()
    now = datetime.now(IST)
    last_open = last_day == now.date() and now.strftime("%H:%M") < "15:30"   # today's daily candle not closed yet
    dx, dxs = [], []
    for kind, slow in ((0, e100), (1, e200)):
        side = np.sign(e50 - slow)
        flips = [k for k in np.nonzero(side[1:] != side[:-1])[0] + 1 if k >= 200 and side[k] != 0]
        for j, k in enumerate(flips):
            d = int(side[k])
            end = flips[j + 1] if j + 1 < len(flips) else len(px) - 1
            mv = (px[end] / px[k] - 1) * 100 * d
            dxs.append([kind, d, round(float(mv), 2), int(end - k), int(j + 1 == len(flips))])
            if k >= len(px) - DAILY_CROSS_DAYS:
                dx.append({"k": "EMA_EARLY" if kind == 0 else "EMA_GOLDEN", "d": d, "date": str(days[k]),
                           "px": round(float(px[k]), 2), "f": int(k == len(px) - 1 and last_open)})
    done = hist[hist.index.date < last_day]
    stb = short_term_breakouts(done, df15, last_day, last_open)
    tv20 = float((done["close"] * done["volume"]).iloc[-20:].mean() / 1e7) if "volume" in done else None
    above20 = bool(closes.iloc[-1] > closes.ewm(span=20, adjust=False).mean().iloc[-1])
    return {"gc": gc, "gc_date": gc_date, "gc_days": gc_days, "ec": ec, "ec_date": ec_date,
            "ec_days": ec_days, "ema200_dist": round(float((c.iloc[-1] / e200[-1] - 1) * 100), 2),
            "dx": dx, "dxs": dxs, "stb": stb, "tv20": round(tv20, 1) if tv20 is not None else None,
            "above20": above20}   # tv20 = ₹ crore traded a day (20 sessions); above20 = last close above its 20-day EMA


def short_term_breakouts(done, df15, last_day, last_open):
    """Chartink's "Short term breakouts" scan on daily candles: the best close of
    the last 5 sessions is 5% above the highest close of the 120 sessions before
    that (ending 6 sessions ago), volume above its 5-day average, and a higher
    close. Today's candle is built from the 15-min bars ("f" = still forming
    until 3:30 PM). Returns the signals of the last DAILY_CROSS_DAYS sessions."""
    if "volume" not in done or len(done) < 130:
        return []
    t15 = df15[df15.index.date == last_day]
    dates = list(done.index.date) + ([last_day] if len(t15) else [])
    c = pd.Series(list(done["close"].to_numpy()) + ([float(t15["close"].iloc[-1])] if len(t15) else []))
    v = pd.Series(list(done["volume"].to_numpy()) + ([float(t15["volume"].sum())] if len(t15) else []))
    hi120 = c.rolling(120).max().shift(6)
    vavg = v.rolling(5).mean()
    sig = (c.rolling(5).max() > hi120 * 1.05) & (v > vavg) & (c > c.shift())
    hi52 = c.rolling(252, min_periods=200).max()   # closing at a 52-week high (information only)
    out = []
    for k in np.nonzero(sig.to_numpy())[0]:
        if k >= len(c) - DAILY_CROSS_DAYS:
            out.append({"date": str(dates[k]), "px": round(float(c[k]), 2), "hi120": round(float(hi120[k]), 2),
                        "volx": round(float(v[k] / vavg[k]), 2) if vavg[k] else None,
                        "f": int(k == len(c) - 1 and last_open),
                        "h52": int(bool(hi52[k] == hi52[k] and c[k] >= hi52[k]))})
    return out


def daily_cross_alerts(name, prev, cur):
    """Alerts for daily EMA crosses that became final (the candle closed) since
    the last scan. The first time a symbol is seen nothing fires — only the
    newest cross date is remembered — so old crosses never alert."""
    done = [x for x in cur.get("dx", []) if not x["f"]]
    newest = max((x["date"] for x in done), default=prev.get("dx_seen", ""))
    seen = prev.get("dx_seen")
    cur["dx_seen"] = max(newest, seen or "")
    if seen is None:
        return []
    return [(x["k"], name, "BUY" if x["d"] == 1 else "SELL", x["px"], x["date"]) for x in done if x["date"] > seen]


MOM_KEY = "__MOMENTUM__"
MOM_TOP, MOM_LOOKBACK, MOM_SKIP = 15, 12, 1
MOM_COST = 0.281   # % per delivery round trip (as momentum_backtest.py), charged on turnover
MOM_BENCH = {"NIFTY 500": "^CRSLDX", "Momentum ETF": "MOMENTUM50.NS"}  # Nifty500 Momentum 50 ETF


def _daily_frame(df):
    d = df.copy()
    d.index = d.index.tz_localize(None).normalize()
    return d[~d.index.duplicated(keep="last")]


def momentum_scores(daily, month):
    """12-1 momentum for the portfolio held in `month` (YYYY-MM): return from the
    close of month-14 to the close of month-2 — ranked at month-1's last close,
    skipping the most recent month. Same rule as momentum_backtest.py."""
    p = pd.Period(month, "M")
    end_p, start_p = p - 1 - MOM_SKIP, p - 1 - MOM_SKIP - MOM_LOOKBACK
    out = {}
    for sym, d in daily.items():
        me = d["close"].groupby(d.index.to_period("M")).last()
        if end_p in me.index and start_p in me.index and me[start_p] > 0:
            out[sym] = float(me[end_p] / me[start_p] - 1)
    return out


def _first_open(d, month):
    """(date, open) of the first session in `month`, or None."""
    if d is None or d.empty:
        return None
    rows = d[d.index.to_period("M") == pd.Period(month, "M")]
    return (str(rows.index[0].date()), float(rows["open"].iloc[0])) if len(rows) else None


def update_momentum(state, universe):
    """Paper-track the monthly momentum portfolio (top MOM_TOP by 12-1 momentum,
    equal weight, bought at the month's first open). On the first scan of a new
    month the previous month is closed at this month's first open, costs are
    charged on turnover, and the new portfolio is formed. Benchmarks over the same
    months: NIFTY 200, a listed Nifty200 Momentum 30 ETF, and an equal-weight
    portfolio of the whole universe. Stores a ready-to-render view in state."""
    cache = load_bars_cache()
    daily = {s: _daily_frame(cache[f"{s}.NS|1d"]) for s in universe if cache.get(f"{s}.NS|1d") is not None}
    if len(daily) < MOM_TOP * 3:
        return
    bench_daily, bench_now = {}, {}
    for name, ticker in MOM_BENCH.items():
        h = daily_history(name, ticker)
        if h is not None:
            bench_daily[name] = _daily_frame(h)
        try:
            b15 = fetch_15m(name, ticker)
            if b15 is not None and len(b15):
                bench_now[name] = float(b15["close"].iloc[-1])
        except Exception as e:  # noqa: BLE001
            print(f"[warn] momentum benchmark {name}: {e}")
    rec = state.setdefault(MOM_KEY, {"months": {}})
    months = rec["months"]
    month = f"{datetime.now(IST):%Y-%m}"

    def price_now(sym):
        info = state.get(sym) or {}
        if info.get("last_close"):
            return float(info["last_close"])
        return float(daily[sym]["close"].iloc[-1]) if sym in daily else None

    if month not in months:
        entries = {s: fo for s, d in daily.items() if (fo := _first_open(d, month))}
        scores = {k: v for k, v in momentum_scores(daily, month).items() if k in entries}
        if len(scores) >= MOM_TOP * 2:
            top = sorted(scores, key=scores.get, reverse=True)[:MOM_TOP]
            prev_key = max(months) if months else None
            if prev_key and not months[prev_key].get("closed"):
                pm = months[prev_key]
                gross = float(np.mean([(entries[s][1] if s in entries else (price_now(s) or pm["entry"][s]))
                                       / pm["entry"][s] - 1 for s in pm["holdings"]]))
                ew = [entries[s][1] / px - 1 for s, px in pm["ew_entry"].items() if s in entries and px]
                bench = {}
                for name, px in pm.get("bench_entry", {}).items():
                    fo = _first_open(bench_daily.get(name), month)
                    if px and fo:
                        bench[name] = fo[1] / px - 1
                pm.update(closed=True, exit_date=next(iter(entries.values()))[0],
                          gross=gross, net=gross - pm["cost"], ew=float(np.mean(ew)) if ew else None, bench=bench)
            prev_hold = set(months[prev_key]["holdings"]) if prev_key else set()
            turnover = len(set(top) - prev_hold) / MOM_TOP if prev_hold else 1.0
            months[month] = {
                "start": next(iter(entries.values()))[0], "holdings": top,
                "entry": {s: entries[s][1] for s in top}, "scores": {s: scores[s] for s in top},
                "turnover": turnover, "cost": (turnover if prev_hold else 0.5) * MOM_COST / 100,
                "ew_entry": {s: v[1] for s, v in entries.items()},
                "bench_entry": {n: fo[1] for n in MOM_BENCH if (fo := _first_open(bench_daily.get(n), month))},
                "closed": False}
            if not rec.get("since"):
                rec["since"] = month
    cur = months.get(month)
    if not cur:
        return
    for name in MOM_BENCH:           # benchmarks added later get this month's entry too
        if name not in cur.setdefault("bench_entry", {}):
            fo = _first_open(bench_daily.get(name), month)
            if fo:
                cur["bench_entry"][name] = fo[1]
    # ── live view
    rows = []
    for rank, sym in enumerate(sorted(cur["holdings"], key=lambda x: -cur["scores"][x]), 1):
        now = price_now(sym)
        rows.append({"sym": sym, "rank": rank, "score": cur["scores"][sym], "entry": cur["entry"][sym],
                     "now": now, "mtd": (now / cur["entry"][sym] - 1) if now else None})
    mtd = float(np.mean([r["mtd"] for r in rows if r["mtd"] is not None])) - cur["cost"]
    ew_now = [price_now(s) / px - 1 for s, px in cur["ew_entry"].items() if px and price_now(s)]
    bench_mtd = {n: bench_now[n] / px - 1 for n, px in cur.get("bench_entry", {}).items() if n in bench_now and px}
    nxt = (pd.Period(month, "M") + 1).strftime("%Y-%m")
    nscores = momentum_scores(daily, nxt)
    ranking = sorted(nscores, key=nscores.get, reverse=True)
    closed = [m for m in sorted(months) if months[m].get("closed")]
    # 200-DMA switch: the filtered version holds the portfolio only in months that start with NIFTY
    # above its 200-day average (decided at the last close before the month), and cash otherwise
    nh = daily_history("NIFTY 50", INDEX_TICKERS["NIFTY 50"])
    nd = _daily_frame(nh)["close"] if nh is not None else None

    def dma_state(before):
        if nd is None:
            return None
        c = nd[nd.index < pd.Timestamp(before)]
        if len(c) < 200:
            return None
        return {"ok": bool(c.iloc[-1] > c.iloc[-200:].mean()), "close": float(c.iloc[-1]), "dma": float(c.iloc[-200:].mean())}
    for m in list(months):
        if "dma_ok" not in months[m]:
            st_ = dma_state(months[m]["start"])
            months[m]["dma_ok"] = None if st_ is None else st_["ok"]
    dma_now = dma_state(datetime.now(IST).strftime("%Y-%m-%d") + " 23:59")

    def cum(key):
        if key == "filt":
            vals = [months[m]["net"] if months[m].get("dma_ok") is not False else 0.0 for m in closed]
            live = mtd if cur.get("dma_ok") is not False else 0.0
            vals = vals + [live]
            return float(np.prod([1 + v for v in vals]) - 1) if vals else None
        vals = [months[m]["net"] if key == "net" else (months[m]["ew"] if key == "ew" else months[m]["bench"].get(key))
                for m in closed]
        live = {"net": mtd, "ew": float(np.mean(ew_now)) if ew_now else None}.get(key, bench_mtd.get(key))
        vals = [v for v in vals + [live] if v is not None]
        return float(np.prod([1 + v for v in vals]) - 1) if vals else None

    rec["view"] = {
        "month": month, "start": cur["start"], "since": rec.get("since"), "rows": rows, "mtd": mtd,
        "ew_mtd": float(np.mean(ew_now)) if ew_now else None, "bench_mtd": bench_mtd,
        "turnover": cur["turnover"], "next_month": nxt, "next_top": ranking[:MOM_TOP],
        "next_in": [s for s in ranking[:MOM_TOP] if s not in cur["holdings"]],
        "next_out": [s for s in cur["holdings"] if s not in ranking[:MOM_TOP]],
        "ranking": [(s, nscores[s]) for s in ranking[:60]],
        "history": [{"month": m, "net": months[m]["net"], "ew": months[m].get("ew"), "bench": months[m].get("bench", {}),
                     "turnover": months[m]["turnover"], "dma_ok": months[m].get("dma_ok")} for m in closed],
        "cum": {"portfolio": cum("net"), "ew": cum("ew"), "filt": cum("filt"), **{n: cum(n) for n in MOM_BENCH}},
        "dma": {"month_ok": cur.get("dma_ok"), "now": dma_now},
        "prev_holdings": months[closed[-1]]["holdings"] if closed else [],
    }


# ─── live prices from INDmoney (INDstocks API), Yahoo as the fallback ─────────
INDSTOCKS_KEY = "__INDSTOCKS__"
INDEX_NAMES_INDSTOCKS = {"NIFTY 50": "NIFTY 50", "BANK NIFTY": "BANK NIFTY", "NIFTY NEXT 50": "NIFTY NEXT 50",
                         "NIFTY MIDCAP 150": "NIFTY MIDCAP 150", "NIFTY SMALLCAP 250": "NIFTY SMALLCAP 250",
                         "NIFTY 500": "NIFTY 500"}


def apply_live_quotes(state, universe, now_str):
    """Overlay INDmoney live prices on this scan's state: `ltp`, `prev_close`
    and the day's change for every stock (and the indices when their codes
    resolve). Signals still come from the 15-min candles; this makes the
    dashboard's "now" prices, moves, alerts and paper P&L live. Returns a short
    label for the page header. Never raises."""
    import indstocks
    if not indstocks.available():
        return "Yahoo · ~15 min delayed"
    try:
        cache = state.get(INDSTOCKS_KEY) or {}
        if cache.get("date") != now_str[:10] or not cache.get("eq"):
            cache = {"date": now_str[:10], "eq": indstocks.equity_codes(indstocks.instruments("equity")),
                     "idx": indstocks.index_ids(indstocks.instruments("index")),
                     "idx_prefix": cache.get("idx_prefix")}
            state[INDSTOCKS_KEY] = cache
        eq = cache["eq"]
        codes = {eq[s]: s for s in universe if s in eq}
        got = indstocks.quotes(list(codes))
        n = 0
        for code, q in got.items():
            sym = codes.get(code)
            info = state.get(sym)
            if not sym or not isinstance(info, dict) or not q.get("live_price"):
                continue
            info.update(ltp=float(q["live_price"]), ltp_at=now_str, prev_close=q.get("prev_close"))
            if q.get("day_change_percentage") is not None:
                info["day_chg_pct"] = float(q["day_change_percentage"])
            n += 1
        # indices: the docs don't say which prefix quotes take, so try and remember
        ids = {INDEX_STATE_PREFIX + name: cache["idx"].get(ix) for name, ix in INDEX_NAMES_INDSTOCKS.items()}
        for prefix in ([cache["idx_prefix"]] if cache.get("idx_prefix") else []) + ["NSE_", "NIDX_", "IDX_"]:
            want = {f"{prefix}{i}": k for k, i in ids.items() if i}
            if not want:
                break
            res = indstocks.quotes(list(want))
            if res:
                cache["idx_prefix"] = prefix
                for code, q in res.items():
                    info = state.get(want.get(code))
                    if isinstance(info, dict) and q.get("live_price"):
                        info.update(ltp=float(q["live_price"]), ltp_at=now_str)
                        if q.get("day_change_percentage") is not None:
                            info["day_chg_pct"] = float(q["day_change_percentage"])
                break
        print(f"[indstocks] live prices for {n}/{len(universe)} stocks")
        return f"INDmoney live · {fmt_time(now_str)}" if n else "Yahoo · ~15 min delayed (INDmoney returned no prices)"
    except Exception as e:  # noqa: BLE001 — Yahoo prices stay in place
        print(f"[warn] INDstocks live prices failed: {e}")
        return "Yahoo · ~15 min delayed (INDmoney unavailable)"


# ─── trading_config.json: paper portfolio, momentum budget, price alerts ────────

CONFIG_FILE = Path(__file__).parent / "trading_config.json"
CONFIG_DEFAULTS = {
    "paper": {"capital": 200000, "per_trade": 20000, "max_open": 8, "max_trades_per_day": 10, "min_traded_cr": 1,
              "daily_loss_limit_pct": 2, "cash_buffer_pct": 10, "target_pct": 3, "stop_pct": 2,
              "window": ["09:45", "14:30"], "square_off": "15:00", "cost_pct": 0.122},
    "momentum": {"budget": 200000, "cash_buffer_pct": 5, "max_position_pct": 10, "band_pct": 2, "min_order": 1000},
    "positional": {"capital": 200000, "per_trade": 20000, "max_open": 10, "max_trades_per_day": 3, "hold_days": 20,
                   "cash_buffer_pct": 5, "cost_pct": 0.28, "telegram_digest": True},
    "alerts": [],
}


def load_trading_config():
    """trading_config.json merged over the defaults (a missing or broken file
    falls back to the defaults, with a warning)."""
    cfg = json.loads(json.dumps(CONFIG_DEFAULTS))
    try:
        user = json.loads(CONFIG_FILE.read_text(encoding="utf-8")) if CONFIG_FILE.exists() else {}
    except Exception as e:  # noqa: BLE001
        print(f"[warn] trading_config.json unreadable ({e}); using defaults")
        user = {}
    for k in ("paper", "momentum", "positional"):
        cfg[k].update({kk: vv for kk, vv in (user.get(k) or {}).items() if not kk.startswith("_")})
    cfg["alerts"] = [a for a in (user.get("alerts") or []) if isinstance(a, dict) and a.get("symbol")]
    return cfg


# ── paper portfolio: double confirmations, traded intraday inside risk limits ──
PAPER_KEY = "__PAPER__"


def _bars_for(name):
    """Cached 15-min bars for a stock or index (whatever this scan fetched)."""
    return load_bars_cache().get(INDEX_TICKERS.get(name, f"{name}.NS"))


def _paper_exit(t, archive, cfg, upto=None):
    """Walk the 15-min bars after an open paper trade's entry candle and return
    (exit_bar, price, reason) for the first exit, or None while it is still open.
    Order inside a candle: stop before target when both are touched (the cautious
    choice), then the strategies' first flip (from the replayed double
    confirmation), then the square-off candle's close."""
    df = _bars_for(t["sym"])
    if df is None or df.empty:
        return None
    buy = t["dir"] == "buy"
    flip = next((h for h in archive if h["strategy"] == "CONFIRMED" and h["name"] == t["sym"]
                 and h["time"][:10] == t["day"] and ("SELL" in h["label"]) != buy and not h.get("open")
                 and h.get("exit_time") and h["exit_time"] > t["bar"]), None)
    stamps = df.index.strftime("%Y-%m-%d %H:%M:%S")
    after = df[(stamps > t["bar"]) & (df.index.strftime("%Y-%m-%d") == t["day"]) & ((stamps <= upto) if upto else True)]
    for ts, row in after.iterrows():
        stamp = ts.strftime("%Y-%m-%d %H:%M:%S")
        hi, lo = float(row["high"]), float(row["low"])
        hit_stop = lo <= t["stop"] if buy else hi >= t["stop"]
        hit_tgt = hi >= t["target"] if buy else lo <= t["target"]
        if hit_stop:
            return stamp, t["stop"], "stop"
        if hit_tgt:
            return stamp, t["target"], "target"
        if flip and flip["exit_time"] == stamp:
            return stamp, float(flip["exit_price"]), "flip"
        if ts.strftime("%H:%M") >= cfg["square_off"]:
            return stamp, float(row["close"]), "square-off"
    # entry day is over but its last candle never reached the square-off time (data gap)
    if upto is None and len(after) and after.index[-1].date() < datetime.now(IST).date():
        return after.index[-1].strftime("%Y-%m-%d %H:%M:%S"), float(after["close"].iloc[-1]), "square-off"
    return None


PAPER_MKT_KEY = "__PAPER_MKT__"   # second book: same rules + "trade with the market"


def market_up(state):
    """NIFTY 50's last completed close above its 20-day EMA (None if unknown)."""
    return (state.get(INDEX_STATE_PREFIX + "NIFTY 50") or {}).get("above20")


def market_up_on(day):
    """NIFTY 50's last close BEFORE `day` above its 20-day EMA (None if unknown)."""
    d = load_bars_cache().get(f'{INDEX_TICKERS["NIFTY 50"]}|1d')
    if d is None or d.empty:
        return None
    c = d["close"][d.index.date < pd.Timestamp(day).date()]
    if len(c) < 25:
        return None
    return bool(c.iloc[-1] > c.ewm(span=20, adjust=False).mean().iloc[-1])


def with_market(state, direction, day=None):
    up = market_up_on(day) if day else market_up(state)
    if up is None and day:
        up = market_up(state)
    return up is not None and up == (direction == "buy")


def _close_trade(t, out, cfg):
    bar, px, why = out
    sign = 1 if t["dir"] == "buy" else -1
    gross = (px - t["entry"]) * t["qty"] * sign
    cost = t["entry"] * t["qty"] * cfg["cost_pct"] / 100
    t.update(status="closed", exit=round(px, 2), exit_bar=bar, reason=why,
             pnl=round(gross - cost, 2), pnl_pct=round((gross - cost) / (t["entry"] * t["qty"]) * 100, 3))


def update_paper(state, confirmed, now_str, cfg, key=PAPER_KEY, market_filter=False):
    """Paper test of the one setup that was above zero out of sample: double
    confirmations, intraday, +target / −stop. Candidates come from the bar-by-bar
    replay (the archive's CONFIRMED entries, each at its own candle time and
    close), so the book does not depend on when scans happen to run — a late or
    end-of-day scan catches up every session since the book started. They are
    taken in time order: exits up to each candidate's candle are applied first,
    then the risk gate (the trader-risk idea) — duplicates, max open positions,
    max trades a day, the daily loss limit, the cash buffer — sees the book as it
    stood at that moment. Blocked entries are logged once with the reason.
    `confirmed` (this scan's live confirmations) is not needed and ignored."""
    p = state.setdefault(key, {"since": now_str[:10], "trades": [], "skipped": []})
    archive = state.get(ARCHIVE_KEY, [])
    n100 = set(state.get(SCAN_META_KEY, {}).get("n100") or [])
    trades = p["trades"]
    seen = {f'{t["sym"]}|{t["bar"]}' for t in trades} | {b.get("key") for b in p["skipped"]}
    cands = []
    for h in archive:
        if h["strategy"] != "CONFIRMED" or h["time"][:10] < p["since"] or h["time"][:10] > now_str[:10]:
            continue
        name, bar = h["name"], h["time"][:19]
        if f"{name}|{bar}" in seen or name not in n100 or not (cfg["window"][0] <= bar[11:16] < cfg["window"][1]):
            continue  # already handled, or outside the paper universe / time window
        tv = (state.get(name) or {}).get("tv20")
        if tv is not None and tv < cfg.get("min_traded_cr", 0):
            continue  # not liquid enough
        direction = "sell" if "SELL" in h["label"] else "buy"
        if market_filter and not with_market(state, direction, bar[:10]):
            continue  # against the market (NIFTY's close before that day vs its 20-day EMA)
        cands.append((bar, name, direction, float(h["price"])))
    for bar, name, direction, price in sorted(cands):
        day = bar[:10]
        for t in trades:                      # the book as it stood at this candle
            if t["status"] == "open":
                out = _paper_exit(t, archive, cfg, upto=bar)
                if out:
                    _close_trade(t, out, cfg)
        open_now = [t for t in trades if t["status"] == "open"]
        realised = sum(t["pnl"] for t in trades if t["status"] == "closed")
        cash = cfg["capital"] + realised - sum(t["entry"] * t["qty"] for t in open_now)
        today_trades = [t for t in trades if t["day"] == day]
        loss_today = sum(t["pnl"] for t in trades if t["status"] == "closed" and t["exit_bar"][:10] == day)
        qty = int(cfg["per_trade"] // price) if price > 0 else 0
        reason = None
        if any(t["sym"] == name for t in today_trades):
            reason = "already traded today"
        elif len(open_now) >= cfg["max_open"]:
            reason = f"{cfg['max_open']} positions already open"
        elif len(today_trades) >= cfg["max_trades_per_day"]:
            reason = f"daily limit of {cfg['max_trades_per_day']} trades reached"
        elif loss_today <= -cfg["capital"] * cfg["daily_loss_limit_pct"] / 100:
            reason = f"daily loss limit ({cfg['daily_loss_limit_pct']}%) hit"
        elif qty < 1:
            reason = "price above the per-trade amount"
        elif cash - qty * price < cfg["capital"] * cfg["cash_buffer_pct"] / 100:
            reason = "would dip into the cash buffer"
        if reason:
            p["skipped"] = (p["skipped"] + [{"time": bar, "key": f"{name}|{bar}", "sym": name, "dir": direction,
                                             "price": price, "reason": reason}])[-300:]
            continue
        sign = 1 if direction == "buy" else -1
        trades.append({"sym": name, "dir": direction, "day": day, "bar": bar, "opened": now_str, "entry": round(price, 2),
                       "qty": qty, "target": round(price * (1 + sign * cfg["target_pct"] / 100), 2),
                       "stop": round(price * (1 - sign * cfg["stop_pct"] / 100), 2), "status": "open"})
    for t in trades:                          # everything up to now
        if t["status"] == "open":
            out = _paper_exit(t, archive, cfg)
            if out:
                _close_trade(t, out, cfg)
    p["trades"] = trades[-3000:]


# ── positional paper book: Chartink "Short term breakouts", held 20 sessions ──
PAPER_POS_KEY = "__PAPER_POS__"


def _sessions(df):
    """Trading days in a 15-min frame: {date: (first open, last close, last candle HH:MM)}."""
    out = {}
    for d, g in df.groupby(df.index.date):
        out[d] = (float(g["open"].iloc[0]), float(g["close"].iloc[-1]), g.index[-1].strftime("%H:%M"))
    return out


def update_positional(state, now_str, cfg):
    """Forward paper test of the breakout scan: every final signal is bought at the
    next session's open (whole shares, liquid names first when slots are short),
    held for hold_days sessions counting the entry day, and sold at that day's
    close. Delivery costs on every round trip. Limits: max open positions, max new
    positions per signal day, cash buffer; blocked entries are logged."""
    p = state.setdefault(PAPER_POS_KEY, {"since": now_str[:10], "trades": [], "skipped": []})
    trades = p["trades"]
    seen = {(t["sym"], t["signal"]) for t in trades} | {(b["sym"], b.get("signal")) for b in p["skipped"]}
    # 1) exits after hold_days sessions
    for t in trades:
        if t["status"] != "open":
            continue
        df = _bars_for(t["sym"])
        if df is None or df.empty:
            continue
        ses = _sessions(df)
        days = [d for d in sorted(ses) if str(d) >= t["day"]]
        if len(days) >= cfg["hold_days"]:
            d = days[cfg["hold_days"] - 1]
            o_, close, last = ses[d]
            if last >= "15:15" or str(d) < now_str[:10]:
                gross = (close - t["entry"]) * t["qty"]
                cost = t["entry"] * t["qty"] * cfg["cost_pct"] / 100
                t.update(status="closed", exit=round(close, 2), exit_bar=f"{d} 15:15:00", reason="time",
                         pnl=round(gross - cost, 2), pnl_pct=round((gross - cost) / (t["entry"] * t["qty"]) * 100, 3))
    # 2) entries: final signals from earlier sessions, at the next session's open
    cands = []
    for sym, info in state.items():
        if not isinstance(info, dict) or not info.get("stb") or sym.startswith("__"):
            continue
        for x in info["stb"]:
            if x["f"] or x["date"] >= now_str[:10] or (sym, x["date"]) in seen:
                continue
            df = _bars_for(sym)
            if df is None or df.empty:
                continue
            ses = _sessions(df)
            nxt = [d for d in sorted(ses) if str(d) > x["date"]]
            if not nxt or (pd.Timestamp(nxt[0]) - pd.Timestamp(x["date"])).days > 5:
                continue  # entry session not in the data (or the book was offline too long)
            if str(nxt[0]) < p["since"]:
                continue  # forward test only: never buy at an open from before the book started
            cands.append((x["date"], -(info.get("tv20") or 0), sym, str(nxt[0]), ses[nxt[0]][0]))
    realised = sum(t["pnl"] for t in trades if t["status"] == "closed")
    open_now = [t for t in trades if t["status"] == "open"]
    cash = cfg["capital"] + realised - sum(t["entry"] * t["qty"] for t in open_now)
    for sig_day, _, sym, day, entry in sorted(cands):
        if any(t["sym"] == sym and (t["status"] == "open" or t["exit_bar"][:10] >= day) for t in trades):
            continue  # a repeat breakout of a stock held (or still held on that entry day)
        qty = int(cfg["per_trade"] // entry) if entry > 0 else 0
        reason = None
        if len(open_now) >= cfg["max_open"]:
            reason = f"{cfg['max_open']} positions already open"
        elif sum(1 for t in trades if t["signal"] == sig_day) >= cfg["max_trades_per_day"]:
            reason = f"already {cfg['max_trades_per_day']} new positions from {sig_day}"
        elif qty < 1:
            reason = "price above the per-trade amount"
        elif cash - qty * entry < cfg["capital"] * cfg["cash_buffer_pct"] / 100:
            reason = "would dip into the cash buffer"
        if reason:
            p["skipped"] = (p["skipped"] + [{"time": now_str, "sym": sym, "dir": "buy", "price": entry,
                                             "signal": sig_day, "reason": reason}])[-300:]
            continue
        t = {"sym": sym, "dir": "buy", "signal": sig_day, "day": day, "bar": f"{day} 09:15:00", "opened": now_str,
             "entry": round(entry, 2), "qty": qty, "status": "open"}
        trades.append(t)
        open_now.append(t)
        cash -= qty * entry
    p["trades"] = trades[-3000:]


def breakout_digest(state, now_str):
    """Telegram text listing today's final breakouts (once a day, after 3:30 PM)."""
    day = now_str[:10]
    if now_str[11:16] < "15:30" or (state.get(PAPER_POS_KEY) or {}).get("digest_sent") == day:
        return None
    hits = []
    for sym, info in state.items():
        if isinstance(info, dict) and not sym.startswith("__"):
            for x in info.get("stb") or []:
                if x["date"] == day and not x["f"]:
                    hits.append((-(info.get("tv20") or 0), sym, x))
    state.setdefault(PAPER_POS_KEY, {"since": day, "trades": [], "skipped": []})["digest_sent"] = day
    if not hits:
        return None
    hits.sort()
    lines = [f"📈 <b>Short-term breakouts today</b> ({len(hits)})"]
    lines += [f"{html_lib.escape(sym)}  ₹{x['px']:,.2f}  · {(x['px'] / x['hi120'] - 1) * 100:+.1f}% over the 120-day high"
              for _, sym, x in hits[:12]]
    if len(hits) > 12:
        lines.append(f"…and {len(hits) - 12} more on the dashboard")
    lines.append("<i>Positional scan: in backtests, held ~20 sessions. Research, not advice.</i>")
    return chr(10).join(lines)


# ── momentum orders sized to the user's budget (the trader-budget / -rebalance idea) ──
def momentum_orders(view, state, cfg):
    """Whole-share orders for the momentum portfolio at today's prices:
    `start` = buy this month's portfolio from scratch; `rebalance` = what changes
    at the next month's first open if you hold this month's portfolio as sized at
    its entry prices (sells first; stocks staying are only resized when they
    drift more than band_pct points; orders under min_order are skipped)."""
    budget = cfg["budget"]
    sleeve = budget * (1 - cfg["cash_buffer_pct"] / 100)

    def px(sym):
        return _current_price(state, sym)

    def size(syms):
        w = min(1 / len(syms), cfg["max_position_pct"] / 100 * budget / sleeve) if syms else 0
        out = []
        for s in syms:
            p = px(s)
            q = int(sleeve * w // p) if p else 0
            out.append({"sym": s, "price": p, "qty": q, "amount": round(q * p, 2) if p else 0})
        return out
    start = size([r["sym"] for r in view["rows"]])
    held = {}
    for r in view["rows"]:
        q = int(sleeve / len(view["rows"]) // r["entry"]) if r["entry"] else 0
        held[r["sym"]] = q
    value = {s: q * (px(s) or 0) for s, q in held.items()}
    cash_left = budget - sum(held[r["sym"]] * r["entry"] for r in view["rows"])
    account = sum(value.values()) + cash_left
    target_w = min(1 / MOM_TOP, cfg["max_position_pct"] / 100)
    target_amt = account * (1 - cfg["cash_buffer_pct"] / 100) * target_w
    sells, buys = [], []
    for s in view.get("next_out", []):
        if held.get(s) and px(s):
            sells.append({"sym": s, "qty": held[s], "price": px(s), "amount": round(held[s] * px(s), 2), "why": "drops out"})
    for s in [x for x in view.get("next_top", []) if x in held]:
        p = px(s)
        if not p:
            continue
        drift = (value[s] - target_amt) / account * 100
        if abs(drift) > cfg["band_pct"]:
            q = int(abs(value[s] - target_amt) // p)
            if q * p >= cfg["min_order"]:
                (sells if drift > 0 else buys).append({"sym": s, "qty": q, "price": p, "amount": round(q * p, 2),
                                                       "why": f"{drift:+.1f} pts off target"})
    for s in view.get("next_in", []):
        p = px(s)
        if p:
            q = int(target_amt // p)
            if q * p >= cfg["min_order"]:
                buys.append({"sym": s, "qty": q, "price": p, "amount": round(q * p, 2), "why": "new in"})
    return {"start": start, "sells": sells, "buys": buys, "account": account, "target_amt": target_amt}


# ── price alerts (the trader-alerts idea): ring once, to Telegram ──
ALERTS_KEY = "__ALERTS__"


def _alert_id(a):
    kind = next((k for k in ("above", "below", "stop", "pct") if k in a), "?")
    return f'{a["symbol"].upper()}|{kind}|{a.get(kind)}|{a.get("direction", "")}'


def check_alerts(state, cfg, now_str):
    """Check each rule in trading_config.json against this scan's prices.
    above / below / stop ring once (again only after the price moves back, when
    "rearm" is true); pct rings at most once a day. Returns the messages."""
    rang = state.setdefault(ALERTS_KEY, {})
    out = []
    for a in cfg["alerts"]:
        sym = a["symbol"].strip().upper()
        info = state.get(sym) or state.get(INDEX_STATE_PREFIX + sym) or {}
        price, chg = info.get("ltp") or info.get("last_close"), info.get("day_chg_pct")
        aid = _alert_id(a)
        rec = rang.get(aid)
        if price is None:
            continue
        note = f" — {html_lib.escape(a['note'])}" if a.get("note") else ""
        label = f"{html_lib.escape(sym)} {_fmt_price(price) if sym not in INDEX_TICKERS else f'{price:,.2f}'}"
        if "pct" in a:
            want = a.get("direction", "either")
            hit = chg is not None and abs(chg) >= float(a["pct"]) and (
                want == "either" or (want == "up") == (chg > 0))
            if hit and (not rec or rec["time"][:10] != now_str[:10]):
                rang[aid] = {"time": now_str, "price": price}
                out.append(f"🔔 <b>{label}</b>  {chg:+.2f}% today (alert at {float(a['pct']):g}%){note}")
            continue
        kind = "above" if "above" in a else ("below" if "below" in a else "stop")
        level = float(a[kind])
        crossed = price >= level if kind == "above" else price <= level
        if crossed and not rec:
            rang[aid] = {"time": now_str, "price": price}
            word = {"above": "is above", "below": "is below", "stop": "hit your stop at"}[kind]
            out.append(f"{'🛑' if kind == 'stop' else '🔔'} <b>{label}</b> {word} {level:,.2f}{note}")
        elif rec and not crossed and a.get("rearm"):
            del rang[aid]
    live_ids = {_alert_id(a) for a in cfg["alerts"]}
    for k in [k for k in rang if k not in live_ids]:
        del rang[k]                    # rule removed from the config: forget it
    return out


def htf_at(htf, frame, ts):
    """Higher-timeframe trend (1 / -1, 0 if unknown) as of `ts` (tz-aware
    Timestamp), from the last candle of that frame that had closed by then."""
    if not htf or frame not in htf:
        return 0
    closes, tr = htf[frame]
    k = int(np.searchsorted(closes, ts.value, side="right")) - 1
    return int(tr[k]) if k >= 0 else 0


def _download(symbol, yf_ticker, period, interval="15m"):
    """One Yahoo download with exponential-backoff retry on rate limiting."""
    last_err = None
    for attempt in range(RETRY_MAX):
        try:
            ticker = yf.Ticker(yf_ticker, session=SESSION) if SESSION else yf.Ticker(yf_ticker)
            df = ticker.history(period=period, interval=interval)
            if df.empty:
                return None
            df = df.rename(columns=str.lower)
            if df.index.tz is not None:
                df.index = df.index.tz_convert(IST)
            if interval != "1d":  # daily candles are stamped at midnight
                df = df.between_time("09:15", "15:30")
            return df.dropna(subset=["open", "close"])[["open", "high", "low", "close", "volume"]]
        except Exception as e:
            msg = str(e).lower()
            is_rate_limit = "rate" in msg or "429" in msg or "too many requests" in msg
            last_err = e
            if is_rate_limit:
                if attempt == RETRY_MAX - 1:
                    raise RateLimited(str(e))
                delay = RETRY_BASE_DELAY * (2 ** attempt) + random.uniform(0, 3)
                print(f"[rate-limit] {symbol}: retry {attempt+1}/{RETRY_MAX} in {delay:.0f}s")
                time.sleep(delay)
            else:
                raise
    raise last_err


def load_state():
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {}


def save_state(state):
    STATE_FILE.write_text(json.dumps(state, indent=2))


def show_toast(title, message):
    """Borderless always-on-top popup pinned to the top-right corner."""
    root = tk.Tk()
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    try:
        root.attributes("-alpha", 0.95)
    except tk.TclError:
        pass

    screen_w = root.winfo_screenwidth()
    x = screen_w - TOAST_WIDTH - TOAST_MARGIN
    y = TOAST_MARGIN
    root.geometry(f"{TOAST_WIDTH}x{TOAST_HEIGHT}+{x}+{y}")

    frame = tk.Frame(root, bg="#1e1e1e", padx=14, pady=12)
    frame.pack(fill="both", expand=True)
    title_color = "#f87171" if "SELL" in title else "#4ade80"
    tk.Label(frame, text=title, bg="#1e1e1e", fg=title_color,
              font=("Segoe UI", 11, "bold"), anchor="w", justify="left",
              wraplength=TOAST_WIDTH - 28).pack(fill="x")
    tk.Label(frame, text=message, bg="#1e1e1e", fg="#f0f0f0",
              font=("Segoe UI", 9), anchor="w", justify="left",
              wraplength=TOAST_WIDTH - 28).pack(fill="x", pady=(6, 0))

    root.after(TOAST_DURATION_MS, root.destroy)
    root.bind("<Button-1>", lambda e: root.destroy())
    root.mainloop()


TELEGRAM_MAX_CHARS = 3900  # Telegram's limit is 4096 per message


def send_telegram(text):
    """Send HTML-formatted text via the Telegram Bot API (stdlib only), split
    into several messages on line boundaries if it's too long. Returns True if
    every part was delivered."""
    if not TELEGRAM_TOKEN:
        return False
    parts, cur = [], ""
    for line in text.split("\n"):
        if cur and len(cur) + len(line) + 1 > TELEGRAM_MAX_CHARS:
            parts.append(cur)
            cur = ""
        cur = f"{cur}\n{line}" if cur else line
    parts.append(cur)
    return all(_send_telegram_part(part) for part in parts if part.strip())


def _send_telegram_part(text):
    data = urllib.parse.urlencode({
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": "true",
    }).encode()
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, data=data, timeout=15) as resp:
                if json.loads(resp.read()).get("ok"):
                    return True
        except Exception as e:
            # don't print the URL — it contains the bot token
            print(f"[warn] Telegram send failed (attempt {attempt+1}/3): {type(e).__name__}: "
                  f"{str(e).replace(TELEGRAM_TOKEN, '***')}")
        time.sleep(2 * (attempt + 1))
    return False


def format_alert(fired, confirmed=(), html=True):
    """One scan's signals as a single message: 🟢 BUY and 🔴 SELL sections,
    one line per signal (ticker · price · strategy), then any new double
    confirmations. No date/time — Telegram timestamps every message."""
    b = (lambda x: f"<b>{html_lib.escape(x)}</b>") if html else (lambda x: x)

    def px(name, price):  # indices are points, not rupees
        return f"{price:,.2f}" if name in INDEX_TICKERS else f"₹{price:,.2f}"

    def line(sig):
        strategy, name, label, price, _ = sig
        strat = STRATEGY_NAMES.get(strategy, strategy)
        strong = " · Strong" if label.endswith("STRONG") else ""
        return f"{b(name)}  {px(name, price)}  ·  {strat}{strong}"

    sections = []
    for emoji, title, side in (("🟢", "BUY", False), ("🔴", "SELL", True)):
        rows = sorted((f for f in fired if ("SELL" in f[2]) == side), key=lambda f: (f[1], f[0]))
        if rows:
            sections.append(f"{emoji} {b(title)}\n" + "\n".join(line(f) for f in rows))
    if confirmed:
        sections.append(f"⭐ {b('Double confirmation')}\n" + "\n".join(
            f"{'🟢' if d == 'buy' else '🔴'} {b(name)}  {px(name, price)}  ·  SuperTrend + ADX DI {d.upper()}"
            for name, d, price in sorted(confirmed)))
    return "\n\n".join(sections)


STRATEGY_NAMES = {"SuperTrend": "SuperTrend", "ADX_DI": "ADX DI", "EMA_EARLY": "EMA 50×100 (daily)",
                  "EMA_GOLDEN": "EMA 50×200 (daily)", "CONFIRMED": "Both"}

TELEGRAM_MODE = os.environ.get("TELEGRAM_MODE", "all").strip().lower() or "all"
TELEGRAM_UNTIL = os.environ.get("TELEGRAM_UNTIL", "").strip()  # e.g. "14:00": no alerts after that
# Which names may alert on Telegram: comma-separated, or "all". Default: the NIFTY 50 index only.
TELEGRAM_SYMBOLS = os.environ.get("TELEGRAM_SYMBOLS", "").strip() or "NIFTY 50"


def telegram_filter(fired, confirmed, now=None, gate_flags=None):
    """Apply the Telegram mode (the dashboard always shows everything):
      all       — every signal + double confirmations (default)
      gated     — only signals whose 1-hour trend agrees, plus double
                  confirmations that pass the 1-hour gate
      confirmed — double confirmations + index signals only
    after limiting to TELEGRAM_SYMBOLS (default "NIFTY 50"; "all" = every
    stock and index), and TELEGRAM_UNTIL, a cut-off time after which nothing
    is sent."""
    now = now or datetime.now(IST)
    if TELEGRAM_SYMBOLS.lower() != "all":
        allowed = {x.strip().upper() for x in TELEGRAM_SYMBOLS.split(",") if x.strip()}
        fired = [f for f in fired if f[1].upper() in allowed]
        confirmed = [c for c in confirmed if c[0].upper() in allowed]
    if TELEGRAM_UNTIL:
        try:
            hh, mm = map(int, TELEGRAM_UNTIL.split(":"))
            if (now.hour, now.minute) > (hh, mm):
                return [], []
        except ValueError:
            print(f"[warn] TELEGRAM_UNTIL={TELEGRAM_UNTIL!r} isn't HH:MM — ignoring it")
    if TELEGRAM_MODE == "confirmed":
        return [f for f in fired if f[1] in INDEX_TICKERS], list(confirmed)
    if TELEGRAM_MODE == "gated" and gate_flags:
        ok = lambda name, label: all(gate_flags(name, label).values())  # noqa: E731
        return ([f for f in fired if ok(f[1], f[2])],
                [c for c in confirmed if ok(c[0], "SELL" if c[1] == "sell" else "BUY")])
    return list(fired), list(confirmed)


def notify_signals(fired, confirmed=(), gate_flags=None):
    """Send one scan's signals: Telegram digest, console, desktop popup."""
    if not fired and not confirmed:
        return
    n_sell = sum("SELL" in f[2] for f in fired)
    if os.environ.get("CI"):
        # GitHub Actions logs are public for a public repo — keep signals out of them
        print(f"[signal] {len(fired)} fired (details hidden from CI logs — see Telegram / dashboard)")
    else:
        print("\n" + format_alert(fired, confirmed, html=False) + "\n")
    tg_fired, tg_conf = telegram_filter(fired, confirmed, gate_flags=gate_flags)
    if tg_fired or tg_conf:
        send_telegram(format_alert(tg_fired, tg_conf))  # before the popup, which blocks
    if DESKTOP_NOTIFY:
        try:
            body = format_alert(fired, confirmed, html=False).splitlines()
            more = f"\n… and {len(body) - 8} more lines" if len(body) > 8 else ""
            show_toast(f"{len(fired) - n_sell} BUY · {n_sell} SELL", "\n".join(body[:8]) + more)
        except Exception as e:
            print(f"[warn] desktop popup failed: {e}")


# ─── Dashboard ──────────────────────────────────────────────────────────────

DASHBOARD_FILE = Path(__file__).parent / "dashboard.html"
SIGNAL_LOG_KEY = "__SIGNALS__"   # live fired signals, kept in the state file
SIGNAL_LOG_MAX = 300
SCAN_META_KEY = "__SCAN__"       # last scan time / coverage
ADX_LABELS = {1.0: "BUY_STRONG", 0.5: "BUY", 0.0: "—", -0.5: "SELL", -1.0: "SELL_STRONG"}
SESSION_BARS = 25                # 15-min bars per NSE session (9:15–3:30)

DASHBOARD_CSS = """
:root{--bg:#f5f6f8;--panel:#fff;--fg:#0f172a;--muted:#64748b;--faint:#94a3b8;--line:#e2e8f0;
--head:#f8fafc;--hover:#f1f5f9;--up:#059669;--up-bg:#ecfdf5;--up-bd:#a7f3d0;--dn:#dc2626;--dn-bg:#fef2f2;
--dn-bd:#fecaca;--accent:#4f46e5;--accent-bg:#eef2ff;--hl:#fffbeb;--warn:#b45309;--warn-bg:#fffbeb;
--shadow:0 1px 2px rgba(15,23,42,.04),0 1px 3px rgba(15,23,42,.06)}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;DARK}}
:root[data-theme="dark"]{color-scheme:dark;DARK}
:root[data-theme="light"]{color-scheme:light}
*{box-sizing:border-box}html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 Inter,-apple-system,BlinkMacSystemFont,
"Segoe UI",Roboto,sans-serif;font-feature-settings:"tnum" 1,"cv11" 1;-webkit-font-smoothing:antialiased}
.wrap{max-width:1680px;margin:0 auto;padding:0 clamp(14px,2vw,32px)}
/* top bar */
.top{position:sticky;top:0;z-index:5;background:color-mix(in srgb,var(--bg) 88%,transparent);
backdrop-filter:saturate(1.4) blur(10px);border-bottom:1px solid var(--line)}
.bar1{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:14px 0 10px}
.brand{display:flex;align-items:center;gap:10px;min-width:0}
.logo{width:30px;height:30px;border-radius:8px;background:var(--fg);color:var(--bg);display:grid;
place-items:center;font-weight:800;font-size:13px;letter-spacing:-.02em;flex:none}
.brand h1{font-size:16px;margin:0;letter-spacing:-.01em;white-space:nowrap}
.brand .sub{font-size:12px;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.tools-r{display:flex;align-items:center;gap:8px;flex:none}
.status{display:inline-flex;align-items:center;gap:7px;height:30px;padding:0 11px;border-radius:999px;
font-size:12px;font-weight:600;border:1px solid var(--line);background:var(--panel);white-space:nowrap}
.status i{width:7px;height:7px;border-radius:50%;background:var(--faint)}
.status.live i{background:var(--up);box-shadow:0 0 0 3px color-mix(in srgb,var(--up) 25%,transparent);
animation:pulse 2s infinite}
.status.old{color:var(--warn);background:var(--warn-bg);border-color:transparent}.status.old i{background:var(--warn)}
@keyframes pulse{50%{opacity:.4}}
.iconbtn{width:30px;height:30px;display:grid;place-items:center;border-radius:8px;border:1px solid var(--line);
background:var(--panel);color:var(--fg);cursor:pointer;padding:0}.iconbtn svg{width:15px;height:15px}
.theme .sun{display:none}:root[data-theme="dark"] .theme .sun{display:block}
:root[data-theme="dark"] .theme .moon{display:none}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]) .theme .sun{display:block}
:root:not([data-theme="light"]) .theme .moon{display:none}}
.tabs{display:flex;gap:4px;overflow-x:auto;scrollbar-width:none;margin-bottom:-1px}
.tabs::-webkit-scrollbar{display:none}
.tab{appearance:none;border:0;background:none;color:var(--muted);font:inherit;font-weight:600;font-size:13px;
padding:9px 12px 11px;border-bottom:2px solid transparent;cursor:pointer;white-space:nowrap}
.tab{display:inline-flex;align-items:center;gap:6px}.tab svg{width:14px;height:14px;opacity:.7}
.tab:hover{color:var(--fg)}.tab.on{color:var(--fg);border-bottom-color:var(--accent)}.tab.on svg{opacity:1;color:var(--accent)}
.tab .n{margin-left:6px;font-size:11px;font-weight:600;color:var(--muted);background:var(--hover);
padding:1px 6px;border-radius:999px}
/* layout */
main{padding:20px 0 40px}.view{display:none}.view.on{display:block}
section{margin-bottom:26px}
.sh{display:flex;align-items:baseline;justify-content:space-between;gap:12px;margin:0 0 10px;flex-wrap:wrap}
.sh h2{font-size:15px;margin:0;letter-spacing:-.01em;display:flex;align-items:center;gap:8px}
.sh h2::before{content:"";width:3px;height:15px;border-radius:2px;background:var(--accent);flex:none}.sh .meta{font-size:12px;color:var(--muted)}
.note{font-size:12px;color:var(--muted);margin:-4px 0 12px;max-width:820px}
.note.below{margin:14px 0 0;max-width:1100px;line-height:1.6}
details.note>summary{cursor:pointer;font-weight:600;width:max-content;max-width:100%}
details.note[open]>summary{margin-bottom:4px}
details.more{margin-top:26px}
details.more>summary{cursor:pointer;font-size:14px;font-weight:700;padding:11px 14px;border:1px solid var(--line);
border-radius:10px;background:var(--panel)}
details.more[open]>summary{margin-bottom:4px}
.fbtn{height:30px;padding:0 12px;border-radius:999px;border:1px solid var(--line);background:var(--panel);color:var(--muted);
font:inherit;font-size:12px;font-weight:700;cursor:pointer}
.fbtn.on{border-color:var(--accent);color:var(--accent)}
.rbtn{display:inline-flex;align-items:center;gap:6px}.rbtn.spin svg{animation:rf 1s linear infinite}@keyframes rf{to{transform:rotate(360deg)}}
.rf-dlg{max-width:440px;width:calc(100% - 32px);color:var(--fg);padding:18px}.rf-dlg::backdrop{background:rgba(0,0,0,.5)}
@media (max-width:560px){.rbtn .lbl{display:none}}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;box-shadow:var(--shadow)}
/* index strip */
.idx{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin-bottom:22px}
.ix{padding:11px 13px;min-width:0;border-left:3px solid var(--line)}
.ix.up{border-left-color:var(--up)}.ix.dn{border-left-color:var(--dn)}
.ix .nm{font-size:11px;font-weight:700;color:var(--muted);letter-spacing:.03em;white-space:nowrap;
overflow:hidden;text-overflow:ellipsis}
.ix .px{font-size:17px;font-weight:700;letter-spacing:-.01em;margin:3px 0 1px}
.ix .ft{display:flex;align-items:center;justify-content:space-between;gap:6px;font-size:12px}
.ix .tags{display:flex;gap:4px;margin-top:7px}
/* kpis */
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:26px}
.kpis.k3{grid-template-columns:repeat(3,1fr);margin-top:-16px}
.kpis.k5{grid-template-columns:repeat(5,1fr)}
.kpi{padding:13px 15px;transition:transform .15s,box-shadow .15s}
.kpi:hover{transform:translateY(-1px);box-shadow:0 4px 14px rgba(15,23,42,.08)}.kpi .k{font-size:12px;color:var(--muted);font-weight:500}
.kpi .v{font-size:24px;font-weight:700;letter-spacing:-.02em;margin:2px 0}
.kpi .s{font-size:12px;color:var(--muted)}
.split{display:flex;height:4px;border-radius:2px;overflow:hidden;background:var(--line);margin-top:9px}
.split b{background:var(--up)}.split i{background:var(--dn)}
/* tags */
.tag{display:inline-flex;align-items:center;height:20px;padding:0 7px;border-radius:5px;font-size:11px;
font-weight:700;letter-spacing:.02em;white-space:nowrap;border:1px solid transparent}
.tag.up{color:var(--up);background:var(--up-bg);border-color:var(--up-bd)}
.tag.dn{color:var(--dn);background:var(--dn-bg);border-color:var(--dn-bd)}
.tag.mute{color:var(--muted);background:var(--hover)}
.tag.ok{color:var(--accent);background:var(--accent-bg)}
.up{color:var(--up)}.dn{color:var(--dn)}.mu{color:var(--muted)}.fa{color:var(--faint)}
/* toolbars */
.tb{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:10px}
.seg{display:inline-flex;padding:2px;border:1px solid var(--line);border-radius:9px;background:var(--panel)}
.seg button{appearance:none;border:0;background:none;color:var(--muted);font:inherit;font-size:12px;
font-weight:600;padding:5px 10px;border-radius:7px;cursor:pointer;white-space:nowrap}
.seg button.on{background:var(--fg);color:var(--bg)}
.tb input[type=search]{flex:1 1 180px;min-width:140px;height:32px;padding:0 11px;border:1px solid var(--line);
border-radius:9px;background:var(--panel);color:var(--fg);font:inherit;font-size:13px}
.tb input:focus{outline:2px solid var(--accent);outline-offset:-1px}
.sel{height:32px;padding:0 30px 0 11px;border:1px solid var(--line);border-radius:9px;background:var(--panel);
color:var(--fg);font:inherit;font-size:13px;font-weight:600;cursor:pointer}
.sel:focus{outline:2px solid var(--accent);outline-offset:-1px}
.sel.dl{padding:0 12px;background-image:none;appearance:none}.sel.dl:hover{border-color:var(--accent)}
.chk{display:inline-flex;align-items:center;gap:6px;font-size:12px;font-weight:600;color:var(--muted);
cursor:pointer;user-select:none}.chk input{accent-color:var(--accent)}
.daysum{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:12px;color:var(--muted);margin:2px 0 10px}
.daysum b{color:var(--fg);font-weight:600}
/* tables */
.tw{overflow:auto;max-height:72vh;border-radius:12px}
table{border-collapse:separate;border-spacing:0;width:100%;font-size:13px}
th{position:sticky;top:0;z-index:1;background:var(--head);color:var(--muted);font-size:11px;font-weight:600;
text-transform:uppercase;letter-spacing:.04em;text-align:left;padding:9px 12px;border-bottom:1px solid var(--line);
white-space:nowrap;cursor:default;user-select:none}
th[data-k]{cursor:pointer}th[data-k]:hover{color:var(--fg)}
th.sorted::after{content:" ↑"}th.sorted.desc::after{content:" ↓"}
td{padding:9px 12px;border-bottom:1px solid var(--line);white-space:nowrap;vertical-align:middle}
tbody tr:last-child td{border-bottom:0}tbody tr:hover td{background:var(--hover)}
tr.fresh td{background:var(--hl)}
.r{text-align:right}.sym{font-weight:600}.sm{font-size:11px;color:var(--faint)}
.empty{padding:28px 16px;text-align:center;color:var(--muted);font-size:13px}
/* accuracy */
.wr{display:flex;align-items:center;gap:8px;min-width:120px}
.wr .tr{flex:1;height:6px;border-radius:3px;background:var(--line);overflow:hidden;min-width:50px}
.wr .tr b{display:block;height:100%;background:var(--up)}.wr .tr b.lo{background:var(--dn)}
tr.grp td{background:var(--head);font-size:11px;font-weight:700;color:var(--muted);text-transform:uppercase;
letter-spacing:.04em;padding:7px 12px}
a.tv{color:inherit;text-decoration:none}a.tv:hover{text-decoration:underline;color:var(--accent)}
.star{appearance:none;border:0;background:none;color:var(--faint);cursor:pointer;font-size:15px;padding:0 6px 0 0;line-height:1}
.star.on{color:#f59e0b}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px}.grid2 section{margin:0}
tr.secrow{cursor:pointer}tr.secrow.on td{background:var(--accent-bg)}
#eq svg{display:block;width:100%;height:220px}
svg.spark{display:block;width:100%;height:160px}
.mf-hero{display:flex;justify-content:space-between;align-items:center;gap:18px;padding:18px 20px;flex-wrap:wrap}
.mf-hero-l{min-width:260px;flex:1}.eyebrow{font-size:11px;font-weight:700;letter-spacing:.06em;color:var(--muted)}
.mf-head{font-size:22px;line-height:1.25;margin:6px 0 6px;letter-spacing:-.02em}
.mf-tiles{display:flex;gap:10px;flex-wrap:wrap}.mf-tile{border:1px solid var(--line);border-radius:10px;padding:9px 13px;min-width:110px}
.mf-tile .k{font-size:11px;color:var(--muted);font-weight:600}.mf-tile .v{font-size:19px;font-weight:700}.mf-tile .s{font-size:12px}
.mf-panel{padding:10px 8px;overflow-x:auto}#mf-sankey svg{display:block;width:100%;min-width:640px;height:auto}
#mf-sankey text{font:600 11px Inter,system-ui,sans-serif;fill:var(--fg)}#mf-sankey .mu{fill:var(--muted);font-weight:500}
#mf-sankey .lnk{fill:none;opacity:.22}#mf-sankey .lnk:hover{opacity:.45}
.mf-bubbles{display:flex;flex-wrap:wrap;align-items:center;justify-content:center;gap:10px;padding:18px;min-height:220px}
.bub{border-radius:50%;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;
font-size:11px;font-weight:700;line-height:1.2;border:1px solid}
.bub.up{background:var(--up-bg);border-color:var(--up-bd);color:var(--up)}.bub.dn{background:var(--dn-bg);border-color:var(--dn-bd);color:var(--dn)}
.bub b{color:var(--fg);font-size:12px}
.mkt{font-size:13px;padding:9px 13px;border-radius:10px;margin:0 0 10px;border:1px solid var(--line);background:var(--panel)}
.mkt.up{border-left:3px solid var(--up)}.mkt.dn{border-left:3px solid var(--dn)}
.book[hidden]{display:none}
.rules{padding:13px 16px;font-size:13px}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
.chip{display:inline-flex;align-items:center;gap:6px;padding:3px 9px;border-radius:999px;background:var(--hover);
font-size:12px;font-weight:600;color:var(--fg);border:1px solid var(--line)}
tfoot td{background:var(--head);font-weight:600;border-top:1px solid var(--line);border-bottom:0}
code{font:12px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;background:var(--hover);padding:1px 5px;border-radius:5px}#eq .lg{display:flex;gap:16px;font-size:12px;color:var(--muted);margin-bottom:6px}
#eq .lg i{display:inline-block;width:14px;height:3px;border-radius:2px;vertical-align:middle;margin-right:6px}
@media (max-width:1180px){.grid2{grid-template-columns:1fr}}
@media (max-width:980px){.kpis.k5{grid-template-columns:repeat(3,1fr)}}
.foot{font-size:12px;color:var(--faint);padding:14px 0 0;border-top:1px solid var(--line);line-height:1.6}
@media (max-width:1100px){.hide-md{display:none}}
@media (max-width:980px){.idx{grid-template-columns:repeat(3,1fr)}}
@media (max-width:700px){.wrap{padding:0 14px}.brand .sub{display:none}
.idx{display:flex;overflow-x:auto;scroll-snap-type:x mandatory;margin:0 -14px 20px;padding:0 14px 4px}
.idx .ix{flex:0 0 46%;scroll-snap-align:start}.kpis{grid-template-columns:repeat(2,1fr)}
.kpis.k5{grid-template-columns:repeat(2,1fr)}
.kpis.k3{grid-template-columns:1fr}
.hide-sm{display:none}td,th{padding:8px 9px}.status .lbl{display:none}.status{padding:0 9px}}
""".replace("DARK", """--bg:#000;--panel:#000;--fg:#f1f5f9;--muted:#8a94a6;--faint:#5b6577;--line:#1c1f26;
--head:#07080a;--hover:#0d0f13;--up:#34d399;--up-bg:#04170f;--up-bd:#0b3a26;--dn:#f87171;--dn-bg:#1c0607;
--dn-bd:#4a1416;--accent:#818cf8;--accent-bg:#0e0f24;--hl:#141005;--warn:#fbbf24;--warn-bg:#191204;--shadow:none""")

# Money-flow chart (Sankey + bubbles), drawn in the browser from the MF data. A raw string,
# so its backslashes (<\/ inside JS strings) reach the page untouched.
# Refresh button: starts a full scan through the GitHub API with a token kept only in the
# viewer's browser (localStorage), then reloads the page when the run has published.
REFRESH_JS = r'''(()=>{const REPO='JayMehta-gif/nifty150-live-signals',API='https://api.github.com/repos/'+REPO;
const btn=document.getElementById('refresh'),dlg=document.getElementById('rf-dlg');if(!btn||!dlg)return;
const msg=document.getElementById('rf-msg'),inp=document.getElementById('rf-token');
const getTok=()=>{try{return localStorage.getItem('gh_token')||''}catch(e){return ''}};
const setTok=v=>{try{v?localStorage.setItem('gh_token',v):localStorage.removeItem('gh_token')}catch(e){}};
const say=(t,busy)=>{btn.title=t;btn.classList.toggle('spin',!!busy);const l=btn.querySelector('.lbl');if(l)l.textContent=busy?'Scanning…':'Refresh'};
const H=t=>({'Authorization':'Bearer '+t,'Accept':'application/vnd.github+json'});
async function start(){const t=getTok();if(!t){dlg.showModal();return}
 say('Starting a full scan…',true);
 try{const r=await fetch(API+'/actions/workflows/live-signals.yml/dispatches',{method:'POST',headers:{...H(t),'Content-Type':'application/json'},
   body:JSON.stringify({ref:'main',inputs:{full_scan:'true'}})});
  if(r.status===401||r.status===403||r.status===404){say('Token rejected');msg.textContent='GitHub rejected the token ('+r.status+'). It needs Actions: Read and write on this repository.';dlg.showModal();return}
  if(!r.ok){say('Could not start ('+r.status+')');return}
  const since=Date.now()-60000;watch(t,since)}catch(e){say('Network error: '+e.message)}}
async function watch(t,since){
 for(let i=0;i<60;i++){await new Promise(z=>setTimeout(z,20000));
  try{const r=await fetch(API+'/actions/workflows/live-signals.yml/runs?per_page=3&event=workflow_dispatch',{headers:H(t)});
   const j=await r.json();const run=(j.workflow_runs||[]).find(x=>Date.parse(x.created_at)>=since);
   if(!run){say('Waiting for GitHub to start the run…',true);continue}
   if(run.status!=='completed'){say('Scan '+run.status.replace('_',' ')+' · run #'+run.run_number,true);continue}
   if(run.conclusion!=='success'){say('Scan finished: '+run.conclusion);return}
   say('Scan done — publishing the page…',true);await new Promise(z=>setTimeout(z,60000));location.reload();return}catch(e){}}
 say('Still running — reload the page in a few minutes')}
btn.onclick=start;
document.getElementById('rf-save').onclick=()=>{const v=inp.value.trim();if(!v){msg.textContent='Paste a token first.';return}
 setTok(v);inp.value='';dlg.close();start()};
document.getElementById('rf-forget').onclick=()=>{setTok('');msg.textContent='Token removed from this browser.'};
document.getElementById('rf-close').onclick=()=>dlg.close();
if(getTok())btn.classList.add('ready');})();
'''

MONEYFLOW_JS = r'''(()=>{if(typeof MF==='undefined'||!MF)return;
const el=document.getElementById('mf-sankey');if(!el)return;
const still=matchMedia('(prefers-reduced-motion: reduce)').matches;
const cr=v=>'₹'+Math.round(Math.abs(v)).toLocaleString('en-IN');
const esc=t=>String(t).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const secs=MF.secs,tin=MF.top_in,tout=MF.top_out;
const rowH=26,top=34,W=1000;
const H=Math.max(top+secs.length*rowH+20,top+(tin.length+tout.length)*rowH+90);
const avail=H-top-30,gap=36,tot=(MF.in+MF.out)||1;
const inH=Math.max(8,(avail-gap)*MF.in/tot),outH=Math.max(8,(avail-gap)*MF.out/tot);
const inY=top,outY=top+inH+gap,cx=600,bw=12;
const lx=175,maxS=Math.max(...secs.map(s=>Math.max(s.in,s.out)),1);
let svg='',dots='';
const curve=(x1,y1,x2,y2)=>{const m=(x1+x2)/2;return 'M'+x1+','+y1.toFixed(1)+' C'+m+','+y1.toFixed(1)+' '+m+','+y2.toFixed(1)+' '+x2+','+y2.toFixed(1)};
const link=(d,w,col,speed,n)=>{svg+='<path class="lnk" d="'+d+'" stroke="'+col+'" stroke-width="'+Math.max(1.2,w).toFixed(1)+'"/>';
 if(still)return;for(let k=0;k<n;k++){const dur=(6/speed).toFixed(1);
  dots+='<circle r="2.2" fill="'+col+'" opacity=".85"><animateMotion dur="'+dur+'s" begin="-'+(k*dur/n).toFixed(1)+'s" repeatCount="indefinite" path="'+d+'"/><\/circle>'}};
/* left: sectors, each with an inflow and an outflow mini-bar */
let oi=0,oo=0;
secs.forEach((s,i)=>{const y=top+i*rowH+rowH/2;
 svg+='<text x="8" y="'+(y+4)+'">'+esc(s.sec)+'<\/text>';
 const gi=Math.max(1,70*s.in/maxS),go=Math.max(1,70*s.out/maxS);
 svg+='<rect x="'+(lx-75)+'" y="'+(y-6)+'" width="'+gi.toFixed(1)+'" height="5" rx="2" fill="var(--up)"/>';
 svg+='<rect x="'+(lx-75)+'" y="'+(y+1)+'" width="'+go.toFixed(1)+'" height="5" rx="2" fill="var(--dn)"/>';
 svg+='<text class="mu" x="'+(lx+2)+'" y="'+(y+1)+'" style="font-size:10px">+'+cr(s.in)+'<\/text>';
 svg+='<text class="mu" x="'+(lx+2)+'" y="'+(y+11)+'" style="font-size:10px">−'+cr(s.out)+'<\/text>';
 const wi=inH*s.in/(MF.in||1),wo=outH*s.out/(MF.out||1);
 link(curve(lx+62,y-3,cx,inY+oi+wi/2),wi,'var(--up)',1,wi>6?2:1);oi+=wi;
 link(curve(lx+62,y+4,cx,outY+oo+wo/2),wo,'var(--dn)',1,wo>6?2:1);oo+=wo});
/* centre: the inflow and outflow totals */
svg+='<rect x="'+cx+'" y="'+inY+'" width="'+bw+'" height="'+inH.toFixed(1)+'" rx="3" fill="var(--up)"/>';
svg+='<rect x="'+cx+'" y="'+outY+'" width="'+bw+'" height="'+outH.toFixed(1)+'" rx="3" fill="var(--dn)"/>';
const rx=cx+bw,sx=770;
const side=(list,y0,h,total,col,label,sign)=>{
 svg+='<text class="mu" x="'+(sx-10)+'" y="'+(y0-12)+'" style="font-size:10px;letter-spacing:.06em">'+label+'<\/text>';
 svg+='<text x="'+(sx-10)+'" y="'+(y0+4)+'" style="font-size:17px;font-weight:800">'+cr(total)+' cr<\/text>';
 let off=0;list.forEach((r,i)=>{const y=y0+22+i*rowH;const w=Math.max(1.2,h*Math.abs(r.net)/(total||1));
  const sp=Math.max(.5,Math.min(3,r.surge||1));
  link(curve(rx,y0+off+w/2,sx,y),w,col,sp,w>5?2:1);off+=w;
  if(r.surge>=2)svg+='<circle cx="'+sx+'" cy="'+y+'" r="7" fill="#f59e0b" opacity=".35"><animate attributeName="r" values="5;9;5" dur="2s" repeatCount="indefinite"/><\/circle>';
  svg+='<circle cx="'+sx+'" cy="'+y+'" r="3.2" fill="'+col+'"/>';
  svg+='<text x="'+(sx+10)+'" y="'+(y+4)+'">'+esc(r.sym)+(r.surge>=2?' ⚡':'')+'<\/text>';
  svg+='<text x="'+(W-6)+'" y="'+(y+4)+'" text-anchor="end" class="'+(sign>0?'':'')+'" style="fill:'+col+'">'+(sign>0?'+':'−')+cr(r.net)+'<\/text>'})};
side(tin,inY+14,inH,MF.in,'var(--up)','INFLOW',1);
side(tout,Math.max(outY+14,inY+14+22+tin.length*rowH+40),outH,MF.out,'var(--dn)','OUTFLOW',-1);
el.innerHTML='<svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="Money flow from sectors to the stocks with the largest inflow and outflow">'+svg+dots+'<\/svg>';
/* fastest movers: bubbles sized by flow */
const bub=(id,list,cls)=>{const box=document.getElementById(id);if(!box)return;
 const mx=Math.max(...list.map(r=>Math.abs(r.net)),1);
 box.innerHTML=list.map(r=>{const d=Math.round(64+70*Math.sqrt(Math.abs(r.net)/mx));
  return '<div class="bub '+cls+'" style="width:'+d+'px;height:'+d+'px" title="'+esc(r.sym)+' · net '+(r.net>=0?'+':'−')+cr(r.net)+' cr"><b>'+esc(r.sym)+'<\/b>'+(r.chg>0?'+':'')+(r.chg==null?'—':r.chg.toFixed(1)+'%')+'<\/div>'}).join('')
  ||'<div class="empty">None today.<\/div>'};
bub('mf-up',MF.movers_up,'up');bub('mf-dn',MF.movers_dn,'dn');
})();
'''

DASHBOARD_JS = """
const $=(s,r=document)=>r.querySelector(s),$$=(s,r=document)=>[...r.querySelectorAll(s)];
const esc=x=>String(x).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
/* theme */
$('#theme').onclick=()=>{const r=document.documentElement;
 const dark=r.dataset.theme?r.dataset.theme==='dark':matchMedia('(prefers-color-scheme: dark)').matches;
 r.dataset.theme=dark?'light':'dark';try{localStorage.setItem('theme',r.dataset.theme)}catch(e){}};
/* status */
(()=>{const t=new Date(document.body.dataset.scanned),st=$('#status'),m=(Date.now()-t)/6e4;if(isNaN(m))return;
 const ago=m<1?'just now':m<120?Math.round(m)+' min ago':m<2880?Math.round(m/60)+' h ago':Math.round(m/1440)+' days ago';
 if(m<=25){st.classList.add('live');st.querySelector('.lbl').textContent='Live · '+ago;}
 else{st.classList.add('old');st.querySelector('.lbl').textContent='Updated '+ago;
 st.title='Scans run Mon–Fri 9:15 AM – 3:30 PM IST';}})();
/* tabs */
function show(id){$$('.tab').forEach(t=>t.classList.toggle('on',t.dataset.v===id));
 $$('.view').forEach(v=>v.classList.toggle('on',v.id==='v-'+id));try{localStorage.setItem('tab',id)}catch(e){}}
$$('.tab').forEach(t=>t.onclick=()=>{show(t.dataset.v);history.replaceState(null,'','#'+t.dataset.v)});
const ok=v=>v&&$('#v-'+v);let first=location.hash.slice(1);
if(!ok(first)){try{first=localStorage.getItem('tab')}catch(e){}}show(ok(first)?first:'live');
/* favourites (per device) */
let FAV=new Set();try{FAV=new Set(JSON.parse(localStorage.getItem('favs')||'[]'))}catch(e){}
const saveFav=()=>{try{localStorage.setItem('favs',JSON.stringify([...FAV]))}catch(e){}};
function paintStars(){$$('.star').forEach(b=>{const on=FAV.has(b.dataset.fav);b.classList.toggle('on',on);b.textContent=on?'★':'☆'})}
document.addEventListener('click',ev=>{const b=ev.target.closest('.star');if(!b)return;const k=b.dataset.fav;
 FAV.has(k)?FAV.delete(k):FAV.add(k);saveFav();paintStars();if(typeof renderPast==='function')renderPast();stk&&stk.run()});
const tvUrl=n=>'https://www.tradingview.com/chart/?interval=15&symbol='+encodeURIComponent('NSE:'+(TVI[n]||n.replace(/-/g,'_')));
const tvA=n=>'<a class="tv sym" href="'+tvUrl(n)+'" target="_blank" rel="noopener" title="Open '+esc(n)+' on TradingView (15 min)">'+esc(n)+'</a>';
/* segmented controls + filters */
function seg(el,fn){const bs=$$('button',el);bs.forEach(b=>b.onclick=()=>{bs.forEach(x=>x.classList.remove('on'));
 b.classList.add('on');fn(b.dataset.f)})}
function filterer(tbodySel,countSel){const rows=$$(tbodySel+' tr[data-sym]'),f={};
 const run=()=>{let n=0;for(const r of rows){const d=r.dataset;let ok=true;
  for(const[k,v]of Object.entries(f)){if(v===''||v==='all')continue;
   if(k==='q'){if(!d.sym.includes(v))ok=false}else if(k==='conf'){if(v&&d.conf!=='1')ok=false}
   else if(k==='focus'){ok=ok&&inFocus(d.sym,d.t||'12:00')}
   else if(k==='view'){ok=ok&&VIEWS[v](d)}else if(d[k]!==v)ok=false}
  r.style.display=ok?'':'none';n+=ok}
  if(countSel)$(countSel).textContent=n+' shown';const e=$(tbodySel+' .nores');if(e)e.style.display=n?'none':'';};
 return {set(k,v){f[k]=v;run()},run}}
const VIEWS={all:()=>true,today:d=>d.today==='1'||FAV.has(d.sym),golden:d=>d.gc==='1',death:d=>d.gc==='-1',fresh:d=>+d.gcd<=10,fav:d=>FAV.has(d.sym),stale:d=>d.stale==='1',aligned:d=>(d.st==='1'&&+d.adx>0)||(d.st==='-1'&&+d.adx<0),near:d=>+d.dist<=NEAR,
 long:d=>d.st==='1',short:d=>d.st==='-1',abuy:d=>+d.adx>0,asell:d=>+d.adx<0};
/* Focus: Nifty 100 stocks + indices, signal candles 9:45 AM – 2:30 PM (switch in the header) */
let FOCUS=true;try{FOCUS=localStorage.getItem('focus')!=='0'}catch(e){}
const inFocus=(n,t)=>!FOCUS||(N100.has(n)&&t>=FOCUS_WIN[0]&&t<FOCUS_WIN[1]);
const live=filterer('#t-live tbody','#c-live'),conf=filterer('#t-conf tbody','#c-conf'),dxf=filterer('#t-dx tbody','#c-dx'),stbf=filterer('#t-stb tbody','#c-stb');
seg($('#f-live-dir'),v=>live.set('dir',v));
/* shared archive (ARCH/NAMES/PX/PDAYS come from the data script).
   ARCH row: [time, name#, label, strategy 0 ST/1 ADX/2 CONFIRMED, price, exit, bars, open, max gain, max drawdown] */
const SN=['SuperTrend','ADX_DI','CONFIRMED'];
const SNAME={SuperTrend:'SuperTrend',ADX_DI:'ADX DI',CONFIRMED:'Both'};
const isSig=r=>r[3]!==2;
const CONF=new Set(ARCH.filter(r=>r[3]===2).map(r=>r[0].slice(0,10)+'|'+r[1]));
const mvOf=r=>{const px=r[7]?PX[r[1]]:r[5];if(!px||!r[4])return null;const m=(px/r[4]-1)*100;return r[2].includes('SELL')?-m:m};
/* past signals, drawn per selected day:
   [time, name, label, strategy, price, exit, move, bars, open, confirmed, max gain, max drawdown, 1H gate] */
const PAST=ARCH.filter(r=>isSig(r)&&PDAYS.has(r[0].slice(0,10))).reverse().map(r=>[r[0],NAMES[r[1]],r[2],SN[r[3]],r[4],
 r[7]?null:r[5],mvOf(r),r[6],r[7],CONF.has(r[0].slice(0,10)+'|'+r[1])?1:0,r[8],r[9],r[12]]);
const PT=$('#t-past tbody'),pf={day:'',dir:'all',strat:'all',conf:false,sym:'',sess:'',str:'all',fav:false};let pk='t',pa=false;
const fp=v=>v==null?'—':v.toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2});
const tg=l=>'<span class="tag '+(l.includes('SELL')?'dn':'up')+'">'+l.replace('_',' ')+'</span>';
const pc=v=>v==null?'<span class="fa">—</span>':Math.abs(v)<0.005?'<span class="mu">0.00%</span>':
 '<span class="'+(v>0?'up':'dn')+'">'+(v>0?'+':'')+v.toFixed(2)+'%</span>';
const t12=t=>{let[h,m]=t.slice(11,16).split(':').map(Number);const ap=h>=12?'PM':'AM';return(h%12||12)+':'+String(m).padStart(2,'0')+' '+ap};
const MON=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
const dshort=t=>+t.slice(8,10)+' '+MON[+t.slice(5,7)-1];
const bt=(b,o)=>b==null?'—':o?(b===0?'<span class="tag ok">new</span>':'<span class="mu">'+b+'+</span>'):b;
let PROWS=[];
function renderPast(){const rows=PAST.filter(r=>r[0].startsWith(pf.day)&&inFocus(r[1],r[0].slice(11,16))&&(pf.dir==='all'||(pf.dir==='sell')===r[2].includes('SELL'))
 &&(pf.strat==='all'||r[3]===pf.strat)&&(!pf.conf||r[9])&&(!pf.sym||r[1]===pf.sym)&&(!pf.fav||FAV.has(r[1]))
 &&(pf.str==='all'||(pf.str==='strong')===r[2].endsWith('STRONG'))
 &&(!pf.sess||(r[0].slice(11,16)>=pf.sess.slice(0,5)&&r[0].slice(11,16)<pf.sess.slice(6))));
 const i={t:0,sym:1,mv:6,bars:7,mfe:10,mae:11}[pk];rows.sort((a,b)=>{const x=a[i],y=b[i];
  const v=typeof x==='string'?x.localeCompare(y):(x??-999)-(y??-999);return pa?v:-v});
 PT.innerHTML=rows.map(r=>'<tr><td class="mu">'+(pf.day?'':dshort(r[0])+', ')+t12(r[0])+'</td><td>'+tvA(r[1])+(r[9]?' <span class="tag ok">✓</span>':'')+
  '</td><td>'+tg(r[2])+'</td><td class="mu hide-md">'+SNAME[r[3]]+'</td><td class="r hide-sm">'+fp(r[4])+
  '</td><td class="r hide-md">'+(r[8]?'<span class="fa">open</span>':fp(r[5]))+'</td><td class="r">'+pc(r[6])+'</td><td class="r">'+pc(r[10])+'</td><td class="r hide-sm">'+pc(r[11])+
  '</td><td class="r">'+bt(r[7],r[8])+'</td></tr>').join('')
  ||'<tr><td colspan="11" class="empty">No signals match these filters.</td></tr>';
 PROWS=rows;$('#c-past').textContent=rows.length+' shown';pastSummary(rows);}
/* summary line for exactly the rows shown (follows every filter) */
function pastSummary(rows){const cl=rows.filter(r=>!r[8]&&r[6]!=null),b=rows.filter(r=>!r[2].includes('SELL')).length;
 const conf=new Set(rows.filter(r=>r[9]).map(r=>r[0].slice(0,10)+'|'+r[1])).size;
 const win=cl.length?cl.filter(r=>r[6]>0).length/cl.length*100:null,avg=cl.length?cl.reduce((x,r)=>x+r[6],0)/cl.length:null;
 const sp=(h)=>'<span>'+h+'</span>';
 $('#past-sum').innerHTML=rows.length?sp('<b>'+rows.length+'</b> signals')+'<span class="up">'+b+' buy</span><span class="dn">'+(rows.length-b)+' sell</span>'+
  sp('<b>'+conf+'</b> double confirmations')+(cl.length?sp('median <b>'+num(med(cl.map(r=>r[7])))+'</b> bars to flip')+
  sp('win rate <b>'+num(win,0,'%')+'</b> ('+cl.length+' closed)')+sp('avg move <b>'+pc(avg)+'</b>')+
  sp('median max gain <b>'+pc(med(cl.map(r=>r[10]).filter(v=>v!=null)))+'</b> · max drawdown <b>'+pc(med(cl.map(r=>r[11]).filter(v=>v!=null)))+'</b>'):''):''}
/* Excel download: a CSV (UTF-8 with BOM, so Excel opens it with ₹/× intact) */
function dlSignals(rows,name){const LF=String.fromCharCode(10),CRLF=String.fromCharCode(13,10),BOM=String.fromCharCode(65279);
 const q=v=>{v=v==null?'':String(v);return v.includes(',')||v.includes('"')||v.includes(LF)?'"'+v.split('"').join('""')+'"':v};
 const n=v=>v==null?'':(Math.abs(v)<0.005?0:+v).toFixed(2);
 const out=[['Date','Time','Symbol','Signal','Strategy','Entry price','Exit price','Status','Move %','Max gain %','Max drawdown %','Bars to flip','Double confirmation day']];
 for(const r of rows)out.push([r[0].slice(0,10),t12(r[0]),r[1],r[2].replace('_',' '),SNAME[r[3]],n(r[4]),r[8]?'':n(r[5]),r[8]?'Open':'Closed',
  n(r[6]),n(r[10]),n(r[11]),r[7]??'',r[9]?'Yes':'No']);
 const blob=new Blob([BOM+out.map(x=>x.map(q).join(',')).join(CRLF)],{type:'text/csv;charset=utf-8'});
 const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=name;document.body.appendChild(a);a.click();
 setTimeout(()=>{URL.revokeObjectURL(a.href);a.remove()},500)}
const ALLSIG=ARCH.filter(r=>isSig(r)).map(r=>[r[0],NAMES[r[1]],r[2],SN[r[3]],r[4],r[7]?null:r[5],mvOf(r),r[6],r[7],
 CONF.has(r[0].slice(0,10)+'|'+r[1])?1:0,r[8],r[9]]).sort((a,b)=>b[0].localeCompare(a[0]));
$('#dl-shown').onclick=()=>dlSignals(PROWS,'signals_'+(pf.day||'all-days')+'.csv');
$('#dl-all').onclick=()=>dlSignals(ALLSIG,'all_signals_'+(ALLSIG.length?ALLSIG[ALLSIG.length-1][0].slice(0,10)+'_to_'+ALLSIG[0][0].slice(0,10):'none')+'.csv');
$$('#t-past th[data-k]').forEach(th=>th.onclick=()=>{const k=th.dataset.k;pa=k===pk?!pa:th.dataset.asc==='1';pk=k;
 $$('#t-past th').forEach(x=>x.classList.remove('sorted','desc'));th.classList.add('sorted');if(!pa)th.classList.add('desc');renderPast()});
const daySel=$('#f-past-day');
daySel.onchange=()=>{pf.day=daySel.value;renderPast()};
seg($('#f-past-dir'),v=>{pf.dir=v;renderPast()});seg($('#f-past-strat'),v=>{pf.strat=v;renderPast()});
$('#f-past-conf').onchange=e=>{pf.conf=e.target.checked;renderPast()};
$('#f-past-sym').onchange=e=>{pf.sym=e.target.value;renderPast()};
$('#f-past-sess').onchange=e=>{pf.sess=e.target.value;renderPast()};
seg($('#f-past-str'),v=>{pf.str=v;renderPast()});
$('#f-past-fav').onchange=e=>{pf.fav=e.target.checked;renderPast()};
daySel.onchange();
/* accuracy: overall or for one stock / index */
function med(a){if(!a.length)return null;const s=[...a].sort((x,y)=>x-y),m=s.length>>1;return s.length%2?s[m]:(s[m-1]+s[m])/2}
function stats(rows){const c=[],o=[],b=[],g=[],d=[];for(const r of rows){const m=mvOf(r);if(m==null)continue;
 if(r[7])o.push(m);else{c.push(m);if(r[6]!=null)b.push(r[6]);if(r[8]!=null){g.push(r[8]);d.push(r[9])}}}
 return{n:rows.length,closed:c.length,open:o.length,win:c.length?c.filter(x=>x>0).length/c.length*100:null,bars:med(b),
  move:med(c),avg:c.length?c.reduce((x,y)=>x+y,0)/c.length:null,open_move:med(o),mfe:med(g),mae:med(d),
  all_avg:(c.length+o.length)?c.concat(o).reduce((x,y)=>x+y,0)/(c.length+o.length):null,
  open_share:(c.length+o.length)?o.length/(c.length+o.length):0}}
const kpi=(k,v,s)=>'<div class="panel kpi"><div class="k">'+k+'</div><div class="v">'+v+'</div><div class="s">'+s+'</div></div>';
const big=v=>v==null?'—':Math.abs(v)<0.005?'<span class="mu">0.00%</span>':'<span class="'+(v>0?'up':'dn')+'">'+(v>0?'+':'')+v.toFixed(2)+'%</span>';
function num(v,d=0,suf=''){return v==null?'—':v.toFixed(d)+suf}
function accRow(tag,rows){const a=stats(rows);
 const warn=a.open_share>0.3?' <span class="tag mute" title="'+Math.round(a.open_share*100)+'% of these signals are still open. Closed-only figures (win rate, median move) are biased towards quick reversals — use Avg incl. open.">⚠ '+Math.round(a.open_share*100)+'% open</span>':'';
 const win=a.win==null?'<span class="fa">—</span>':'<div class="wr"><span style="min-width:38px">'+a.win.toFixed(0)+
  '%</span><span class="tr"><b class="'+(a.win<50?'lo':'')+'" style="width:'+a.win.toFixed(0)+'%"></b></span></div>';
 return '<tr><td>'+tg(tag)+'</td><td class="r">'+a.n+'</td><td class="r hide-sm">'+a.closed+'</td><td>'+win+'</td><td class="r">'+
  num(a.bars)+'</td><td class="r">'+pc(a.move)+'</td><td class="r">'+pc(a.mfe)+'</td><td class="r">'+pc(a.mae)+
  '</td><td class="r hide-sm">'+pc(a.avg)+'</td><td class="r"><b>'+pc(a.all_avg)+'</b></td><td class="r hide-sm">'+a.open+' · '+pc(a.open_move)+warn+'</td></tr>'}
function renderAcc(sym){const ni=sym?NAMES.indexOf(sym):-1;
 const rows=ARCH.filter(r=>(!sym||r[1]===ni)&&inFocus(NAMES[r[1]],r[0].slice(11,16)));
 const sig=rows.filter(r=>isSig(r)),cf=rows.filter(r=>r[3]===2),all=stats(sig),con=stats(cf);
 const days=[...new Set(sig.map(r=>r[0].slice(0,10)))].sort();
 $('#acc-span').textContent=days.length?dshort(days[0])+' – '+dshort(days[days.length-1])+' · '+days.length+' sessions':'no signals';
 $('#acc-what').textContent=(sym?'Accuracy for '+sym+' only':FOCUS?'Focus: Nifty 100 + indices, 9:45 AM – 2:30 PM':'All '+NAMES.length+' stocks & indices, all day');
 $('#acc-kpis').innerHTML=kpi('Signals tracked',all.n,all.closed+' closed · '+all.open+' open')+
  kpi('Win rate (closed)',num(all.win,0,'%'),'moved in the signal’s favour by its flip')+
  kpi('Median bars to flip',num(all.bars),'≈ '+(all.bars==null?'—':(all.bars*15/60).toFixed(1)+' h')+' of trading')+
  kpi('Confirmed setups win rate',num(con.win,0,'%'),con.closed+' closed · median '+pc(con.move));
 $('#acc-k3').innerHTML=[['Median move at flip','move','where price was when the strategy flipped'],
  ['Median max gain','mfe','furthest in the signal’s favour before the flip'],
  ['Median max drawdown','mae','furthest against the signal before the flip']].map(([t,k,h])=>kpi(t,big(all[k]),h+' · confirmed '+pc(con[k]))).join('');
 const st=sig.filter(r=>r[3]===0),ad=sig.filter(r=>r[3]===1),
  L=(a,l)=>a.filter(r=>r[2]===l),grp=t=>'<tr class="grp"><td colspan="11">'+t+'</td></tr>';
 $('#acc-body').innerHTML=grp('SuperTrend')+accRow('BUY',L(st,'BUY'))+accRow('SELL',L(st,'SELL'))+accRow('ALL',st)+
  grp('ADX DI')+accRow('BUY',L(ad,'BUY'))+accRow('BUY_STRONG',L(ad,'BUY_STRONG'))+accRow('SELL',L(ad,'SELL'))+
  accRow('SELL_STRONG',L(ad,'SELL_STRONG'))+accRow('ALL',ad)+
  grp('Double confirmation — SuperTrend + ADX DI (enter on 2nd signal, exit on 1st flip)')+
  accRow('CONFIRMED BUY',L(cf,'BUY'))+accRow('CONFIRMED SELL',L(cf,'SELL'));
 accRows=rows;renderSim(rows);renderHours(sig);$('#lb-wrap').style.display=sym?'none':'';if(!sym)renderLeaders(sig);
 const w=$('#acc-log-wrap');w.style.display=sym?'':'none';if(!sym)return;
 const log=[...rows].reverse();$('#acc-log-title').textContent=sym+' — every signal';$('#acc-log-count').textContent=log.length+' signals';
 $('#acc-log').innerHTML=log.map(r=>'<tr><td class="mu">'+dshort(r[0])+', '+t12(r[0])+'</td><td>'+tg(r[3]===2?'CONFIRMED '+r[2]:r[2])+
  '</td><td class="mu hide-sm">'+SNAME[SN[r[3]]]+'</td><td class="r hide-sm">'+fp(r[4])+
  '</td><td class="r hide-md">'+(r[7]?'<span class="fa">open</span>':fp(r[5]))+'</td><td class="r">'+pc(mvOf(r))+'</td><td class="r">'+
  pc(r[8])+'</td><td class="r hide-sm">'+pc(r[9])+'</td><td class="r">'+bt(r[6],r[7])+'</td></tr>').join('')||
  '<tr><td colspan="9" class="empty">No signals for this one yet.</td></tr>'}
/* exit-rule simulator: ARCH r[10]/r[11] = bars until price first moved SIM_LEVELS[i]% in / against the
   signal's favour (0 = never). Same-candle touches count as the stop (cautious). */
const simT=$('#sim-t'),simS=$('#sim-s');
[simT,simS].forEach((el,k)=>{el.innerHTML='<option value="-1">None</option>'+SIM_LEVELS.map((v,i)=>'<option value="'+i+'">'+v+'%</option>').join('');});
simT.value='1';simS.value='-1';
function simOne(r,ti,si){const tb=ti<0?0:(r[10][ti]||0),sb=si<0?0:(r[11][si]||0);
 if(tb&&(!sb||tb<sb))return[SIM_LEVELS[ti],'t'];if(sb)return[-SIM_LEVELS[si],'s'];
 if(r[7])return[null,'o'];return[mvOf(r),'f']}
function simRow(label,rows,ti,si){let res=[],t=0,st=0,f=0;const base=[];
 for(const r of rows){const[v,k]=simOne(r,ti,si);if(v==null)continue;res.push(v);k==='t'?t++:k==='s'?st++:f++;}
 for(const r of rows){if(!r[7]){const m=mvOf(r);if(m!=null)base.push(m)}}
 const avg=res.length?res.reduce((a,b)=>a+b,0)/res.length:null,bavg=base.length?base.reduce((a,b)=>a+b,0)/base.length:null;
 const win=res.length?res.filter(x=>x>0).length/res.length*100:null;
 const wr=win==null?'<span class="fa">—</span>':'<div class="wr"><span style="min-width:38px">'+win.toFixed(0)+'%</span><span class="tr"><b class="'+(win<50?'lo':'')+'" style="width:'+win.toFixed(0)+'%"></b></span></div>';
 const d=(avg!=null&&bavg!=null)?avg-bavg:null;
 return '<tr><td>'+label+'</td><td class="r">'+res.length+'</td><td>'+wr+'</td><td class="r">'+pc(avg)+'</td><td class="r">'+pc(med(res))+
  '</td><td class="r hide-sm">'+t+'</td><td class="r hide-sm">'+st+'</td><td class="r hide-sm">'+f+'</td><td class="r">'+(d==null?'—':pc(d)+' <span class="sm">per trade</span>')+'</td></tr>'}
function renderSim(rows){const ti=+simT.value,si=+simS.value,sig=rows.filter(r=>isSig(r));
 $('#sim-note').textContent=ti<0&&si<0?'No target or stop: every trade exits at the flip (same as the table above).':'';
 $('#sim-body').innerHTML=simRow('All signals',sig,ti,si)+simRow('SuperTrend',sig.filter(r=>r[3]===0),ti,si)+
  simRow('ADX DI',sig.filter(r=>r[3]===1),ti,si)+simRow('Double confirmation',rows.filter(r=>r[3]===2),ti,si);
 renderEquity(sig,ti,si)}
function renderEquity(sig,ti,si){const closed=sig.filter(r=>!r[7]).sort((a,b)=>a[0]<b[0]?-1:1);
 const base=[],rule=[];let a=0,b=0;for(const r of closed){const m=mvOf(r);if(m==null)continue;a+=m;base.push(a);
  const[v]=simOne(r,ti,si);b+=v==null?0:v;rule.push(b)}
 const el=$('#eq');if(base.length<2){el.innerHTML='<div class="empty">Not enough closed signals yet.</div>';return}
 const all=base.concat(rule),lo=Math.min(0,...all),hi=Math.max(0,...all),W=1000,H=220,P=8;
 const X=i=>P+i*(W-2*P)/(base.length-1),Y=v=>H-P-(v-lo)*(H-2*P)/((hi-lo)||1);
 const line=(arr,c)=>'<polyline fill="none" stroke="'+c+'" stroke-width="2" vector-effect="non-scaling-stroke" points="'+arr.map((v,i)=>X(i).toFixed(1)+','+Y(v).toFixed(1)).join(' ')+'"/>';
 const showRule=!(ti<0&&si<0);
 el.innerHTML='<div class="lg"><span><i style="background:var(--faint)"></i>Exit at flip: '+pc(a)+'</span>'+
  (showRule?'<span><i style="background:var(--accent)"></i>With simulator rule: '+pc(b)+'</span>':'')+'<span>'+base.length+' trades</span></div>'+
  '<svg viewBox="0 0 '+W+' '+H+'" preserveAspectRatio="none"><line x1="0" x2="'+W+'" y1="'+Y(0)+'" y2="'+Y(0)+'" stroke="var(--line)" stroke-dasharray="4 4" vector-effect="non-scaling-stroke"/>'+
  line(base,'var(--faint)')+(showRule?line(rule,'var(--accent)'):'')+'</svg>'}
function renderHours(sig){const h={};for(const r of sig){const k=r[0].slice(11,13);(h[k]=h[k]||[]).push(r)}
 $('#acc-hour').innerHTML=Object.keys(h).sort().map(k=>{const a=stats(h[k]),hr=+k;
  const lbl=(hr%12||12)+(hr<12?' AM':' PM');
  const wr=a.win==null?'—':'<div class="wr"><span style="min-width:38px">'+a.win.toFixed(0)+'%</span><span class="tr"><b class="'+(a.win<50?'lo':'')+'" style="width:'+a.win.toFixed(0)+'%"></b></span></div>';
  return '<tr><td>'+lbl+'</td><td class="r">'+a.n+'</td><td>'+wr+'</td><td class="r">'+pc(a.avg)+'</td><td class="r">'+pc(a.mfe)+'</td></tr>'}).join('')}
function renderLeaders(sig){const g={};for(const r of sig)(g[r[1]]=g[r[1]]||[]).push(r);
 const rows=Object.entries(g).map(([k,v])=>[NAMES[k],stats(v)]).filter(([,a])=>a.closed>=5).sort((x,y)=>y[1].avg-x[1].avg);
 const row=([n,a])=>'<tr><td>'+tvA(n)+'</td><td class="r">'+a.closed+'</td><td>'+(a.win==null?'—':a.win.toFixed(0)+'%')+'</td><td class="r">'+pc(a.avg)+'</td><td class="r hide-sm">'+pc(a.mfe)+'</td></tr>';
 const top=rows.slice(0,8),bot=rows.slice(-8).filter(x=>!top.includes(x));
 $('#acc-lb').innerHTML=rows.length?'<tr class="grp"><td colspan="5">Best</td></tr>'+top.map(row).join('')+
  (bot.length?'<tr class="grp"><td colspan="5">Worst</td></tr>'+bot.map(row).join(''):''):'<tr><td colspan="5" class="empty">Not enough closed signals yet.</td></tr>'}
let accRows=ARCH;
[simT,simS].forEach(el=>el.onchange=()=>renderSim(accRows));
const accSel=$('#f-acc-sym');
accSel.onchange=()=>{renderAcc(accSel.value);try{localStorage.setItem('accsym',accSel.value)}catch(e){}};
try{const v=localStorage.getItem('accsym');if(v&&[...accSel.options].some(o=>o.value===v))accSel.value=v}catch(e){}
renderAcc(accSel.value);
const fbk=$('#f-book');if(fbk)seg(fbk,v=>$$('.book').forEach(b=>b.hidden=b.dataset.book!==v));
const stk=filterer('#t-stocks tbody','#c-stocks');seg($('#f-stk-view'),v=>stk.set('view',v));stk.set('view','today');
const secSel=$('#f-stk-sector');secSel.onchange=()=>{stk.set('sector',secSel.value);
 $$('tr.secrow').forEach(r=>r.classList.toggle('on',r.dataset.sec===secSel.value))};
$$('tr.secrow').forEach(r=>r.onclick=()=>{secSel.value=secSel.value===r.dataset.sec?'':r.dataset.sec;secSel.onchange();
 $('#f-stk-q').scrollIntoView({behavior:'smooth',block:'center'})});
paintStars();
/* Focus switch: re-filter every view */
const fb=$('#focus');
function applyFocus(){fb.classList.toggle('on',FOCUS);fb.textContent=FOCUS?'Focus':'All signals';
 for(const f of[live,conf,dxf,stbf])f.set('focus',FOCUS?'1':'');
 $('#dx-n100').style.display=FOCUS?'':'none';$('#dx-all').style.display=FOCUS?'none':'';
 renderPast();renderAcc(accSel.value)}
fb.onclick=()=>{FOCUS=!FOCUS;try{localStorage.setItem('focus',FOCUS?'1':'0')}catch(e){}applyFocus()};
applyFocus();
$('#f-stk-q').oninput=e=>stk.set('q',e.target.value.trim().toUpperCase());stk.run();
/* sortable tables */
$$('table[data-sort]').forEach(tbl=>{const tb=$('tbody',tbl);let key=tbl.dataset.sort,asc=true;
 $$('th[data-k]',tbl).forEach(th=>th.onclick=()=>{const k=th.dataset.k;asc=k===key?!asc:th.dataset.asc==='1';key=k;
  $$('th',tbl).forEach(x=>x.classList.remove('sorted','desc'));th.classList.add('sorted');if(!asc)th.classList.add('desc');
  const rows=$$('tr[data-sym]',tb);rows.sort((a,b)=>{const x=a.dataset[k],y=b.dataset[k];
   const v=isNaN(+x)||isNaN(+y)?x.localeCompare(y):(+x)-(+y);return asc?v:-v});rows.forEach(r=>tb.appendChild(r))})});
"""


# ── formatting helpers ─────────────────────────────────────────────────────

def _fmt_price(p):
    return f"{p:,.2f}" if isinstance(p, (int, float)) else "—"


def _ist(ts):
    """'2026-10-09 15:15:00' or a bar timestamp with +05:30 -> naive IST datetime."""
    return datetime.fromisoformat(str(ts)[:19])


def fmt_time(ts):
    """12-hour IST clock time, e.g. '3:15 PM'."""
    try:
        return _ist(ts).strftime("%I:%M %p").lstrip("0")
    except ValueError:
        return str(ts)


def fmt_day(ts):
    """e.g. 'Fri, 9 Oct'."""
    try:
        d = _ist(ts)
        return f"{d:%a}, {d.day} {d:%b}"
    except ValueError:
        return str(ts)


def fmt_stamp(ts, year=False):
    """e.g. '9 Oct, 3:15 PM' (or '9 Oct 2026, 3:15 PM')."""
    try:
        d = _ist(ts)
        return f"{d.day} {d:%b}{f' {d.year}' if year else ''}, {fmt_time(ts)}"
    except ValueError:
        return str(ts)


def _direction(label):
    return "sell" if "SELL" in label else "buy"


TV_INDEX = {"NIFTY 50": "NIFTY", "BANK NIFTY": "BANKNIFTY", "NIFTY NEXT 50": "NIFTYJR",
            "NIFTY MIDCAP 150": "NIFTYMIDCAP150", "NIFTY SMALLCAP 250": "NIFTYSMLCAP250",
            "NIFTY 500": "CNX500"}


def tv_url(name):
    """TradingView 15-min chart for a stock or index ("-" becomes "_", "&" stays)."""
    sym = TV_INDEX.get(name, name.replace("-", "_"))
    return "https://www.tradingview.com/chart/?interval=15&symbol=" + urllib.parse.quote("NSE:" + sym)


def _tv(name, cls="sym"):
    e = html_lib.escape
    return (f'<a class="tv {cls}" href="{e(tv_url(name))}" target="_blank" rel="noopener" '
            f'title="Open {e(name)} on TradingView (15 min)">{e(name)}</a>')


def _pct(v, signed=True):
    if v is None:
        return '<span class="fa">—</span>'
    if abs(v) < 0.005:
        return '<span class="mu">0.00%</span>'
    cls = "up" if v > 0 else "dn"
    return f'<span class="{cls}">{v:+.2f}%</span>' if signed else f'<span class="{cls}">{v:.2f}%</span>'


def _tag(label, kind=None):
    kind = kind or ("dn" if "SELL" in label else "up")
    return f'<span class="tag {kind}">{html_lib.escape(label.replace("_", " "))}</span>'


def _st_tag(st):
    return {1: _tag("LONG", "up"), -1: _tag("SHORT", "dn")}.get(st, '<span class="fa">—</span>')


def _adx_tag(adx):
    label = ADX_LABELS.get(adx, "—")
    return _tag(label) if adx else '<span class="fa">—</span>'


def _gc_tag(info, short=False):
    """Golden / death cross badge with sessions since the cross."""
    gc = info.get("gc")
    if gc not in (1, -1):
        return '<span class="fa">—</span>'
    days = info.get("gc_days")
    fresh = days is not None and days <= FRESH_CROSS_DAYS
    label = ("GOLDEN" if gc == 1 else "DEATH") + ("" if short else " CROSS")
    since = info.get("gc_date", "")
    title = (f'Daily EMA50 {"above" if gc == 1 else "below"} EMA200 since {fmt_day(since)} ({days} sessions)'
             if since else "")
    return (f'<span class="tag {"up" if gc == 1 else "dn"}" title="{html_lib.escape(title)}">{label}</span>'
            f'<span class="sm"> {days}d{" · new" if fresh else ""}</span>')


def _tf_tag(v):
    return {1: _tag("UP", "up"), -1: _tag("DOWN", "dn")}.get(v, '<span class="fa">—</span>')


def _strat_name(strategy):
    return STRATEGY_NAMES.get(strategy, strategy)


def _bars_txt(bars, still_open):
    if bars is None:
        return '<span class="fa">—</span>'
    if still_open:
        return '<span class="tag ok">new</span>' if bars == 0 else f'<span class="mu">{bars}+</span>'
    return str(bars)


# ── analytics ──────────────────────────────────────────────────────────────

def _current_price(state, name):
    """INDmoney live price from this scan when available, else the latest candle close."""
    info = state.get(name) or state.get(INDEX_STATE_PREFIX + name) or {}
    return info.get("ltp") or info.get("last_close")


def outcome(sig, now_px):
    """(move in the signal's favour %, closed?) — at the bar where its strategy
    flipped if it has, else from signal price to `now_px`."""
    end = sig.get("exit_price") if not sig.get("open", True) else now_px
    if not end or not sig.get("price"):
        return None, not sig.get("open", True)
    move = (end / sig["price"] - 1) * 100.0
    return (move if _direction(sig["label"]) == "buy" else -move), not sig.get("open", True)


def find_confluence(signals, days=None):
    """Stocks where SuperTrend and ADX_DI both fired the same direction on the
    same trading day (the latest signal of each strategy that day counts).
    Returns {day: [entry, ...]} newest day first; an entry's "time"/"price"
    are those of the second (confirming) signal."""
    latest = {}
    for s in sorted(signals, key=lambda x: x["time"]):
        latest.setdefault((s["time"][:10], s["name"]), {})[s["strategy"]] = s
    by_day = {}
    for (day, name), strat in latest.items():
        st, adx = strat.get("SuperTrend"), strat.get("ADX_DI")
        if st and adx and _direction(st["label"]) == _direction(adx["label"]):
            last = max(st, adx, key=lambda x: x["time"])
            by_day.setdefault(day, []).append({"name": name, "dir": _direction(st["label"]),
                                               "time": last["time"], "price": last["price"],
                                               "st": st, "adx": adx})
    for entries in by_day.values():
        entries.sort(key=lambda x: x["time"], reverse=True)
    days_sorted = sorted(by_day, reverse=True)
    return {d: by_day[d] for d in (days_sorted[:days] if days else days_sorted)}


def confirmed_trades(archive):
    """Double confirmations as trades (enter on the 2nd signal, exit on the 1st
    flip) — built bar-exactly in bar_signals() as strategy "CONFIRMED"."""
    return [h for h in archive if h["strategy"] == "CONFIRMED"]


def strategy_signals(archive):
    """Archive minus the derived CONFIRMED trades: the raw strategy signals."""
    return [h for h in archive if h["strategy"] != "CONFIRMED"]


def _match_replay(archive, name, strategies, direction, day, upto=None):
    """Latest replayed signal for a stock on a day (to attach max gain/drawdown
    to a live alert or a live double confirmation)."""
    hits = [h for h in archive if h["name"] == name and h["strategy"] in strategies
            and _direction(h["label"]) == direction and h["time"][:10] == day
            and (upto is None or h["time"] <= upto)]
    return max(hits, key=lambda h: h["time"]) if hits else None


def accuracy_stats(signals, state):
    n = len(signals)
    closed, live = [], []
    bars = []
    mfe, mae = [], []
    for s in signals:
        mv, is_closed = outcome(s, _current_price(state, s["name"]))
        if mv is None:
            continue
        (closed if is_closed else live).append(mv)
        if is_closed and s.get("bars") is not None:
            bars.append(s["bars"])
        if is_closed and s.get("mfe") is not None:
            mfe.append(s["mfe"])
            mae.append(s["mae"])
    med = lambda xs: float(np.median(xs)) if xs else None  # noqa: E731
    return {"n": n, "closed": len(closed), "open": len(live), "mfe": med(mfe), "mae": med(mae),
            "win": (sum(m > 0 for m in closed) / len(closed) * 100) if closed else None,
            "bars": med(bars), "move": med(closed), "avg": float(np.mean(closed)) if closed else None,
            "open_move": med(live)}


# ── page ───────────────────────────────────────────────────────────────────

def _momentum_view_html(state, sectors):
    """Momentum tab: paper-tracked monthly top-15 portfolio, benchmarks, next
    month's list, ranking and month-by-month history."""
    e = html_lib.escape
    v = (state.get(MOM_KEY) or {}).get("view")
    if not v:
        return '<div class="panel empty">The momentum portfolio forms on the first scan with 13+ months of daily data.</div>'
    mon = lambda m: pd.Period(m, "M").strftime("%b %Y")  # noqa: E731
    pct = lambda x: _pct(x * 100) if x is not None else '<span class="fa">—</span>'  # noqa: E731
    bm = v.get("bench_mtd", {})
    cum = v.get("cum", {})
    since = v.get("since") or v["month"]
    kpis = (
        f'<div class="panel kpi"><div class="k">This month ({e(mon(v["month"]))})</div><div class="v">{pct(v["mtd"])}</div>'
        f'<div class="s">NIFTY 500 {pct(bm.get("NIFTY 500"))} · momentum ETF {pct(bm.get("Momentum ETF"))}</div></div>'
        f'<div class="panel kpi"><div class="k">Paper return since {e(mon(since))}</div><div class="v">{pct(cum.get("portfolio"))}</div>'
        f'<div class="s">NIFTY 500 {pct(cum.get("NIFTY 500"))} · ETF {pct(cum.get("Momentum ETF"))}</div></div>'
        f'<div class="panel kpi"><div class="k">Equal weight, all stocks</div><div class="v">{pct(v.get("ew_mtd"))}</div>'
        f'<div class="s">this month · since {e(mon(since))} {pct(cum.get("ew"))}</div></div>'
        f'<div class="panel kpi"><div class="k">Next rebalance ({e(mon(v["next_month"]))})</div>'
        f'<div class="v">{len(v["next_in"])} in · {len(v["next_out"])} out</div>'
        f'<div class="s">at the first session’s open · already determined by data</div></div>')
    dm = v.get("dma") or {}
    now_d = dm.get("now") or {}
    if dm.get("month_ok") is None:
        sw_state = '<span class="tag mute">not enough NIFTY history</span>'
    elif dm["month_ok"]:
        sw_state = '<span class="tag up">INVESTED this month</span>'
    else:
        sw_state = '<span class="tag dn">IN CASH this month</span>'
    now_txt = (f'NIFTY {now_d["close"]:,.0f} is <b class="{"up" if now_d["ok"] else "dn"}">{"above" if now_d["ok"] else "below"}</b> '
               f'its 200-day average ({now_d["dma"]:,.0f}, {(now_d["close"] / now_d["dma"] - 1) * 100:+.1f}%) — '
               f'{"next month starts invested if it stays there" if now_d["ok"] else "next month starts in cash if it stays there"}'
               if now_d else "NIFTY history unavailable")
    switch = (f'<div class="panel mkt {"up" if dm.get("month_ok") else "dn"}" style="margin:0 0 14px">'
              f'<b>200-DMA switch (optional):</b> the filtered version holds this portfolio only in months that start with NIFTY '
              f'above its 200-day average, and cash otherwise. {sw_state}<div class="sm" style="margin-top:4px">{now_txt}. '
              f'Since {e(mon(since))}: always invested {pct(cum.get("portfolio"))} · with the switch {pct(cum.get("filt"))}. '
              f'In the 5-year backtest the switch cut the worst drawdown from −32% to −18% but gave up about 13 points a year.</div></div>')
    leaving = set(v["next_out"])
    hold = "".join(
        f'<tr data-sym="{e(r["sym"])}" data-mtd="{r["mtd"] if r["mtd"] is not None else -9}" data-score="{r["score"]}">'
        f'<td class="r mu">{r["rank"]}</td><td>{_tv(r["sym"])}</td><td class="mu hide-md">{e(sectors.get(r["sym"], "—"))}</td>'
        f'<td class="r">{_pct(r["score"] * 100)}</td><td class="r">{_fmt_price(r["entry"])}</td>'
        f'<td class="r">{_fmt_price(r["now"])}</td><td class="r">{pct(r["mtd"])}</td>'
        f'<td>{_gc_tag(state.get(r["sym"], {}), short=True)}</td>'
        f'<td>{_tag("LEAVES", "dn") if r["sym"] in leaving else _tag("STAYS", "mute")}</td></tr>'
        for r in v["rows"])
    nxt_in = set(v["next_in"])
    ranking = "".join(
        f'<tr data-sym="{e(sym)}"><td class="r mu">{k}</td><td>{_tv(sym)}{" " + _tag("NEW", "ok") if sym in nxt_in else ""}</td>'
        f'<td class="mu hide-md">{e(sectors.get(sym, "—"))}</td><td class="r">{_pct(sc * 100)}</td>'
        f'<td>{_gc_tag(state.get(sym, {}), short=True)}</td></tr>'
        for k, (sym, sc) in enumerate(v["ranking"][:30], 1))
    hist = "".join(
        f'<tr><td>{e(mon(h["month"]))}</td><td class="r">{pct(h["net"])}</td>'
        f'<td class="r">{pct(h["bench"].get("NIFTY 500", h["bench"].get("NIFTY 200")))}</td><td class="r">{pct(h["bench"].get("Momentum ETF"))}</td>'
        f'<td class="r">{pct(h.get("ew"))}</td>'
        f'<td class="r">{pct(h["net"] if h.get("dma_ok") is not False else 0.0)}{"" if h.get("dma_ok") is not False else " <span class=sm>cash</span>"}</td>'
        f'<td class="r">{h["turnover"] * 100:.0f}%</td></tr>' for h in reversed(v["history"]))
    chips = lambda xs, kind: " ".join(f'<span class="tag {kind}">{e(x)}</span>' for x in xs) or '<span class="fa">none</span>'  # noqa: E731

    def tbl(head, rows, empty):
        return (f'<div class="panel tw"><table><thead><tr>{head}</tr></thead><tbody>'
                f'{rows or f"<tr><td colspan=9 class=empty>{empty}</td></tr>"}</tbody></table></div>')

    return f"""<div class="sh"><h2>Momentum portfolio — paper tracking</h2><span class="meta">top {MOM_TOP} by 12-1 momentum · equal weight · rebalanced monthly</span></div>
<div class="kpis">{kpis}</div>
{switch}
<section><div class="sh"><h2>Holdings — {e(mon(v["month"]))}</h2><span class="meta">bought at the open on {e(fmt_day(v["start"]))} · turnover {v["turnover"] * 100:.0f}% · costs included</span></div>
{tbl('<th class="r">#</th><th>Stock</th><th class="hide-md">Sector</th><th class="r">12-1 momentum</th><th class="r">Entry</th><th class="r">Now</th><th class="r">Month to date</th><th>Daily trend</th><th>Next month</th>', hold, "")}</section>
{_momentum_orders_html(v, state, load_trading_config()["momentum"])}
<div class="grid2"><section><div class="sh"><h2>Next month — {e(mon(v["next_month"]))}</h2><span class="meta">ranking ends a month back, so this list is already fixed</span></div>
<div class="panel" style="padding:14px 16px;font-size:13px;line-height:2"><b>Coming in:</b> {chips(v["next_in"], "up")}<br>
<b>Going out:</b> {chips(v["next_out"], "dn")}</div>
<div style="margin-top:12px">{tbl('<th class="r">#</th><th>Stock</th><th class="hide-md">Sector</th><th class="r">12-1 momentum</th><th>Daily trend</th>', ranking, "")}</div></section>
<section><div class="sh"><h2>Month by month</h2><span class="meta">paper results after costs</span></div>
{tbl('<th>Month</th><th class="r">Portfolio</th><th class="r">NIFTY 500</th><th class="r">Momentum ETF</th><th class="r">Equal weight</th><th class="r" title="Cash in months that started with NIFTY below its 200-day average">With 200-DMA switch</th><th class="r">Turnover</th>', hist, "First month in progress — results appear here as each month closes.")}</section></div>
<details class="note below"><summary>Rules and caveats</summary><b>Rules</b> (same as momentum_backtest.py): at each month-end, rank the stocks by their return over the past
12 months skipping the latest month; hold the top {MOM_TOP} in equal weight from the next month's first open; charge delivery costs
(~{MOM_COST:.2f}% per round trip) on every stock swapped. Universe: the Nifty 500 (October 2026 was formed from the earlier
150-stock list). Benchmarks: NIFTY 500, a listed Nifty500 Momentum 50 ETF (NSE's real momentum index, after fund costs) and an
equal-weight portfolio of all the stocks. <b>Read with care:</b> the historical backtests (momentum_report.md,
momentum_report_n500.md) are inflated by survivorship bias — over Aug 2022 – Sep 2026 a real Nifty200 Momentum 30 ETF beat the
Nifty 200 by about 2.7 points a year, against ~19–23 in the backtests. This tab is a forward paper record from {e(mon(since))}, so it carries no such bias.
Paper tracking only — not a recommendation; speak to a SEBI-registered adviser before investing.</details>"""


def _inr(v, sign=False, dec=0):
    """Rupees with Indian digit grouping: ₹2,00,000 / −₹1,234."""
    if v is None:
        return '<span class="fa">—</span>'
    neg = v < 0
    s = f"{abs(v):.{dec}f}"
    whole, _, frac = s.partition(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        head = ",".join([head[max(i - 2, 0):i] for i in range(len(head), 0, -2)][::-1])
        whole = f"{head},{tail}"
    txt = f"₹{whole}{'.' + frac if frac else ''}"
    if sign:
        cls = "up" if v > 0 else ("dn" if neg else "mu")
        return f'<span class="{cls}">{"−" if neg else ("+" if v > 0 else "")}{txt}</span>'
    return f"−{txt}" if neg else txt


def _spark(values, w=1000, h=160):
    """Inline SVG line of a running total (e.g. cumulative paper P&L)."""
    if len(values) < 2:
        return '<div class="empty">The curve appears after two closed trades.</div>'
    lo, hi = min(0, *values), max(0, *values)
    X = lambda i: 6 + i * (w - 12) / (len(values) - 1)  # noqa: E731
    Y = lambda v: h - 6 - (v - lo) * (h - 12) / ((hi - lo) or 1)  # noqa: E731
    pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(values))
    col = "var(--up)" if values[-1] >= 0 else "var(--dn)"
    return (f'<svg class="spark" viewBox="0 0 {w} {h}" preserveAspectRatio="none">'
            f'<line x1="0" x2="{w}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" stroke="var(--line)" stroke-dasharray="4 4" vector-effect="non-scaling-stroke"/>'
            f'<polyline fill="none" stroke="{col}" stroke-width="2" vector-effect="non-scaling-stroke" points="{pts}"/></svg>')


CONFIG_EDIT_URL = "https://github.com/JayMehta-gif/nifty150-live-signals/edit/main/trading_config.json"


def _paper_stats(state, key, cfg):
    p = state.get(key) or {}
    trades = p.get("trades", [])
    closed = [t for t in trades if t["status"] == "closed"]
    opened = [t for t in trades if t["status"] == "open"]
    unreal = 0.0
    for t in opened:
        now = _current_price(state, t["sym"])
        unreal += ((now - t["entry"]) * t["qty"] * (1 if t["dir"] == "buy" else -1)) if now else 0.0
    realised = sum(t["pnl"] for t in closed)
    return {"n": len(closed), "open": len(opened), "realised": realised, "unreal": unreal,
            "equity": cfg["capital"] + realised + unreal,
            "win": (sum(t["pnl"] > 0 for t in closed) / len(closed) * 100) if closed else None,
            "avg": (sum(t["pnl_pct"] for t in closed) / len(closed)) if closed else None, "since": p.get("since")}


PAPER_BOOKS = ((PAPER_KEY, "A", "All confirmations", "intraday: every double confirmation that passes the universe, window and liquidity rules"),
               (PAPER_MKT_KEY, "B", "With the market", "intraday: the same, but buys only when NIFTY is above its 20-day EMA and sells only when below"),
               (PAPER_POS_KEY, "C", "Positional breakouts", "Chartink short-term breakouts: buy at the next open, sell after 20 sessions"))


def _paper_tab_html(state, cfg, pcfg=None):
    """Paper trades tab: two books side by side (with / without the market filter)."""
    e = html_lib.escape
    up = market_up(state)
    since = min([x for x in ((state.get(k) or {}).get("since") for k, *_ in PAPER_BOOKS) if x] or [""])
    rules = [f"{_inr(cfg['per_trade'])} a trade (whole shares)", f"+{cfg['target_pct']:g}% target", f"−{cfg['stop_pct']:g}% stop",
             f"entries {cfg['window'][0]}–{cfg['window'][1]}", "closes by 3:15 PM", f"over ₹{cfg.get('min_traded_cr', 0):g} cr traded a day",
             f"max {cfg['max_open']} open", f"max {cfg['max_trades_per_day']} a day",
             f"stop for the day at −{cfg['daily_loss_limit_pct']:g}%", f"{cfg['cash_buffer_pct']:g}% cash kept", f"{cfg['cost_pct']:g}% costs a trade"]
    comp = ""
    pcfg = pcfg or CONFIG_DEFAULTS["positional"]
    book_cfg = lambda k: pcfg if k == PAPER_POS_KEY else cfg  # noqa: E731
    for key, bid, title, desc in PAPER_BOOKS:
        st = _paper_stats(state, key, book_cfg(key))
        win = "—" if st["win"] is None else f'{st["win"]:.0f}%'
        comp += (f'<tr><td><span class="tag ok">{bid}</span> <b>{e(title)}</b><div class="sm hide-sm">{e(desc)}</div></td>'
                 f'<td class="r">{st["n"]}</td><td class="r">{win}</td>'
                 f'<td class="r">{_pct(st["avg"])}</td><td class="r hide-sm">{_inr(st["realised"], sign=True)}</td><td class="r hide-md">{st["open"]}</td>'
                 f'<td class="r"><b>{_inr(st["equity"])}</b></td></tr>')
    books = "".join(f'<div class="book" data-book="{bid}"{"" if bid == "A" else " hidden"}>{_paper_view_html(state, book_cfg(key), key)}</div>'
                    for key, bid, *_ in PAPER_BOOKS)
    mk = ("unknown" if up is None else ("NIFTY is <b class=up>above</b> its 20-day EMA → book B takes buys only" if up
                                        else "NIFTY is <b class=dn>below</b> its 20-day EMA → book B takes sells only"))
    return f"""<div class="sh"><h2>Paper trades</h2><span class="meta">forward test since {e(fmt_day(since)) if since else "the next scan"} · nothing is really bought or sold</span></div>
<div class="panel rules"><b>Books A and B</b> trade double confirmations (SuperTrend + ADX DI) on liquid Nifty 100 stocks intraday;
<b>book C</b> holds Chartink's short-term breakouts for {pcfg["hold_days"] if pcfg else 20} sessions (₹{(pcfg or CONFIG_DEFAULTS["positional"])["per_trade"]:,} a position, max {(pcfg or CONFIG_DEFAULTS["positional"])["max_open"]} open, {(pcfg or CONFIG_DEFAULTS["positional"])["cost_pct"]:g}% delivery costs). Intraday rules:
<div class="chips">{"".join(f'<span class="chip">{e(r)}</span>' for r in rules)}</div>
<div class="sm" style="margin-top:6px">Today: {mk}. Change the rules in <a class="tv" href="{CONFIG_EDIT_URL}" target="_blank" rel="noopener">trading_config.json</a>.
On 57 past sessions the market filter lifted these trades from about 0% to +0.14–0.26% each — this tab checks whether that holds going forward.</div></div>
<section style="margin-top:14px"><div class="sh"><h2>Books compared</h2><span class="meta">₹2 lakh each · after costs</span></div>
<div class="panel tw"><table><thead><tr><th>Book</th><th class="r">Closed</th><th class="r">Win rate</th><th class="r">Avg / trade</th>
<th class="r hide-sm">Realised</th><th class="r hide-md">Open</th><th class="r">Equity</th></tr></thead><tbody>{comp}</tbody></table></div></section>
<div class="tb"><div class="seg" id="f-book"><button class="on" data-f="A">A · all</button><button data-f="B">B · with market</button><button data-f="C">C · positional</button></div></div>
{books}"""


def _paper_view_html(state, cfg, key=PAPER_KEY):
    """One paper book: KPIs, running P&L, exits, positions, trades, risk-gate blocks."""
    e = html_lib.escape
    p = state.get(key) or {}
    trades = p.get("trades", [])
    cap = cfg["capital"]
    closed = [t for t in trades if t["status"] == "closed"]
    opened = [t for t in trades if t["status"] == "open"]
    realised = sum(t["pnl"] for t in closed)

    def unreal(t):
        now = _current_price(state, t["sym"])
        return ((now - t["entry"]) * t["qty"] * (1 if t["dir"] == "buy" else -1)) if now else 0.0
    unrealised = sum(unreal(t) for t in opened)
    equity = cap + realised + unrealised
    wins = [t for t in closed if t["pnl"] > 0]
    day = (state.get(SCAN_META_KEY) or {}).get("time", "")[:10]
    today_n = sum(1 for t in trades if t["day"] == day)
    blocked = p.get("skipped", [])
    blocked_today = sum(1 for b in blocked if b["time"][:10] == day)
    since = p.get("since")
    kpis = (
        f'<div class="panel kpi"><div class="k">Paper equity</div><div class="v">{_inr(equity)}</div>'
        f'<div class="s">{_pct((equity / cap - 1) * 100)} on {_inr(cap)} capital</div></div>'
        f'<div class="panel kpi"><div class="k">Realised P&amp;L</div><div class="v">{_inr(realised, sign=True)}</div>'
        f'<div class="s">{len(closed)} closed trades · after costs</div></div>'
        f'<div class="panel kpi"><div class="k">Win rate</div><div class="v">{(len(wins) / len(closed) * 100 if closed else 0):.0f}%</div>'
        f'<div class="s">avg {_pct(sum(t["pnl_pct"] for t in closed) / len(closed)) if closed else "—"} per trade</div></div>'
        f'<div class="panel kpi"><div class="k">Open now</div><div class="v">{len(opened)}<span class="mu" style="font-size:14px"> / {cfg["max_open"]}</span></div>'
        f'<div class="s">unrealised {_inr(unrealised, sign=True)}</div></div>'
        f'<div class="panel kpi"><div class="k">Today</div><div class="v">{today_n}<span class="mu" style="font-size:14px"> / {cfg["max_trades_per_day"]}</span></div>'
        f'<div class="s">{blocked_today} blocked by the risk rules</div></div>')
    open_rows = "".join(
        f'<tr><td>{_tv(t["sym"])}</td><td>{_tag("BUY" if t["dir"] == "buy" else "SELL")}</td>'
        f'<td class="mu">{e(fmt_time(t["bar"]))}</td><td class="r">{t["qty"]}</td><td class="r">{_fmt_price(t["entry"])}</td>'
        f'<td class="r up">{_fmt_price(t.get("target"))}</td><td class="r dn">{_fmt_price(t.get("stop"))}</td>'
        f'<td class="r">{_fmt_price(_current_price(state, t["sym"]))}</td><td class="r">{_inr(unreal(t), sign=True)}</td></tr>'
        for t in sorted(opened, key=lambda x: x["bar"], reverse=True))
    reason_tag = {"target": ("TARGET", "up"), "stop": ("STOP", "dn"), "flip": ("FLIP", "mute"), "square-off": ("3:15 CLOSE", "mute"),
                  "time": (f"{cfg.get('hold_days', 20)} DAYS", "mute")}
    closed_rows = "".join(
        f'<tr><td class="mu">{e(fmt_day(t["day"]))}</td><td>{_tv(t["sym"])}</td><td>{_tag("BUY" if t["dir"] == "buy" else "SELL")}</td>'
        f'<td class="r">{t["qty"]}</td><td class="r">{_fmt_price(t["entry"])} <span class="sm">{e(fmt_time(t["bar"]))}</span></td>'
        f'<td class="r">{_fmt_price(t["exit"])} <span class="sm">{e(fmt_time(t["exit_bar"]))}</span></td>'
        f'<td>{_tag(*reason_tag.get(t["reason"], (t["reason"].upper(), "mute")))}</td>'
        f'<td class="r">{_inr(t["pnl"], sign=True)}</td><td class="r">{_pct(t["pnl_pct"])}</td></tr>'
        for t in sorted(closed, key=lambda x: x["exit_bar"], reverse=True)[:150])
    by_reason = {}
    for t in closed:
        by_reason.setdefault(t["reason"], []).append(t["pnl"])
    reason_chips = " ".join(
        f'<span class="chip">{_tag(*reason_tag.get(r, (r.upper(), "mute")))} {len(v)} · {_inr(sum(v), sign=True)}</span>'
        for r, v in sorted(by_reason.items(), key=lambda kv: -len(kv[1]))) or '<span class="fa">No closed trades yet.</span>'
    block_rows = "".join(
        f'<tr><td class="mu">{e(fmt_stamp(b["time"]))}</td><td>{_tv(b["sym"])}</td><td>{_tag("BUY" if b["dir"] == "buy" else "SELL")}</td>'
        f'<td class="r">{_fmt_price(b["price"])}</td><td>{e(b["reason"])}</td></tr>' for b in blocked[::-1][:40])
    curve, run = [], 0.0
    for t in sorted(closed, key=lambda x: x["exit_bar"]):
        run += t["pnl"]
        curve.append(run)

    def tbl(head, rows, empty):
        return (f'<div class="panel tw"><table><thead><tr>{head}</tr></thead><tbody>'
                f'{rows or f"<tr><td colspan=10 class=empty>{empty}</td></tr>"}</tbody></table></div>')
    return f"""<div class="kpis k5" style="margin-top:14px">{kpis}</div>
<div class="grid2"><section><div class="sh"><h2>Running P&amp;L</h2><span class="meta">closed trades, after costs</span></div>
<div class="panel" style="padding:12px 14px">{_spark(curve)}</div></section>
<section><div class="sh"><h2>How trades ended</h2><span class="meta">count · P&amp;L</span></div>
<div class="panel" style="padding:14px 16px"><div class="chips">{reason_chips}</div></div></section></div>
<section style="margin-top:22px"><div class="sh"><h2>Open positions</h2><span class="meta">{len(opened)} open</span></div>
{tbl('<th>Stock</th><th>Side</th><th>Entered</th><th class="r">Qty</th><th class="r">Entry</th><th class="r">Target</th><th class="r">Stop</th><th class="r">Now</th><th class="r">P&amp;L</th>', open_rows, "No open paper positions.")}</section>
<section><div class="sh"><h2>Closed trades</h2><span class="meta">latest {min(len(closed), 150)} of {len(closed)}</span></div>
{tbl('<th>Day</th><th>Stock</th><th>Side</th><th class="r">Qty</th><th class="r">Entry</th><th class="r">Exit</th><th>Why</th><th class="r">P&amp;L</th><th class="r">%</th>', closed_rows, "No closed paper trades yet — the first ones appear after the next double confirmation.")}</section>
<details class="more"><summary>Blocked by the risk rules <span class="mu">{len(blocked)}</span></summary>
<div style="margin-top:12px">{tbl('<th>When</th><th>Stock</th><th>Side</th><th class="r">Price</th><th>Reason</th>', block_rows, "Nothing blocked yet.")}</div></details>"""


def _momentum_orders_html(view, state, cfg):
    """Momentum tab: whole-share orders for the user's budget."""
    try:
        o = momentum_orders(view, state, cfg)
    except Exception as ex:  # noqa: BLE001
        return f'<div class="panel empty">Orders unavailable ({html_lib.escape(str(ex))}).</div>'
    mon = lambda m: pd.Period(m, "M").strftime("%b %Y")  # noqa: E731
    start_rows = "".join(
        f'<tr><td>{_tv(r["sym"])}</td><td class="r">{_fmt_price(r["price"])}</td><td class="r"><b>{r["qty"]}</b></td><td class="r">{_inr(r["amount"])}</td></tr>'
        for r in o["start"])
    invested = sum(r["amount"] for r in o["start"])

    def order_rows(rows, side):
        return "".join(
            f'<tr><td>{_tag(side, "dn" if side == "SELL" else "up")}</td><td>{_tv(r["sym"])}</td><td class="r"><b>{r["qty"]}</b></td>'
            f'<td class="r">{_fmt_price(r["price"])}</td><td class="r">{_inr(r["amount"])}</td><td class="mu">{html_lib.escape(r["why"])}</td></tr>'
            for r in rows)
    reb = order_rows(o["sells"], "SELL") + order_rows(o["buys"], "BUY")
    return f"""<div class="grid2" style="margin-bottom:22px"><section><div class="sh"><h2>Start now with {_inr(cfg['budget'])}</h2>
<span class="meta">{mon(view["month"])} portfolio at today's prices · whole shares</span></div>
<div class="panel tw"><table><thead><tr><th>Stock</th><th class="r">Price</th><th class="r">Shares</th><th class="r">Amount</th></tr></thead>
<tbody>{start_rows}</tbody><tfoot><tr><td colspan="3">Invested · cash left</td><td class="r"><b>{_inr(invested)}</b> · {_inr(cfg['budget'] - invested)}</td></tr></tfoot></table></div></section>
<section><div class="sh"><h2>Next rebalance — {mon(view["next_month"])}</h2><span class="meta">if you hold this month's list · sells first</span></div>
<div class="panel tw"><table><thead><tr><th>Order</th><th>Stock</th><th class="r">Shares</th><th class="r">Price now</th><th class="r">Amount</th><th>Why</th></tr></thead>
<tbody>{reb or '<tr><td colspan="6" class="empty">No trades needed — every stock stays and none drifted past the band.</td></tr>'}</tbody></table></div>
<p class="note below">Placed at the first open of {mon(view["next_month"])}; share counts use today's prices, so check them that morning.
Stocks that stay are only resized if they drift more than {cfg['band_pct']:g} points; orders under {_inr(cfg['min_order'])} are skipped.
Budget, cash buffer ({cfg['cash_buffer_pct']:g}%) and per-stock cap ({cfg['max_position_pct']:g}%) are set in
<a class="tv" href="{CONFIG_EDIT_URL}" target="_blank" rel="noopener">trading_config.json</a>. Nothing is ever placed for you.</p></section></div>"""


def _alerts_html(state, cfg):
    """Live tab: the user's price alerts and whether each has rung."""
    e = html_lib.escape
    rang = state.get(ALERTS_KEY) or {}
    rows = []
    for a in cfg["alerts"]:
        sym = a["symbol"].strip().upper()
        info = state.get(sym) or state.get(INDEX_STATE_PREFIX + sym) or {}
        kind = next((k for k in ("above", "below", "stop", "pct") if k in a), "?")
        rule = (f'moves {float(a["pct"]):g}% {a.get("direction", "either way") if a.get("direction") in ("up", "down") else "either way"}'
                if kind == "pct" else f'{kind} {float(a[kind]):,.2f}')
        rec = rang.get(_alert_id(a))
        status = (f'<span class="tag ok">rang {e(fmt_stamp(rec["time"]))}</span>' if rec
                  else ('<span class="tag mute">unknown symbol</span>' if not info else '<span class="tag mute">waiting</span>'))
        rows.append(f'<tr><td>{_tv(sym)}</td><td>{e(rule)}</td><td class="r">{_fmt_price(info.get("ltp") or info.get("last_close"))}</td>'
                    f'<td class="r">{_pct(info.get("day_chg_pct"))}</td><td>{status}</td><td class="mu">{e(a.get("note", ""))}</td></tr>')
    body = "".join(rows) or (f'<tr><td colspan="6" class="empty">No price alerts yet. Add rules such as '
                             f'<code>{{"symbol": "RELIANCE", "above": 1500}}</code> to the <code>alerts</code> list in '
                             f'<a class="tv" href="{CONFIG_EDIT_URL}" target="_blank" rel="noopener">trading_config.json</a> — '
                             f'each rings once on Telegram.</td></tr>')
    return (f'<section><div class="sh"><h2>Your price alerts</h2><span class="meta">{len(cfg["alerts"])} rules · '
            f'<a class="tv" href="{CONFIG_EDIT_URL}" target="_blank" rel="noopener">edit</a></span></div>'
            f'<div class="panel tw"><table><thead><tr><th>Stock</th><th>Rule</th><th class="r">Now</th><th class="r">Day</th>'
            f'<th>Status</th><th>Note</th></tr></thead><tbody>{body}</tbody></table></div></section>')


# ─── money flow (the "Market Pulse" view): where today's money went ─────────
SECTOR_SHORT = {"Financial Services": "Financials", "Capital Goods": "Cap goods", "Healthcare": "Healthcare",
                "Automobile and Auto Components": "Auto", "Fast Moving Consumer Goods": "FMCG", "Chemicals": "Chemicals",
                "Information Technology": "IT", "Consumer Services": "Consumer svcs", "Metals & Mining": "Metals",
                "Power": "Power", "Oil Gas & Consumable Fuels": "Oil & gas", "Consumer Durables": "Durables",
                "Services": "Services", "Realty": "Realty", "Construction": "Construction",
                "Construction Materials": "Cement", "Telecommunication": "Telecom", "Textiles": "Textiles",
                "Media Entertainment & Publication": "Media", "Diversified": "Diversified"}


def money_flow(state, stocks, sectors):
    """Estimated money flow for the latest session from each stock's 15-min
    candles: every candle's traded value (close × volume) is split into buying
    and selling by where it closed in its high–low range (the Chaikin money-flow
    multiplier: +1 at the high, −1 at the low). Not real order data — an estimate
    from price and volume, like any 'money flow' screen."""
    cache = load_bars_cache()
    day = None
    for sym in stocks:
        b = cache.get(f"{sym}.NS")
        if b is not None and len(b):
            d = b.index[-1].date()
            day = d if day is None or d > day else day
    if day is None:
        return None
    rows = []
    for sym, info in stocks.items():
        b = cache.get(f"{sym}.NS")
        if b is None or not len(b) or b.index[-1].date() != day:
            continue
        t = b[b.index.date == day]
        rng = (t["high"] - t["low"]).replace(0, np.nan)
        mult = (((t["close"] - t["low"]) - (t["high"] - t["close"])) / rng).fillna(0.0)
        val = t["close"] * t["volume"] / 1e7                      # ₹ crore per candle
        inflow, outflow = float((val * mult.clip(lower=0)).sum()), float((val * (-mult).clip(lower=0)).sum())
        tv20 = info.get("tv20")
        turnover = float(val.sum())
        rows.append({"sym": sym, "sec": SECTOR_SHORT.get(sectors.get(sym, ""), sectors.get(sym) or "Other"),
                     "in": round(inflow, 1), "out": round(outflow, 1), "net": round(inflow - outflow, 1),
                     "chg": info.get("day_chg_pct"), "px": _current_price(state, sym),
                     "surge": round(turnover / tv20, 2) if tv20 else None})
    if not rows:
        return None
    sec = {}
    for r in rows:
        g = sec.setdefault(r["sec"], {"sec": r["sec"], "in": 0.0, "out": 0.0, "n": 0})
        g["in"] += r["in"]; g["out"] += r["out"]; g["n"] += 1
    secs = sorted(({**g, "in": round(g["in"], 1), "out": round(g["out"], 1), "net": round(g["in"] - g["out"], 1)}
                   for g in sec.values()), key=lambda g: -g["net"])
    tin, tout = sum(r["in"] for r in rows), sum(r["out"] for r in rows)
    adv = sum(1 for r in rows if (r["chg"] or 0) > 0)
    dec = sum(1 for r in rows if (r["chg"] or 0) < 0)
    nifty = (state.get(INDEX_STATE_PREFIX + "NIFTY 50") or {}).get("day_chg_pct") or 0.0
    # mood 0–100: half breadth, a third net-flow share, the rest NIFTY's move (±1.5% = full swing)
    mood = 50 + 25 * ((adv - dec) / max(adv + dec, 1)) + 15 * ((tin - tout) / max(tin + tout, 1)) \
        + 10 * max(-1.0, min(1.0, nifty / 1.5))
    mood = int(round(max(0, min(100, mood))))
    word = "Strong" if mood >= 65 else "Constructive" if mood >= 52 else "Cautious" if mood >= 38 else "Weak"
    losers = [g["sec"] for g in secs[::-1] if g["net"] < 0][:2]
    gainers = [g["sec"] for g in secs if g["net"] > 0][:2]
    net = tin - tout
    if losers and gainers:
        head = f"Money left {' and '.join(losers)} and moved into {' and '.join(gainers)}."
    elif gainers:
        head = f"Money flowed into {' and '.join(gainers)}."
    elif losers:
        head = f"Money left {' and '.join(losers)}."
    else:
        head = "Money flow was flat."
    top_in = sorted((r for r in rows if r["net"] > 0), key=lambda r: -r["net"])[:8]
    top_out = sorted((r for r in rows if r["net"] < 0), key=lambda r: r["net"])[:8]
    movers_up = sorted((r for r in rows if (r["chg"] or 0) > 0), key=lambda r: -(r["chg"] or 0))[:6]
    movers_dn = sorted((r for r in rows if (r["chg"] or 0) < 0), key=lambda r: (r["chg"] or 0))[:6]
    return {"day": str(day), "in": round(tin), "out": round(tout), "net": round(net), "adv": adv, "dec": dec,
            "unch": len(rows) - adv - dec, "n": len(rows), "mood": mood, "word": word,
            "head": f"{head} Net flow {'+' if net >= 0 else '−'}₹{abs(net):,.0f} cr.",
            "secs": secs, "top_in": top_in, "top_out": top_out, "movers_up": movers_up, "movers_dn": movers_dn}


def _moneyflow_view_html(state, mf):
    e = html_lib.escape
    if not mf:
        return '<div class="panel empty">Money flow appears after the first scan with 15-minute data.</div>'
    ix = {n: state.get(INDEX_STATE_PREFIX + n) or {} for n in ("NIFTY 50", "BANK NIFTY")}
    tiles = "".join(
        f'<div class="mf-tile"><div class="k">{e(n)}</div><div class="v">{_fmt_price(_current_price(state, n))}</div>'
        f'<div class="s">{_pct(i.get("day_chg_pct"))}</div></div>' for n, i in ix.items())
    net_cls = "up" if mf["net"] >= 0 else "dn"
    return f"""<div class="panel mf-hero"><div class="mf-hero-l"><div class="eyebrow">MONEY FLOW · {e(fmt_day(mf["day"]))}</div>
<h2 class="mf-head">{e(mf["head"])}</h2>
<div class="sm">Estimated from price × volume on 15-minute candles across {mf["n"]} stocks — not actual order data.</div></div>
<div class="mf-tiles"><div class="mf-tile"><div class="k">Mood</div><div class="v">{mf["mood"]}<span class="mu" style="font-size:13px">/100</span></div>
<div class="s">{e(mf["word"])}</div></div>{tiles}</div></div>
<div class="kpis" style="margin-top:14px">
<div class="panel kpi"><div class="k">Inflow</div><div class="v up">{_inr(mf["in"])} cr</div><div class="s">buying pressure</div></div>
<div class="panel kpi"><div class="k">Outflow</div><div class="v dn">{_inr(mf["out"])} cr</div><div class="s">selling pressure</div></div>
<div class="panel kpi"><div class="k">Net flow</div><div class="v {net_cls}">{"+" if mf["net"] >= 0 else "−"}{_inr(abs(mf["net"]))} cr</div>
<div class="split"><b style="width:{mf["in"] / max(mf["in"] + mf["out"], 1) * 100:.1f}%"></b><i style="width:{mf["out"] / max(mf["in"] + mf["out"], 1) * 100:.1f}%"></i></div></div>
<div class="panel kpi"><div class="k">Breadth</div><div class="v">{mf["adv"]} : {mf["dec"]}</div><div class="s">advancers : decliners · {mf["unch"]} unchanged</div>
<div class="split"><b style="width:{mf["adv"] / max(mf["adv"] + mf["dec"], 1) * 100:.1f}%"></b><i style="width:{mf["dec"] / max(mf["adv"] + mf["dec"], 1) * 100:.1f}%"></i></div></div></div>
<section><div class="sh"><h2>Where the money went</h2><span class="meta">thickness = ₹ flow · dot speed = volume vs its 20-day average · glow = volume surge (2×+)</span></div>
<div class="panel mf-panel"><div id="mf-sankey"></div></div></section>
<section><div class="sh"><h2>Fastest movers</h2><span class="meta">bubble size = ₹ flow</span></div>
<div class="grid2"><div class="panel mf-bubbles" id="mf-up"></div><div class="panel mf-bubbles" id="mf-dn"></div></div></section>
<details class="note below"><summary>How this is worked out</summary>Each 15-minute candle's traded value (close × volume)
is counted as buying when the candle closes near its high and as selling when it closes near its low, in proportion
(the Chaikin money-flow multiplier). Summed over the day this gives each stock's inflow and outflow; sectors are NSE's
industry groups. Mood blends breadth (half), the net-flow share (a third) and NIFTY's move. It describes what happened
today — it is not a forecast or a trade signal.</details>"""


def write_dashboard(state):
    """Render dashboard.html from the state file — a static page with four tabs:
    Live (indices, today's confirmations and signals), Past signals (day-wise
    replay of the last HISTORY_DAYS sessions), Accuracy (win rate, median bars
    and median move per signal type over the archive) and Stocks."""
    e = html_lib.escape
    meta = state.get(SCAN_META_KEY, {})
    scan_time = meta.get("time")
    universe = meta.get("universe") or NIFTY150
    stocks = {s: state[s] for s in universe if s in state}
    log = state.get(SIGNAL_LOG_KEY, [])
    archive = [h for h in state.get(ARCHIVE_KEY, []) if not h["strategy"].startswith("EMA_")]
    tcfg = load_trading_config()
    n_paper_open = sum(1 for t in (state.get(PAPER_KEY) or {}).get("trades", []) if t["status"] == "open")
    n100 = meta.get("n100") or (sorted(pd.read_csv(NIFTY100_FALLBACK)["Symbol"].str.strip())
                                if NIFTY100_FALLBACK.exists() else [])

    def hhmm(sig):
        """Candle time (HH:MM) of a live signal, for the Focus time window."""
        return str(sig.get("bar") or sig["time"])[11:16]

    # ── index strip
    ix_html = []
    for name in INDEX_TICKERS:
        info = state.get(INDEX_STATE_PREFIX + name)
        if not info:
            continue
        dist = info.get("distance_pct")
        dist_txt = e(f"{dist:.2f}% to flip") if dist is not None else ""
        ix_html.append(
            f'<div class="panel ix {"up" if (info.get("day_chg_pct") or 0) > 0 else ("dn" if (info.get("day_chg_pct") or 0) < 0 else "")}">'
            f'<div class="nm" title="{e(name)}">{_tv(name, "")}</div>'
            f'<div class="px">{_fmt_price(info.get("ltp") or info.get("last_close"))}</div>'
            f'<div class="ft">{_pct(info.get("day_chg_pct"))}'
            f'<span class="sm">{dist_txt}</span></div>'
            f'<div class="tags">{_st_tag(info.get("st_trend"))}{_adx_tag(info.get("adx_cond"))}</div>'
            f'<div class="tags">{_gc_tag(info, short=True)}</div></div>')

    # ── live: today's signals + confirmations
    latest_day = log[-1]["time"][:10] if log else None
    today = [s for s in log if s["time"][:10] == latest_day][::-1]
    n_buy = sum(_direction(s["label"]) == "buy" for s in today)
    conf_today = find_confluence(log).get(latest_day, []) if latest_day else []
    st_long = sum(v.get("st_trend") == 1 for v in stocks.values())
    st_short = sum(v.get("st_trend") == -1 for v in stocks.values())
    adx_buy = sum((v.get("adx_cond") or 0) > 0 for v in stocks.values())
    adx_sell = sum((v.get("adx_cond") or 0) < 0 for v in stocks.values())

    def split(u, d):
        t = (u + d) or 1
        return f'<div class="split"><b style="width:{u / t * 100:.1f}%"></b><i style="width:{d / t * 100:.1f}%"></i></div>'

    def now_move(s):
        mv, _ = outcome({**s, "open": True}, _current_price(state, s["name"]))
        return mv

    n_golden = sum(v.get("gc") == 1 for v in stocks.values())
    n_death = sum(v.get("gc") == -1 for v in stocks.values())
    n_fresh = sum(1 for v in stocks.values() if v.get("gc") in (1, -1)
                  and v.get("gc_days") is not None and v["gc_days"] <= FRESH_CROSS_DAYS)  # 0 = crossed today
    kpis = (
        f'<div class="panel kpi"><div class="k">Signals {"today" if latest_day else ""}</div>'
        f'<div class="v">{len(today)}</div><div class="s"><span class="up">{n_buy} buy</span> · '
        f'<span class="dn">{len(today) - n_buy} sell</span></div>'
        f'{split(n_buy, len(today) - n_buy)}</div>'
        f'<div class="panel kpi"><div class="k">Double confirmations</div><div class="v">{len(conf_today)}</div>'
        f'<div class="s"><span class="up">{sum(c["dir"] == "buy" for c in conf_today)} buy</span> · '
        f'<span class="dn">{sum(c["dir"] == "sell" for c in conf_today)} sell</span></div></div>'
        f'<div class="panel kpi"><div class="k">SuperTrend</div><div class="v">{st_long}'
        f'<span class="mu" style="font-size:14px"> / {st_short}</span></div><div class="s">long / short</div>'
        f'{split(st_long, st_short)}</div>'
        f'<div class="panel kpi"><div class="k">Golden cross (daily)</div><div class="v">{n_golden}'
        f'<span class="mu" style="font-size:14px"> / {n_death}</span></div><div class="s">golden / death · '
        f'{n_fresh} crossed in the last {FRESH_CROSS_DAYS} sessions</div>{split(n_golden, n_death)}</div>'
        f'<div class="panel kpi"><div class="k">ADX DI</div><div class="v">{adx_buy}'
        f'<span class="mu" style="font-size:14px"> / {adx_sell}</span></div><div class="s">buy / sell state</div>'
        f'{split(adx_buy, adx_sell)}</div>')


    def excursion_cells(h):
        if not h:
            return '<td class="r"><span class="fa">—</span></td><td class="r hide-sm"><span class="fa">—</span></td>'
        return f'<td class="r">{_pct(h.get("mfe"))}</td><td class="r hide-sm">{_pct(h.get("mae"))}</td>'

    mup = market_up(state)

    def mkt_tag(direction):
        if mup is None:
            return '<span class="fa">—</span>'
        return ('<span class="tag ok" title="Trades with the market — NIFTY vs its 20-day EMA">✓ with</span>'
                if mup == (direction == "buy") else '<span class="tag mute" title="Against the market">against</span>')
    mkt_line = ("" if mup is None else
                f'<div class="mkt {"up" if mup else "dn"}"><b>Market:</b> NIFTY closed {"above" if mup else "below"} its 20-day EMA — '
                f'confirmations that {"buy" if mup else "sell"} trade with it. On 57 past sessions those did clearly better '
                f'(+0.14–0.26% a trade vs about 0%).</div>')
    conf_rows = "".join(
        f'<tr data-sym="{e(c["name"])}" data-t="{hhmm(c["st"] if c["st"]["time"] > c["adx"]["time"] else c["adx"])}"><td>{_tv(c["name"])}</td>'
        f'<td>{_tag("CONFIRMED " + c["dir"].upper())}</td><td>{mkt_tag(c["dir"])}</td>'
        f'<td>{_tag(c["st"]["label"])} <span class="mu">{e(fmt_time(c["st"]["time"]))}</span></td>'
        f'<td>{_tag(c["adx"]["label"])} <span class="mu">{e(fmt_time(c["adx"]["time"]))}</span></td>'
        f'<td class="r">{_fmt_price(c["price"])}</td><td class="r">{_fmt_price(_current_price(state, c["name"]))}</td>'
        f'<td class="r">{_pct(now_move({"label": c["dir"].upper(), "price": c["price"], "name": c["name"]}))}</td>'
        f'{excursion_cells(_match_replay(archive, c["name"], ("CONFIRMED",), c["dir"], latest_day))}</tr>'
        for c in conf_today)
    live_rows = "".join(
        f'<tr data-sym="{e(s["name"])}" data-dir="{_direction(s["label"])}" '
        f'data-t="{"12:00" if s["strategy"].startswith("EMA_") else hhmm(s)}" '
        f'{" class=fresh" if s["time"] == scan_time else ""}>'
        f'<td class="mu">{e(fmt_time(s["time"]))}</td><td>{_tv(s["name"])}</td><td>{_tag(s["label"])}</td>'
        f'<td class="mu hide-sm">{_strat_name(s["strategy"])}</td><td class="r">{_fmt_price(s["price"])}</td>'
        f'<td class="r">{_pct(now_move(s))}</td>'
        f'{excursion_cells(_match_replay(archive, s["name"], (s["strategy"],), _direction(s["label"]), s["time"][:10], s["time"]))}</tr>'
        for s in today)

    # ── daily EMA crosses (last DAILY_CROSS_DAYS sessions): one row per stock,
    # the latest cross of each EMA pair, newest first
    by_stock = {}
    for key, info in state.items():
        if not isinstance(info, dict) or not info.get("dx"):
            continue
        nm = info.get("name") or key
        for x in info["dx"]:
            by_stock.setdefault(nm, {}).setdefault(x["k"], []).append(x)

    def cross_cell(xs, now_px):
        if not xs:
            return '<td><span class="fa">—</span></td>'
        x = max(xs, key=lambda c: c["date"])
        mv = (now_px / x["px"] - 1) * 100 * x["d"] if now_px and x["px"] else None
        what = (("GOLDEN" if x["d"] == 1 else "DEATH") if x["k"] == "EMA_GOLDEN" else ("BUY" if x["d"] == 1 else "SELL"))
        forming = ' <span class="tag mute" title="Today’s candle is still open — final at 3:30 PM">forming</span>' if x["f"] else ""
        chop = (f' <span class="tag mute" title="Crossed {len(xs)} times in {DAILY_CROSS_DAYS} sessions — choppy, the latest is shown">'
                f'×{len(xs)}</span>' if len(xs) > 1 else "")
        return (f'<td>{_tag(what, "up" if x["d"] == 1 else "dn")}{forming}{chop}'
                f'<div class="sm">{e(fmt_day(x["date"]))} · at {_fmt_price(x["px"])} · {_pct(mv)}</div></td>')

    cross_list = []
    for nm, kinds in by_stock.items():
        latest = max(x["date"] for xs in kinds.values() for x in xs)
        now_px = _current_price(state, nm)
        info = state.get(nm) or state.get(INDEX_STATE_PREFIX + nm) or {}
        cross_list.append((latest, nm, (
            f'<tr data-sym="{e(nm)}" data-t="12:00"><td>{_tv(nm)}</td>'
            f'{cross_cell(kinds.get("EMA_EARLY"), now_px)}{cross_cell(kinds.get("EMA_GOLDEN"), now_px)}'
            f'<td class="r">{_fmt_price(now_px)}</td><td class="hide-sm">{_gc_tag(info, short=True)}</td></tr>')))
    cross_list.sort(key=lambda t: (t[0], t[1]), reverse=True)
    cross_rows = "".join(r for _, _, r in cross_list)

    # ── positional: Chartink "Short term breakouts" (daily), newest first
    stb_list = []
    for key, info in state.items():
        if not isinstance(info, dict) or not info.get("stb") or key.startswith("__"):
            continue
        now_px = _current_price(state, key)
        for x in info["stb"]:
            mv = (now_px / x["px"] - 1) * 100 if now_px and x["px"] else None
            forming = (' <span class="tag mute" title="Today’s candle is still open — final at 3:30 PM">forming</span>'
                       if x["f"] else "")
            over = (x["px"] / x["hi120"] - 1) * 100 if x.get("hi120") else None
            volx = f'{x["volx"]:.1f}×' if x.get("volx") else "—"
            if x.get("h52"):
                forming += ' <span class="tag ok" title="Closed at a 52-week high that day">52w high</span>'
            stb_list.append((x["date"], info.get("tv20") or 0, (
                f'<tr data-sym="{e(key)}" data-t="12:00"><td class="mu">{e(fmt_day(x["date"]))}</td><td>{_tv(key)}{forming}</td>'
                f'<td class="r">{_fmt_price(x["px"])}</td><td class="r">{_pct(over)}</td>'
                f'<td class="r">{volx}</td><td class="r">{_fmt_price(now_px)}</td><td class="r">{_pct(mv)}</td>'
                f'<td class="r hide-sm">{(info.get("tv20") or 0):,.0f}</td></tr>')))
    stb_list.sort(key=lambda t: (t[0], t[1]), reverse=True)
    stb_rows = "".join(r for _, _, r in stb_list)

    # 5-year record of the daily crosses, for the Accuracy tab (all stocks / Nifty 100)
    def cross_record(names):
        groups = {}
        for nm in names:
            info = state.get(nm) or state.get(INDEX_STATE_PREFIX + nm) or {}
            for kind, d, mv, held, still_open in info.get("dxs", []):
                groups.setdefault((kind, d), []).append((mv, held, still_open))
        out = []
        for kind, title in ((0, "EMA 50×100 — Early Cross"), (1, "EMA 50×200 — Golden / Death Cross")):
            out.append(f'<tr class="grp"><td colspan="7">{title} (hold until the opposite cross)</td></tr>')
            for d in (1, -1):
                g = groups.get((kind, d), [])
                closed = [m for m, _, o in g if not o]
                lbl = ("GOLDEN" if d == 1 else "DEATH") if kind else ("BUY" if d == 1 else "SELL")
                if not closed:
                    out.append(f'<tr><td>{_tag(lbl, "up" if d == 1 else "dn")}</td><td class="r" colspan="6"><span class="fa">—</span></td></tr>')
                    continue
                win = sum(m > 0 for m in closed) / len(closed) * 100
                srt = sorted(closed)
                medv = srt[len(srt) // 2] if len(srt) % 2 else (srt[len(srt) // 2 - 1] + srt[len(srt) // 2]) / 2
                held = sorted(h for _, h, o in g if not o)
                out.append(f'<tr><td>{_tag(lbl, "up" if d == 1 else "dn")}</td><td class="r">{len(g)}</td>'
                           f'<td class="r">{len(g) - len(closed)}</td>'
                           f'<td><div class="wr"><span style="min-width:38px">{win:.0f}%</span><span class="tr"><b class="{"lo" if win < 50 else ""}" style="width:{win:.0f}%"></b></span></div></td>'
                           f'<td class="r">{_pct(sum(closed) / len(closed))}</td><td class="r">{_pct(medv)}</td>'
                           f'<td class="r">{held[len(held) // 2]}</td></tr>')
        return "".join(out)
    rec_all = cross_record(list(stocks) + list(INDEX_TICKERS))
    rec_n100 = cross_record([n for n in n100 if n in stocks] + list(INDEX_TICKERS))

    # ── past signals (replayed, last HISTORY_DAYS sessions)
    days_all = sorted({h["time"][:10] for h in archive}, reverse=True)
    past_days = days_all[:HISTORY_DAYS]
    past = sorted((h for h in strategy_signals(archive) if h["time"][:10] in past_days),
                  key=lambda h: h["time"], reverse=True)
    conf_keys = {(h["time"][:10], h["name"]) for h in confirmed_trades(archive)}
    # The whole archive goes to the page once as compact JSON; Past signals and
    # Accuracy (overall or per stock/index) are drawn from it in the browser.
    # Row: [time, name#, label, strategy (0 ST / 1 ADX / 2 CONFIRMED), price,
    #       exit price, bars, open, max gain, max drawdown]
    strat_code = {"SuperTrend": 0, "ADX_DI": 1, "CONFIRMED": 2}
    names = sorted({h["name"] for h in archive})
    name_ix = {n: i for i, n in enumerate(names)}
    arch_rows = [[h["time"], name_ix[h["name"]], h["label"], strat_code[h["strategy"]], round(h["price"], 2),
                  round(h["exit_price"], 2) if h.get("exit_price") else None, h.get("bars"),
                  1 if h.get("open", True) else 0, h.get("mfe"), h.get("mae"),
                  h.get("hf") or [], h.get("ha") or [], int(bool(h.get("gh")))]
                 for h in sorted(archive, key=lambda x: x["time"])]
    prices = {name_ix[n]: _current_price(state, n) for n in names}
    # The archive and the 500-row stock table are the bulk of the page; both go in
    # gzip-compressed (base64) and are unpacked in the browser (DecompressionStream).
    def gz(text):
        return base64.b64encode(gzip.compress(text.encode("utf-8"), 9)).decode("ascii")

    mf = money_flow(state, stocks, meta.get("sectors", {}))
    data_js = ("const MF=" + json.dumps(mf, separators=(",", ":")) + ";const NAMES=" + json.dumps(names) + ";const ARCH_GZ=\"" + gz(json.dumps(arch_rows, separators=(",", ":"))) + "\""
               + ";const PX=" + json.dumps(prices, separators=(",", ":"))
               + ";const PDAYS=new Set(" + json.dumps(past_days) + ");const N100=new Set(" + json.dumps(n100 + list(INDEX_TICKERS))
               + ");const FOCUS_WIN=" + json.dumps([FOCUS_FROM, FOCUS_TO]) + ";const SIM_LEVELS="
               + json.dumps(list(SIM_LEVELS)) + ";const TVI=" + json.dumps(TV_INDEX)
               + ";").replace("</", "<\\/")
    per_day = {d: sum(1 for h in past if h["time"][:10] == d) for d in past_days}
    day_opts = "".join(f'<option value="{d}">{e(fmt_day(d))} · {per_day[d]} signals</option>' for d in past_days)
    if past_days:
        day_opts += f'<option value="">All {len(past_days)} days · {len(past)} signals</option>'
    past_counts = {}
    for h in past:
        past_counts[h["name"]] = past_counts.get(h["name"], 0) + 1

    def sym_options(cnt, all_label):
        ix = "".join(f'<option value="{e(n)}">{e(n)} · {cnt[n]}</option>' for n in INDEX_TICKERS if n in cnt)
        st = "".join(f'<option value="{e(n)}">{e(n)} · {cnt[n]}</option>' for n in sorted(cnt) if n not in INDEX_TICKERS)
        return (f'<option value="">{all_label} · {sum(cnt.values())}</option>'
                + (f'<optgroup label="Indices">{ix}</optgroup>' if ix else "")
                + (f'<optgroup label="Stocks">{st}</optgroup>' if st else ""))
    past_sym_opts = sym_options(past_counts, "All stocks &amp; indices")

    # ── accuracy: symbol picker (stats themselves are computed in the browser)
    span = (f"{fmt_day(days_all[-1])} – {fmt_day(days_all[0])} · {len(days_all)} sessions"
            if days_all else "no data yet")
    counts = {}
    for h in strategy_signals(archive):
        counts[h["name"]] = counts.get(h["name"], 0) + 1
    idx_opts = "".join(f'<option value="{e(n)}">{e(n)} · {counts[n]}</option>' for n in INDEX_TICKERS if n in counts)
    stk_opts = "".join(f'<option value="{e(n)}">{e(n)} · {counts[n]}</option>'
                       for n in sorted(counts) if n not in INDEX_TICKERS)
    sym_opts = (f'<option value="">All stocks &amp; indices · {sum(counts.values())}</option>'
                + (f'<optgroup label="Indices">{idx_opts}</optgroup>' if idx_opts else "")
                + (f'<optgroup label="Stocks">{stk_opts}</optgroup>' if stk_opts else ""))

    # ── stocks
    days_all_latest = max((h["time"][:10] for h in archive), default=None)
    last_sig = {}
    for h in sorted(strategy_signals(archive), key=lambda x: x["time"]):
        last_sig[h["name"]] = h
    for s in log:
        if s["name"] not in last_sig or s["time"] > last_sig[s["name"]]["time"]:
            last_sig[s["name"]] = s
    fresh = {s["name"] for s in log if s["time"] == scan_time}
    # "Setups": a double confirmation on the latest day, or a daily EMA cross in the last DAILY_CROSS_DAYS sessions
    sig_today = ({c["name"] for c in conf_today}
                 | {h["name"] for h in archive if h["strategy"] == "CONFIRMED" and h["time"][:10] == days_all_latest}
                 | {sym for sym, v in stocks.items() if v.get("dx")})
    sectors = meta.get("sectors", {})
    newest_bar = max((v.get("last_ts", "") for v in stocks.values()), default="")
    stale = {sym for sym, v in stocks.items() if v.get("last_ts", "") < newest_bar}
    stock_rows = []
    for sym in sorted(stocks, key=lambda x: (stocks[x].get("distance_pct") is None, stocks[x].get("distance_pct") or 0)):
        info = stocks[sym]
        st, adx, dist, chg = (info.get("st_trend"), info.get("adx_cond") or 0.0,
                              info.get("distance_pct"), info.get("day_chg_pct"))
        ls = last_sig.get(sym)
        dist_s = f"{dist:.2f}%" if dist is not None else "—"
        mv = outcome({**ls, "open": True}, info.get("last_close"))[0] if ls else None
        max_txt = (f' · max {ls["mfe"]:+.2f}% / {ls["mae"]:+.2f}%' if ls and ls.get("mfe") is not None else "")
        sector = sectors.get(sym, "—")
        stale_tag = (f' <span class="tag mute" title="Latest candle is {e(fmt_stamp(info.get("last_ts", "")))} — '
                     f'Yahoo hasn\'t published newer data for this stock">stale</span>' if sym in stale else "")
        stock_rows.append(
            f'<tr data-sym="{e(sym)}" data-sector="{e(sector)}" data-stale="{int(sym in stale)}" data-today="{int(sym in sig_today)}" '
            f'data-st="{st}" data-adx="{adx}" data-dist="{dist if dist is not None else 999}" '
            f'data-chg="{chg if chg is not None else 0}" data-px="{info.get("ltp") or info.get("last_close") or 0}" '
            f'data-mv="{mv if mv is not None else -999}" '
            f'data-gc="{info.get("gc", 0)}" data-gcd="{info.get("gc_days", 999) if info.get("gc") else 999}" '
            f'data-gck="{info.get("gc", 0) * 10000 - (info.get("gc_days") or 0)}"'
            f'{" class=fresh" if sym in fresh else ""}>'
            f'<td><button class="star" data-fav="{e(sym)}" aria-label="Favourite">☆</button>{_tv(sym)}{stale_tag}</td>'
            f'<td class="mu hide-md">{e(sector)}</td><td class="r">{_fmt_price(info.get("ltp") or info.get("last_close"))}</td>'
            f'<td class="r">{_pct(chg)}</td><td>{_st_tag(st)}</td>'
            f'<td>{_adx_tag(adx)}</td><td>{_gc_tag(info)}</td>'
            f'<td class="r">{dist_s}</td>'
            f'<td>{(_tag(ls["label"]) + " " + _pct(mv) + "<div class=sm>" + e(fmt_stamp(ls["time"])) + max_txt + "</div>") if ls else "<span class=fa>—</span>"}</td></tr>')

    by_sector = {}
    for sym, v in stocks.items():
        by_sector.setdefault(sectors.get(sym, "Other"), []).append(v)
    sector_rows = []
    for sec, vs in sorted(by_sector.items(), key=lambda kv: -sum(v.get("st_trend") == 1 for v in kv[1]) / len(kv[1])):
        n = len(vs)
        lng = sum(v.get("st_trend") == 1 for v in vs)
        ab = sum((v.get("adx_cond") or 0) > 0 for v in vs)
        asl = sum((v.get("adx_cond") or 0) < 0 for v in vs)
        chgs = [v["day_chg_pct"] for v in vs if v.get("day_chg_pct") is not None]
        gold = sum(v.get("gc") == 1 for v in vs)
        sector_rows.append(
            f'<tr data-sym="{e(sec)}" data-sec="{e(sec)}" class="secrow"><td class="sym">{e(sec)}</td><td class="r">{n}</td>'
            f'<td><div class="wr"><span style="min-width:38px">{lng / n * 100:.0f}%</span><span class="tr">'
            f'<b class="{"lo" if lng / n < 0.5 else ""}" style="width:{lng / n * 100:.0f}%"></b></span></div></td>'
            f'<td class="r"><span class="up">{ab}</span> / <span class="dn">{asl}</span></td>'
            f'<td class="r">{gold}/{n} <span class="sm">golden</span></td>'
            f'<td class="r">{_pct(sum(chgs) / len(chgs) if chgs else None)}</td></tr>')
    sector_opts = '<option value="">All sectors</option>' + "".join(
        f'<option value="{e(sec)}">{e(sec)} · {len(vs)}</option>' for sec, vs in sorted(by_sector.items()))

    def table(tid, head, rows, empty, sort=None):
        return (f'<div class="panel tw"><table id="{tid}"{f" data-sort={sort}" if sort else ""}><thead><tr>{head}</tr>'
                f'</thead><tbody>{rows}<tr class="nores" style="display:{"none" if rows else ""}">'
                f'<td colspan="12" class="empty">{empty}</td></tr></tbody></table></div>')

    scanned_iso = f"{scan_time.replace(' ', 'T')}+05:30" if scan_time else ""
    stale_txt = f' · {len(stale)} stale' if stale else ""
    sub = (f'{meta.get("checked")}/{meta.get("total")} stocks{stale_txt} · {len(INDEX_TICKERS)} indices · '
           f'{e(fmt_stamp(scan_time, year=True))} IST' if scan_time else "Waiting for the first full scan")
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta http-equiv="refresh" content="300"><meta name="color-scheme" content="light dark">
<script>try{{const t=localStorage.getItem('theme');if(t==='light'||t==='dark')
document.documentElement.dataset.theme=t;}}catch(e){{}}</script>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<title>Technical Dashboard</title><style>{DASHBOARD_CSS}</style></head>
<body data-scanned="{e(scanned_iso)}">
<div class="top"><div class="wrap">
<div class="bar1"><div class="brand"><div class="logo"><svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M3 17l5-5 4 4 8-9"/><path d="M15 7h5v5"/></svg></div><div style="min-width:0"><h1>Technical Dashboard</h1>
<div class="sub">SuperTrend ({ATR_PERIOD}×{MULTIPLIER:g}) + ADX DI · {sub} · prices: {e(meta.get("prices", "Yahoo · ~15 min delayed"))} · candles: {e((meta.get("candles") or "Yahoo · ~15 min delayed").split(" · ")[0])}</div></div></div>
<div class="tools-r"><button class="fbtn on" id="focus" title="Focus: only Nifty 100 stocks + indices, and only signals from 9:45 AM to 2:30 PM. Click to show everything.">Focus</button>
<button class="fbtn rbtn" id="refresh" title="Run a full scan now"><svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a9 9 0 1 1-3-6.7L21 8"/><path d="M21 3v5h-5"/></svg><span class="lbl">Refresh</span></button>
<span class="status" id="status"><i></i><span class="lbl">Waiting</span></span>
<button class="iconbtn theme" id="theme" title="Light / dark" aria-label="Switch light or dark theme">
<svg class="moon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"
stroke-linejoin="round"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>
<svg class="sun" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round">
<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>
</button></div></div>
<nav class="tabs"><button class="tab" data-v="live"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M5.6 5.6a9 9 0 0 0 0 12.8M18.4 5.6a9 9 0 0 1 0 12.8"/></svg>Live</button>
<button class="tab" data-v="flow"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 7h6c4 0 4 10 8 10h4"/><path d="M3 17h6c4 0 4-10 8-10h4"/></svg>Money flow</button>
<button class="tab" data-v="paper"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 19V5M4 19h16M8 15l4-4 3 3 5-6"/></svg>Paper trades{f'<span class="n">{n_paper_open}</span>' if n_paper_open else ""}</button>
<button class="tab" data-v="past"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>Past signals</button>
<button class="tab" data-v="accuracy"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/></svg>Accuracy</button>
<button class="tab" data-v="momentum"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 17l6-6 4 4 8-8"/><path d="M14 7h7v7"/></svg>Momentum</button>
<button class="tab" data-v="stocks"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 6h16M4 12h16M4 18h16"/></svg>Stocks<span class="n">{len(stocks)}</span></button></nav>
</div></div>

<main class="wrap">
<div class="view" id="v-live">
<div class="idx">{"".join(ix_html) or '<div class="panel empty" style="grid-column:1/-1">No index data yet.</div>'}</div>
<div class="kpis k5">{kpis}</div>
<section><div class="sh"><h2>Double confirmations</h2><span class="meta" id="c-conf">{e(fmt_day(latest_day)) if latest_day else ""}</span></div>
<p class="note">SuperTrend and ADX DI gave the same signal on the same day — the latest signal of each counts.</p>
{mkt_line}
{table("t-conf", '<th>Stock</th><th>Setup</th><th title="Buys when NIFTY is above its 20-day EMA, sells when below">Market</th><th>SuperTrend</th><th>ADX DI</th><th class="r">At signal</th><th class="r">Now</th><th class="r">Move</th><th class="r">Max gain</th><th class="r hide-sm">Max drawdown</th>',
       conf_rows, "No double confirmations today yet.")}</section>
<section><div class="sh"><h2>Daily EMA crosses</h2><span class="meta" id="c-dx">last {DAILY_CROSS_DAYS} sessions</span></div>
<p class="note">EMA50 crossing EMA100 (early cross) or EMA200 (golden / death cross) on daily candles — the TradingView "EMA 50, 100 and 200" indicator.</p>
{table("t-dx", '<th>Stock</th><th title="EMA50 crossing EMA100 — latest cross in the window">EMA 50×100 (early)</th><th title="EMA50 crossing EMA200 — latest cross in the window">EMA 50×200 (golden / death)</th><th class="r">Now</th><th class="hide-sm">Daily trend</th>',
       cross_rows, "No daily EMA crosses in this window.")}</section>
<section><div class="sh"><h2>Positional: short-term breakouts</h2><span class="meta" id="c-stb">last {DAILY_CROSS_DAYS} sessions</span></div>
<p class="note">Chartink's most-liked scan, on daily candles: best close of 5 days at least 5% above the prior 120-day high, volume above its
5-day average, higher close. In a 5-year backtest these beat the average stock by about 1.5% over the next 20 sessions (every year positive) —
before tax, and flattered by survivorship bias. Book C on the Paper tab tracks it forward.</p>
{table("t-stb", '<th>Signal day</th><th>Stock</th><th class="r">Close</th><th class="r">Above 120-day high</th><th class="r">Volume</th><th class="r">Now</th><th class="r">Since</th><th class="r hide-sm">₹ cr / day</th>',
       stb_rows, "No breakouts in the last 10 sessions.")}</section>
{_alerts_html(state, tcfg)}
<details class="more"><summary>All signals today <span class="mu" id="c-live"></span></summary>
<div class="tb" style="margin:12px 0"><div class="seg" id="f-live-dir"><button class="on" data-f="all">All</button>
<button data-f="buy">Buy</button><button data-f="sell">Sell</button></div></div>
{table("t-live", '<th>Time</th><th>Stock</th><th>Signal</th><th class="hide-sm">Strategy</th><th class="r">Price</th><th class="r">Move</th><th class="r">Max gain</th><th class="r hide-sm">Max drawdown</th>',
       live_rows, "No signals yet today — they appear here as each scan finds them.")}</details>
</div>

<div class="view" id="v-past">
<div class="sh"><h2>Past signals</h2><span class="meta" id="c-past"></span></div>
<div class="tb"><select class="sel" id="f-past-day" aria-label="Day">{day_opts or '<option value="">No data yet</option>'}</select>
<div class="seg" id="f-past-dir"><button class="on" data-f="all">All</button><button data-f="buy">Buy</button><button data-f="sell">Sell</button></div>
<div class="seg" id="f-past-strat"><button class="on" data-f="all">All</button><button data-f="SuperTrend">SuperTrend</button><button data-f="ADX_DI">ADX DI</button></div>
<select class="sel" id="f-past-sess" aria-label="Time of day"><option value="">All day</option>
<option value="09:15-11:00">9:15 – 11 AM</option><option value="11:00-14:00">11 AM – 2 PM</option>
<option value="14:00-15:30">2 – 3:30 PM</option></select>
<div class="seg" id="f-past-str"><button class="on" data-f="all">Any strength</button><button data-f="strong">Strong</button><button data-f="normal">Not strong</button></div>
<label class="chk"><input type="checkbox" id="f-past-conf"> Confirmed only</label>
<label class="chk"><input type="checkbox" id="f-past-fav"> ★ only</label>
<select class="sel" id="f-past-sym" aria-label="Stock or index">{past_sym_opts}</select>
<button class="sel dl" id="dl-shown" title="Download the signals shown below (current filters) as a spreadsheet">⬇ Excel (shown)</button>
<button class="sel dl" id="dl-all" title="Download every signal in the archive as a spreadsheet">⬇ Excel (all signals)</button></div>
<div class="daysum" id="past-sum"></div>
{table("t-past", '<th class="sorted desc" data-k="t" data-asc="0">Time</th><th data-k="sym" data-asc="1">Stock</th><th>Signal</th><th class="hide-md">Strategy</th><th class="r hide-sm">Price</th><th class="r hide-md">Exit</th><th class="r" data-k="mv" data-asc="0">Move</th><th class="r" data-k="mfe" data-asc="0">Max gain</th><th class="r hide-sm" data-k="mae" data-asc="1">Max drawdown</th><th class="r" data-k="bars" data-asc="1">Bars</th>',
       "", "No signals match these filters.")}
<details class="note below"><summary>How to read this table</summary>Every signal from the last {HISTORY_DAYS} sessions, replayed bar by bar from 15-minute data. Time = the
15-min candle the signal formed on (labelled by its start, like TradingView); <b>Move</b> = price change in the signal's favour
up to its flip (or to now if still open); <b>Max gain</b> / <b>Max drawdown</b> = furthest price went in the signal's favour /
against it before the flip; <b>Bars</b> = 15-min bars until that strategy flipped (SuperTrend reversed / ADX left that side).
✓ = part of a double confirmation that day. <b>Focus</b> (top right) limits this to Nifty 100 stocks + indices and
signals from 9:45 AM to 2:30 PM; switch it off to see everything.</details>
</div>

<div class="view" id="v-accuracy">
<div class="sh"><h2>Accuracy tracker</h2><span class="meta" id="acc-span">{e(span)}</span></div>
<div class="tb"><select class="sel" id="f-acc-sym" aria-label="Stock or index">{sym_opts}</select>
<span class="mu" id="acc-what" style="font-size:12px"></span></div>
<div class="kpis" id="acc-kpis"></div>
<div class="kpis k3" id="acc-k3"></div>
<div class="panel tw"><table><thead><tr><th>Signal</th><th class="r">Signals</th><th class="r hide-sm">Closed</th>
<th>Win rate</th><th class="r">Median bars</th><th class="r">Median move</th><th class="r">Median max gain</th>
<th class="r">Median max drawdown</th><th class="r hide-sm">Avg move</th>
<th class="r" title="Closed signals at their exit plus open signals at today's price">Avg incl. open</th>
<th class="r hide-sm">Open · now</th></tr></thead><tbody id="acc-body"></tbody></table></div>
<section style="margin-top:26px"><div class="sh"><h2>Daily EMA crosses — 5-year record</h2>
<span class="meta">every cross since 2021 on daily candles, held until the opposite cross · before costs</span></div>
<div class="panel tw"><table><thead><tr><th>Cross</th><th class="r">Crosses</th><th class="r">Still open</th><th>Win rate</th>
<th class="r">Avg move</th><th class="r">Median move</th><th class="r">Median sessions held</th></tr></thead>
<tbody id="dx-n100">{rec_n100}</tbody><tbody id="dx-all" style="display:none">{rec_all}</tbody></table></div>
<p class="note below">Today's Nifty 500 / 100 members only, so stocks that dropped out of the index are missing (survivorship bias
flatters these numbers). Open crosses aren't in the win rate. A delivery round trip costs ~{MOM_COST:.2f}%.</p></section>
<details class="more"><summary>More analysis — exit simulator, equity curve, time of day, stock leaderboard</summary>
<section style="margin-top:18px"><div class="sh"><h2>Exit-rule simulator</h2>
<span class="meta">what if you exited at a profit target or stop-loss instead of waiting for the flip?</span></div>
<div class="tb"><label class="chk">Target <select class="sel" id="sim-t"></select></label>
<label class="chk">Stop-loss <select class="sel" id="sim-s"></select></label>
<span class="mu" style="font-size:12px" id="sim-note"></span></div>
<div class="panel tw"><table><thead><tr><th>Signals</th><th class="r">Trades</th><th>Win rate</th><th class="r">Avg / trade</th>
<th class="r">Median</th><th class="r hide-sm">Hit target</th><th class="r hide-sm">Hit stop</th><th class="r hide-sm">Exited at flip</th>
<th class="r">vs waiting for flip</th></tr></thead><tbody id="sim-body"></tbody></table></div></section>
<section style="margin-top:26px"><div class="sh"><h2>Equity curve</h2>
<span class="meta">cumulative % if every closed signal were taken with equal size, in time order</span></div>
<div class="panel" style="padding:14px 16px"><div id="eq"></div></div></section>
<div class="grid2" style="margin-top:26px"><section><div class="sh"><h2>By time of day</h2>
<span class="meta">signal candle hour</span></div><div class="panel tw"><table><thead><tr><th>Hour</th><th class="r">Signals</th>
<th>Win rate</th><th class="r">Avg move</th><th class="r">Median max gain</th></tr></thead><tbody id="acc-hour"></tbody></table></div></section>
<section id="lb-wrap"><div class="sh"><h2>Stock leaderboard</h2><span class="meta">min 5 closed signals · by avg move</span></div>
<div class="panel tw"><table><thead><tr><th>Stock</th><th class="r">Closed</th><th>Win rate</th><th class="r">Avg move</th>
<th class="r hide-sm">Median max gain</th></tr></thead><tbody id="acc-lb"></tbody></table></div></section></div></details>
<section id="acc-log-wrap" style="display:none;margin-top:26px"><div class="sh"><h2 id="acc-log-title">Signals</h2>
<span class="meta" id="acc-log-count"></span></div>
<div class="panel tw"><table><thead><tr><th>When</th><th>Signal</th><th class="hide-sm">Strategy</th>
<th class="r hide-sm">Price</th><th class="r hide-md">Exit</th><th class="r">Move</th><th class="r">Max gain</th>
<th class="r hide-sm">Max drawdown</th><th class="r">Bars</th></tr></thead><tbody id="acc-log"></tbody></table></div></section>
<details class="note below"><summary>How these numbers are worked out</summary>A signal <b>wins</b> if price moved in its favour (up after a buy, down after a sell) by the bar where that
strategy flipped. <b>Median bars</b> = 15-min bars until the flip; <b>Median move</b> = typical % move in the signal's favour at
the flip; <b>Max gain</b> / <b>Max drawdown</b> = the furthest price went in the signal's favour / against it
(candle highs and lows) before the flip. Open signals aren't in the win rate or median move — <b>Avg incl. open</b> adds them at today's price, and ⚠ flags rows
where many signals are still open, where closed-only figures understate them. Builds up to {ARCHIVE_KEEP_DAYS} days of history.
<b>Simulator</b>: a trade exits at the target or stop, whichever price reaches first (if both are touched in the same 15-min candle
it assumes the stop — the cautious choice); otherwise at the flip. Open signals that haven't hit either level aren't counted.
Ignores brokerage, taxes and slippage. <b>Focus</b> (top right) applies here too.</details>
</div>

<div class="view" id="v-flow">
{_moneyflow_view_html(state, mf)}
</div>

<div class="view" id="v-paper">
{_paper_tab_html(state, tcfg["paper"], tcfg["positional"])}
</div>

<div class="view" id="v-momentum">
{_momentum_view_html(state, meta.get("sectors", {}))}
</div>

<div class="view" id="v-stocks">
<section><div class="sh"><h2>Sector breadth</h2><span class="meta">tap a sector to filter the stocks below</span></div>
{table("t-sectors", '<th>Sector</th><th class="r">Stocks</th><th>SuperTrend long</th><th class="r">ADX buy / sell</th><th class="r">Golden cross</th><th class="r">Avg day</th>',
       "".join(sector_rows), "No sector data yet.")}</section>
<div class="sh"><h2>All stocks</h2><span class="meta" id="c-stocks"></span></div>
<div class="tb"><input type="search" id="f-stk-q" placeholder="Search stock…" autocomplete="off">
<select class="sel" id="f-stk-sector" aria-label="Sector">{sector_opts}</select>
<div class="seg" id="f-stk-view"><button class="on" data-f="today" title="Double confirmation on the latest day or a daily EMA cross in the last {DAILY_CROSS_DAYS} sessions, plus your starred stocks">Setups + ★</button><button data-f="all">All {len(stocks)}</button><button data-f="fav" title="Your starred stocks">★</button>
<button data-f="golden" title="Daily EMA50 above EMA200">Golden cross</button><button data-f="death" title="Daily EMA50 below EMA200">Death cross</button>
<button data-f="fresh" title="Golden or death cross in the last 10 sessions">New cross</button><button data-f="aligned" title="SuperTrend and ADX DI point the same way">Aligned</button>
<button data-f="near" title="Within {WATCHLIST_PCT:g}% of a SuperTrend flip">Near flip</button><button data-f="long">ST long</button>
<button data-f="short">ST short</button><button data-f="abuy">ADX buy</button><button data-f="asell">ADX sell</button>
<button data-f="stale" title="Latest candle older than the rest">Stale</button></div></div>
{table("t-stocks", '<th data-k="sym" data-asc="1">Stock</th><th class="hide-md" data-k="sector" data-asc="1">Sector</th><th class="r" data-k="px" data-asc="0">Price</th><th class="r" data-k="chg" data-asc="0">Day</th><th data-k="st" data-asc="0">SuperTrend</th><th data-k="adx" data-asc="0">ADX DI</th><th data-k="gck" data-asc="0" title="Daily EMA50 vs EMA200 — golden / death cross, sessions since">Daily trend</th><th class="r sorted" data-k="dist" data-asc="1">To flip</th><th data-k="mv" data-asc="0">Last signal</th>',
       "", "No stocks match.", "dist")}
</div>

<div class="foot">All times IST. Data: Yahoo Finance (~15 min delayed); this page refreshes every 5 minutes.
Golden / death cross = daily EMA50 above / below EMA200 (the TradingView "EMA 50, 100 and 200" indicator) — a
trend read, not a trade signal: in backtests (ema_cross_report.md) trading the crosses lagged buy-and-hold.
SELL signals and the accuracy figures are not from the original backtests. Not investment advice.</div>
</main>
<script>{data_js}</script>
<dialog id="rf-dlg" class="panel rf-dlg"><h3 style="margin:0 0 6px">Run a scan from here</h3>
<p class="sm" style="margin:0 0 10px">The Refresh button starts the GitHub workflow for you. It needs a GitHub token, saved only in this browser
and sent only to GitHub. Create one at GitHub → Settings → Developer settings → Fine-grained tokens: repository access
<b>only nifty150-live-signals</b>, permission <b>Actions: Read and write</b>.</p>
<input id="rf-token" type="password" placeholder="github_pat_…" autocomplete="off" style="width:100%;height:34px;padding:0 10px;border:1px solid var(--line);border-radius:8px;background:var(--panel);color:var(--fg)">
<div class="sm" id="rf-msg" style="margin:6px 0;color:var(--dn)"></div>
<div style="display:flex;gap:8px;justify-content:flex-end;flex-wrap:wrap">
<a class="fbtn" style="display:inline-flex;align-items:center;text-decoration:none" href="https://github.com/JayMehta-gif/nifty150-live-signals/actions/workflows/live-signals.yml" target="_blank" rel="noopener">Open GitHub instead</a>
<button class="fbtn" id="rf-forget">Forget token</button><button class="fbtn" id="rf-close">Close</button>
<button class="fbtn on" id="rf-save">Save &amp; run</button></div></dialog>
<script>{REFRESH_JS}</script>
<script>{MONEYFLOW_JS}</script>
<script>const STOCKS_GZ="{gz("".join(stock_rows))}";</script>
<script>const NEAR={WATCHLIST_PCT};
(async()=>{{
const gunzip=async b64=>{{const bin=Uint8Array.from(atob(b64),c=>c.charCodeAt(0));
 return await new Response(new Blob([bin]).stream().pipeThrough(new DecompressionStream('gzip'))).text()}};
let ARCH=[];
try{{ARCH=JSON.parse(await gunzip(ARCH_GZ));
 document.querySelector('#t-stocks tbody').insertAdjacentHTML('afterbegin',await gunzip(STOCKS_GZ));}}
catch(err){{document.querySelector('main').insertAdjacentHTML('afterbegin','<div class="panel empty">This browser could not unpack the dashboard data — please update it.</div>');}}
{DASHBOARD_JS}
}})();</script></body></html>"""
    DASHBOARD_FILE.write_text(page, encoding="utf-8")


# ─── Market hours gate ──────────────────────────────────────────────────────

def seconds_until_next_check():
    now = datetime.now(IST)
    if now.weekday() >= 5:  # Sat/Sun
        days_ahead = 7 - now.weekday()
        nxt = (now + timedelta(days=days_ahead)).replace(hour=9, minute=15, second=0, microsecond=0)
        return (nxt - now).total_seconds()
    open_t = now.replace(hour=9, minute=15, second=0, microsecond=0)
    close_t = now.replace(hour=15, minute=30, second=0, microsecond=0)
    if now < open_t:
        return (open_t - now).total_seconds()
    if now > close_t:
        nxt = open_t + timedelta(days=(3 if now.weekday() == 4 else 1))
        return (nxt - now).total_seconds()
    return 0  # market is open now


# ─── Scan ───────────────────────────────────────────────────────────────────

PACE_FRACTION = 0.85  # fraction of the poll window spent spreading requests
ONCE_PACE_SECONDS = 0.3  # --once mode: 500 stocks must fit a 15-min cycle
ONCE_LATEST_RUN = (16, 15)  # --once: allow late/delayed runs to catch the final bar
MIN_SCAN_GAP = 8 * 60       # --once: a run this soon after the last scan is a duplicate trigger


INDEX_STATE_PREFIX = "__INDEX__"  # state keys for indices, kept apart from stocks


def evaluate(name, df, prev, htf=None):
    """Run the strategies (SuperTrend, ADX DI) on one bar series. Returns (new_state, fired) where
    fired lists the signals that changed since `prev` (last cycle's state).
    `htf` (from htf_trends) adds the 1-hour trend gate."""
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    last_ts = str(df.index[-1])
    last_close = float(c[-1])

    atr = _atr_rma(h, l, c, ATR_PERIOD)
    trend, st_upper, st_lower = _supertrend(c, h, l, atr, MULTIPLIER)
    st_trend = int(trend[-1])
    # how far price is from the band it must cross to flip — drives the watchlist
    active_band = float(st_lower[-1] if st_trend == 1 else st_upper[-1])
    distance_pct = abs(last_close - active_band) / last_close * 100.0 if last_close else None

    is_open = np.array([t.hour == 9 and t.minute == 15 for t in df.index.time])
    di_plus, di_minus, sig = _calc_di_sig(h, l, c, DI_LEN, SIG_LEN)
    condition = _build_condition(di_plus, di_minus, sig, HL_RANGE, HL_TREND, is_open)
    adx_cond = float(condition[-1])

    fired = []
    prev_st = prev.get("st_trend")
    prev_adx = prev.get("adx_cond")
    if prev_st is not None and prev_st == -1 and st_trend == 1:
        fired.append(("SuperTrend", name, "BUY", last_close, last_ts))
    if prev_st is not None and prev_st == 1 and st_trend == -1:
        fired.append(("SuperTrend", name, "SELL", last_close, last_ts))
    if prev_adx is not None and prev_adx not in (1.0, 0.5) and adx_cond in (1.0, 0.5):
        label = "BUY_STRONG" if adx_cond == 1.0 else "BUY"
        fired.append(("ADX_DI", name, label, last_close, last_ts))
    if prev_adx is not None and prev_adx not in (-1.0, -0.5) and adx_cond in (-1.0, -0.5):
        label = "SELL_STRONG" if adx_cond == -1.0 else "SELL"
        fired.append(("ADX_DI", name, label, last_close, last_ts))

    # % change vs. the previous session's last close (for the dashboard)
    dates = df.index.date
    prev_session = c[dates < dates[-1]]
    day_chg_pct = (float((last_close / prev_session[-1] - 1) * 100.0)
                   if len(prev_session) and prev_session[-1] else None)

    new_state = {"st_trend": st_trend, "adx_cond": adx_cond, "last_ts": last_ts,
                 "last_close": last_close, "distance_pct": distance_pct,
                 "day_chg_pct": day_chg_pct, "name": name,
                 "tf1h": htf_at(htf, "1h", df.index[-1] + pd.Timedelta(minutes=15)),
                 "history": bar_signals(name, df, c, trend, condition, htf),
                 "history_from": str(df.index[np.isin(dates, _replay_days(dates))][0])}
    return new_state, fired


HISTORY_DAYS = 10        # trading days selectable in the dashboard's "Past signals" tab
SIM_LEVELS = (0.5, 1.0, 1.5, 2.0, 3.0)  # % targets / stops the exit simulator can test
REPLAY_DAYS = 10         # trading days replayed per scan (of the ~15 fetched; the rest is warm-up)
ARCHIVE_KEY = "__ARCHIVE__"
ARCHIVE_KEEP_DAYS = 120  # calendar days of replayed signals kept for the accuracy tracker (~80 sessions)
BACKFILL_PERIOD = "60d"  # --backfill: Yahoo's limit for 15-min history
BACKFILL_WARMUP = 3      # sessions at the start of the backfill used only to settle the indicators


def _replay_days(dates):
    """The trading days to replay: the last REPLAY_DAYS, always leaving the
    first BACKFILL_WARMUP sessions of the data to settle the indicators."""
    days = sorted(set(dates))
    return days[-min(REPLAY_DAYS, max(len(days) - BACKFILL_WARMUP, 1)):]


def bar_signals(name, df, close, trend, condition, htf=None):
    """Every signal the strategies gave, bar by bar, over the last REPLAY_DAYS
    trading days in `df` — the same state changes the live scan alerts on, but
    replayed on completed bars. "time" is the 15-min candle the signal formed
    on, labelled by its start like TradingView (the 3:15 PM candle closes the
    session at 3:30); "price" is that candle's close.
    "bars" is how many 15-min bars the signal lasted before that strategy
    turned (SuperTrend flipped back / ADX left that side); "open" means it
    hasn't turned yet and "bars" counts the bars so far. "exit_price" /
    "exit_time" are the close and candle time of the bar where it turned.
    "mfe" / "mae" are the maximum move in the signal's favour / against it
    (from candle highs and lows) between the signal and its flip, or so far.

    Double confirmations are added as strategy "CONFIRMED" entries: the latest
    SuperTrend and ADX DI signal of a day agree in direction and the first is
    still active when the second fires; the trade enters on the second signal
    and exits when the first of the two flips."""
    high = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    st_side = trend.astype(np.int8)
    adx_side = np.sign(condition).astype(np.int8)
    last = len(close) - 1

    def flip_index(side, i):
        changed = np.nonzero(side[i + 1:] != side[i])[0]
        return (i + 1 + int(changed[0]), False) if len(changed) else (last, True)

    def candle(j):
        return df.index[j].strftime("%Y-%m-%d %H:%M:%S")

    def first_hits(i, end, buy):
        """For each SIM_LEVELS % move: bars after the signal until price first
        reached it in the signal's favour (hf) / against it (ha); 0 = never."""
        p = close[i]
        up = (high[i + 1:end + 1] / p - 1) * 100.0
        dn = (1 - low[i + 1:end + 1] / p) * 100.0
        fav, adv = (up, dn) if buy else (dn, up)

        def hits(x):
            out = []
            for lvl in SIM_LEVELS:
                j = np.nonzero(x >= lvl)[0]
                out.append(int(j[0]) + 1 if len(j) else 0)
            return out
        return hits(fav), hits(adv)

    def gates(i, buy):
        """Stage gate at the signal: did the 1-hour trend (last candle
        closed by this candle's close) point the same way?"""
        t = df.index[i] + pd.Timedelta(minutes=15)
        want = 1 if buy else -1
        return {"gh": htf_at(htf, "1h", t) == want}

    def entry(i, end, still_open, strategy, label):
        buy = "SELL" not in label
        if end > i:
            hi = (high[i + 1:end + 1].max() / close[i] - 1) * 100.0
            lo = (low[i + 1:end + 1].min() / close[i] - 1) * 100.0
            mfe, mae = (hi, lo) if buy else (-lo, -hi)
            hf, ha = first_hits(i, end, buy)
        else:
            mfe = mae = 0.0
            hf = ha = [0] * len(SIM_LEVELS)
        return {"time": candle(i), "strategy": strategy, "name": name, "label": label,
                "price": float(close[i]), "bar": str(df.index[i]),
                "bars": int(end - i), "open": still_open,
                "exit_price": None if still_open else float(close[end]),
                "exit_time": None if still_open else candle(end),
                "mfe": round(float(max(mfe, 0.0)), 3), "mae": round(float(min(mae, 0.0)), 3),
                "hf": hf, "ha": ha, **gates(i, buy), "_i": int(i), "_end": int(end)}

    dates = df.index.date
    days = _replay_days(dates)
    out = []
    for i in np.nonzero(np.isin(dates, days))[0]:
        if i == 0:
            continue
        labels = []
        if trend[i - 1] == -1 and trend[i] == 1:
            labels.append(("SuperTrend", "BUY"))
        elif trend[i - 1] == 1 and trend[i] == -1:
            labels.append(("SuperTrend", "SELL"))
        cur, prv = condition[i], condition[i - 1]
        if cur in (1.0, 0.5) and prv not in (1.0, 0.5):
            labels.append(("ADX_DI", "BUY_STRONG" if cur == 1.0 else "BUY"))
        elif cur in (-1.0, -0.5) and prv not in (-1.0, -0.5):
            labels.append(("ADX_DI", "SELL_STRONG" if cur == -1.0 else "SELL"))
        sides = {"SuperTrend": st_side, "ADX_DI": adx_side}
        for strat, label in labels:
            end, still_open = flip_index(sides[strat], i)
            out.append(entry(i, end, still_open, strat, label))

    latest = {}
    for sig in out:  # chronological, so the last one per day/strategy wins
        latest.setdefault(sig["time"][:10], {})[sig["strategy"]] = sig
    for day, by in latest.items():
        st, adx = by.get("SuperTrend"), by.get("ADX_DI")
        if not (st and adx) or ("SELL" in st["label"]) != ("SELL" in adx["label"]):
            continue
        first, second = sorted((st, adx), key=lambda x: x["_i"])
        if not first["open"] and first["_end"] <= second["_i"]:
            continue  # first had already flipped — not active together
        closed_ends = [x["_end"] for x in (first, second) if not x["open"]]
        end, still_open = (min(closed_ends), False) if closed_ends else (last, True)
        out.append(entry(second["_i"], end, still_open, "CONFIRMED",
                         "SELL" if "SELL" in st["label"] else "BUY"))
    for sig in out:
        del sig["_i"], sig["_end"]
    return out


def archive_history(state, new_state):
    """Move a symbol's freshly replayed signals into the rolling archive. The
    replay window is authoritative: that symbol's archived signals inside it are
    replaced (so a signal on a still-forming bar that disappears is dropped and
    open signals get their exit filled in); older ones are kept up to
    ARCHIVE_KEEP_DAYS for the accuracy tracker."""
    history = new_state.pop("history", [])
    since = new_state.pop("history_from", None)
    if since is None:
        return
    name = history[0]["name"] if history else new_state.get("name")
    cutoff = (datetime.now(IST) - timedelta(days=ARCHIVE_KEEP_DAYS)).strftime("%Y-%m-%d")
    archive = [h for h in state.get(ARCHIVE_KEY, [])
               if h["time"][:10] >= cutoff and not (h["name"] == name and h["bar"] >= since)
               and not h["strategy"].startswith("EMA_")]   # 15-min EMA crosses retired (now daily)
    state[ARCHIVE_KEY] = archive + history


def build_scan_order(universe, state):
    """Return (watchlist, rest): symbols within WATCHLIST_PCT of their last-
    known SuperTrend flip line, nearest first, then everyone else. Symbols
    with no prior distance (first run, or skipped last cycle) go in `rest`."""
    watchlist, rest = [], []
    for symbol in universe:
        dist = state.get(symbol, {}).get("distance_pct")
        if dist is not None and dist <= WATCHLIST_PCT:
            watchlist.append((dist, symbol))
        else:
            rest.append(symbol)
    watchlist.sort()
    return [s for _, s in watchlist], rest


def scan_indices(state, backfill=False):
    """Same strategies on the index series themselves (see INDEX_TICKERS)."""
    fired = []
    for name, yf_ticker in INDEX_TICKERS.items():
        key = INDEX_STATE_PREFIX + name
        try:
            df = _download(name, yf_ticker, BACKFILL_PERIOD) if backfill else fetch_15m(name, yf_ticker)
            if df is None or len(df) < 60:
                continue
            prev = state.get(key, {})
            state[key], index_fired = evaluate(name, df, prev, htf_trends(name, yf_ticker, df))
            state[key].update(daily_ema_trend(name, yf_ticker, df))
            index_fired += daily_cross_alerts(name, prev, state[key])
            archive_history(state, state[key])
            fired.extend(index_fired)
        except Exception as e:
            print(f"[warn] index {name}: {e}")
    return fired


def scan_once(per_symbol_delay=None, backfill=False):
    """Scan the universe with requests paced across the poll window, so the
    150-symbol sweep never bursts. Symbols sitting close to a SuperTrend flip
    (per last cycle's distance_pct) are scanned first so a live flip is picked
    up early; the rest are spaced ~POLL_SECONDS * PACE_FRACTION / len(rest)
    apart (with jitter). Passing per_symbol_delay (--once mode) uses that one
    spacing for everything. A circuit breaker pauses the whole scan if rate
    limiting keeps recurring. The indices are scanned last."""
    state = load_state()
    universe = load_universe()
    fired = []
    checked = 0
    consecutive_rate_limits = 0

    watchlist, rest = build_scan_order(universe, state)
    if watchlist:
        print(f"[watchlist] {len(watchlist)} symbol(s) near a SuperTrend flip — scanning them first")
    scan_order = watchlist + rest

    if per_symbol_delay is None:
        rest_budget = max(POLL_SECONDS * PACE_FRACTION - len(watchlist) * WATCHLIST_DELAY, 0)
        rest_delay = rest_budget / len(rest) if rest else 0
        watch_delay = WATCHLIST_DELAY
    else:
        rest_delay = watch_delay = per_symbol_delay

    candle_src = "Yahoo · ~15 min delayed" if backfill else prefetch_15m(
        [(s, f"{s}.NS") for s in scan_order] + list(INDEX_TICKERS.items()))
    for idx, symbol in enumerate(scan_order):
        try:
            df = _download(symbol, f"{symbol}.NS", BACKFILL_PERIOD) if backfill else fetch_15m(symbol)
            consecutive_rate_limits = 0

            if df is None or len(df) < 60:
                continue

            prev = state.get(symbol, {})
            state[symbol], symbol_fired = evaluate(symbol, df, prev, htf_trends(symbol, f"{symbol}.NS", df))
            state[symbol].update(daily_ema_trend(symbol, f"{symbol}.NS", df))
            symbol_fired += daily_cross_alerts(symbol, prev, state[symbol])
            archive_history(state, state[symbol])
            fired.extend(symbol_fired)
            checked += 1

        except RateLimited:
            consecutive_rate_limits += 1
            print(f"[warn] {symbol}: still rate-limited after {RETRY_MAX} retries, skipping this cycle")
            if consecutive_rate_limits >= CIRCUIT_BREAKER_THRESHOLD:
                print(f"[circuit-breaker] {consecutive_rate_limits} consecutive rate-limit hits — "
                      f"cooling down {COOLDOWN_SECONDS}s before resuming")
                time.sleep(COOLDOWN_SECONDS)
                consecutive_rate_limits = 0

        except Exception as e:
            print(f"[warn] {symbol}: {e}")

        if idx < len(scan_order) - 1 and (backfill or FETCH_USED_NETWORK):
            delay = watch_delay if idx < len(watchlist) else rest_delay
            time.sleep(delay * random.uniform(0.7, 1.3))

    fired.extend(scan_indices(state, backfill))
    try:
        update_momentum(state, universe)
    except Exception as e:  # noqa: BLE001 — never let the paper tracker break alerts
        print(f"[warn] momentum update failed: {e}")

    now_str = f"{datetime.now(IST):%Y-%m-%d %H:%M:%S}"
    log = state.get(SIGNAL_LOG_KEY, [])
    def gate_flags(name, label):
        info = state.get(name) or state.get(INDEX_STATE_PREFIX + name) or {}
        want = -1 if "SELL" in label else 1
        return {"gh": info.get("tf1h") == want}
    log.extend({"time": now_str, "strategy": strategy, "name": name, "label": label,
                "price": price, "bar": ts, **gate_flags(name, label)}
               for strategy, name, label, price, ts in fired)
    state[SIGNAL_LOG_KEY] = log[-SIGNAL_LOG_MAX:]
    sectors = {**state.get(SCAN_META_KEY, {}).get("sectors", {}), **SECTORS}
    n100 = load_nifty100() or state.get(SCAN_META_KEY, {}).get("n100", [])
    state[SCAN_META_KEY] = {"time": now_str, "checked": checked, "total": len(universe), "sectors": sectors,
                            "universe": universe, "n100": n100}

    state[SCAN_META_KEY]["prices"] = apply_live_quotes(state, universe, now_str)
    state[SCAN_META_KEY]["candles"] = candle_src

    # double confirmations completed by this scan's signals
    new_conf = [c for c in find_confluence(state[SIGNAL_LOG_KEY]).get(now_str[:10], []) if c["time"] == now_str]
    confirmed = [(c["name"], c["dir"], c["price"]) for c in new_conf]
    cfg = load_trading_config()
    alert_msgs = []
    if not backfill:
        try:
            cands = [{**c, "bar": max(str(c["st"].get("bar") or c["st"]["time"]),
                                      str(c["adx"].get("bar") or c["adx"]["time"]))} for c in new_conf]
            update_paper(state, cands, now_str, cfg["paper"])
            update_paper(state, cands, now_str, cfg["paper"], key=PAPER_MKT_KEY, market_filter=True)
            update_positional(state, now_str, cfg["positional"])
        except Exception as e:  # noqa: BLE001 — the paper book must never break a scan
            print(f"[warn] paper portfolio update failed: {e}")
        try:
            alert_msgs = check_alerts(state, cfg, now_str)
            if cfg["positional"].get("telegram_digest"):
                dg = breakout_digest(state, now_str)
                if dg:
                    alert_msgs.append(dg)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] price alerts failed: {e}")

    save_state(state)
    save_bars_cache()
    write_dashboard(state)
    print(f"[{now_str}] checked {checked}/{len(universe)} stocks "
          f"+ {len(INDEX_TICKERS)} indices, {len(fired)} new signal(s), {len(alert_msgs)} price alert(s)")
    if alert_msgs and not send_telegram(chr(10).join(alert_msgs)) and TELEGRAM_TOKEN:
        print("[warn] price alerts: Telegram send failed")
    if backfill:
        print("[backfill] archive now spans", len({h["time"][:10] for h in state.get(ARCHIVE_KEY, [])}), "sessions; no alerts sent")
        return
    notify_signals(fired, confirmed, gate_flags)


def once_skip_reason(now, last_scan=None, probe=None):
    """Why a scheduled (--once) run should do nothing, or None to scan:
    a second trigger within MIN_SCAN_GAP of the last scan (the external timer
    and GitHub's own schedule both fire), or no NIFTY 50 candle dated today
    (an NSE holiday, or the first candle isn't published yet)."""
    if last_scan is None and STATE_FILE.exists():
        last_scan = load_state().get(SCAN_META_KEY, {}).get("time")
    if last_scan and (now.replace(tzinfo=None) - datetime.fromisoformat(last_scan)).total_seconds() < MIN_SCAN_GAP:
        return f"duplicate trigger (last scan {last_scan[11:16]})"
    if probe is None:
        probe = _download("NIFTY 50", INDEX_TICKERS["NIFTY 50"], "1d")
    if probe is None or probe.empty or probe.index[-1].date() != now.date():
        return "no market data for today (holiday, or first candle not published yet)"
    return None


def main():
    print(f"Nifty150 live signal notifier — SuperTrend({ATR_PERIOD}x{MULTIPLIER}) + ADX DI/DI-")
    print(f"Universe: {len(NIFTY150)} stocks  |  Poll: every {POLL_SECONDS//60} min  |  State: {STATE_FILE}")
    while True:
        wait = seconds_until_next_check()
        if wait > 0:
            resume_at = datetime.now(IST) + timedelta(seconds=wait)
            print(f"Market closed — sleeping until {resume_at:%Y-%m-%d %H:%M} IST")
            time.sleep(min(wait, 3600))  # wake hourly to re-check, handles long waits safely
            continue
        t0 = time.time()
        scan_once()
        elapsed = time.time() - t0
        remaining = POLL_SECONDS - elapsed
        if remaining > 0:
            time.sleep(remaining)


if __name__ == "__main__":
    if "--test-telegram" in sys.argv:
        if not TELEGRAM_TOKEN:
            sys.exit("Telegram is not configured — see the Telegram note at the top of this file.")
        ok = send_telegram("✅ <b>Technical Dashboard</b> — Telegram alerts are working.\n"
                           "Signals will arrive like this:\n\n" + format_alert(
                               [("SuperTrend", "RELIANCE", "BUY", 1207.70, ""),
                                ("ADX_DI", "RELIANCE", "BUY_STRONG", 1207.70, ""),
                                ("SuperTrend", "M&M", "SELL", 2792.00, "")],
                               [("RELIANCE", "buy", 1207.70)]))
        sys.exit(0 if ok else "Telegram test message failed — check the token and chat id.")
    if "--once" in sys.argv:
        # Single scan for schedulers (GitHub Actions) — the cron decides timing,
        # this gate just drops runs that GitHub delayed past the session.
        now = datetime.now(IST)
        late = (now.hour, now.minute) > ONCE_LATEST_RUN
        last = (load_state().get(SCAN_META_KEY, {}).get("time") or "") if STATE_FILE.exists() else ""
        if late and last[:10] == f"{now:%Y-%m-%d}" and last[11:16] >= "15:35":
            print(f"[{now:%Y-%m-%d %H:%M} IST] end-of-day scan already done at {last[11:16]} — skipping")
            sys.exit(0)
        if late and now.weekday() < 5:
            # GitHub often starts scheduled runs hours late: rather than skip, do one
            # end-of-day scan (final bars, breakouts, daily crosses, paper books catch up)
            print(f"[{now:%Y-%m-%d %H:%M} IST] after the close — running the end-of-day scan")
        if now.weekday() >= 5 or (now.hour, now.minute) < (9, 15):
            print(f"[{now:%Y-%m-%d %H:%M} IST] outside market hours — skipping scan")
            if STATE_FILE.exists():  # still (re)publish the page from the last scan
                write_dashboard(load_state())
            sys.exit(0)
        reason = once_skip_reason(now)
        if reason:
            print(f"[{now:%Y-%m-%d %H:%M} IST] {reason} — skipping scan")
            if STATE_FILE.exists() and "duplicate" not in reason:
                write_dashboard(load_state())
            sys.exit(0)
        scan_once(float(os.environ.get("SCAN_PACE_SECONDS", ONCE_PACE_SECONDS)))
        sys.exit(0)
    if "--warm" in sys.argv:
        # Pre-market (scheduled ~8:30 AM IST): the slow once-a-day downloads —
        # 15 days of 15-min bars, 60 days hourly, 5 years daily — for every
        # symbol, so market-hours scans only fetch today's bars. No signals,
        # no alerts, no dashboard; just fills the bar cache.
        uni = load_universe()
        names = [(s, f"{s}.NS") for s in uni] + list(INDEX_TICKERS.items()) + list(MOM_BENCH.items())
        print("[warm] 15-min candles:", prefetch_15m(names))
        t0 = time.time()
        for k, (name, yt) in enumerate(names, 1):
            try:
                df = fetch_15m(name, yt)
                if df is not None:
                    htf_trends(name, yt, df)
                daily_history(name, yt)
            except Exception as e:  # noqa: BLE001
                print(f"[warn] warm {name}: {e}")
            if k % 50 == 0:
                print(f"[warm] {k}/{len(names)} ({time.time() - t0:.0f}s)")
                save_bars_cache()
            time.sleep(float(os.environ.get("SCAN_PACE_SECONDS", ONCE_PACE_SECONDS)))
        save_bars_cache()
        print(f"[warm] cached {len(names)} symbols in {time.time() - t0:.0f}s")
        sys.exit(0)
    if "--backfill" in sys.argv:
        # One-off: download Yahoo's full 60 days of 15-min bars and replay every
        # session (bar the first few, which only warm up the indicators) into the
        # archive, so the Accuracy tab starts with ~40 sessions instead of 10.
        # Later scans keep replaying the last REPLAY_DAYS and the archive keeps
        # ARCHIVE_KEEP_DAYS. Also rewrites the dashboard; sends no alerts.
        REPLAY_DAYS = 60
        scan_once(float(os.environ.get("SCAN_PACE_SECONDS", ONCE_PACE_SECONDS)), backfill=True)
        sys.exit(0)
    if "--test" in sys.argv:
        print("[--test] Ignoring market-hours gate, running one scan against latest available bars.")
        scan_once(float(os.environ.get("SCAN_PACE_SECONDS", ONCE_PACE_SECONDS)))
        sys.exit(0)
    main()
