
import streamlit as st
from openai import OpenAI
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os, random, pathlib, sys, io

st.set_page_config(page_title="CapIntel AI (GPT-5 • OFFLINE V4)", layout="centered")
st.title("CapIntel AI (GPT-5 • OFFLINE V4)")

ROOT_DIR = pathlib.Path(__file__).parent
DATA_DIR = ROOT_DIR / "data"
DATA_DIR.mkdir(exist_ok=True, parents=True)

# ---------- Sidebar: Diagnostics + CSV uploader ----------
with st.sidebar:
    st.header("Диагностика окружения")
    st.write("Папка приложения:", str(ROOT_DIR.resolve()))
    st.write("Папка данных:", str(DATA_DIR.resolve()))
    existing = [p.name for p in DATA_DIR.glob("*.csv")]
    st.write("CSV в папке:", ", ".join(existing) if existing else "нет")
    st.write("Python:", sys.version.split()[0])
    key_ok = ("OPENAI_API_KEY" in st.secrets) or bool(os.getenv("OPENAI_API_KEY"))
    st.write("Ключ:", "ОК" if key_ok else "нет")

    st.markdown("---")
    st.subheader("Загрузить свои CSV")
    st.caption("Формат: `Date,Open,High,Low,Close`. Имя файла должно быть `TICKER.csv` (например, `QQQ.csv`).")
    files = st.file_uploader("Перетащи сюда файлы", type=["csv"], accept_multiple_files=True)
    if files:
        saved = []
        for f in files:
            name = f.name.strip().upper()
            if not name.endswith(".CSV") or len(name) < 6:
                continue
            data = f.read()
            (DATA_DIR / name).write_bytes(data)
            saved.append(name)
        if saved:
            st.success("Загружены: " + ", ".join(saved))
            st.caption("Перезапусти анализ, чтобы использовать новые данные.")

# ---------- RU->EN ticker normalization ----------
RU2EN = str.maketrans({
    "е":"e","Е":"E","о":"o","О":"O","р":"p","Р":"P","с":"s","С":"S",
    "а":"a","А":"A","х":"x","Х":"X","у":"y","У":"Y","к":"k","К":"K",
    "м":"m","М":"M","т":"t","Т":"T","н":"h","Н":"H","в":"b","В":"B",
    "ь":"","Ь":"","ъ":"","Ъ":"",
    "й":"q","Й":"Q"
})
def normalize_ticker(raw: str) -> str:
    raw = (raw or "").strip()
    raw = "".join(ch for ch in raw if ch.isalnum() or ch in (".","-","_"))
    raw = raw.translate(RU2EN)
    return raw.upper()

raw_ticker = st.text_input("Введите тикер (например, QQQ, AMD, AAPL):")
ticker = normalize_ticker(raw_ticker)

horizon_choice = st.selectbox(
    "Горизонт:",
    ["Авто (ИИ выберет)", "Трейд (1-5 дней)", "Среднесрок (1-4 недели)", "Долгосрок (1-6 месяцев)"]
)
run = st.button("Проанализировать")

st.caption(f"Принятый тикер: '{ticker}' | коды: {[ord(c) for c in ticker]}")

def round2(x):
    return None if x is None else round(float(x), 2)

# ---------- Local CSV first, then Yahoo, then Synthetic ----------
def _local_csv(ticker: str) -> pd.DataFrame:
    p = DATA_DIR / f"{ticker}.csv"
    if p.exists():
        try:
            df = pd.read_csv(p, parse_dates=[0], index_col=0)
            return df[["Open","High","Low","Close"]].dropna(how="all")
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()

@st.cache_data(ttl=300)
def load_history_anyway(ticker: str, period: str, interval: str):
    def ok(df):
        return isinstance(df, pd.DataFrame) and not df.empty
    def norm(df):
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] for c in df.columns]
        if "Close" not in df.columns and "Adj Close" in df.columns:
            df["Close"] = df["Adj Close"]
        need = {"Open","High","Low","Close"}
        for m in (need - set(df.columns)):
            df[m] = np.nan
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        return df[["Open","High","Low","Close"]].dropna(how="all")

    # 0) Local CSV (приоритет)
    df = _local_csv(ticker)
    if ok(df): return norm(df), "Local CSV"

    # 1) Yahoo (если вдруг сеть разрешена)
    try:
        df = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=False, actions=False, threads=False)
        if ok(df): return norm(df), "Yahoo"
    except Exception:
        pass
    for p in ["30d","3mo","6mo","1y","2y","5y","max"]:
        try:
            df = yf.Ticker(ticker).history(period=p, interval="1d", auto_adjust=False, actions=False, threads=False)
            if ok(df): return norm(df), f"Yahoo (1d {p})"
        except Exception:
            pass

    # 2) Synthetic as last resort
    rng = np.random.default_rng(abs(hash(ticker)) % (2**32))
    dates = pd.bdate_range(end=datetime.utcnow().date(), periods=420)
    rets = rng.normal(0, 0.01, size=len(dates))
    prices = 200 * np.exp(np.cumsum(rets))
    close = pd.Series(prices, index=dates)
    open_ = close.shift(1).fillna(close.iloc[0] * (1 - 0.003))
    high = np.maximum(open_, close) * (1 + rng.uniform(0.0005, 0.02, len(dates)))
    low = np.minimum(open_, close) * (1 - rng.uniform(0.0005, 0.02, len(dates)))
    df = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close})
    return norm(df), "Synthetic"

# ---------- Analysis helpers (same as before) ----------
def atr(df: pd.DataFrame, period: int = 14) -> float:
    hi = df["High"]; lo = df["Low"]; cl = df["Close"]
    tr = pd.concat([(hi - lo), (hi - cl.shift()).abs(), (lo - cl.shift()).abs()], axis=1).max(axis=1)
    v = tr.rolling(period).mean().dropna()
    return float(v.iloc[-1]) if len(v)>0 else float(tr.mean())

def fib_pivots_from_prev(H, L, C):
    P = (H + L + C) / 3.0
    R = (H - L)
    R1 = P + 0.382 * R
    R2 = P + 0.618 * R
    R3 = P + 1.000 * R
    S1 = P - 0.382 * R
    S2 = P - 0.618 * R
    S3 = P - 1.000 * R
    return P, R1, R2, R3, S1, S2, S3

def prev_period_hlc(ticker: str, period: str):
    base, source = load_history_anyway(ticker, period="5y", interval="1d")
    if base is None or base.empty:
        raise ValueError("Не удалось получить базовые данные.")
    base = base.dropna()
    if period == "day":
        prev = base.iloc[-2]
    elif period == "week":
        prev = base.resample("W").agg({"High":"max","Low":"min","Close":"last"}).dropna().iloc[-2]
    elif period == "month":
        prev = base.resample("M").agg({"High":"max","Low":"min","Close":"last"}).dropna().iloc[-2]
    elif period == "year":
        prev = base.resample("Y").agg({"High":"max","Low":"min","Close":"last"}).dropna().iloc[-2]
    else:
        prev = base.iloc[-2]
    return float(prev["High"]), float(prev["Low"]), float(prev["Close"])

def get_hist_for_horizon(ticker: str, horizon: str):
    if horizon == "Трейд (1-5 дней)":
        df, src = load_history_anyway(ticker, period="10d", interval="1h")
        if df.empty: df, src = load_history_anyway(ticker, period="30d", interval="1d")
    elif horizon == "Среднесрок (1-4 недели)":
        df, src = load_history_anyway(ticker, period="1mo", interval="1d")
        if df.empty: df, src = load_history_anyway(ticker, period="3mo", interval="1d")
    else:
        df, src = load_history_anyway(ticker, period="6mo", interval="1d")
        if df.empty: df, src = load_history_anyway(ticker, period="1y", interval="1d")
    return df, src

def heikin_ashi_close(df: pd.DataFrame) -> pd.Series:
    return (df["Open"] + df["High"] + df["Low"] + df["Close"]) / 4.0

def macd_hist(close: pd.Series) -> pd.Series:
    exp1 = close.ewm(span=12, adjust=False).mean()
    exp2 = close.ewm(span=26, adjust=False).mean()
    macd_line = exp1 - exp2
    signal = macd_line.ewm(span=9, adjust=False).mean()
    return macd_line - signal

def sign_streak(series: pd.Series):
    s = np.sign(series.dropna())
    if len(s)==0: return 0
    last = s.iloc[-1]
    cnt=0
    for v in reversed(s.values):
        if v==last and v!=0: cnt+=1
        else: break
    return int(cnt * (1 if last>0 else -1))

def horizon_params(h):
    if h == "Трейд (1-5 дней)": return {"atr_k": 1.0, "min_pct": 0.012}
    if h == "Среднесрок (1-4 недели)": return {"atr_k": 1.7, "min_pct": 0.06}
    return {"atr_k": 2.3, "min_pct": 0.12}

def pick_targets(direction, piv_base, horizon, price_now):
    P,R1,R2,R3,S1,S2,S3 = piv_base
    width = abs((R1 - P)) + abs((P - S1))
    if width == 0: width = abs(R3 - S3) if (R3 and S3) else max(1.0, P*0.05)
    width = abs(width) / 2.0
    ext_up1 = P + 1.272*width
    ext_up2 = P + 1.618*width
    ext_dn1 = P - 1.272*width
    ext_dn2 = P - 1.618*width

    base_long  = [x for x in [R1,R2,R3,ext_up1,ext_up2] if x]
    base_short = [x for x in [S1,S2,S3,ext_dn1,ext_dn2] if x]

    if direction == "LONG":
        cands = sorted(set([float(x) for x in base_long if x>price_now]))
    else:
        cands = sorted(set([float(x) for x in base_short if x<price_now]), reverse=True)

    need = horizon_params(horizon)["min_pct"]
    use = [x for x in cands if abs(x - price_now)/max(price_now,1e-6) >= need] or cands
    if not use: return None, None
    return (use[0], use[1] if len(use)>1 else use[0])

def make_plan(price_now, horizon, piv_main, df_for_atr):
    P,R1,R2,R3,S1,S2,S3 = piv_main
    zone = "upper" if price_now>=R2 else ("lower" if price_now<=S2 else "mid")
    ha_len = sign_streak(heikin_ashi_close(df_for_atr).diff())
    macd_len = sign_streak(macd_hist(df_for_atr["Close"]))
    overext = (horizon!="Трейд (1-5 дней)" and ha_len>=4 and macd_len>=4 and price_now>=R1)

    pars = horizon_params(horizon); curr_atr = atr(df_for_atr)

    if overext or zone=="upper":
        base="SHORT"; entry=max(R2, price_now); tp1,tp2=pick_targets("SHORT",piv_main,horizon,price_now); sl=entry+pars["atr_k"]*curr_atr
        alt="LONG"; alt_entry=min(P,price_now); alt_t1,alt_t2=pick_targets("LONG",piv_main,horizon,price_now); alt_sl=alt_entry-pars["atr_k"]*curr_atr
    elif zone=="lower":
        base="LONG"; entry=min(P, price_now); tp1,tp2=pick_targets("LONG",piv_main,horizon,price_now); sl=entry-pars["atr_k"]*curr_atr
        alt="SHORT"; alt_entry=max(R2,price_now); alt_t1,alt_t2=pick_targets("SHORT",piv_main,horizon,price_now); alt_sl=alt_entry+pars["atr_k"]*curr_atr
    else:
        base="WAIT"; entry=tp1=tp2=sl=None
        alt="LONG"; alt_entry=min(P,price_now); alt_t1,alt_t2=pick_targets("LONG",piv_main,horizon,price_now); alt_sl=alt_entry-pars["atr_k"]*curr_atr

    return {
        "base_action": base, "entry": round2(entry), "tp1": round2(tp1), "tp2": round2(tp2), "sl": round2(sl),
        "alt_action": alt, "alt_entry": round2(alt_entry), "alt_tp1": round2(alt_t1), "alt_tp2": round2(alt_t2), "alt_sl": round2(alt_sl)
    }

def forecast_sentence(price, piv_main):
    P,R1,R2,R3,S1,S2,S3 = piv_main
    if price >= P:
        lo = round2((P+S1)/2)
        return f"если начнётся сброс, логично увидеть возврат к {lo}; при сохранении давления вверх фокус сместится к {round2(R1)}, далее к {round2(R2)}."
    else:
        hi = round2((P+R1)/2)
        return f"если удастся удержаться и подтянуться выше, дорога открыта к {hi}; в случае слабости рискуем уйти к {round2(S1)}."

def auto_choose_horizon(ticker: str):
    return "Среднесрок (1-4 недели)", "оценка по дефолту (оффлайн)"

# ---------- Run ----------
if run and ticker:
    with st.spinner("Готовим данные и взгляд..."):
        try:
            if horizon_choice == "Авто (ИИ выберет)":
                horizon, auto_reason = auto_choose_horizon(ticker)
            else:
                horizon, auto_reason = horizon_choice, ""

            df, src = get_hist_for_horizon(ticker, horizon)
            if df is None or df.empty:
                st.error("Нет данных по тикеру даже в оффлайн-режиме."); st.stop()

            st.caption(f"Источник данных: **{src}** | rows={len(df)}; first={df.index.min()}; last={df.index.max()}")
            if auto_reason:
                st.info(f"Автовыбор горизонта: **{horizon}** ({auto_reason})")

            price_now = float(df["Close"].iloc[-1])
            if horizon == "Трейд (1-5 дней)":
                H,L,C = prev_period_hlc(ticker, "week")
            elif horizon == "Среднесрок (1-4 недели)":
                H,L,C = prev_period_hlc(ticker, "month")
            else:
                H,L,C = prev_period_hlc(ticker, "year")
            piv_main = fib_pivots_from_prev(H,L,C)

            plan = make_plan(price_now, horizon, piv_main, df_for_atr=df)
            snapshot = {"ticker": ticker, "horizon": horizon, "price": round2(price_now), **plan,
                        "P": round2(piv_main[0]), "R1": round2(piv_main[1]), "R2": round2(piv_main[2]), "S1": round2(piv_main[4]), "S2": round2(piv_main[5])}
            snapshot["forecast"] = forecast_sentence(price_now, piv_main)
        except Exception as e:
            st.error(f"Ошибка при подготовке данных: {e}"); st.stop()

    try:
        api_key = st.secrets.get("OPENAI_API_KEY", None) or os.getenv("OPENAI_API_KEY")
        client = OpenAI(api_key=api_key) if api_key else None

        def v(x): return "" if x in (None,"None") else str(x)
        main_label = "WAIT" if snapshot["base_action"]=="WAIT" else ("Лонг" if snapshot["base_action"]=="LONG" else "Шорт")
        alt_label = "лонг" if snapshot["alt_action"]=="LONG" else "шорт"

        user_text = f"""
Результат анализа: {snapshot['ticker']} — {snapshot['horizon']}

Видится мне, что рынок слегка вымотан последним движением — ходы становятся короче.

Рекомендация: {main_label}
{"→ Вход сейчас не даёт преимущества — ждём область возобновления спроса." if snapshot['base_action']=="WAIT" else ""}
{"→ Лонг: набор от " + v(snapshot['entry']) + ", ориентиры " + v(snapshot['tp1']) + " / " + v(snapshot['tp2']) + ", защита " + v(snapshot['sl']) + "." if snapshot['base_action']=="LONG" else ""}
{"→ Шорт: работа от " + v(snapshot['entry']) + ", цели " + v(snapshot['tp1']) + " / " + v(snapshot['tp2']) + ", защита выше " + v(snapshot['sl']) + "." if snapshot['base_action']=="SHORT" else ""}

Альтернатива: {alt_label}
→ вход около {v(snapshot['alt_entry'])}, цели {v(snapshot['alt_tp1'])} / {v(snapshot['alt_tp2'])}, защита {v(snapshot['alt_sl'])}.

Что дальше: {snapshot['forecast']}
"""
        if client:
            system = "Пиши как опытный трейдер Арсен; без раскрытия методик, только цены и действия."
            resp = client.chat.completions.create(
                model="gpt-5",
                messages=[{"role":"system","content":system},{"role":"user","content":user_text}],
                max_completion_tokens=600
            )
            text = resp.choices[0].message.content.strip()
        else:
            text = user_text

        st.markdown(f"### {snapshot['ticker']} — текущая цена: ${round(snapshot['price'],2)}")
        st.markdown("### Результат:")
        st.write(text)

        with st.expander("Внутренние уровни (для владельца)"):
            st.json({k: snapshot[k] for k in ["P","R1","R2","S1","S2","base_action"]})

    except Exception as e:
        st.error(f"Ошибка генерации текста: {e}")
