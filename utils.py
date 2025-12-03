import ta

def add_technical_indicators(df):
    df["rsi"] = ta.momentum.rsi(df["Close"])
    df["macd"] = ta.trend.macd_diff(df["Close"])
    df["sma_20"] = df["Close"].rolling(20).mean()
    df["ema_20"] = df["Close"].ewm(span=20).mean()
    df["vol_change"] = df["Volume"].pct_change()
    df = df.dropna()
    return df
