"""Load local price files or collect daily quotes using the legacy Yahoo source."""

import csv
import json
from pathlib import Path
from urllib.error import URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd

from .schemas import OHLC_COLUMNS, validate_prices


def load_price_csv(path: Path, *, legacy_symbols: tuple[str, str] | None = None) -> pd.DataFrame:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream, strict=True), [])
        if not header:
            raise ValueError("CSV 缺少欄位標題")
        if len(set(header)) != len(header):
            raise ValueError("CSV 欄位名稱不可重複")
        stream.seek(0)
        frame = pd.read_csv(stream, dtype={"symbol": "string"}, keep_default_na=False)
        if not isinstance(frame.index, pd.RangeIndex):
            raise ValueError("CSV 資料列欄位數與標題不符")

    if legacy_symbols is None:
        return validate_prices(frame)

    legs = []
    for symbol in legacy_symbols:
        mapping = {"date": "date", symbol: "close"}
        mapping.update({f"{symbol}_{field}": field for field in OHLC_COLUMNS if field != "close"})
        missing = sorted(set(mapping) - set(frame.columns))
        if missing:
            raise ValueError(f"舊版 combined CSV 缺少必要欄位：{', '.join(missing)}")
        leg = frame.loc[:, list(mapping)].rename(columns=mapping)
        legs.append(leg.assign(symbol=symbol, volume=float("nan")))
    return validate_prices(pd.concat(legs, ignore_index=True), allow_missing_volume=True)


def fetch_yahoo_daily(symbol: str, range_str: str) -> pd.DataFrame:
    """Fetch daily OHLCV and label sessions in the exchange's timezone."""
    query = urlencode({"interval": "1d", "range": range_str})
    url = f"https://query2.finance.yahoo.com/v8/finance/chart/{quote(symbol, safe='')}?{query}"
    request = Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; Featured/0.1)"})
    try:
        with urlopen(request, timeout=20) as response:
            payload = json.load(response)
    except (URLError, TimeoutError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Yahoo 行情下載失敗（{symbol}）：{error}") from error

    try:
        result = payload["chart"]["result"][0]
        timezone = ZoneInfo(result["meta"]["exchangeTimezoneName"])
        dates = pd.to_datetime(result["timestamp"], unit="s", utc=True).tz_convert(timezone)
        quotes = result["indicators"]["quote"][0]
        frame = pd.DataFrame({name: quotes[name] for name in (*OHLC_COLUMNS, "volume")})
        frame["date"] = dates.strftime("%Y-%m-%d")
        frame["symbol"] = symbol
    except (KeyError, IndexError, TypeError, ValueError, ZoneInfoNotFoundError) as error:
        raise ValueError(f"Yahoo 行情格式無效或無可用資料（{symbol}）") from error
    return validate_prices(frame)
