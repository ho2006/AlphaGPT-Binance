import argparse
import hashlib
import json
import shutil
import tempfile
import time
import zipfile
from datetime import date, timedelta
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import duckdb

from model_core.config import ROOT, SYMBOLS


DAY_MS = 86_400_000
BASE_URL = "https://data.binance.vision/data/futures/um/daily/aggTrades"
COLUMNS = {
    "agg_trade_id": "BIGINT", "price": "DOUBLE", "quantity": "DOUBLE",
    "first_trade_id": "BIGINT", "last_trade_id": "BIGINT",
    "transact_time": "BIGINT", "is_buyer_maker": "BOOLEAN",
}


def connect(database):
    database = Path(database)
    database.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(database))
    con.execute("SET threads = 4")
    con.execute("SET memory_limit = '2GB'")
    con.execute("""
        CREATE TABLE IF NOT EXISTS imports (
            symbol VARCHAR, day DATE, sha256 VARCHAR, source VARCHAR,
            rows BIGINT, first_id BIGINT, last_id BIGINT,
            first_ms BIGINT, last_ms BIGINT,
            imported_at TIMESTAMP DEFAULT current_timestamp,
            PRIMARY KEY (symbol, day)
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS agg_trades (
            symbol VARCHAR, agg_trade_id BIGINT, price DOUBLE, quantity DOUBLE,
            first_trade_id BIGINT, last_trade_id BIGINT,
            transact_time BIGINT, is_buyer_maker BOOLEAN
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS flow_1m (
            symbol VARCHAR, time_ms BIGINT, open DOUBLE, high DOUBLE,
            low DOUBLE, close DOUBLE, base_volume DOUBLE, quote_volume DOUBLE,
            signed_base DOUBLE, signed_quote DOUBLE, quote_square DOUBLE,
            agg_count BIGINT, PRIMARY KEY (symbol, time_ms)
        )
    """)
    return con


def day_ms(day):
    return (date.fromisoformat(str(day)) - date(1970, 1, 1)).days * DAY_MS


def fetch(url, destination):
    for attempt in range(4):
        try:
            with urlopen(url, timeout=45) as response, Path(destination).open("wb") as target:
                shutil.copyfileobj(response, target)
            return
        except OSError as error:
            if isinstance(error, HTTPError) and error.code == 404 or attempt == 3:
                raise
            time.sleep(2 ** attempt)


def ingest_csv(con, csv_path, symbol, day, digest, source):
    if symbol not in SYMBOLS or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Invalid symbol or archive SHA256")
    start = day_ms(day)
    existing = con.execute("SELECT sha256 FROM imports WHERE symbol=? AND day=?", [symbol, str(day)]).fetchone()
    if existing:
        if existing[0] != digest:
            raise ValueError("Archive revision differs; use a fresh database")
        return False
    with Path(csv_path).open(encoding="utf-8") as handle:
        first = handle.readline().strip().split(",")
    header = first == list(COLUMNS)
    if not header and (len(first) != 7 or not first[0].isdigit()):
        raise ValueError("Unexpected USD-M aggregate trade CSV schema")
    con.execute("BEGIN TRANSACTION")
    try:
        relation = con.read_csv(str(csv_path), header=header, columns=COLUMNS, null_padding=False)
        relation.create_view("incoming_csv", replace=True)
        con.execute("CREATE OR REPLACE TEMP TABLE incoming AS SELECT * FROM incoming_csv")
        stats = con.execute("""
            SELECT count(*), min(agg_trade_id), max(agg_trade_id),
                   min(transact_time), max(transact_time),
                   count(DISTINCT agg_trade_id),
                   count(*) FILTER (WHERE agg_trade_id IS NULL OR agg_trade_id < 0
                       OR price IS NULL OR NOT isfinite(price) OR price <= 0
                       OR quantity IS NULL OR NOT isfinite(quantity) OR quantity <= 0
                       OR NOT isfinite(price * quantity * price * quantity)
                       OR first_trade_id IS NULL OR first_trade_id < 0
                       OR last_trade_id IS NULL OR last_trade_id < first_trade_id
                       OR transact_time IS NULL OR is_buyer_maker IS NULL)
            FROM incoming
        """).fetchone()
        count, first_id, last_id, first_ms, last_ms, unique, invalid = stats
        if not count or invalid or unique != count or last_id - first_id + 1 != count:
            raise ValueError("Invalid, duplicate or discontinuous aggregate trades")
        if first_ms < start or last_ms >= start + DAY_MS:
            raise ValueError("Archive timestamp outside declared UTC day or not milliseconds")
        backward = con.execute("""
            SELECT count(*) FROM (
                SELECT transact_time, lag(transact_time) OVER (ORDER BY agg_trade_id) AS prior
                FROM incoming
            ) WHERE transact_time < prior
        """).fetchone()[0]
        if backward:
            raise ValueError("Trade time runs backwards")
        for offset in (-1, 1):
            neighbor = con.execute("SELECT first_id,last_id FROM imports WHERE symbol=? AND day=?", [symbol, str(date.fromisoformat(str(day)) + timedelta(days=offset))]).fetchone()
            if neighbor and ((offset == -1 and neighbor[1] + 1 != first_id) or (offset == 1 and last_id + 1 != neighbor[0])):
                raise ValueError("Aggregate trade ID gap across archive days")
        con.execute("INSERT INTO agg_trades SELECT ?, * FROM incoming ORDER BY agg_trade_id", [symbol])
        con.execute("""
            INSERT INTO flow_1m
            SELECT ?, (transact_time // 60000) * 60000 AS minute,
                arg_min(price, agg_trade_id), max(price), min(price), arg_max(price, agg_trade_id),
                sum(quantity), sum(price * quantity),
                sum(CASE WHEN is_buyer_maker THEN -quantity ELSE quantity END),
                sum(CASE WHEN is_buyer_maker THEN -price * quantity ELSE price * quantity END),
                sum(pow(price * quantity, 2)), count(*)
            FROM incoming GROUP BY minute ORDER BY minute
        """, [symbol])
        con.execute("INSERT INTO imports (symbol,day,sha256,source,rows,first_id,last_id,first_ms,last_ms) VALUES (?,?,?,?,?,?,?,?,?)", [symbol, str(day), digest, source, count, first_id, last_id, first_ms, last_ms])
        con.execute("COMMIT")
        return True
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        con.execute("DROP VIEW IF EXISTS incoming_csv")
        con.execute("DROP TABLE IF EXISTS incoming")


def download(database, start, end, symbols=SYMBOLS):
    start, end = date.fromisoformat(start), date.fromisoformat(end)
    if start >= end or not symbols or any(symbol not in SYMBOLS for symbol in symbols):
        raise ValueError("Invalid date range or symbols")
    con = connect(database)
    try:
        day = start
        while day < end:
            for symbol in symbols:
                if con.execute("SELECT 1 FROM imports WHERE symbol=? AND day=?", [symbol, str(day)]).fetchone():
                    print(f"{symbol} {day}: already committed", flush=True)
                    continue
                name = f"{symbol}-aggTrades-{day}"
                url = f"{BASE_URL}/{symbol}/{name}.zip"
                with tempfile.TemporaryDirectory(prefix="flow-", dir=Path(database).parent) as temp:
                    archive, checksum, csv_path = (Path(temp) / value for value in ("archive.zip", "checksum", "trades.csv"))
                    fetch(url + ".CHECKSUM", checksum)
                    expected = checksum.read_text().split()[0].lower()
                    fetch(url, archive)
                    with archive.open("rb") as handle:
                        actual = hashlib.file_digest(handle, "sha256").hexdigest()
                    if actual != expected:
                        raise ValueError(f"Archive checksum mismatch: {url}")
                    with zipfile.ZipFile(archive) as bundle:
                        if bundle.namelist() != [name + ".csv"]:
                            raise ValueError("Unexpected archive members")
                        with bundle.open(name + ".csv") as source, csv_path.open("wb") as target:
                            shutil.copyfileobj(source, target)
                    ingest_csv(con, csv_path, symbol, day, actual, url)
                info = con.execute("SELECT rows FROM imports WHERE symbol=? AND day=?", [symbol, str(day)]).fetchone()
                print(f"{symbol} {day}: {info[0]:,} trades committed", flush=True)
            day += timedelta(days=1)
        con.execute("CHECKPOINT")
        return con.execute("SELECT symbol,count(*),sum(rows) FROM imports GROUP BY symbol ORDER BY symbol").fetchall()
    finally:
        con.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", type=Path, default=ROOT / "data" / "orderflow.duckdb")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--symbols", nargs="+", choices=SYMBOLS, default=SYMBOLS)
    args = parser.parse_args()
    print(json.dumps(download(args.database, args.start, args.end, args.symbols)))
