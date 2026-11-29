"""명령줄 실행: python -m stockscan 005930 AAPL SPY"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from . import report
from .data import DataError, YahooSource, default_benchmark, fetch, load_csv
from .timing import analyze_full


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m stockscan",
        description="주식·ETF 저점 신호와 상승 전환 단계를 판단합니다 (투자 조언 아님).",
    )
    p.add_argument("symbols", nargs="*", help="종목코드/티커 (예: 005930 069500 AAPL SPY)")
    p.add_argument("--period", default="3y", help="조회 기간 (기본 3y, 예: 2y 5y 10y)")
    p.add_argument("--benchmark", help="비교 지수 티커 (기본: 국내 ^KS11/^KQ11, 해외 ^GSPC)")
    p.add_argument("--csv", help="Yahoo 대신 로컬 CSV 파일 분석 (Date/Open/High/Low/Close/Volume)")
    p.add_argument("--no-market", action="store_true", help="비교 지수·VIX 를 가져오지 않음")
    p.add_argument("--json", action="store_true", help="JSON 으로 출력")
    args = p.parse_args(argv)

    if not args.symbols and not args.csv:
        p.error("종목을 하나 이상 입력하거나 --csv 를 지정하세요.")

    source = YahooSource()
    cache: dict[str, pd.Series | None] = {}

    def series(ticker: str) -> pd.Series | None:
        if args.no_market:
            return None
        if ticker not in cache:
            try:
                cache[ticker] = source.history(ticker, period=args.period)["Close"]
            except (DataError, KeyError) as e:
                print(f"[경고] {ticker} 데이터를 가져오지 못했습니다: {e}", file=sys.stderr)
                cache[ticker] = None
        return cache[ticker]

    results = []
    jobs: list[tuple[str, pd.DataFrame]] = []
    if args.csv:
        try:
            jobs.append((args.csv, load_csv(args.csv)))
        except DataError as e:
            print(f"[오류] {e}", file=sys.stderr)
            return 1
    for sym in args.symbols:
        try:
            jobs.append(fetch(sym, source, period=args.period))
        except DataError as e:
            print(f"[오류] {e}", file=sys.stderr)

    vix = series("^VIX")
    for ticker, df in jobs:
        bench_t = args.benchmark or default_benchmark(ticker)
        bench = None if bench_t.upper() == ticker.upper() else series(bench_t)
        try:
            results.append(analyze_full(df, ticker=ticker, bench=bench, vix=vix, bench_name=bench_t))
        except ValueError as e:
            print(f"[오류] {ticker}: {e}", file=sys.stderr)

    if not results:
        return 1
    if args.json:
        print(report.to_json(results))
        return 0
    for a in results:
        print(report.to_text(a))
        print()
    if len(results) > 1:
        print(pd.DataFrame([report.summary_row(a) for a in results]).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
