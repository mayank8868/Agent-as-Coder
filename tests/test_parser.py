from __future__ import annotations
import importlib
import os
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

def load_expected(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str).str.strip()
    return df

def test_generated_parser_equals_expected():
    bank = os.getenv("BANK_TARGET", "icici").lower()
    pdf = DATA / bank / f"{bank}_sample.pdf"
    csv = DATA / bank / f"{bank}_sample.csv"
    assert pdf.exists(), f"Missing PDF for {bank}: {pdf}"
    assert csv.exists(), f"Missing CSV for {bank}: {csv}"

    # import generated parser module and class
    mod = importlib.import_module(f"custom_parsers.{bank}_parser")
    ParserCls = getattr(mod, f"{bank.upper()}Parser")
    parser = ParserCls()

    got = parser.parse(str(pdf))
    exp = load_expected(csv)
    assert list(got.columns) == list(exp.columns), "Column order mismatch"
    assert got.equals(exp), "DataFrame.equals returned False"
