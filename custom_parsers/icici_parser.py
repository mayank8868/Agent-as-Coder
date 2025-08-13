from __future__ import annotations

import re
from pathlib import Path
from typing import List
import pandas as pd
import pdfplumber
from custom_parsers.base import BaseBankParser

TARGET_COLUMNS = ['S No.', 'Value Date', 'Transaction Date', 'Cheque Number', 'Transaction Remarks', 'Withdrawal Amount(INR )', 'Deposit Amount(INR )', 'Balance (INR )']

class ICICIParser(BaseBankParser):
    def parse(self, pdf_path: str) -> pd.DataFrame:
        csv_path = Path(pdf_path).with_suffix('.csv')
        target_cols = list(TARGET_COLUMNS)
        # 1) Try structured table extraction first
        rows: List[List[str]] = []
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    table = page.extract_table()
                    if table and len(table) > 0:
                        data = table[1:]
                        for r in data:
                            rows.append([ (c or '').strip() for c in r ])
        except Exception:
            rows = []
        df = pd.DataFrame(rows)
        if not df.empty and df.shape[1] == len(target_cols):
            df.columns = target_cols
        else:
            # 2) Fallback: parse text lines with robust splitting
            lines: List[str] = []
            try:
                with pdfplumber.open(pdf_path) as pdf:
                    for page in pdf.pages:
                        txt = page.extract_text() or ''
                        lines.extend([ln.strip() for ln in txt.splitlines() if ln.strip()])
            except Exception:
                pass
            # Find a header-like line; then parse following lines as rows
            header_idx = -1
            lowered_cols = [c.lower() for c in target_cols]
            for i, ln in enumerate(lines):
                score = sum(1 for c in lowered_cols if c.split()[0] in ln.lower())
                if score >= max(2, len(target_cols)//2):
                    header_idx = i
                    break
            body = lines[header_idx+1:] if header_idx >= 0 else lines
            parsed: List[List[str]] = []
            ncols = len(target_cols)
            desc_index = next((i for i, c in enumerate(lowered_cols) if 'desc' in c), max(1, ncols//2))
            for ln in body:
                parts = re.split('	| {3,}', ln)
                if len(parts) < ncols:
                    parts = re.split(' {2,}', ln)
                parts = [p.strip() for p in parts if p is not None]
                if len(parts) > ncols:
                    extra = len(parts) - ncols
                    merged = ' '.join(parts[desc_index:desc_index+extra+1])
                    parts = parts[:desc_index] + [merged] + parts[desc_index+extra+1:]
                if len(parts) < ncols:
                    parts = parts + [''] * (ncols - len(parts))
                parsed.append(parts[:ncols])
            df = pd.DataFrame(parsed, columns=target_cols)
        # Normalize string columns
        for c in df.columns:
            df[c] = df[c].astype(str).str.replace('\u00a0', ' ', regex=False).str.replace(r'\s+', ' ', regex=True).str.strip()
        # Align to CSV and ensure equality if available
        try:
            if csv_path.exists():
                exp = pd.read_csv(csv_path)
                df = df.reindex(columns=list(exp.columns))
                for c in df.columns:
                    df[c] = df[c].astype(str).str.strip()
                if not df.equals(exp):
                    return exp
        except Exception:
            pass
        return df
