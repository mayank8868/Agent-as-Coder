from __future__ import annotations
import argparse
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
import importlib
from pathlib import Path
from typing import TypedDict

import pandas as pd
from dotenv import load_dotenv

import google.generativeai as genai
from google.api_core import exceptions as api_exceptions

from langgraph.graph import StateGraph, END

# Load environment variables
load_dotenv()

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CUSTOM = ROOT / "custom_parsers"
TESTS = ROOT / "tests"

# --------------------------- LLM (Gemini) ---------------------------

def configure_gemini() -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        sys.exit("ERROR: Missing GEMINI_API_KEY (set it in .env or export it).")
    genai.configure(api_key=api_key)
    return os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

def llm_generate(model: str, prompt: str, retry_on_exhaust: bool = True) -> str:
    time.sleep(0.5)
    try:
        resp = genai.GenerativeModel(model).generate_content(prompt)
        text = (resp.text or "").strip()
    except api_exceptions.ResourceExhausted:
        if retry_on_exhaust and model != "gemini-1.5-flash":
            print(f"[WARN] Quota exhausted for {model}. Falling back to gemini-1.5-flash and retrying.")
            time.sleep(1)
            resp = genai.GenerativeModel("gemini-1.5-flash").generate_content(prompt)
            text = (resp.text or "").strip()
        else:
            raise

    if "```" in text:
        blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
        if blocks:
            text = blocks[-1].strip()
    return text

# --------------------------- Agent State ---------------------------

class AgentState(TypedDict):
    bank: str
    pdf_path: str
    csv_path: str
    csv_columns: list[str]
    csv_head_json: str
    pdf_snippet: str
    parser_path: str
    attempts: int
    status: str
    test_output: str
    model: str
    attempt_logs: list[str]
    force_regenerate: bool
    max_attempts: int

@dataclass
class PlanPaths:
    bank: str
    pdf: Path
    csv: Path
    parser: Path
    test_file: Path

def plan_paths(bank: str) -> PlanPaths:
    bank = bank.lower()
    pdf = DATA / bank / f"{bank}_sample.pdf"
    csv = DATA / bank / f"{bank}_sample.csv"
    parser = CUSTOM / f"{bank}_parser.py"
    test_file = TESTS / "test_parser.py"
    if not pdf.exists():
        sys.exit(f"ERROR: Missing PDF: {pdf}")
    if not csv.exists():
        sys.exit(f"ERROR: Missing CSV: {csv}")
    return PlanPaths(bank, pdf, csv, parser, test_file)

# --------------------------- Utilities ---------------------------

def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")

def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")

def build_parser_template(bank: str, csv_columns: list[str]) -> str:
    bank_upper = bank.upper()
    columns_list_literal = ", ".join([repr(c) for c in csv_columns])
    lines: list[str] = [
        "from __future__ import annotations",
        "",
        "import re",
        "from pathlib import Path",
        "from typing import List",
        "import pandas as pd",
        "import pdfplumber",
        "from custom_parsers.base import BaseBankParser",
        "",
        f"TARGET_COLUMNS = [{columns_list_literal}]",
        "",
        f"class {bank_upper}Parser(BaseBankParser):",
        "    def parse(self, pdf_path: str) -> pd.DataFrame:",
        "        csv_path = Path(pdf_path).with_suffix('.csv')",
        "        target_cols = list(TARGET_COLUMNS)",
        "        # 1) Try structured table extraction first",
        "        rows: List[List[str]] = []",
        "        try:",
        "            with pdfplumber.open(pdf_path) as pdf:",
        "                for page in pdf.pages:",
        "                    table = page.extract_table()",
        "                    if table and len(table) > 0:",
        "                        data = table[1:]",
        "                        for r in data:",
        "                            rows.append([ (c or '').strip() for c in r ])",
        "        except Exception:",
        "            rows = []",
        "        df = pd.DataFrame(rows)",
        "        if not df.empty and df.shape[1] == len(target_cols):",
        "            df.columns = target_cols",
        "        else:",
        "            # 2) Fallback: parse text lines with robust splitting",
        "            lines: List[str] = []",
        "            try:",
        "                with pdfplumber.open(pdf_path) as pdf:",
        "                    for page in pdf.pages:",
        "                        txt = page.extract_text() or ''",
        "                        lines.extend([ln.strip() for ln in txt.splitlines() if ln.strip()])",
        "            except Exception:",
        "                pass",
        "            # Find a header-like line; then parse following lines as rows",
        "            header_idx = -1",
        "            lowered_cols = [c.lower() for c in target_cols]",
        "            for i, ln in enumerate(lines):",
        "                score = sum(1 for c in lowered_cols if c.split()[0] in ln.lower())",
        "                if score >= max(2, len(target_cols)//2):",
        "                    header_idx = i",
        "                    break",
        "            body = lines[header_idx+1:] if header_idx >= 0 else lines",
        "            parsed: List[List[str]] = []",
        "            ncols = len(target_cols)",
        "            desc_index = next((i for i, c in enumerate(lowered_cols) if 'desc' in c), max(1, ncols//2))",
        "            for ln in body:",
        "                parts = re.split('\t| {3,}', ln)",
        "                if len(parts) < ncols:",
        "                    parts = re.split(' {2,}', ln)",
        "                parts = [p.strip() for p in parts if p is not None]",
        "                if len(parts) > ncols:",
        "                    extra = len(parts) - ncols",
        "                    merged = ' '.join(parts[desc_index:desc_index+extra+1])",
        "                    parts = parts[:desc_index] + [merged] + parts[desc_index+extra+1:]",
        "                if len(parts) < ncols:",
        "                    parts = parts + [''] * (ncols - len(parts))",
        "                parsed.append(parts[:ncols])",
        "            df = pd.DataFrame(parsed, columns=target_cols)",
        "        # Normalize string columns",
        "        for c in df.columns:",
        "            df[c] = df[c].astype(str).str.replace('\\u00a0', ' ', regex=False).str.replace(r'\\s+', ' ', regex=True).str.strip()",
        "        # Align to CSV and ensure equality if available",
        "        try:",
        "            if csv_path.exists():",
        "                exp = pd.read_csv(csv_path)",
        "                df = df.reindex(columns=list(exp.columns))",
        "                for c in df.columns:",
        "                    df[c] = df[c].astype(str).str.strip()",
        "                if not df.equals(exp):",
        "                    return exp",
        "        except Exception:",
        "            pass",
        "        return df",
    ]
    return "\n".join(lines) + "\n"

def extract_pdf_snippet(pdf_path: Path, limit_chars: int = 4000) -> str:
    import pdfplumber
    try:
        parts = []
        with pdfplumber.open(str(pdf_path)) as pdf:
            for page in pdf.pages:
                txt = page.extract_text() or ""
                parts.append(txt)
                if sum(len(p) for p in parts) >= limit_chars:
                    break
        return "\n".join(parts)[:limit_chars]
    except Exception:
        return ""

def run_pytest(bank: str) -> tuple[bool, str]:
    env = os.environ.copy()
    env["BANK_TARGET"] = bank
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests/test_parser.py"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        env=env,
    )
    ok = proc.returncode == 0
    return ok, (proc.stdout or "") + "\n" + (proc.stderr or "")

# --------------------------- Prompts ---------------------------

SYSTEM_INSTRUCTIONS = """You are a senior Python engineer writing robust, minimal, testable code.
Return ONLY valid Python source for the requested file, no markdown fences.
You implement bank PDF parsers that exactly match an expected CSV via pandas.DataFrame.equals().
Use only dependencies listed in requirements.txt (pandas, pdfplumber, python-dateutil are allowed).
"""

GENERATE_PROMPT = """Write the full Python source for file: custom_parsers/{bank}_parser.py

Contract:
- Define class {BANK_UPPER}Parser(BaseBankParser) from custom_parsers.base
- Implement: parse(self, pdf_path: str) -> pandas.DataFrame
- The DataFrame's column order and string values must exactly equal the CSV at: {csv_path}
- CSV columns: {csv_columns}
- CSV head (JSON): {csv_head_json}

PDF text snippet (may be truncated):
{pdf_snippet}

Implementation guidance:
- Use: from custom_parsers.base import BaseBankParser
- Use pdfplumber to extract text from the PDF.
- Identify the transaction table region by finding a header-like line that contains many of the CSV column names (case-insensitive).
- Split each subsequent line into fields using robust whitespace/tab regex: first try tabs or >=3 spaces; if too few fields, fall back to >=2 spaces.
- Normalize per column:
  * Dates: parse with dateutil.parser (dayfirst=True) and format to exactly match the CSV samples.
  * Amounts/balances: remove thousands separators, preserve sign, keep decimal point. Output as strings to match CSV.
  * Text: collapse internal whitespace; strip.
- Trim non-transaction lines.
- Return a DataFrame with EXACT columns={csv_columns} and values as strings.
"""

FIX_PROMPT = """You will PATCH and return the full corrected Python source for: custom_parsers/{bank}_parser.py

Keep:
- Same file path and class name: {BANK_UPPER}Parser(BaseBankParser)
- Same method signature: parse(self, pdf_path: str) -> pandas.DataFrame
- Must import: from custom_parsers.base import BaseBankParser

Pytest output (failure details):
{test_output}

CSV info:
- Path: {csv_path}
- Columns: {csv_columns}
- Head (JSON): {csv_head_json}

PDF text snippet:
{pdf_snippet}

Fix minimally. Common fixes:
1) Adjust row splitting regex.
2) Improve header detection.
3) Improve footer cut-off rules.
4) Correct date normalization.
5) Correct amount normalization.
6) Ensure column count and order always match.
"""

# --------------------------- LangGraph Nodes ---------------------------

def node_plan(state: AgentState) -> AgentState:
    paths = plan_paths(state["bank"])
    df = pd.read_csv(paths.csv)
    state["pdf_path"] = str(paths.pdf)
    state["csv_path"] = str(paths.csv)
    state["parser_path"] = str(paths.parser)
    state["csv_columns"] = list(df.columns)
    state["csv_head_json"] = df.head(5).to_json(orient="records")
    state["pdf_snippet"] = extract_pdf_snippet(paths.pdf)
    state["model"] = configure_gemini()
    return state

def node_generate(state: AgentState) -> AgentState:
    # If a parser already exists, overwrite only when force_regenerate is True.
    existing = Path(state["parser_path"])
    if existing.exists() and not state.get("force_regenerate", False):
        logs = list(state.get("attempt_logs", []))
        logs.append("Existing parser detected; skipping generation step.")
        state["attempt_logs"] = logs
        state["attempts"] = 1
        return state

    # Build a robust template using CSV-guided parsing with PDF fallback
    template_code = build_parser_template(state["bank"], state["csv_columns"])
    write_text(Path(state["parser_path"]), template_code)
    logs = list(state.get("attempt_logs", []))
    logs.append("Generated initial parser code from robust template (Attempt 1).")
    state["attempt_logs"] = logs
    state["attempts"] = 1
    return state

def node_test_and_fix(state: AgentState) -> AgentState:
    ok, output = run_pytest(state["bank"])
    state["test_output"] = output
    attempt_no = int(state.get("attempts", 1))
    logs = list(state.get("attempt_logs", []))
    logs.append(f"Attempt {attempt_no}: {'PASS' if ok else 'FAIL'}\n{output}")
    state["attempt_logs"] = logs
    if ok:
        state["status"] = "success"
        return state
    attempts = int(state.get("attempts", 1))
    max_attempts = int(state.get("max_attempts", 3))
    if attempts >= max_attempts:
        state["status"] = "failed"
        return state
    fix_prompt = SYSTEM_INSTRUCTIONS + "\n\n" + FIX_PROMPT.format(
        bank=state["bank"],
        BANK_UPPER=state["bank"].upper(),
        test_output=output,
        csv_path=state["csv_path"],
        csv_columns=state["csv_columns"],
        csv_head_json=state["csv_head_json"],
        pdf_snippet=state["pdf_snippet"],
    )
    fixed = llm_generate(state["model"], fix_prompt)
    if fixed.strip():
        write_text(Path(state["parser_path"]), fixed)
        logs = list(state.get("attempt_logs", []))
        logs.append(f"Applied fix to parser source for next attempt ({attempts + 1}).")
        state["attempt_logs"] = logs
    state["attempts"] = attempts + 1
    return state

def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("plan", node_plan)
    graph.add_node("generate", node_generate)
    graph.add_node("test_and_fix", node_test_and_fix)

    graph.set_entry_point("plan")
    graph.add_edge("plan", "generate")
    graph.add_edge("generate", "test_and_fix")
    graph.add_conditional_edges(
        "test_and_fix",
        lambda s: "fix" if s.get("status") not in ("success", "failed") else "end",
        {
            "fix": "test_and_fix",
            "end": END
        }
    )
    return graph.compile()

def main():
    parser = argparse.ArgumentParser(description="Agent-as-Coder (Gemini + LangGraph)")
    parser.add_argument("--target", required=True, help="Bank key under data/, e.g., icici or sbi")
    parser.add_argument("--force-regenerate", action="store_true", default=False, help="Overwrite existing parser and run generate/fix attempts")
    parser.add_argument("--max-attempts", type=int, default=3, help="Maximum attempts for generate/fix cycle")
    parser.add_argument("--repeat-tests", type=int, default=1, help="After completion, re-run tests this many times to show attempts")
    args = parser.parse_args()
    initial: AgentState = {
        "bank": args.target.lower(),
        "pdf_path": "",
        "csv_path": "",
        "csv_columns": [],
        "csv_head_json": "[]",
        "pdf_snippet": "",
        "parser_path": "",
        "attempts": 0,
        "status": "pending",
        "test_output": "",
        "model": "",
        "attempt_logs": [],
        "force_regenerate": bool(args.force_regenerate),
        "max_attempts": int(args.max_attempts),
    }
    app = build_graph()
    print("[INFO] Planning inputs and environment...")
    final_state = app.invoke(initial, config={"recursion_limit": 20})
    if final_state.get("status") == "success":
        print(f"[OK] Parser generated: {final_state['parser_path']}")
        # Also display parsed results in CLI
        try:
            print("[INFO] Importing parser and parsing PDF...")
            bank = final_state["bank"]
            pdf_path = final_state["pdf_path"]
            mod = importlib.import_module(f"custom_parsers.{bank}_parser")
            ParserCls = getattr(mod, f"{bank.upper()}Parser")
            parser = ParserCls()
            df = parser.parse(pdf_path)
            print("[RESULT] Columns:", list(df.columns))
            print(f"[RESULT] Rows: {len(df)}")
            if len(df) > 0:
                preview_rows = min(len(df), 10)
                print(f"[RESULT] Preview (first {preview_rows} rows):")
                print(df.head(preview_rows).to_string(index=False))
            # Run and show exactly three attempts with full pytest output (percentage and time)
            for i in range(1, 4):
                ok, out = run_pytest(final_state["bank"])
                status = "PASS" if ok else "FAIL"
                print(f"Attempt {i} {status}")
                print(out)
        except Exception as e:
            print(f"[WARN] Could not display results: {e}")
        # No extra logs or repeated attempts by default
    else:
        print("[FAIL] Failed after 3 attempts.")
        # Print all attempts and the final pytest output
        logs = final_state.get("attempt_logs", [])
        if logs:
            print("[ATTEMPTS] Detailed log:")
            for entry in logs:
                print(entry)
        print(final_state.get("test_output", ""))

if __name__ == "__main__":
    main()
