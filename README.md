# Agent-as-Coder — Bank PDF Parser (Gemini + LangGraph)

An autonomous agent that generates a custom bank statement parser from a sample PDF and expected CSV, then runs tests and self-fixes (≤ 3 attempts) until `pandas.DataFrame.equals` passes.

## Quickstart (5 steps)

1) Install and activate
```bash
python -m venv venv
# Windows PowerShell
venv\Scripts\Activate.ps1
# macOS/Linux
source venv/bin/activate
pip install -r requirements.txt
```

2) Set your Gemini API key
```bash
# Windows (new shell may be required afterwards)
setx GEMINI_API_KEY "<your_api_key>"
# macOS/Linux
export GEMINI_API_KEY="<your_api_key>"
```

3) Run the agent for ICICI
```bash
python agent.py --target icici
```

4) Verify tests
```bash
pytest -q tests/test_parser.py
```

5) Try a new bank (e.g., SBI)
Place `sbi_sample.pdf` and `sbi_sample.csv` under `data/sbi/`, then run:
```bash
python agent.py --target sbi
```

## Agent diagram (one paragraph)

Plan → Generate → Test → Fix (loop ≤ 3): The agent plans by reading the expected CSV (columns and head) and extracting a text snippet from the PDF. It then generates `custom_parsers/{bank}_parser.py` with a robust template (table extraction, text fallback, normalization, and CSV-alignment). Next, it runs pytest to validate `parse(pdf_path) -> DataFrame` equals the CSV. If tests fail, it prepares a focused fix prompt using the pytest failure, patches the parser, and retries until success or the attempt limit is reached. On success it prints a DataFrame preview and three timed attempts in the CLI.

## Demo

Video walkthrough of a fresh clone → agent run → green pytest:

- Google Drive: https://drive.google.com/file/d/1NC5aGM6K-ODcnMgnnsg6ooTHk6obUPN7/view?usp=sharing
