"""Build src/aquaculture_digital_twin.ipynb from src/aquaculture_digital_twin.py.

The .py file is the source of truth; re-run this after any change:
    python tools/make_notebook.py
"""
import json
import re
from pathlib import Path

root = Path(__file__).resolve().parents[1]
src = (root / "src" / "aquaculture_digital_twin.py").read_text(encoding="utf-8")
lines = src.splitlines()

# Split before each top-level section banner (a "# ====" line followed by a
# numbered title line) and before the two big part markers.
starts = [0]
for i, ln in enumerate(lines):
    if ln.startswith("# ===== ") and i > 0:
        starts.append(i)
    elif re.fullmatch(r"# =+", ln) and i + 1 < len(lines) and re.match(r"# \d+\.", lines[i + 1]):
        starts.append(i)
starts = sorted(set(starts)) + [len(lines)]

code_chunks = []
for a, b in zip(starts, starts[1:]):
    chunk = "\n".join(lines[a:b]).strip("\n")
    if chunk.strip():
        compile(chunk, f"cell@{a + 1}", "exec")  # each cell must be complete
        code_chunks.append(chunk)

# Last cell: run main() directly instead of the __main__ guard.
last = code_chunks[-1]
guard = 'if __name__ == "__main__":\n    main()'
assert guard in last, "main guard not found"
code_chunks[-1] = last.replace(guard, "").rstrip()
code_chunks.append("# Run the whole pipeline.\nmain()")

settings = '''# ---------------------------------------------------------------
# RUN SETTINGS: edit here, then Kernel -> Restart & Run All.
# (Settings are read once, when the cells below run.)
# ---------------------------------------------------------------
import os

# Folder that contains WQ\\ and the Control / Experimental lab files.
os.environ["DT_BASE_DIR"] = r"C:\\Users\\User\\Desktop\\수질에너지"

# "1" = quick check (minutes; NOT research results). "0" = full run.
os.environ["DT_QUICK_CHECK"] = "1"

# "NONE", "HOLD_CURRENT" or "FUTURE_REALIZED" (oracle upper bound only).
# Do one full run for each mode; each writes to its own output folder.
os.environ["DT_ACTION_INPUT_MODE"] = "HOLD_CURRENT"'''

intro = """# Aquaculture Digital Twin: DO forecasting, Mamba ablations, MPC (no energy data)

Generated from `src/aquaculture_digital_twin.py`. Edit the `.py` file and rebuild with `python tools/make_notebook.py`, so the two never drift apart.

**How to run**
1. Set the options in the first code cell.
2. Run a quick check first (`DT_QUICK_CHECK = "1"`) to make sure every stage works on your data.
3. Set `DT_QUICK_CHECK = "0"` and do one full run for each `DT_ACTION_INPUT_MODE`: `NONE`, `HOLD_CURRENT`, `FUTURE_REALIZED`.
4. After changing a setting, use **Kernel → Restart & Run All**. Settings are read only once.

Requirements: `pip install numpy pandas scikit-learn matplotlib scipy statsmodels xgboost joblib openpyxl torch mambapy`

Hyperparameters are chosen on the validation set only. Do not change them after looking at test results."""

def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}

def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.splitlines(keepends=True)}

cells = [md(intro), code(settings)]
for ch in code_chunks:
    title = next((l.lstrip("# ").strip() for l in ch.splitlines()
                  if re.match(r"# (\d+\.|===== )", l)), None)
    if title:
        cells.append(md(f"## {title.strip('= ').strip()}"))
    cells.append(code(ch))

for i, c in enumerate(cells):
    c["id"] = f"cell-{i:02d}"

nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = root / "src" / "aquaculture_digital_twin.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"wrote {out} with {len(cells)} cells ({len(code_chunks) + 1} code)")
