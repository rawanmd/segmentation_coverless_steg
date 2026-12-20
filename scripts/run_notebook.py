#!/usr/bin/env python3
"""Execute a notebook's code cells in order in one namespace and store their stdout as stream outputs.

Used for 09/10, which only print (no rich outputs), so no Jupyter kernel is needed:
    PYTHONPATH=. .venv/bin/python scripts/run_notebook.py 09_locked_test.ipynb
Stops at the first exception (the notebook file is then left unchanged).
"""
import contextlib
import io
import json
import sys
from pathlib import Path


class _Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def run(path):
    path = Path(path)
    nb = json.loads(path.read_text())
    ns = {"__name__": "__main__"}
    n = 0
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        n += 1
        buf = io.StringIO()
        with contextlib.redirect_stdout(_Tee(sys.__stdout__, buf)):
            exec(compile("".join(cell["source"]), f"<{path.name} cell {i}>", "exec"), ns)
        text = buf.getvalue()
        cell["execution_count"] = n
        cell["outputs"] = [{"name": "stdout", "output_type": "stream", "text": text.splitlines(keepends=True)}] if text else []
    path.write_text(json.dumps(nb, indent=1) + "\n")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        run(p)
