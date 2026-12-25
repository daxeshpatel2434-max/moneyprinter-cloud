"""Regenerate the .ipynb from pipeline.py (for manual upload to Kaggle)."""
from pathlib import Path
import nbformat as nbf

here = Path(__file__).parent
nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.cells = [
    nbf.v4.new_markdown_cell("# Flux.1 Dev -> Wan 2.2 -> 4K\nAccelerator: **GPU T4 x2**, Internet: **On**, then **Run All**."),
    nbf.v4.new_code_cell((here / "pipeline.py").read_text(encoding="utf-8")),
]
nbf.write(nb, here / "flux_wan_4k.ipynb")
