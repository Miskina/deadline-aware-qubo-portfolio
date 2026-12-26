"""How the report's files are written: every table as LaTeX and as text, tables of values with every digit, and a manifest."""
import json
from pathlib import Path
from typing import Any

import pandas as pd

from qubo_portfolio.data.index import sha256


def csv(t: pd.DataFrame) -> str:
    return t.to_csv(index=False, float_format="%.17g")


def in_report(folder: Path, name: str, files: dict[str, str], record: dict[str, Any]) -> None:
    """Files directly in the report's folder, which several scripts share, so with a manifest of their own, <name>.manifest.json."""
    if (folder / f"{name}.manifest.json").exists():
        raise SystemExit(f"{folder}: has {name} already")
    folder.mkdir(parents=True, exist_ok=True)
    for file, content in files.items():
        (folder / file).write_text(content)
    manifest = {"made": record, "files": {file: sha256(folder / file) for file in files}}
    (folder / f"{name}.manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
