"""The stored timing models: one folder per configuration, processed/models/timing/<algorithm>/<device>/ (paths.TIMING_MODELS):
    F.txt, s.txt    the LightGBM corrections, in LightGBM's own text format
    base.json       the configuration's name; per target the base (kind and parameters) and the booster's input columns
    margins.json    log_error: the out-of-fold q90 log errors per target, the margins' input
    fit.json        the manifest (design note 17): inputs with their hashes, settings, the hashes of the four files above
written once from the run's builds by migration/convert_models.py, or by `fit.main` (`save`). The 22 converted models' manifests
(kind "converted") are kept outside their unit, under CONVERTED_MANIFESTS/<algorithm>/<device>/fit.json.

    python -m qubo_portfolio.prediction.timing.store converted     write the converted models' manifests (never overwrites)
    python -m qubo_portfolio.prediction.timing.store check [ROOT]  integrity and inputs_current of every model under ROOT
"""
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm
import numpy as np
import pandas as pd

from ... import paths
from .bases import Base
from .bases.linear import LinearBase
from .bases.sa_layout import LayoutBase
from .margins import Margins
from .model import TARGETS, Target, TimingModel

BASES: dict[str, Callable[[Mapping[str, Any]], Base]] = {"linear": LinearBase, "sa_layout": LayoutBase}
OUTPUTS = ("F.txt", "s.txt", "base.json", "margins.json")
MANIFEST = "fit.json"
CONVERTED_MANIFESTS = paths.TIMING_MANIFESTS


def folders(root: Path = paths.TIMING_MODELS) -> list[Path]:
    """The model folders under root, sorted."""
    return [b.parent for b in sorted(root.glob("*/*/base.json"))]


# ------------------------------------------------------------------ manifests

def manifest_path(folder: Path) -> Path | None:
    """The folder's fit.json; for a converted model of paths.TIMING_MODELS, its manifest under CONVERTED_MANIFESTS."""
    own = Path(folder) / MANIFEST
    if own.exists():
        return own
    try:
        rel = Path(folder).resolve().relative_to(paths.TIMING_MODELS.resolve())
    except ValueError:
        return None
    converted = CONVERTED_MANIFESTS / rel / MANIFEST
    return converted if converted.exists() else None


def manifest(folder: Path) -> dict[str, Any] | None:
    p = manifest_path(folder)
    return json.loads(p.read_text()) if p else None


def output_hashes(folder: Path) -> dict[str, str]:
    from ...data.index import sha256
    return {f: sha256(Path(folder) / f) for f in OUTPUTS}


def verify(folder: Path) -> list[str]:
    """The model files that do not hash as the manifest records (empty: intact). A folder without a manifest: ["no manifest"]."""
    m = manifest(folder)
    if m is None:
        return ["no manifest"]
    now = output_hashes(folder)
    return [f for f in OUTPUTS if now[f] != m["outputs"].get(f)]


def unit_of(path: str, rows: list[dict[str, str]]) -> dict[str, str]:
    """The index row of the unit holding `path` (relative to data/): the longest unit path that is it or a parent of it."""
    hits = [r for r in rows if path == r["path"] or path.startswith(r["path"] + "/")]
    if not hits:
        raise ValueError(f"{path}: in no unit of the index")
    return max(hits, key=lambda r: len(r["path"]))


def units(paths_: list[str]) -> list[dict[str, str]]:
    """[{unit, tree_sha256}] of the units holding the paths, as data/INDEX.csv records them; sorted, once each."""
    from ...data import index
    rows = index.read()
    found = {r["unit"]: r["tree_sha256"] for r in (unit_of(p, rows) for p in paths_)}
    return [{"unit": u, "tree_sha256": h} for u, h in sorted(found.items())]


def _tree_now(unit: str) -> str:
    from ...data import index
    row = next(r for r in index.read() if r["unit"] == unit)
    return index.tree_hash((inside, index.sha256(f)) for inside, f in index.unit_files(row["path"]))


def inputs_current(folder: Path) -> list[str]:
    """What has changed since the fit (empty: nothing): the data set description, and every input unit, rehashed now."""
    from ...data.index import sha256
    m = manifest(folder)
    if m is None:
        return ["no manifest"]
    out = []
    d = m["inputs"].get("description")
    if d and sha256(paths.DATASETS / f"{d['name']}.json") != d["sha256"]:
        out.append(f"description {d['name']}")
    out += [u["unit"] for u in m["inputs"]["units"] + m.get("converted", {}).get("units", []) if _tree_now(u["unit"]) != u["tree_sha256"]]
    return out


# ------------------------------------------------------------------ loading

@dataclass(frozen=True, eq=False)
class CheckedModel(TimingModel):
    """A model with a manifest: it predicts only from the feature table it was fitted on (same columns, same set name when the
    table names one in attrs["feature_set"])."""
    feature_set: str = ""
    feature_columns: tuple[str, ...] = ()

    def predict(self, sizes: pd.DataFrame, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        name = features.attrs.get("feature_set")
        if name is not None and name != self.feature_set:
            raise ValueError(f"{self.configuration}: fitted on feature set {self.feature_set!r}, given {name!r}")
        if tuple(features.columns) != self.feature_columns:
            raise ValueError(f"{self.configuration}: the feature table's columns are not those of {self.feature_set!r}")
        return super().predict(sizes, features)


def load_models(root: Path = paths.TIMING_MODELS) -> dict[str, TimingModel]:
    """{configuration: TimingModel} of every model stored under root. A model with a manifest is checked against it (its files'
    hashes) and refuses other features (CheckedModel)."""
    out: dict[str, TimingModel] = {}
    for folder in folders(root):
        m = manifest(folder)
        if m is not None and (bad := verify(folder)):
            raise ValueError(f"{folder}: {bad} differ from the manifest {manifest_path(folder)}")
        p = json.loads((folder / "base.json").read_text())
        targets = {}
        for t in TARGETS:
            spec = p["targets"][t]
            booster = lightgbm.Booster(model_file=str(folder / f"{t}.txt"))
            if booster.feature_name() != spec["columns"]:
                raise ValueError(f"{folder}: {t}.txt's features are not base.json's columns")
            targets[t] = Target(BASES[spec["base"]["kind"]](spec["base"]), booster, tuple(spec["columns"]))
        if type(targets["F"].base) is not type(targets["s"].base):
            raise ValueError(f"{folder}: F and s have different kinds of base")
        args = (p["configuration"], folder.parent.name, folder.name, targets["F"], targets["s"])
        if m is None:
            out[p["configuration"]] = TimingModel(*args)
        else:
            fs = m["inputs"]["feature_set"]
            out[p["configuration"]] = CheckedModel(*args, feature_set=fs["name"], feature_columns=tuple(fs["columns"]))
    return out


def load_margins(root: Path = paths.TIMING_MODELS) -> dict[str, Margins]:
    """{configuration: Margins} of every model stored under root."""
    out = {}
    for folder in folders(root):
        configuration = json.loads((folder / "base.json").read_text())["configuration"]
        log_error = json.loads((folder / "margins.json").read_text())["log_error"]
        out[configuration] = Margins.of(float(log_error["F"]), float(log_error["s"]))
    return out


# ------------------------------------------------------------------ writing

ROUNDING = "%.6g"   # the run's params.csv


def save(folder: Path, configuration: str, targets: Mapping[str, tuple[lightgbm.Booster, Mapping[str, Any], tuple[str, ...]]],
         q90: Mapping[str, float], record: Mapping[str, Any]) -> None:
    """One configuration in the format load_models reads: per target (booster, base parameters, columns); the q90 log errors
    (margins.json: rounded as the run stored them, and exact); then the manifest `record` (inputs and settings) with the
    files' hashes. Never overwrites."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    for t in TARGETS:
        (folder / f"{t}.txt").write_text(targets[t][0].model_to_string())
    base = dict(configuration=configuration, targets={t: dict(base=dict(b), columns=list(c), trees=booster.num_trees())
                                                      for t, (booster, b, c) in targets.items()})
    (folder / "base.json").write_text(json.dumps(base, indent=1) + "\n")
    margins = dict(quantile="q90", log_error={t: float(ROUNDING % v) for t, v in q90.items()}, log_error_full=dict(q90),
                   rounding=f"log_error {ROUNDING} as the run's params.csv; log_error_full exact")
    (folder / "margins.json").write_text(json.dumps(margins, indent=1) + "\n")
    (folder / MANIFEST).write_text(json.dumps(dict(record, outputs=output_hashes(folder)), indent=1) + "\n")


# ------------------------------------------------------------------ the converted models' manifests

def converted_record(folder: Path, record: Mapping[str, Any]) -> dict[str, Any]:
    """The manifest of a model converted from the run's build: `record` (inputs as fit.record computes them for its spec) with
    the run's settings (the build's build_info.json) and the build and margin units."""
    from ...data.index import sha256
    p = json.loads((Path(folder) / "base.json").read_text())
    machine = record["inputs"]["description"]["name"].removeprefix("timing_")
    build = paths.PROCESSED / f"timing_models/{machine}/build"
    info = json.loads((build / "build_info.json").read_text())
    rel = str(build.relative_to(paths.DATA))
    settings = dict(record["settings"], threads=info["threads"]["learner_n_jobs"], versions=info["versions"],
                    commit=dict(parent=info["git"]["commit"], dirty=info["git"]["dirty"]))
    settings["lightgbm"] = dict(settings["lightgbm"], n_jobs=info["threads"]["learner_n_jobs"])
    settings["base"] = {t: dict(b, params=p["targets"][t]["base"]) for t, b in settings["base"].items()}
    converted = dict(by="migration/convert_models.py", build=p["build"], models={t: p["targets"][t]["model"] for t in TARGETS},
                     build_info_sha256=sha256(build / "build_info.json"),
                     units=units([rel, str(paths.PROCESSED.relative_to(paths.DATA) / "margins")]))
    return dict(record, kind="converted", settings=settings, converted=converted, outputs=output_hashes(folder))


def write_converted(root: Path = paths.TIMING_MODELS, out: Path = CONVERTED_MANIFESTS) -> list[Path]:
    """The manifests of the 22 converted models (fit.RUN_FITS), under out/<algorithm>/<device>/fit.json. Never overwrites."""
    from . import fit
    written = []
    for spec in fit.RUN_FITS:
        folder = Path(root) / spec.algorithm / spec.device
        target = Path(out) / spec.algorithm / spec.device / MANIFEST
        if target.exists():
            raise SystemExit(f"{target} exists; not overwritten")
        prepared = fit.prepare_configuration(spec)
        record = converted_record(folder, fit.record(spec, prepared, threads=0))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(record, indent=1) + "\n")
        written.append(target)
    return written


def main() -> None:
    import argparse
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("command", choices=["converted", "check"])
    a.add_argument("root", nargs="?", type=Path, default=paths.TIMING_MODELS)
    args = a.parse_args()
    if args.command == "converted":
        for p in write_converted(args.root):
            print(f"wrote {p}")
        return
    bad = 0
    for folder in folders(args.root):
        broken, changed = verify(folder), inputs_current(folder)
        bad += bool(broken or changed)
        print(f"{'ok  ' if not (broken or changed) else 'FAIL'} {folder}: files {broken or 'intact'}; inputs {changed or 'current'}")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
