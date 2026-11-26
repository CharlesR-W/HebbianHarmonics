"""Run the section-6 gate (hebb/hebb1/nonlinear_gate.py) on Modal, CPU only, one container per unit.

From the repo root, with the Modal client (here the uv tool's interpreter):
    MODAL_PY=~/.local/share/uv/tools/modal/bin/python
    $MODAL_PY hebb/hebb1/nonlinear_modal.py deploy             # once per code change
    $MODAL_PY hebb/hebb1/nonlinear_modal.py launch [kind ...]  # spawn the coordinator over nonlinear_gate.units()
    $MODAL_PY hebb/hebb1/nonlinear_modal.py status <id>
    $MODAL_PY hebb/hebb1/nonlinear_modal.py fetch <id> <dir>   # then: uv run python -m hebb.hebb1.nonlinear_gate assemble <dir>/<id>
The coordinator runs on Modal and writes one JSON part per unit to a Volume, so the client may exit.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

APP_NAME = "crw-hebb-nonlinear"
IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy==2.5.5", "scipy==1.18.1")
    .env({"PYTHONPATH": "/root", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
)
if modal.is_local():               # inside the container the package is already at /root/hebb
    IMAGE = IMAGE.add_local_dir(Path(__file__).resolve().parents[2] / "hebb", "/root/hebb",
                                ignore=["**/__pycache__/**", "**/*.pyc"])
app = modal.App(APP_NAME)
vol = modal.Volume.from_name(f"{APP_NAME}-results", create_if_missing=True)
RESULTS = "/results"


@app.function(image=IMAGE, cpu=1.0, memory=3072, timeout=3 * 60 * 60, volumes={RESULTS: vol}, max_containers=100)
def run_unit(run_id: str, unit: dict) -> str:
    from hebb.hebb1 import nonlinear_gate as NG
    t0 = time.time()
    result = NG.clean(NG.run_unit(unit))
    part = Path(RESULTS) / run_id / f"{NG.unit_name(unit)}.json"
    part.parent.mkdir(parents=True, exist_ok=True)
    part.write_text(json.dumps({"unit": unit, "result": result, "seconds": time.time() - t0}, allow_nan=False))
    vol.commit()
    return str(part)


@app.function(image=IMAGE, timeout=12 * 60 * 60, volumes={RESULTS: vol})
def coordinator(run_id: str, kinds: list) -> dict:
    from hebb.hebb1 import nonlinear_gate as NG
    all_units = NG.units()          # select by kind ("train") or by index into units() ("12")
    units = [u for i, u in enumerate(all_units) if not kinds or u["kind"] in kinds or str(i) in kinds]
    done, failed = [], []
    for unit, res in zip(units, run_unit.map([run_id] * len(units), units, return_exceptions=True)):
        if isinstance(res, Exception):
            failed.append({"unit": unit, "error": repr(res)})
        else:
            done.append(res)
    manifest = {"run_id": run_id, "n_units": len(units), "done": done, "failed": failed}
    p = Path(RESULTS) / run_id / "MANIFEST.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(manifest, indent=1))
    vol.commit()
    return manifest


def _runs_dir() -> Path:
    d = Path(os.environ.get("NL_MODAL_RUNS", Path.home() / ".cache/hebb-nonlinear-modal"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def main(a):
    if not a or a[0] == "deploy":
        import subprocess
        subprocess.run([sys.executable, "-m", "modal", "deploy", __file__], check=True)
    elif a[0] == "launch":
        run_id = time.strftime("%Y%m%d-%H%M%S")
        call = modal.Function.from_name(APP_NAME, "coordinator").spawn(run_id, a[1:])
        rec = {"run_id": run_id, "call_id": call.object_id, "kinds": a[1:], "launched": time.ctime()}
        (_runs_dir() / f"{run_id}.json").write_text(json.dumps(rec, indent=1))
        print(json.dumps(rec, indent=1))
    elif a[0] == "status":
        rec = json.loads((_runs_dir() / f"{a[1]}.json").read_text())
        try:
            m = modal.FunctionCall.from_id(rec["call_id"]).get(timeout=0)
        except TimeoutError:
            try:
                n = sum(1 for e in vol.listdir(f"/{a[1]}", recursive=True) if e.path.endswith(".json"))
            except Exception:
                n = 0
            print(f"running: {n} parts written")
            return
        print(f"finished: {len(m['done'])} done, {len(m['failed'])} failed")
        for f in m["failed"]:
            print("  FAILED", f)
    elif a[0] == "fetch":
        dest = Path(a[2]) / a[1]
        dest.mkdir(parents=True, exist_ok=True)
        n = 0
        for e in vol.listdir(f"/{a[1]}", recursive=True):
            if e.type == modal.volume.FileEntryType.FILE:
                (dest / Path(e.path).name).write_bytes(b"".join(vol.read_file(e.path)))
                n += 1
        print(f"fetched {n} files to {dest}")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
