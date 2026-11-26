"""Run hebb/hebb1/recovery_pilot.py on one Modal CPU container (the local machine is shared). From the repo root:
uv run --with modal python -m modal run hebb/hebb1/recovery_modal.py
Writes site/data/hebb/recovery/pilot.json locally (same file the local run writes).
"""
from pathlib import Path

import modal

CPUS = 16
app = modal.App('hebb-recovery-pilot')
image = (modal.Image.debian_slim(python_version='3.12')
         .pip_install('numpy==2.5.5', 'scipy==1.18.1', 'cvxpy==1.9.3')
         .env({'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'WORKERS': str(CPUS)})
         .add_local_python_source('hebb'))


@app.function(image=image, cpu=CPUS, memory=16384, timeout=3600)
def run() -> str:
    from hebb.hebb1 import recovery_pilot as rp
    rp.OUT = Path('/tmp/pilot.json')
    rp.main()
    return rp.OUT.read_text()


@app.local_entrypoint()
def main():
    text = run.remote()
    OUT = Path(__file__).resolve().parents[2] / 'site/data/hebb/recovery/pilot.json'
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text)
    print('Wrote', OUT, len(text), 'bytes')
