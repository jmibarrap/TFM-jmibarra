# loop24 stage 1: minimal run snapshot

Minimal snapshot of the thesis repository: only the files `step1/loop24/stage1.py` needs, in the original folder layout. Branch of origin: `claude/pcf-conjecture-algorithm-b6be0e`. The design is in `step1/loop24/PREREG.md`; the deviations are in `step1/loop24/DEVIATIONS.md`.

## Setup (Python 3.13)
    pip install -r requirements.txt

## Run (from step1/loop24; W = number of cores minus 2)
Linux or macOS:

    cd step1/loop24
    PYTHONHASHSEED=0 python stage1.py run W > stage1.log 2>&1

Windows PowerShell:

    cd step1/loop24
    $env:PYTHONHASHSEED = "0"; python stage1.py run W > stage1.log 2>&1

- PYTHONHASHSEED=0 is required: it makes the network structure search reproducible (registered).
- The run is resumable per run: if it stops, run the same command again.
- Expect about 5 GB of RAM and 3-5 h on 14 workers.
- At the end it writes stage1.txt and stage1.pkl.

## Bring back
`step1/loop24/state1/`, `cache1.pkl`, `stage1.log`, `stage1.txt` and `stage1.pkl`.
