"""Private MAMMA HaMeR entry point in the existing ExMR runtime."""
from pathlib import Path
import json
import sys

sys.dont_write_bytecode = True
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from mocap.runtime_registry import activate

activate(root, 'exmr')
from mocap.mamma_hands import MARKER, run


def emit(kind, **value):
    print(MARKER+json.dumps(dict(type=kind, **value)), flush=True)


if len(sys.argv) != 2:
    raise ValueError('An explicit MAMMA hand request is required')
run(Path(sys.argv[1]), emit)
