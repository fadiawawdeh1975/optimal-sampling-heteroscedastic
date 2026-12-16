"""Code for "Optimal sampling for least-squares approximation under heteroscedastic noise"."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"          # summary tables (and raw/ per-replication tables)
FIGURES = ROOT / "figures"
CACHE = ROOT / "results" / "cache"  # regenerable intermediate files (not tracked by git)


def out_dir(sub=None):
    """Create and return results/ (or results/<sub>/)."""
    d = RESULTS / sub if sub else RESULTS
    d.mkdir(parents=True, exist_ok=True)
    return d
