#!/usr/bin/env bash
# Reproduce every table and figure of the paper (about 1.5 hours on a two-core machine).
# Each script can also be run on its own; see README.md.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}

$PY experiments/sec6_constants.py
$PY experiments/sec6_large_opt.py
$PY experiments/sec6_lower_bounds.py
$PY experiments/sec6_unknown_noise.py
$PY experiments/lemma_boundary_layer.py
$PY applications/spread_option.py
$PY applications/heston_reference.py
$PY applications/heston_study.py
$PY applications/heston_tail_risk.py
$PY figures/make_figures.py
