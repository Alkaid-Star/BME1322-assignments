"""Protocol-compatible desktop AI: keep az/ and models/ beside this file.

Exported as gomoku_az.py in the downloadable local bundle.
"""
import hashlib
import importlib
import importlib.util
import os
from pathlib import Path
import sys

NAME = 'AlphaZero Universal v2 Network + v3 Search (CPU)'

# Default native math libraries to one thread before importing NumPy/PyTorch.
for _option in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_option, '1')

_ROOT = Path(__file__).resolve().parent
# Load a private package by absolute path: GUI import-by-file works from any cwd,
# and another project/package named az cannot shadow the bundled implementation.
_PACKAGE = '_gomoku_az_v3_' + hashlib.sha256(str(_ROOT).encode()).hexdigest()[:16]
if _PACKAGE not in sys.modules:
    _spec = importlib.util.spec_from_file_location(
        _PACKAGE, _ROOT/'az'/'__init__.py', submodule_search_locations=[str(_ROOT/'az')])
    if _spec is None or _spec.loader is None:
        raise ImportError('AI runtime missing; keep the entire extracted folder together')
    _module = importlib.util.module_from_spec(_spec)
    sys.modules[_PACKAGE] = _module
    _spec.loader.exec_module(_module)
_DesktopAI = importlib.import_module(_PACKAGE+'.inference_v3').DesktopAI


class GomokuAI(_DesktopAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length,
                         weights_path=_ROOT/'models'/'alphazero_v3'/'network_selected.pt')
