"""Desktop inference only: selected universal network and ThreatPUCT v3.

No training, Slurm, absolute workspace paths or downloads are required.
"""
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time

# Import NumPy first: Conda MKL may conflict with PyTorch's OpenMP library when
# an inherited MKL_THREADING_LAYER=INTEL reaches a fresh GUI spawn process.
import numpy as np
import torch

from .game import State
from .mcts import SearchConfig
from .mcts_v3 import ThreatPUCT
from .tactics_v2 import segments
from .universal_network import UniversalEvaluator, UniversalNetworkConfig, UniversalPolicyValueNet, validate_rule


SELECTED_SHA256 = 'a36787132049cf14a15dfe3dc7b9286232e0e5f4383cff4cb57b0d4da5ea731e'


def load_selected_network(path):
    """Load the bundled, integrity-checked CPU checkpoint without training imports."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Model weights missing: {path}. Keep the whole extracted AI folder together.')
    if hashlib.sha256(path.read_bytes()).hexdigest() != SELECTED_SHA256:
        raise ValueError('Bundled model checksum mismatch; restore the original network_selected.pt')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload.get('format') != 'az-universal-network-v1':
        raise ValueError('Expected the selected universal network export')
    config = UniversalNetworkConfig(**payload['network'])
    with torch.random.fork_rng(devices=[]):
        model = UniversalPolicyValueNet(config)
    model.load_state_dict(payload['model'], strict=True)
    digest = hashlib.sha256(json.dumps(asdict(model.config), sort_keys=True).encode())
    for name, tensor in sorted(model.state_dict().items()):
        tensor = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        digest.update(tensor.numpy().tobytes())
    if digest.hexdigest() != payload['model_id']:
        raise ValueError('Model tensor digest mismatch')
    return model.eval(), payload['model_id']


class DesktopAI:
    """One instance per game; model initialization is outside the move budget."""
    def __init__(self, player_id, board_size, win_length, *, weights_path):
        if type(player_id) is not int or player_id not in (1, 2):
            raise ValueError('player_id must be 1 (black) or 2 (white)')
        validate_rule(board_size, win_length)
        self.player_id, self.board_size, self.win_length = player_id, board_size, win_length
        # Small, serial CPU inference; these settings affect the hosting process.
        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                # PyTorch disallows resetting this after another host model ran.
                # This eager network does not launch parallel inter-op tasks.
                pass
        begin = time.perf_counter()
        self.model, self.model_id = load_selected_network(weights_path)
        evaluator = UniversalEvaluator(self.model)
        # Warm up kernels and rule-window cache before the first timed move.
        evaluator(State.new(board_size, win_length))
        segments(board_size, win_length)
        self.engine = ThreatPUCT(evaluator, SearchConfig(simulations=10**9), seed=42)
        self.initialization_seconds = time.perf_counter()-begin
        self.stats = {}

    def get_move(self, board, last_opponent_move, time_limit):
        """Return zero-based (row, col); board uses Python integers 0/1/2."""
        begin = time.perf_counter()
        self.stats = {}
        if isinstance(time_limit, bool) or not isinstance(time_limit, (int, float)) or not math.isfinite(time_limit) or time_limit < 0:
            raise ValueError('time_limit must be finite and nonnegative, in seconds')
        if len(board) != self.board_size:
            raise ValueError('Board size differs from this AI instance')
        last = None
        if last_opponent_move is not None:
            if (not isinstance(last_opponent_move, (tuple, list)) or len(last_opponent_move) != 2
                    or any(type(v) is not int or not 0 <= v < self.board_size for v in last_opponent_move)):
                raise ValueError('last_opponent_move must be an in-bounds (row, col), or None')
            last = last_opponent_move[0]*self.board_size+last_opponent_move[1]
        state = State.from_board(board, self.win_length, self.player_id, last)
        if state.terminal:
            raise ValueError('Cannot request a move after game over')
        remaining = max(0., time_limit-(time.perf_counter()-begin))
        result = self.engine.search(state, time_limit=remaining, add_root_noise=False)
        self.stats = dict(asdict(result.stats), root_tactic=result.root_tactic,
                          proof_line=list(result.proof_line), model_id=self.model_id,
                          search_version='ThreatPUCT v3', device='cpu')
        self.stats['search_elapsed'] = self.stats['elapsed']
        self.stats['elapsed'] = time.perf_counter()-begin
        self.stats['budget_seconds'] = time_limit
        self.stats['over_budget'] = self.stats['elapsed'] > time_limit
        return divmod(result.action, self.board_size)
