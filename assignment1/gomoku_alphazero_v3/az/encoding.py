"""Current-player encoding, legal masks and matching D4 transformations."""

import numpy as np

from .game import State

ENCODING_VERSION = "relative4-v1"
INPUT_CHANNELS = 4


def encode(state: State):
    n = state.board_size
    board = np.asarray(state.cells).reshape(n, n)
    planes = np.zeros((INPUT_CHANNELS, n, n), dtype=np.float32)
    planes[0] = board == state.to_play
    planes[1] = board == 3 - state.to_play
    if state.last_move is not None:
        planes[2].flat[state.last_move] = 1
    planes[3].fill(state.to_play == 1)
    return planes


def legal_mask(state: State):
    mask = np.zeros(len(state.cells), dtype=bool)
    mask[list(state.legal_actions())] = True
    return mask


def transform_spatial(array, symmetry):
    """0..3 rotations; 4..7 horizontal reflection followed by rotation."""
    if type(symmetry) is not int or not 0 <= symmetry < 8:
        raise ValueError("symmetry must be an integer in [0, 8)")
    array = np.asarray(array)
    if array.ndim < 2 or array.shape[-1] != array.shape[-2]:
        raise ValueError("The last two axes must form a square")
    if symmetry >= 4:
        array = np.flip(array, axis=-1)
    return np.rot90(array, symmetry % 4, axes=(-2, -1)).copy()


def augment(planes, policy, mask, symmetry):
    n = planes.shape[-1]
    if planes.shape != (INPUT_CHANNELS, n, n) or policy.shape != (n * n,) or mask.shape != (n * n,):
        raise ValueError("Encoding, policy and mask shapes disagree")
    return (transform_spatial(planes, symmetry),
            transform_spatial(policy.reshape(n, n), symmetry).reshape(-1),
            transform_spatial(mask.reshape(n, n), symmetry).reshape(-1))
