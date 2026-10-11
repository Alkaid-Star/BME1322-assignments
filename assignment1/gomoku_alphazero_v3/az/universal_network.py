"""One rule-conditioned network for every assignment rule (5 <= N <= 15)."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .encoding import encode, transform_spatial
from .game import State
from .network import ResidualBlock

ENCODING_VERSION = "relative6-nk-v1"
INPUT_CHANNELS = 6
RULE_SCALE = 15.0
ALL_RULES = tuple((n, k) for n in range(5, 16) for k in range(3, n + 1))


def validate_rule(n, k):
    State._validate_rules(n, k)
    if n > 15:
        raise ValueError("Universal v1 supports assignment boards 5 <= N <= 15")


def rule_planes(planes, n, k):
    validate_rule(n, k)
    if planes.shape != (4, n, n):
        raise ValueError("Expected the legacy four relative planes")
    rules = np.empty((2, n, n), dtype=np.float32)
    rules[0].fill(n / RULE_SCALE)
    rules[1].fill(k / RULE_SCALE)
    return np.concatenate((planes, rules), axis=0)


def encode_universal(state):
    return rule_planes(encode(state), state.board_size, state.win_length)


def augment_universal(planes, policy, mask, symmetry):
    n = planes.shape[-1]
    if planes.shape != (6, n, n) or policy.shape != (n*n,) or mask.shape != (n*n,):
        raise ValueError("Universal encoding, policy and mask shapes disagree")
    return (transform_spatial(planes, symmetry),
            transform_spatial(policy.reshape(n, n), symmetry).reshape(-1),
            transform_spatial(mask.reshape(n, n), symmetry).reshape(-1))


@dataclass(frozen=True)
class UniversalNetworkConfig:
    channels: int = 32
    blocks: int = 2
    encoding_version: str = ENCODING_VERSION

    def __post_init__(self):
        if type(self.channels) is not int or self.channels < 2:
            raise ValueError("channels must be an integer >= 2")
        if type(self.blocks) is not int or self.blocks < 1:
            raise ValueError("blocks must be a positive integer")
        if self.encoding_version != ENCODING_VERSION:
            raise ValueError("Unsupported universal encoding; legacy weights need explicit conversion")


class UniversalPolicyValueNet(nn.Module):
    """Dynamic spatial policy and pooled value; one native N per minibatch.

    K may differ between examples in a batch. GroupNorm has no cross-example
    statistics. No padding, board mask, or fixed-size fully connected policy.
    """

    def __init__(self, config=None):
        super().__init__()
        self.config = config or UniversalNetworkConfig()
        c = self.config.channels
        self.stem = nn.Sequential(nn.Conv2d(6, c, 3, padding=1, bias=False),
                                  nn.GroupNorm(1, c), nn.ReLU())
        self.blocks = nn.Sequential(*(ResidualBlock(c) for _ in range(self.config.blocks)))
        self.policy_head = nn.Sequential(nn.Conv2d(c, 2, 1), nn.ReLU(),
                                         nn.Conv2d(2, 1, 1), nn.Flatten(1))
        self.value_head = nn.Sequential(nn.Conv2d(c, 4, 1), nn.ReLU(),
                                        nn.AdaptiveAvgPool2d(1), nn.Flatten(1),
                                        nn.Linear(4, c), nn.ReLU(), nn.Linear(c, 1), nn.Tanh())

    def forward(self, planes):
        if (planes.ndim != 4 or planes.shape[0] < 1 or planes.shape[1] != 6
                or planes.shape[2] != planes.shape[3] or not 5 <= planes.shape[2] <= 15):
            raise ValueError("Expected batch x 6 x N x N with 5 <= N <= 15")
        features = self.blocks(self.stem(planes))
        return self.policy_head(features), self.value_head(features).squeeze(-1)


class UniversalEvaluator:
    def __init__(self, model):
        if not isinstance(model, UniversalPolicyValueNet):
            raise TypeError("Use a universal model with six-plane rule encoding")
        self.model = model.eval()

    def __call__(self, state):
        validate_rule(state.board_size, state.win_length)
        if state.terminal:
            raise ValueError("Use the exact game result for terminal positions")
        planes = torch.from_numpy(encode_universal(state)).unsqueeze(0)
        device = next(self.model.parameters()).device
        self.model.eval()
        with torch.inference_mode():
            logits, value = self.model(planes.to(device))
        return logits[0].cpu().numpy().astype(np.float64), float(value[0].item())
