"""Small residual policy/value network for one explicitly configured N/K."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .encoding import ENCODING_VERSION, INPUT_CHANNELS, encode
from .game import State


@dataclass(frozen=True)
class NetworkConfig:
    board_size: int = 5
    win_length: int = 3
    channels: int = 32
    blocks: int = 2
    encoding_version: str = ENCODING_VERSION

    def __post_init__(self):
        State._validate_rules(self.board_size, self.win_length)
        if type(self.channels) is not int or self.channels < 2:
            raise ValueError("channels must be an integer >= 2")
        if type(self.blocks) is not int or self.blocks < 1:
            raise ValueError("blocks must be a positive integer")
        if self.encoding_version != ENCODING_VERSION:
            raise ValueError("Unsupported input encoding")


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(1, channels), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(1, channels),
        )

    def forward(self, x):
        return torch.relu(x + self.layers(x))


class PolicyValueNet(nn.Module):
    """GroupNorm makes a position's prediction independent of batch companions."""

    def __init__(self, config=None):
        super().__init__()
        self.config = config or NetworkConfig()
        c = self.config.channels
        self.stem = nn.Sequential(nn.Conv2d(INPUT_CHANNELS, c, 3, padding=1, bias=False),
                                  nn.GroupNorm(1, c), nn.ReLU())
        self.blocks = nn.Sequential(*(ResidualBlock(c) for _ in range(self.config.blocks)))
        self.policy_head = nn.Sequential(nn.Conv2d(c, 2, 1), nn.ReLU(),
                                         nn.Conv2d(2, 1, 1), nn.Flatten(1))
        self.value_head = nn.Sequential(nn.Conv2d(c, 4, 1), nn.ReLU(),
                                        nn.AdaptiveAvgPool2d(1), nn.Flatten(1),
                                        nn.Linear(4, c), nn.ReLU(), nn.Linear(c, 1), nn.Tanh())

    def forward(self, planes):
        n = self.config.board_size
        if planes.ndim != 4 or tuple(planes.shape[1:]) != (INPUT_CHANNELS, n, n):
            raise ValueError("Expected batch x 4 x configured N x N input")
        features = self.blocks(self.stem(planes))
        return self.policy_head(features), self.value_head(features).squeeze(-1)


class NeuralEvaluator:
    """Own a frozen inference copy or stop training before constructing this wrapper."""

    def __init__(self, model):
        self.model = model.eval()

    def __call__(self, state):
        config = self.model.config
        if (state.board_size, state.win_length) != (config.board_size, config.win_length):
            raise ValueError("State N/K does not match the model's training configuration")
        if state.terminal:
            raise ValueError("Evaluate terminal states with exact game rules")
        device = next(self.model.parameters()).device
        planes = torch.from_numpy(encode(state)).unsqueeze(0).to(device)
        self.model.eval()
        with torch.inference_mode():
            logits, value = self.model(planes)
        return logits[0].cpu().numpy().astype(np.float64), float(value[0].item())
