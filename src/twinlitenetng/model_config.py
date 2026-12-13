from typing import TypedDict


class ModelConfig(TypedDict):
    p: int
    q: int
    channels: tuple[int, int, int, int, int]


CHANNELS = 3
MODEL_CONFIGS: dict[str, ModelConfig] = {
    "nano": {"p": 1, "q": 1, "channels": (4, 8, 16, 32, 64)},
    "small": {"p": 2, "q": 3, "channels": (8, 16, 32, 64, 128)},
    "medium": {"p": 3, "q": 5, "channels": (16, 32, 64, 128, 256)},
    "large": {"p": 5, "q": 7, "channels": (32, 64, 128, 256, 512)},
}
