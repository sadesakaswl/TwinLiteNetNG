import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict


type Task = Literal["DA", "LL"]
type TaskSelection = Literal["both", "DA", "LL"]
TASKS = ("both", "DA", "LL")


def selected_tasks(task: TaskSelection) -> tuple[Task, ...]:
    return ("DA", "LL") if task == "both" else (task,)


@dataclass(frozen=True, slots=True)
class Hyperparameters:
    lr: float = 0.0005
    alpha1: float = 0.7
    gamma1: float = 1.33333333333
    alpha2: float = 0.9
    gamma2: float = 1.33333333333
    alpha3: float = 0.25
    gamma3: float = 2.0
    weight_decay: float = 0.0005
    momentum: float = 0.9
    muon_momentum: float = 0.95
    eps: float = 1e-8
    degrees: float = 10
    translate: float = 0.1
    scale: float = 0.5
    shear: float = 0.0
    hgain: float = 0.015
    sgain: float = 0.7
    vgain: float = 0.4
    width_crop: int = 960
    height_crop: int = 540
    prob_perspective: float = 0.5
    prob_hsv: float = 0.5
    prob_flip: float = 0.5
    prob_bilateral: float = 0.1
    prob_gaussian: float = 0.1
    prob_crop: float = 0.1
    prob_tire_mark: float = 0.30
    prob_asphalt_crack: float = 0.30
    prob_pothole: float = 0.30
    prob_asphalt_patch: float = 0.30
    prob_crack_seal: float = 0.30
    prob_road_surface_guidance: float = 0.60
    prob_road_shadow: float = 0.30
    prob_wet_road: float = 0.30
    prob_faded_lane: float = 0.30
    road_shadow_strength: float = 0.75
    wet_road_strength: float = 0.75
    faded_lane_strength: float = 0.75

    @classmethod
    def load(cls, path: Path | None) -> Hyperparameters:
        if path is None:
            return cls()
        with path.open("rb") as file:
            values = tomllib.load(file)
        for key, value in values.items():
            if key in {"width_crop", "height_crop"}:
                if type(value) is not int or value < 1:
                    raise ValueError(f"{key} must be a positive integer")
            elif type(value) not in {int, float}:
                raise ValueError(f"{key} must be numeric")
            if (key.startswith("prob_") or key.endswith("_strength")) and not 0 <= value <= 1:
                raise ValueError(f"{key} must be between 0 and 1")
        unknown = values.keys() - cls.__dataclass_fields__.keys()
        if unknown:
            raise ValueError(f"Unknown hyperparameters: {', '.join(sorted(unknown))}")
        return cls(**values)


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
