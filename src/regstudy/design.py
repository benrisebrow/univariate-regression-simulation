"""Covariate designs, independent data streams, and scenario definitions."""

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np

from .functions import FUNCTIONS

STREAMS = ("train", "test", "cv", "forest", "neural")
FUNCTION_IDS = {name: number for number, name in enumerate(FUNCTIONS)}
MAIN_CONFIG = Path("configs/main.json")


def uniform(rng, size):
    return rng.uniform(0, 1, size=size)


DESIGNS = {"uniform": uniform}


@dataclass(frozen=True, order=True)
class Scenario:
    function: str
    n: int
    sigma: float


@dataclass(frozen=True)
class Config:
    design: str
    master_seed: int
    namespace: int
    functions: tuple[str, ...]
    sample_sizes: tuple[int, ...]
    noise_levels: tuple[float, ...]
    repetitions: int
    test_size: int
    batch_size: int

    @property
    def scenarios(self):
        return tuple(
            Scenario(function, n, sigma)
            for function in self.functions
            for sigma in self.noise_levels
            for n in self.sample_sizes
        )


def load_config(path=None):
    if path is None:
        # The fixed main design also works from an installed package.
        return Config("uniform", 20261207, 0, tuple(FUNCTIONS), (100, 500, 2000), (0.25, 1.0), 200, 20_000, 10)
    source = json.loads(Path(path).read_text())
    source["functions"] = tuple(FUNCTIONS if source["functions"] == "all" else source["functions"])
    source["sample_sizes"] = tuple(source["sample_sizes"])
    source["noise_levels"] = tuple(source["noise_levels"])
    config = Config(**source)
    if config.design not in DESIGNS:
        raise ValueError(f"Unknown covariate design {config.design!r}")
    if not config.functions or any(name not in FUNCTIONS for name in config.functions):
        raise ValueError("Specify at least one recognised regression function")
    for sequence in (config.functions, config.sample_sizes, config.noise_levels):
        if len(sequence) != len(set(sequence)):
            raise ValueError("Configuration contains duplicate scenario levels")
    if not config.sample_sizes or min(config.sample_sizes) < 10:
        raise ValueError("Training sizes must be at least 10")
    if not config.noise_levels or any(
        sigma < 0 or not np.isfinite(sigma) or round(sigma * 100) / 100 != sigma for sigma in config.noise_levels
    ):
        raise ValueError("Noise levels must be finite, nonnegative, and given to at most two decimal places")
    if min(config.repetitions, config.test_size, config.batch_size) < 1:
        raise ValueError("Repetition, test and batch sizes must be positive")
    return config


def derive_seeds(config, scenario, repetition):
    """Derive independently keyed streams, with uint32 seeds for sklearn."""
    entropy = (
        config.master_seed, config.namespace, FUNCTION_IDS[scenario.function],
        scenario.n, round(scenario.sigma * 100), repetition,
    )
    seeds = {}
    for stream_id, stream in enumerate(STREAMS):
        dtype = np.uint32 if stream in ("cv", "forest") else np.uint64
        seeds[stream] = int(np.random.SeedSequence((*entropy, stream_id)).generate_state(1, dtype=dtype)[0])
    return seeds


def generate_sample(design, function, size, sigma, seed):
    """Generate one X/Y sample, preserving original ordering."""
    rng = np.random.Generator(np.random.PCG64(seed))
    x = DESIGNS[design](rng, size)
    y = FUNCTIONS[function](x) + rng.normal(0, sigma, size=size)
    x.setflags(write=False)
    y.setflags(write=False)
    return x, y


def generate_data(config, scenario, seeds):
    training = generate_sample(config.design, scenario.function, scenario.n, scenario.sigma, seeds["train"])
    test = generate_sample(config.design, scenario.function, config.test_size, scenario.sigma, seeds["test"])
    return training, test
