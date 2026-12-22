import os
import time

import hickle as hkl
import numpy as np
import torch
from notifypy import Notify

from model.types import SimulationResult


def mean_square(x: torch.Tensor) -> torch.Tensor:
    return torch.mean(x**2)


def normalize(
    x: torch.Tensor, x_min: torch.Tensor, x_max: torch.Tensor
) -> torch.Tensor:
    return ((x - x_min) / (x_max - x_min)) * 2 - 1


def denormalize(
    x: torch.Tensor, x_min: torch.Tensor, x_max: torch.Tensor
) -> torch.Tensor:
    return ((x + 1) / 2) * (x_max - x_min) + x_min


def timer(func, *args):
    start_time = time.monotonic()
    result = func(*args)
    elapsed_time = time.monotonic() - start_time
    return result, elapsed_time


def benchmark(func, benchmark_file: str, *args):
    if os.path.exists(benchmark_file):
        print("Benchmark file already exists. Skipping benchmark.")
        return

    times = np.zeros(100)
    for i in range(100):
        print(f"Iteration {i + 1}/100")
        _, elapsed_time = timer(func, *args)
        times[i] = elapsed_time

    hkl.dump(times, benchmark_file)


def save_simulation(simulation: SimulationResult, filename: str):
    hkl.dump(simulation, filename)


def load_simulation(filename: str) -> SimulationResult:
    return hkl.load(filename)


def notify_training_end():
    notification = Notify()
    notification.application_name = "PyTorch"
    notification.title = "Your neural network has finished training!"
    notification.message = "Check the results now."
    notification.send(block=False)
