from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, TypedDict

import numpy as np
import torch

Array = np.ndarray
Tensor = torch.Tensor

Input_function = Callable[[float | Array], float | Array]

StateNames = Literal["c1", "c2", "c3", "Tg", "q1", "q2", "q3", "Tp", "Tw"]

State = dict[StateNames, Array]

StateTensor = dict[StateNames, Tensor]


@dataclass(frozen=True)
class Input:
    Text: Input_function


InputArray = Array


class SimulationResult(TypedDict):
    t: Array
    y: Array
    u_array: InputArray
    s: State
