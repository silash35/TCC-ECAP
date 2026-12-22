from typing import Any

import numpy as np

from model.types import Array, Input


def make_Text(rng: np.random.Generator):
    random_values = rng.uniform(280, 350, size=10)

    amplitudes = rng.uniform(15, 40, size=4)
    periods = rng.uniform(1000, 10000, size=4)
    offsets = rng.uniform(290, 320, size=4)

    def Text(t: float | Array, op: Any = np):
        output = op.ones_like(t) * 290.0

        spacing = 3000.0

        output = op.where(t >= 1 * spacing, 350.0, output)
        output = op.where(t >= 2 * spacing, 303.0, output)

        for i, value in enumerate(random_values):
            output = op.where(t >= (3 + i) * spacing, value, output)

        for i in range(4):
            output = op.where(
                t >= (14 + i) * spacing,
                offsets[i] + amplitudes[i] * op.sin(t / periods[i]),
                output,
            )

        output = op.where(t >= 17 * spacing, 280.0, output)

        output = op.where(
            t >= 19 * spacing,
            offsets[3] + amplitudes[3] * op.sin(t / periods[3]),
            output,
        )

        return output

    return Text


rng_train = np.random.default_rng(42)
rng_test = np.random.default_rng(23)

u_train = Input(Text=make_Text(rng_train))
u_test = Input(Text=make_Text(rng_test))
