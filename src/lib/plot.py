import matplotlib.pyplot as plt
from matplotlib import colors as mcolors

from model.contants import PhysicalConstants as C
from model.types import InputArray, State

colors = list(mcolors.TABLEAU_COLORS.keys())

plt.rcParams.update(
    {
        "figure.figsize": (16, 6),
        "figure.constrained_layout.use": True,
        "axes.grid": True,
        # 'figure.dpi': 300,
        "font.size": 16,
        "scatter.marker": ".",
        "lines.linewidth": 2,
    }
)

save_folder = "../figures/"


def _save_or_show(filename: str | None = None):
    if filename is not None:
        plt.savefig(save_folder + filename + ".png")
        plt.close()
    else:
        plt.show()


def plot_loss(train_loss, model_name):
    plt.figure()
    plt.plot(train_loss)
    plt.xlabel("Época")
    plt.ylabel("Custo")

    _save_or_show(f"loss-{model_name}")


def _breakthrough_curves(s: State):
    return (s["c1"][-1] / C.c10, s["c2"][-1] / C.c20, s["c3"][-1] / C.c30)


def plot_results(t, s: State, u_array: InputArray, filename: str | None = None):
    t_h = t / 3600.0
    c1co, c2co, c3co = _breakthrough_curves(s)
    Text = u_array[0]

    _, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

    # Entrada
    axes[0].plot(t_h, Text, label="T$_{ext}$")
    axes[0].set_ylabel("Temperatura / K")
    axes[0].legend()

    # Curvas C/C0 na saída
    axes[1].plot(t_h, c1co, label="H$_2$")
    axes[1].plot(t_h, c2co, label="CH$_4$")
    axes[1].plot(t_h, c3co, label="CO$_2$")
    axes[1].set_ylabel("C/C$_0$")
    axes[1].legend()

    # Temperatura do gás
    indices = [0, len(s["Tg"]) // 2, len(s["Tg"]) - 1]

    for i in indices:
        axes[2].plot(t_h, s["Tg"][i], label=f"Z={i}")

    axes[2].set_xlabel("Tempo / h")
    axes[2].set_ylabel("Tg / K")
    axes[2].legend()

    _save_or_show(filename)


def plot_comparison(
    t,
    s1: State,
    s2: State,
    u_array: InputArray,
    labels: tuple[str, str],
    filename: str | None = None,
):
    t_h = t / 3600.0
    c1co_1, c2co_1, c3co_1 = _breakthrough_curves(s1)
    c1co_2, c2co_2, c3co_2 = _breakthrough_curves(s2)

    _, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

    # Entrada
    axes[0].plot(t_h, u_array[0], label="T$_{ext}$")
    axes[0].set_ylabel("Temperatura / K")
    axes[0].legend()

    ref_style = {"linestyle": "dotted", "linewidth": 5}

    # CH4 e CO2
    axes[1].plot(t_h, c2co_2, label=f"CH$_4$ ({labels[1]})", **ref_style)
    axes[1].plot(t_h, c3co_2, label=f"CO$_2$ ({labels[1]})", **ref_style)
    axes[1].plot(t_h, c2co_1, label=f"CH$_4$ ({labels[0]})")
    axes[1].plot(t_h, c3co_1, label=f"CO$_2$ ({labels[0]})")
    axes[1].set_ylabel("C/C$_0$")
    axes[1].legend()

    # H2
    axes[2].plot(t_h, c1co_2, label=f"H$_2$ ({labels[1]})", **ref_style)
    axes[2].plot(t_h, c1co_1, label=f"H$_2$ ({labels[0]})", color="tab:green")
    axes[2].set_xlabel("Tempo / h")
    axes[2].set_ylabel("C/C$_0$")
    axes[2].legend()

    _save_or_show(filename)
