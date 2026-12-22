# Modelagem Orientada a Dados e Controle Preditivo Aplicados a Processos de Adsorção por Modulação de Pressão

Code and materials for my undergraduate thesis _“Modelagem Orientada a Dados e Controle Preditivo Aplicados a Processos de Adsorção por Modulação de Pressão”_, presented in Control and Process Automation Engineering at the Federal University of Bahia (UFBA), 2026.

The work has two parts:

- **PINN surrogate (this repository):** a Physics-Informed Neural Network for the PSA adsorption step, deployed on a Raspberry Pi 4.
- **Predictive control:** a comparison between a conventional MPC and an Infinite Horizon MPC (IHMPC) using an identified ARX model. Its code is available at [silash35/BOGE-2026](https://github.com/silash35/BOGE-2026).

## Structure

| Folder     | Description                                                          |
| ---------- | -------------------------------------------------------------------- |
| `src/`     | Notebooks, phenomenological model (`model/`), and utilities (`lib/`) |
| `export/`  | Simulation data, trained models, and benchmarks                      |
| `figures/` | Generated figures                                                    |
| `LaTeX/`   | Thesis and slides, in Portuguese                                     |

## Running

Install the dependencies with [uv](https://docs.astral.sh/uv/):

    uv sync

Then run the notebooks in `src/`.
