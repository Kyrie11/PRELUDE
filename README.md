# PCI Planner (nuPlan) – Reference Implementation

This folder contains a **runnable** reference implementation that integrates a
PyTorch planner model into the **nuPlan devkit** training + simulation pipeline.

It is designed to be the *engineering starting point* for the method described
in your `final_method_v2.md`.

## What you get

- `PCIPlannerModel` (nuPlan `TorchModuleWrapper`):
  - Uses nuPlan **Agents + VectorMap** features.
  - Outputs an ego future trajectory (8s horizon by default) so it can be used
    with nuPlan's `MLPlanner`.
  - Exposes auxiliary heads (`template_*`, `pref_*`) that correspond to modules
    in your paper.

- A utility script to **print metrics** from a simulation experiment folder:
  - `python -m pci_nuplan.scripts.print_metrics --exp_dir <SIM_OUTPUT_DIR>`

## 1) Install

1. Install nuPlan devkit following the official instructions.
2. Install this package:

```bash
cd pci_nuplan
pip install -e .
```

## 2) Train (imitation)

This reference model is compatible with the standard imitation-learning
objective used by the nuPlan devkit.

The simplest path is to start from an existing baseline training config (e.g.
`training_simple_vector_model`) and override the model target.

Example (you may need to adapt config names to your nuPlan version):

```bash
python -m nuplan.planning.script.run_training \
  +training=training_simple_vector_model \
  model._target_=pci_nuplan.models.pci_planner_model.PCIPlannerModel \
  model.num_modes=1 \
  model.embed_dim=256
```

> Note: nuPlan uses Hydra configs. The exact config group name may differ.

## 3) Simulate + metrics

Use `MLPlanner` with your trained checkpoint. Example:

```bash
python -m nuplan.planning.script.run_simulation \
  planner=ml_planner \
  planner.ml_planner.checkpoint_path=/path/to/your.ckpt \
  planner.ml_planner.model_config._target_=pci_nuplan.models.pci_planner_model.PCIPlannerModel
```

After the simulation finishes, print metrics:

```bash
python -m pci_nuplan.scripts.print_metrics --exp_dir /path/to/nuplan/exp/<...>
```

## Notes / limitations

- The full paper method (EB-STM beam search, PCI selection, CVaR, etc.) requires
  additional targets (e.g., other agents' futures) and more integration work.
- This repo provides the **core nuPlan plumbing** plus the network skeleton so
  you can iterate quickly.
