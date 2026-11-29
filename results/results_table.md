# Results

k = 4 views per object, 200 objects per test split, one fixed start view per object (same for every method).
Agent rows are mean +/- std across 5 seeds (11, 22, 33, 44, 55). Baselines are single values.
fixed_seq uses the same views for every object with the same start view, fit on the training meshes (`results/fixed_seq_k4.npy`).

Columns:
- **Score**: final normalized area score, F(S) / F_all
- **Obj SD**: std of the final score across objects (agents: averaged over seeds)
- **AUC**: mean of the score curve over views 1..k
- **% greedy**: per object, (method - start) / (greedy - start), averaged
- **Binary**: fraction of visible patches seen at all
- **Rel. improvement**: relative improvement, (method - farthest) / (greedy - farthest) from mean scores; 0 = farthest-point, 1 = greedy (agents: per seed, then mean +/- std)

## Test seen (ModelNet10 classes, held-out objects)

| Method | Score | Obj SD | AUC | % greedy | Binary | Rel. improvement |
|---|---|---|---|---|---|---|
| random | 0.549 | 0.080 | 0.406 | 66.6 | 0.817 | -0.47 |
| farthest | 0.604 | 0.085 | 0.442 | 78.2 | 0.870 | 0.00 |
| fixed_seq | 0.656 | 0.062 | 0.479 | 87.5 | 0.894 | 0.46 |
| top_k_area | 0.645 | 0.090 | 0.466 | 84.5 | 0.885 | 0.36 |
| greedy | 0.719 | 0.070 | 0.519 | 100.0 | 0.910 | 1.00 |
| full | 0.705 +/- 0.004 | 0.074 | 0.480 +/- 0.004 | 97.2 +/- 0.8 | 0.893 +/- 0.002 | 0.88 +/- 0.04 |
| hist1 | 0.701 +/- 0.001 | 0.074 | 0.478 +/- 0.003 | 96.4 +/- 0.1 | 0.894 +/- 0.002 | 0.85 +/- 0.00 |
| nodirs | 0.698 +/- 0.005 | 0.076 | 0.471 +/- 0.007 | 95.8 +/- 0.9 | 0.892 +/- 0.002 | 0.82 +/- 0.04 |

## Test unseen (10 classes not used in training)

| Method | Score | Obj SD | AUC | % greedy | Binary | Rel. improvement |
|---|---|---|---|---|---|---|
| random | 0.534 | 0.090 | 0.400 | 66.0 | 0.835 | -0.61 |
| farthest | 0.596 | 0.082 | 0.436 | 79.6 | 0.881 | 0.00 |
| fixed_seq | 0.611 | 0.083 | 0.452 | 82.0 | 0.889 | 0.15 |
| top_k_area | 0.634 | 0.099 | 0.457 | 86.1 | 0.884 | 0.38 |
| greedy | 0.697 | 0.080 | 0.506 | 100.0 | 0.918 | 1.00 |
| full | 0.630 +/- 0.007 | 0.105 | 0.444 +/- 0.003 | 85.8 +/- 1.5 | 0.882 +/- 0.003 | 0.33 +/- 0.07 |
| hist1 | 0.629 +/- 0.005 | 0.104 | 0.445 +/- 0.003 | 85.7 +/- 1.0 | 0.884 +/- 0.003 | 0.33 +/- 0.04 |
| nodirs | 0.626 +/- 0.007 | 0.099 | 0.438 +/- 0.006 | 85.0 +/- 1.5 | 0.881 +/- 0.006 | 0.29 +/- 0.07 |

## Per-seed final score

| Condition | Split | s11 | s22 | s33 | s44 | s55 | Mean +/- SD |
|---|---|---|---|---|---|---|---|
| full | test seen | 0.708 | 0.698 | 0.709 | 0.705 | 0.706 | 0.705 +/- 0.004 |
| hist1 | test seen | 0.702 | 0.702 | 0.702 | 0.701 | 0.701 | 0.701 +/- 0.001 |
| nodirs | test seen | 0.702 | 0.691 | 0.699 | 0.702 | 0.696 | 0.698 +/- 0.005 |
| full | test unseen | 0.637 | 0.621 | 0.625 | 0.627 | 0.638 | 0.630 +/- 0.007 |
| hist1 | test unseen | 0.637 | 0.629 | 0.626 | 0.627 | 0.627 | 0.629 +/- 0.005 |
| nodirs | test unseen | 0.630 | 0.623 | 0.636 | 0.621 | 0.619 | 0.626 +/- 0.007 |

## Greedy vs. optimal (k = 3, test seen, baselines only)

| Method | Score | Obj SD | AUC | % greedy | Binary | Rel. improvement |
|---|---|---|---|---|---|---|
| random | 0.468 | 0.087 | 0.351 | 59.3 | 0.748 | -0.51 |
| farthest | 0.528 | 0.089 | 0.388 | 74.5 | 0.828 | 0.00 |
| top_k_area | 0.572 | 0.116 | 0.407 | 81.6 | 0.813 | 0.38 |
| greedy | 0.646 | 0.080 | 0.453 | 100.0 | 0.878 | 1.00 |
| optimal | 0.653 | 0.077 | 0.440 | 101.8 | 0.879 | 1.06 |

## Learning curves (training meshes, eval return = 10 x score gain)

Baseline returns on all 500 training meshes (k = 4, same fixed start views; from `results/eval_train_k4.json` via `src/train_returns.py`):

| Baseline | Score | Return |
|---|---|---|
| random | 0.547 | 3.248 |
| farthest | 0.604 | 3.823 |
| top_k_area | 0.633 | 4.108 |
| greedy | 0.713 | 4.910 |

Floor = random return (3.25): a run fails if it never reaches it. The random, farthest-point (3.82), and greedy (4.91) returns are the reference lines in the learning-curve figure.

| Condition | AUC | Final return | Failed | Minutes per run |
|---|---|---|---|---|
| full | 4.624 +/- 0.025 | 4.747 +/- 0.087 | 0/5 | 31.8 - 32.2 |
| hist1 | 4.616 +/- 0.018 | 4.724 +/- 0.090 | 0/5 | 31.9 - 32.3 |
| nodirs | 4.571 +/- 0.054 | 4.697 +/- 0.107 | 0/5 | 31.9 - 32.3 |

## Varied training classes

Same conditions, seeds, and settings, trained on 10 varied classes instead of ModelNet10:
chair, person, plant, cone, bowl, tent, keyboard, laptop, stairs, radio (50 objects per class, 500 in total).
Specs `nbv_div_full`, `nbv_div_hist1`, `nbv_div_nodirs`; outputs in `results/diverse/`.
fixed_seq is fit on the varied training meshes (`results/diverse/fixed_seq_k4.npy`).

### Test seen (varied classes, held-out objects)

| Method | Score | Obj SD | AUC | % greedy | Binary | Rel. improvement |
|---|---|---|---|---|---|---|
| random | 0.568 | 0.098 | 0.431 | 65.2 | 0.870 | -0.47 |
| farthest | 0.624 | 0.095 | 0.463 | 77.0 | 0.918 | 0.00 |
| fixed_seq | 0.682 | 0.085 | 0.506 | 87.0 | 0.939 | 0.48 |
| top_k_area | 0.676 | 0.103 | 0.507 | 85.3 | 0.934 | 0.43 |
| greedy | 0.744 | 0.084 | 0.551 | 100.0 | 0.949 | 1.00 |
| full | 0.713 +/- 0.003 | 0.091 | 0.508 +/- 0.007 | 93.0 +/- 0.5 | 0.936 +/- 0.001 | 0.74 +/- 0.02 |
| hist1 | 0.708 +/- 0.004 | 0.091 | 0.501 +/- 0.004 | 92.1 +/- 0.8 | 0.936 +/- 0.001 | 0.70 +/- 0.03 |
| nodirs | 0.709 +/- 0.002 | 0.092 | 0.505 +/- 0.006 | 92.2 +/- 0.5 | 0.934 +/- 0.002 | 0.71 +/- 0.02 |

### Test unseen (same 10 unseen classes and objects as above)

| Method | Score | Obj SD | AUC | % greedy | Binary | Rel. improvement |
|---|---|---|---|---|---|---|
| random | 0.534 | 0.090 | 0.400 | 66.0 | 0.835 | -0.61 |
| farthest | 0.596 | 0.082 | 0.436 | 79.6 | 0.881 | 0.00 |
| fixed_seq | 0.623 | 0.083 | 0.454 | 84.2 | 0.894 | 0.27 |
| top_k_area | 0.634 | 0.099 | 0.457 | 86.1 | 0.884 | 0.38 |
| greedy | 0.697 | 0.080 | 0.506 | 100.0 | 0.918 | 1.00 |
| full | 0.647 +/- 0.004 | 0.099 | 0.452 +/- 0.002 | 89.0 +/- 0.8 | 0.889 +/- 0.003 | 0.50 +/- 0.04 |
| hist1 | 0.641 +/- 0.005 | 0.096 | 0.448 +/- 0.002 | 87.8 +/- 1.0 | 0.886 +/- 0.001 | 0.44 +/- 0.05 |
| nodirs | 0.642 +/- 0.002 | 0.097 | 0.449 +/- 0.005 | 88.1 +/- 0.5 | 0.889 +/- 0.003 | 0.45 +/- 0.02 |

### Per-seed final score

| Condition | Split | s11 | s22 | s33 | s44 | s55 | Mean +/- SD |
|---|---|---|---|---|---|---|---|
| full | test seen (varied) | 0.709 | 0.712 | 0.714 | 0.713 | 0.716 | 0.713 +/- 0.003 |
| hist1 | test seen (varied) | 0.704 | 0.706 | 0.707 | 0.713 | 0.710 | 0.708 +/- 0.004 |
| nodirs | test seen (varied) | 0.708 | 0.707 | 0.709 | 0.712 | 0.708 | 0.709 +/- 0.002 |
| full | test unseen | 0.649 | 0.652 | 0.645 | 0.642 | 0.646 | 0.647 +/- 0.004 |
| hist1 | test unseen | 0.641 | 0.642 | 0.632 | 0.645 | 0.642 | 0.641 +/- 0.005 |
| nodirs | test unseen | 0.639 | 0.640 | 0.643 | 0.643 | 0.645 | 0.642 +/- 0.002 |

### Furniture vs. varied training on the unseen classes (full condition)

Relative improvement = (agent - farthest) / (greedy - farthest), per seed, then mean +/- std.

| Training classes | Score | Seed range | Relative improvement | % greedy |
|---|---|---|---|---|
| furniture (ModelNet10) | 0.630 +/- 0.007 | 0.621 - 0.638 | 0.33 +/- 0.07 | 85.8 +/- 1.5 |
| varied | 0.647 +/- 0.004 | 0.642 - 0.652 | 0.50 +/- 0.04 | 89.0 +/- 0.8 |

Per unseen class (20 objects each), final score averaged over the 5 seeds:

| Class | Furniture | Varied | Difference |
|---|---|---|---|
| bottle | 0.631 | 0.693 | +0.062 |
| bookshelf | 0.448 | 0.499 | +0.051 |
| vase | 0.574 | 0.601 | +0.027 |
| guitar | 0.748 | 0.773 | +0.025 |
| airplane | 0.711 | 0.722 | +0.012 |
| bench | 0.685 | 0.691 | +0.006 |
| cup | 0.573 | 0.576 | +0.004 |
| lamp | 0.580 | 0.583 | +0.003 |
| piano | 0.671 | 0.664 | -0.008 |
| car | 0.677 | 0.664 | -0.014 |

### Learning curves (varied training meshes)

Baseline returns on the 500 varied training meshes (from `results/diverse/eval_train_div_k4.json`):

| Baseline | Score | Return |
|---|---|---|
| random | 0.567 | 3.202 |
| farthest | 0.620 | 3.727 |
| top_k_area | 0.675 | 4.279 |
| greedy | 0.744 | 4.966 |

| Condition | AUC | Final return | Failed | Minutes per run |
|---|---|---|---|---|
| full | 4.611 +/- 0.022 | 4.801 +/- 0.164 | 0/5 | 31.0 - 31.2 |
| hist1 | 4.582 +/- 0.031 | 4.788 +/- 0.180 | 0/5 | 31.0 - 31.4 |
| nodirs | 4.564 +/- 0.034 | 4.775 +/- 0.159 | 0/5 | 31.2 - 31.2 |

## Compute

Each matrix: 15 runs x 5M frames on one NVIDIA RTX 5090, 3 runs in parallel (about 2,500 fps each), about 31-32 minutes per run, about 2 h 40 min per matrix. Two matrices (furniture and varied training): 30 runs, about 5 h 20 min.
