# Learning Next-Best-View Policies for Object Coverage

A PPO agent (SLM-Lab, custom CNN) picks k = 4 views of a ModelNet40 object to see
as much of its surface as possible. All commands run from the repo root.

| Path | Contents |
|---|---|
| `data_setup.sh` | ModelNet40 download and setup |
| `src/` | Data, environment, network, evaluation, and figure code |
| `run_slm.py`, `specs/nbv.yaml` | SLM-Lab launcher and specs |
| `scripts/` | Training, evaluation, and figure scripts |
| `patches/` | SLM-Lab patch |
| `results/` | Evaluation results, `results_table.md`, `run-manifest.csv`, figures |
| `docs/ai-use.md` | AI-use disclosure |

## 1. Requirements

- Python with `requirements.txt` (venv or conda). Tested with Python 3.14.3,
  numpy 2.4.2, open3d 0.20.0, trimesh 4.12.2, scipy 1.17.0, gymnasium 1.4.0,
  matplotlib 3.10.8
- SLM-Lab v5.2.0 (with `patches/slm_lab_v5_2_project2.patch`, and `uv`)
- An NVIDIA GPU for training (results were produced on one RTX 5090)
- About 2 GB of disk space for ModelNet40

## 2. Install

```bash
python -m venv .venv && source .venv/bin/activate    # or a conda environment
python -m pip install -r requirements.txt

git clone https://github.com/kengz/SLM-Lab.git
cd SLM-Lab
git checkout b9139ef2faec794baf1a3aab54052f0cd6add46c
git apply ../patches/slm_lab_v5_2_project2.patch
uv sync
uv pip install matplotlib
mkdir -p slm_lab/spec/nbv
ln -s ../../../../specs/nbv.yaml slm_lab/spec/nbv/nbv.yaml
cd ..
```

SLM-Lab only reads specs inside `slm_lab/spec/`, so the link points it at
`specs/nbv.yaml`.

## 3. Data

```bash
./data_setup.sh                          # ModelNet40 classes into data/raw/
python src/splits.py                     # mesh lists in data/splits/
python src/precompute.py --workers 8     # score tables and depth images in data/cache/
```

- `train`, `test_seen`: the ModelNet10 classes, 50 and 20 objects per class
- `test_unseen`: 10 other classes, 20 objects per class
- `train_div`, `test_seen_div`: 10 varied classes, 50 and 20 objects per class

The class lists are in `src/splits.py`. `python src/choose_k.py` compares the
baseline scores for k = 2 to 8.

## 4. Training runs

```bash
./scripts/run_matrix.sh                  # nbv_full, nbv_hist1, nbv_nodirs; seeds 11, 22, 33, 44, 55
```

Each condition runs in its own tmux session. All runs use 5,000,000 frames with an
evaluation every 20,000 frames, and save to `SLM-Lab/data/<spec>_<timestamp>/`.

- `full`: depth images of all chosen views, view directions, visited flags, step
- `hist1`: as `full`, but only the latest depth image
- `nodirs`: as `full`, without view directions

The varied training set runs from data setup to evaluation in one script, and its
results go to `results/diverse/`:

```bash
./scripts/run_diverse.sh
```

Each set of 15 runs took about 2 h 40 min on one RTX 5090, 3 runs at a time.

## 5. Evaluation and figures

```bash
./scripts/evaluation.sh
./scripts/view_figures.sh                # one view figure per test object
./scripts/sequence_figures.sh            # one view-sequence figure per test object
```

`evaluation.sh` computes the baseline returns on the training meshes, fits the
fixed-sequence baseline, evaluates all baselines and agents on both test sets,
computes the learning-curve metrics, and draws the figures in `results/figures/`.
Every method starts each object from the same start view. Agents take the most
likely view not yet chosen.

## 6. Baselines and metrics

Baselines:

- Random: views chosen at random
- Farthest-point: each new view has the largest angle to the views chosen so far
- Fixed sequence: for each start view, the views with the best mean score over the
  training meshes; the same views for every test object
- Top-k area: the k − 1 views with the largest projected area
- Greedy: each step adds the view with the largest score gain
- Optimal: brute force over all sets of k − 1 views

Top-k area, greedy, and optimal use the test object's full score table.

Metrics:

- Score: final normalized area score, F(S) / F_all
- Obj SD: standard deviation of the final score across objects
- AUC: mean of the normalized score after views 1 to k
- % greedy: per object, (method − start) / (greedy − start), averaged
- Binary: fraction of visible patches seen by at least one chosen view
- Rel. improvement: (method − farthest) / (greedy − farthest), from mean scores;
  0 = farthest-point, 1 = greedy
- Learning curves: SLM-Lab evaluation return on the training meshes,
  10 × (final score − start score). AUC is the area under the curve divided by the
  frame range; a run fails if it never reaches the random-baseline return.
- Agent values: mean ± standard deviation across the 5 seeds
