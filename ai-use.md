# Use of AI Tools

## Tools used

Tool: Claude Opus 5.5

## Assistance received

- Planning: Revision for a step-by-step implementation plan with general
  sketches for the environment, network, SLM-Lab spec, evaluation, and metrics.
- Explanations: Defining which baselines matter, how to use a custom network and get it working with SLM-Lab.
- Code: Data setup and precompute scripts were adapted from a previous codebase that used mesh computation code, the SLM-Lab launcher and spec,
  training and setup scripts (for downloading the data sets, then preprocessing it before training)
- Review and debugging: reviews of the repo after each stage, which found bugs in
  `env.py` and `slm_net.py`, and checks of the results against the tables.
- Experiment design: The fixed-sequence baseline came from feedback on the limits of the first results (farthest-point does not test whether
  the agent uses the depth images).
- Documentation: Drafting the setup steps in the README.

## Affected work

Written by AI:

- `data_setup.sh`, `scripts/run_matrix.sh`, `scripts/view_figures.sh`, `scripts/sequence_figures.sh`
- `src/precompute.py`, `src/splits.py`
- `src/meshes.py`: `sample_patches` and `make_splits`
- `run_slm.py`, `specs/nbv.yaml` (I later changed k and frame budget)
- `src/train_returns.py`, `src/figures.py`, `src/view_figure.py`, `src/sequence_figure.py`
- `scripts/run_diverse.sh`, `data_setup.sh`, and the SLM-Lab specs
- The train-return and fixed-sequence steps in `scripts/evaluation.sh`

Written by me, following AI-guided debugging and review:

- `src/score.py`, `src/baselines.py`, `src/env.py`, `src/slm_net.py`,
  `src/slm_policy.py`, `src/evaluate.py`, `src/metrics.py`, `src/choose_k.py`
- Initial draft of `scripts/evaluation.sh`

## Verification and revision

- `src/env.py`: ran Gymnasium's `check_env` for the `full`, `hist1`, and `nodirs`
  settings, and checked that the episode's total reward divided by 10 equals the
  final score minus the start score (0.27453 for both).
- `run_slm.py`, `specs/nbv.yaml`, `src/slm_net.py`: a 20,000-frame dev run trained
  without errors; the loss stayed finite and the log showed `NBVConvNet`.
- `src/fixed_sequence.py`: for 4 start views, a brute-force search over all
  candidate views picked the same views 2 to 4 as the fitted table.
- `src/meshes.py` changes: the original `train`, `test_seen`, and `test_unseen`
  lists came out identical after adding the varied splits.
- `results/results_table.md`: recomputed scores, AUC, and % greedy from the
  evaluation JSON, the existing rows were reproduced exactly.

## Correctness and originality

- Read the AI-written scripts and checked how each metric and baseline is computed.
- Ran each verification above and compared outputs with the raw files.

## Prompts used

Main prompts used for this project.

Planning:

- "Can you review the plan I drafted and make sure that am I within scope? My main concern is over how to use SLM-Lab and Gym."
- "How can I incorporate a custom CNN into the SLM-Lab training process?"

Data and precompute:

- "Can you write a data setup script that I can run to install, extract, and set up the data directory for future use?"

Evaluation and baselines:

- "How can I save train-cache baseline evaluations?"
- "Does the idea behind using a fixed sequence of views to verify what the agent is learning make sense for this context?"

Varied training classes:

- "I am running a separate test on a more varied set of objects. How can I make sure the output does not conflict with my data from previous runs."
- "Write a shell script that is to automate loading in these specific objects from ModelNet40, then running the training process once more?"

README and AI-use file:

- "Draft the README's setup portion. Although I am using a conda environment, the environment setup can be replicated with a standard python environment."

Data plotting:

- "How can I display what the agent "sees" from a viewpoint, from a sequence of viewpoints around an object?"
- "Write a python script to plot the learning curve from SLM-Lab's results."

Report cleanup:

- "Review my report and check for grammar and syntax issues (run-on sentences, improper punctation)."
- "Can you fill in these Latex tables with data from this results file?"