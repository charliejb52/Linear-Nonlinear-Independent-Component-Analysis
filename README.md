# Comparative Study of Linear and Nonlinear ICA (ECE 685D, Project 3, Group 7)

This repository contains the code behind the report. It compares five approaches to independent component analysis on the course synthetic and speech benchmarks: linear ICA, time-contrastive learning (TCL), generalized contrastive learning (GCL), structural-sparsity-constrained nonlinear ICA, and volume-preserving ICA. Every table and figure in the report comes from one of the notebooks below. The notebooks are included with their executed outputs. The TCL and sparsity run outputs are also committed under `results/`. The linear ICA, GCL and volume-preserving ICA notebooks write their outputs to `linear_ica_results/`, `gcl_results/` and `vp_ica_results/` when run, and those folders are not committed.

## Who worked on what

| Person | Methods and notebooks | Report parts |
|---|---|---|
| Aradhana | GCL (`experiments/gcl-nonlinear-ica.ipynb`) | GCL section, results, figures, and speech listening notes. Abstract, evaluation protocol, and comparative discussion and conclusion. |
| Jacob | TCL (`tcl-nonlinear-ica.ipynb`), structural sparsity (`structural-sparsity-nonlinear-ica.ipynb`) | TCL and structural-sparsity sections, tables, figures and listening notes |
| Charles | Linear ICA (`experiments/linear-ica.ipynb`), volume-preserving ICA (`experiments/vp-nonlinear-ica.ipynb`) | Linear and volume-preserving sections, tables, figures and listening notes |

## Repository layout

| Path | Contents |
|---|---|
| `experiments/linear-ica.ipynb` | Linear ICA |
| `tcl-nonlinear-ica.ipynb` | TCL |
| `experiments/gcl-nonlinear-ica.ipynb` | GCL ([reproduction details](#generalized-contrastive-learning-gcl)) |
| `structural-sparsity-nonlinear-ica.ipynb` | Structural sparsity |
| `experiments/vp-nonlinear-ica.ipynb` | Volume-preserving ICA |
| `results/tcl/`, `results/sparsity/` | Saved outputs of the TCL and sparsity runs (CSV, JSON, figures, audio, model weights) |
| `gcl_results/`, `linear_ica_results/`, `vp_ica_results/` | Output folders written when the GCL, linear ICA and volume-preserving notebooks run (not committed) |
| `Documents/` | Project handout and the three method papers |

## Setup

All notebooks use the official course data at one pinned commit, [`0dde330…`](https://github.com/muelliot/ECE685D-NonlinearICA-Data/tree/0dde33060f9f52c62dbed5dbdfde00184fff3a3f). They download the files they need on first run and cache them, so the first run needs internet access.

The methods were run in different environments, so each has its own requirements file. Install the one for the method you want to reproduce.

| Method | Requirements | Recorded environment |
|---|---|---|
| TCL, structural sparsity | `requirements-tcl-sparsity.txt` | Python 3.12.15, PyTorch 2.14.1 (CUDA 13.0), NVIDIA RTX 5080 |
| GCL | `experiments/requirements-gcl.txt` | Python 3.15.2, CPU kernel |
| Linear ICA, volume-preserving ICA | `requirements-linear-vp.txt` | Python 3.14.2, PyTorch 2.13.0 (CPU), Apple M2 Pro, macOS |

Open a notebook in VS Code or Jupyter, select the kernel for the matching environment, and run all cells from top to bottom. Seeds are fixed in each notebook (685 in every notebook). Training the GPU-based methods takes hours, so a full rerun is slow and overwrites the saved results. Training is stochastic, so a rerun may change numbers slightly. The saved `results/` files are the numbers quoted in the report.

Per-method details follow, including data paths, environment variables, runtimes, and output files.

## TCL and structural sparsity

Notebooks: `tcl-nonlinear-ica.ipynb` (time-contrastive learning) and `structural-sparsity-nonlinear-ica.ipynb` (structural-sparsity-constrained nonlinear ICA). Each contains the data description, assumptions, model, fit procedure, held-out metrics, figures, audio players and a discussion.

- **Install and run.** From the repository root, `python -m pip install -r requirements-tcl-sparsity.txt`. The recorded run used a CUDA build of PyTorch. The requirements file explains how to install it. Open each notebook in VS Code or Jupyter and run all cells.
- **Hardware and runtime.** A CUDA GPU is recommended. The sparsity notebook uses CUDA graphs for training when a GPU is present and falls back to ordinary eager PyTorch on a CPU, which is much slower. Recorded training times on the RTX 5080: TCL about 40 minutes in total (about 26 minutes synthetic and 14 minutes speech, summed over the seed restarts), plus ablations and evaluation, which were not timed. Sparsity about 2 hours in total (about 73 minutes synthetic, including ablations, and 53 minutes speech), plus evaluation and audio export, which were not timed.
- **Data.** Each notebook downloads the TCL or Sparse files (about 0.7 GB each) into `~/.cache/ece685d-ica-data/<commit>`. Set `ICA_DATA_ROOT` to the directory containing `synthetic/` and `speech/` to use a local copy.
- **Outputs.** Results go to `results/tcl` and `results/sparsity`. Set `TCL_RESULTS_DIR` or `SPARSITY_RESULTS_DIR` to write elsewhere. Per domain, `summary.csv` holds the test metrics, `per_recording_mcc.csv` the file-level scores, `metrics.json` the splits, settings and selected checkpoints, and `training_history.csv` the epoch diagnostics.
- **Recorded run.**

| Method | Domain | Fit / validation / test files | Held-out samples |
|---|---|---|---:|
| TCL | Synthetic | 450 / 50 / 100 | 600,000 |
| TCL | Speech, 8 kHz | 180 / 20 / 50 | 1,410,321 |
| Sparsity | Synthetic | 450 / 50 / 100 | 600,000 |
| Sparsity | Speech, 8 kHz | 180 / 20 / 50 | 1,443,721 |

- **Which numbers go in the common table.** For TCL, the row is ordinary TCL followed by FastICA. Its signed score is near zero by construction, because its absolute-valued features discard the sign. The magnitude columns (against $|s_i|$) and the signed-TCL variant are reported in the text. Sparsity's NLL-rule model is the primary result. The support-rule model was defined after the first MCC results and is post hoc.
- **Papers.** Hyvärinen and Morioka (2016), "Unsupervised Feature Extraction by Time-Contrastive Learning and Nonlinear ICA" (NeurIPS 2016). Zheng, Ng and Zhang (2022), "On the Identifiability of Nonlinear ICA: Sparsity and Beyond" (NeurIPS 2022).

## Generalized contrastive learning (GCL)

The [executed GCL notebook](experiments/gcl-nonlinear-ica.ipynb) contains the method, data assumptions, held-out metrics, figures, and audio examples. Its **Report summary** section explains the main findings.

### Reproduce

The recorded run used Python 3.15.2 with a CPU kernel. From the repository root, run the following commands, select the matching Python kernel, and run all notebook cells.

```sh
cd experiments
python -m pip install -r requirements-gcl.txt
python -m jupyter lab gcl-nonlinear-ica.ipynb
```

For a headless run, use the same environment from `experiments/`.

```sh
python -c 'import nbformat; from nbclient import NotebookClient; p = "gcl-nonlinear-ica.ipynb"; n = nbformat.read(p, as_version=4); NotebookClient(n, timeout=2400, kernel_name="python3").execute(); nbformat.write(n, "gcl-rerun.ipynb")'
```

On the first run, the notebook downloads the official `synthetic/GCL` and `speech/GCL` files (about 440 MB) from the pinned course data commit. To reuse a local copy, set `GCL_DATA_ROOT` to the directory containing `synthetic/GCL` and `speech/GCL`. The notebook writes results to `gcl_results/` relative to its working directory. Set `GCL_RESULTS_DIR` to choose another location.

### Recorded run

| Domain | Sources | Fit / validation / test files | Held-out samples |
|---|---:|---|---:|
| Synthetic | 4 | 450 / 50 / 100 | 600,000 |
| Speech, 8 kHz | 4 | 180 / 20 / 50 | 1,449,640 |

Model selection uses mixtures and permitted auxiliary labels. FastICA fits on mixture-derived features or directly on mixtures. The notebook opens the ground-truth source arrays only for held-out evaluation. The signed variant uses the published mixing architecture class as a prior and learns its own parameters.

- **Metrics.** `gcl_results/{synthetic,speech}/summary.csv` contains test binary cross-entropy, contrastive accuracy, and pooled and per-recording MCC summaries. Use the ordinary GCL + FastICA row's pooled signed Pearson and Spearman MCC in the shared results tables. Magnitude MCC compares estimates with source magnitudes and is reported separately in the discussion.
- **Diagnostics and figures.** `training_history.csv` and `training_curves.png` show epoch diagnostics. `metrics.json` records the splits, assignments, scores, and selected checkpoints. `per_recording_mcc.csv` gives file-level scores. `source_recovery.png` compares references and estimates. The speech plot uses the most energetic 80 ms window in the first test recording, selected after scoring for visibility.
- **Listening.** `gcl_results/speech/audio/` contains 60 WAVs across three held-out recordings. In `mixture_0000/`, compare `mixture_1.wav`, `reference_1.wav`, `gcl_1.wav`, `signed_gcl_1.wav`, and `fastica_1.wav`. For this clip, ordinary GCL made the target voice easier to hear, with heavy distortion and unintelligible words. Signed GCL improved word recognition with audible noise. Direct FastICA had slightly less noise with similar word clarity. `gcl_results/speech/listening_clip_correlations.csv` records target and other-speaker correlations for the listening clips.

[Hyvärinen, Sasaki, and Turner (2019)](https://proceedings.mlr.press/v89/hyvarinen19a.html)

## Linear ICA and volume-preserving ICA

Notebooks: `experiments/linear-ica.ipynb` (linear ICA with a NumPy FastICA implementation) and `experiments/vp-nonlinear-ica.ipynb` (volume-preserving nonlinear ICA with a GIN-style coupling flow, plus the same FastICA as a linear baseline). Each contains the data description, assumptions, model, fit procedure, held-out metrics, figures and audio players. The two notebooks are independent and can be run in either order.

- **Install and run.** From the repository root, `python -m pip install -r requirements-linear-vp.txt`. Open each notebook in VS Code or Jupyter from `experiments/`, select the kernel for that environment, and run all cells. For a headless run from `experiments/`, use the same command as for GCL with the notebook name changed, for example:

  ```sh
  python -c 'import nbformat; from nbclient import NotebookClient; p = "vp-nonlinear-ica.ipynb"; n = nbformat.read(p, as_version=4); NotebookClient(n, timeout=3600, kernel_name="python3").execute(); nbformat.write(n, "vp-rerun.ipynb")'
  ```

- **Hardware and runtime.** Both notebooks ran on the CPU of an Apple M2 Pro (16 GB RAM); no GPU is needed. With the data already downloaded, the linear notebook runs in about 20 seconds (FastICA fits in 0.6 s on synthetic and 3.2 s on speech). The volume-preserving notebook takes about 12 minutes: training takes about 3.7 minutes on synthetic and 6 minutes on speech, and the linear baseline about 30 seconds in total. Rerunning on the same machine reproduced every reported score exactly.
- **Data.** On first run, the notebooks download the `Linear_ICA` files (about 380 MB) and the `Volume` files (about 390 MB) from the pinned course commit into `.gcl_course_data/<commit>/` relative to the working directory, shared with the GCL notebook. Set `GCL_DATA_ROOT` to the directory containing `synthetic/` and `speech/` to use a local copy.
- **Outputs.** Results go to `linear_ica_results/` and `vp_ica_results/` relative to the working directory. Set `LINEAR_ICA_RESULTS_DIR` or `VP_ICA_RESULTS_DIR` to write elsewhere. Per domain, `summary.csv` holds the test metrics, `per_recording_mcc.csv` the file-level scores, `metrics.json` the splits, settings, unmixing matrices and diagnostics, and `source_recovery.png` the figure. The volume-preserving notebook also saves the trained flow as `flow_state_dict.pt`. These folders are not committed; the executed notebooks contain the same tables, figures and audio in their saved outputs.
- **Training budget.** In the volume-preserving notebook, `EPOCHS` (in the evaluation helpers cell) sets the number of passes over the fit data, where one epoch is `N // 500` steps. The reported run used `EPOCHS = {"synthetic": 5, "speech": 2}` (26,865 and 39,748 steps) instead of the class default of 100 epochs, which would take hours on a CPU. The synthetic training loss was still decreasing at the end, so a longer budget may improve the results.
- **Recorded run.**

| Method | Domain | Fit / validation / test files | Held-out samples |
|---|---|---|---:|
| Linear ICA | Synthetic | 450 / 50 / 100 | 600,000 |
| Linear ICA | Speech, 8 kHz | 180 / 20 / 50 | 1,462,281 |
| Volume-preserving | Synthetic | 450 / 50 / 100 | 600,000 |
| Volume-preserving | Speech, 8 kHz | 180 / 20 / 50 | 1,429,481 |

- **Which numbers go in the common table.** Use the pooled signed Pearson and signed Spearman MCC from each `summary.csv`. For linear ICA, the diagnostic column is the Amari index of the learned unmixing matrix times a least-squares estimate of the mixing matrix (`amari_index` in `summary.csv`; 0 means perfect unmixing up to order, scale and sign). For volume-preserving ICA, it is the test loss (`test_loss` in `metrics.json`), computed from mixtures and labels only. The volume-preserving notebook's linear-baseline and raw-mixture rows support the "Linear baseline on the volume-preserving benchmark" discussion and are not table rows.
- **Papers.** Hyvärinen and Oja (2000), "Independent Component Analysis: Algorithms and Applications" (Neural Networks 13(4–5)). Yang, Wang, Sun, Zhang, Zhang, Li and Yan (2022), "Nonlinear ICA Using Volume-Preserving Transformations" (ICLR 2022).

## Where each report table and figure comes from

| Report item | Produced by | Saved output |
|---|---|---|
| Synthetic and speech tables, linear ICA row | `experiments/linear-ica.ipynb` | `linear_ica_results/{synthetic,speech}/summary.csv` (written on run; also in the notebook's saved output) |
| Synthetic and speech tables, TCL row | `tcl-nonlinear-ica.ipynb` (Sections 9 and 20) | `results/tcl/summary_all.csv` |
| Synthetic and speech tables, GCL row | `experiments/gcl-nonlinear-ica.ipynb` | `gcl_results/{synthetic,speech}/summary.csv` (written on run) |
| Synthetic and speech tables, sparsity row | `structural-sparsity-nonlinear-ica.ipynb` (Sections 10 and 21) | `results/sparsity/summary_all.csv` |
| Synthetic and speech tables, volume-preserving row | `experiments/vp-nonlinear-ica.ipynb` | `vp_ica_results/{synthetic,speech}/summary.csv` and `metrics.json` (written on run; also in the notebook's saved output) |
| Linear baseline on the volume-preserving benchmark | `experiments/vp-nonlinear-ica.ipynb` | MCC scores: the `Linear ICA (FastICA on mixtures)` and `Raw mixtures` rows of `vp_ica_results/{synthetic,speech}/summary.csv`. The source kurtosis values and the least-squares linear ceiling quoted in that subsection were computed in a separate check and are not produced by the notebook. |
| Figures 1 and 2 (GCL) | `experiments/gcl-nonlinear-ica.ipynb` | `source_recovery.png` in `gcl_results/{synthetic,speech}/` (written on run) |
| Figures 3 and 4 (TCL) | `tcl-nonlinear-ica.ipynb` (Section 11 and Section 20) | `results/tcl/{synthetic,speech}/source_recovery.png` |
| Figures 5 and 6 (linear ICA) | `experiments/linear-ica.ipynb` | `linear_ica_results/{synthetic,speech}/source_recovery.png` (written on run) |
| Figures 7 and 8 (volume-preserving ICA) | `experiments/vp-nonlinear-ica.ipynb` | `vp_ica_results/{synthetic,speech}/source_recovery.png` (written on run) |
| Speech listening: linear, volume-preserving | `experiments/linear-ica.ipynb`, `experiments/vp-nonlinear-ica.ipynb` | `linear_ica_results/speech/audio/` and `vp_ica_results/speech/audio/` (written on run). Each has `mixture_0000/`, `mixture_0025/` and `mixture_0049/` with `mixture_k.wav`, `reference_k.wav` and `linear_ica_k.wav` (plus `vp_ica_k.wav` for volume-preserving) for channels k = 1–4. The report's clip is `mixture_0000/*_1.wav`. |
| Speech listening: GCL | `experiments/gcl-nonlinear-ica.ipynb` | `gcl_results/speech/audio/` (written on run) |
| Speech listening: TCL | `tcl-nonlinear-ica.ipynb` (Section 21) | `results/tcl/speech/audio/` |
| Speech listening: structural sparsity | `structural-sparsity-nonlinear-ica.ipynb` (Section 22) | `results/sparsity/speech/audio/` |

The common comparison columns are signed Pearson and signed Spearman MCC, computed with one Hungarian assignment on the pooled held-out samples. TCL and GCL also report magnitude MCC, which uses $|s_i|$ as the target, in the text. For structural sparsity, the NLL-rule model is the primary result, and the support-rule model is a post hoc comparison.

## Notes for graders

- Ground-truth sources `S` are used only in the held-out evaluation cells. Model selection and fitting use mixtures and permitted auxiliary labels.
- Listening judgments were made by one listener, on test recording 0000, and are qualitative.
