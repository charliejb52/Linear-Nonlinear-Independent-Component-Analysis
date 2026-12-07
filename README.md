# Comparative Study of Linear and Nonlinear ICA (ECE 685D, Project 3, Group 7)

This repository contains the code behind the report. It compares five approaches to independent component analysis on the course synthetic and speech benchmarks: linear ICA, time-contrastive learning (TCL), generalized contrastive learning (GCL), structural-sparsity-constrained nonlinear ICA, and volume-preserving ICA. Every table and figure in the report comes from one of the notebooks below. The notebooks are included with their executed outputs. The TCL and sparsity run outputs are also committed under `results/`. The linear ICA, GCL and volume-preserving ICA notebooks write their outputs to `linear_ica_results/`, `gcl_results/` and `vp_ica_results/` when run, and those folders are not committed.

## Who worked on what

| Person | Methods and notebooks | Report parts |
|---|---|---|
| Aradhana | GCL (`experiments/gcl-nonlinear-ica.ipynb`) | Abstract, evaluation protocol, comparative discussion and conclusion |
| Jacob | TCL (`tcl-nonlinear-ica.ipynb`), structural sparsity (`structural-sparsity-nonlinear-ica.ipynb`) | TCL and structural-sparsity sections, tables, figures and listening notes |
| Charles | Linear ICA (`experiments/linear-ica.ipynb`), volume-preserving ICA (`experiments/vp-nonlinear-ica.ipynb`) | Linear and volume-preserving sections, tables, figures and listening notes |

## Repository layout

| Path | Contents |
|---|---|
| `experiments/linear-ica.ipynb` | Linear ICA |
| `tcl-nonlinear-ica.ipynb` | TCL |
| `experiments/gcl-nonlinear-ica.ipynb` | GCL (details in `experiments/README.md`) |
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
| Linear ICA | **TODO (@Charles)** | **TODO** |
| Volume-preserving ICA | **TODO (@Charles)** | **TODO** |

Open a notebook in VS Code or Jupyter, select the kernel for the matching environment, and run all cells from top to bottom. Seeds are fixed in each notebook (685 for the TCL, sparsity and GCL runs). Training the GPU-based methods takes hours, so a full rerun is slow and overwrites the saved results. Training is stochastic, so a rerun may change numbers slightly. The saved `results/` files are the numbers quoted in the report.

Per-method details (data paths, environment variables, runtimes, output files) are below. GCL's are in [`experiments/README.md`](experiments/README.md).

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

## Linear ICA and volume-preserving ICA

**TODO (@Charles): write this section** (see the checklist at the bottom of this file). Notebooks: `experiments/linear-ica.ipynb` and `experiments/vp-nonlinear-ica.ipynb`. Cover the same points as the TCL and structural-sparsity section above.

## Where each report table and figure comes from

| Report item | Produced by | Saved output |
|---|---|---|
| Synthetic and speech tables, linear ICA row | `experiments/linear-ica.ipynb` | `linear_ica_results/` (written on run) |
| Synthetic and speech tables, TCL row | `tcl-nonlinear-ica.ipynb` (Sections 9 and 20) | `results/tcl/summary_all.csv` |
| Synthetic and speech tables, GCL row | `experiments/gcl-nonlinear-ica.ipynb` | `gcl_results/{synthetic,speech}/summary.csv` (written on run) |
| Synthetic and speech tables, sparsity row | `structural-sparsity-nonlinear-ica.ipynb` (Sections 10 and 21) | `results/sparsity/summary_all.csv` |
| Synthetic and speech tables, volume-preserving row | `experiments/vp-nonlinear-ica.ipynb` | `vp_ica_results/` (written on run) |
| Figures 1 and 2 (GCL) | `experiments/gcl-nonlinear-ica.ipynb` | `source_recovery.png` in `gcl_results/{synthetic,speech}/` (written on run) |
| Figures 3 and 4 (TCL) | `tcl-nonlinear-ica.ipynb` (Section 11 and Section 20) | `results/tcl/{synthetic,speech}/source_recovery.png` |
| Speech listening: linear, volume-preserving | `experiments/linear-ica.ipynb`, `experiments/vp-nonlinear-ica.ipynb` | **TODO (@Charles): audio folder names** |
| Speech listening: GCL | `experiments/gcl-nonlinear-ica.ipynb` | `gcl_results/speech/audio/` (written on run) |
| Speech listening: TCL | `tcl-nonlinear-ica.ipynb` (Section 21) | `results/tcl/speech/audio/` |
| Speech listening: structural sparsity | `structural-sparsity-nonlinear-ica.ipynb` (Section 22) | `results/sparsity/speech/audio/` |

The common comparison columns are signed Pearson and signed Spearman MCC, computed with one Hungarian assignment on the pooled held-out samples. TCL and GCL also report magnitude MCC, which uses $|s_i|$ as the target, in the text. For structural sparsity, the NLL-rule model is the primary result, and the support-rule model is a post hoc comparison.

## Notes for graders

- Ground-truth sources `S` are used only in the held-out evaluation cells. Model selection and fitting use mixtures and permitted auxiliary labels.
- Listening judgments were made by one listener, on test recording 0000, and are qualitative.
- **TODO (team):** remove or complete the stub notebooks `experiments/controlled-synthetic-experiment.ipynb` and `experiments/speech-source-separation-experiment.ipynb`. They contain only a heading ("Part II" and "Part III") and no code.

---

## TODO for @Charles (delete this whole section when everything is done)

Everything else in this README is finished. These are the parts only you can fill in, because they depend on how you ran your notebooks. Search the file for `TODO (@Charles)` to find each spot.

1. **Environment.** In your environment, run `python --version` and `pip freeze | findstr /i "torch numpy scipy scikit matplotlib ipykernel nbclient nbformat"` (on Mac or Linux use `grep -i -E` with the same names). Put the result in a requirements file for your two notebooks, for example `requirements-linear-vp.txt` in the repository root. Then fill in the two "Linear ICA" and "Volume-preserving ICA" rows of the table in **Setup**, with the Python version, the PyTorch version if you used it, and the hardware (GPU or CPU).
2. **Write the "Linear ICA and volume-preserving ICA" section** above, with the same points as the TCL and structural-sparsity section:
   - how to install and run (the command and the notebook order)
   - hardware and recorded run times
   - how the data is downloaded and which environment variable points to a local copy (your notebooks mention `GCL_DATA_ROOT`)
   - where the outputs are written (`linear_ica_results/`, `vp_ica_results/`) and the names of the summary and per-recording files
   - the recorded-run table (fit, validation and test files, and held-out samples)
   - what `EPOCHS` controls in the volume-preserving notebook and the value used for the reported run
   - which numbers go into the common table (the Amari index and test-loss diagnostics, and Pearson and Spearman MCC)
3. **Fix the report map.** In "Where each report table and figure comes from", replace "(written on run)" for the linear and volume-preserving rows with the actual output file names, and fill in the audio folder names for the speech listening row.
4. **Stub notebooks.** `experiments/controlled-synthetic-experiment.ipynb` and `experiments/speech-source-separation-experiment.ipynb` contain only a heading ("Part II" and "Part III") and no code. Delete them, or fill them in. If you delete them, also remove the matching line in "Notes for graders" below.
5. **Output folders.** `linear_ica_results/` and `vp_ica_results/` are in `.gitignore`, so they are not committed. That is fine if the executed notebooks keep their saved outputs, but check that they do. If you want the output files in the repository, remove the entry from `.gitignore` and commit them.
6. **When you push**, send Jacob the new commit hash. The report's "Reproducibility" section links to this README at a pinned commit, and that link has to be updated to the version with your section.
7. **Last step.** Delete this checklist and every remaining `TODO` line.
