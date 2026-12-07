# GCL for Project 3

Open `gcl-nonlinear-ica.ipynb` for the executed synthetic and speech experiments. The final **Report summary** section has the GCL write-up. The notebook includes the literature review, data assumptions, model, fit procedure, held-out metrics, figures, and audio players.

## Reproduce

The recorded run used Python 3.15.2 with a CPU kernel. From this directory, install the tested dependencies and launch the notebook.

```sh
python -m pip install -r requirements-gcl.txt
python -m jupyter lab gcl-nonlinear-ica.ipynb
```

Choose the kernel for the environment you installed into and run all cells. Run headlessly with the same environment if desired.

```sh
python -c 'import nbformat; from nbclient import NotebookClient; p = "gcl-nonlinear-ica.ipynb"; n = nbformat.read(p, as_version=4); NotebookClient(n, timeout=2400, kernel_name="python3").execute(); nbformat.write(n, "gcl-rerun.ipynb")'
```

The notebook downloads the GCL files at the pinned course commit on first run (about 440 MB). To use a local copy, set `GCL_DATA_ROOT` to the directory containing `synthetic/GCL` and `speech/GCL`. The notebook uses this path for the official train and test files and metadata. Set `GCL_RESULTS_DIR` to write into another directory. Keep the dependency file with the notebook when adding it under `experiments/gcl/` in the team repository.

## Recorded run

| Domain | Sources | Fit / validation / test files | Held-out samples |
|---|---:|---|---:|
| Synthetic | 4 | 450 / 50 / 100 | 600,000 |
| Speech, 8 kHz | 4 | 180 / 20 / 50 | 1,449,640 |

Both model selection and FastICA fitting use mixtures and permitted auxiliary labels. Source arrays are opened only for held-out evaluation. The signed variant uses the published mixing architecture class as a prior. It learns its own parameters.

- `gcl_results/{synthetic,speech}/summary.csv` contains test BCE, contrastive accuracy, and both pooled and per-recording MCC summaries for each method. Use signed Pearson and signed Spearman in the common team table. The magnitude columns describe a different target.
- `training_history.csv` and `training_curves.png` show epoch diagnostics. `metrics.json` records the splits, assignments, metrics and selected checkpoint diagnostics. `per_recording_mcc.csv` contains the underlying file-level scores.
- `source_recovery.png` compares references and estimates. The speech figure shows the most energetic 80 ms window in the first test file, selected after evaluation for visibility.
- `gcl_results/speech/audio/` contains 60 WAVs for three test recordings. Start with `mixture_0000` and compare `reference_1.wav`, `gcl_1.wav`, `signed_gcl_1.wav`, and `fastica_1.wav`. Listen for intelligibility, other speakers and audible distortion relative to the modulated reference. For test recording 0000, source 1, ordinary GCL made the target voice easier to hear than in the mixture, with heavy distortion and unintelligible words. Signed GCL made the words easier to recognize, with audible noise. Direct FastICA had slightly less audible noise and similar word clarity. `listening_clip_correlations.csv` records target and other-speaker correlations for the same clips.

[Official course data at the evaluated commit](https://github.com/muelliot/ECE685D-NonlinearICA-Data/tree/0dde33060f9f52c62dbed5dbdfde00184fff3a3f)

[Hyvärinen, Sasaki, and Turner (2019)](https://proceedings.mlr.press/v89/hyvarinen19a.html)
