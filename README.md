# EEG Motor Imagery Analysis

A Python-based EEG analysis project exploring whether motor-imagery recordings can distinguish **hand** and **feet** imagery. The project uses MNE-Python to preprocess and visualize EEG signals, extract sensorimotor features, perform statistical comparisons, and evaluate machine-learning models.

> **Research status:** This is an exploratory analysis and portfolio project, not a clinical or diagnostic system. Reported scores depend on the participant set, validation strategy, and notebook execution.

## Project goals

- Load and inspect EEG recordings from the PhysioNet EEG Motor Movement/Imagery Database (EEGMMIDB).
- Preprocess EEG signals and extract task-related epochs.
- Examine Mu and Beta sensorimotor rhythms.
- Visualize spatial and time-frequency patterns.
- Compare hand and feet imagery statistically.
- Evaluate within-participant, run-held-out, and cross-participant classification.

## Repository structure

```text
.
├── AGENTS.md
├── README.md
├── apply_eeg_improvements.py
└── notebooks/
    └── eeg_analysis.ipynb
```

- **`notebooks/eeg_analysis.ipynb`** — primary end-to-end analysis, visualizations, statistical tests, and model evaluations.
- **`apply_eeg_improvements.py`** — notebook maintenance script that applies selected analysis updates. Review its changes before running; it edits the notebook and creates a backup.
- **`AGENTS.md`** — instructions and project context for AI coding agents.

## Dataset

The notebook uses the [PhysioNet EEG Motor Movement/Imagery Database (EEGMMIDB)](https://physionet.org/content/eegmmidb/1.0.0/), accessed through MNE-Python's `mne.datasets.eegbci` helpers.

The single-participant analysis currently selects participant 1 and motor-imagery runs **6, 10, and 14**. The cross-subject section evaluates the first ten participants using the same run selection.

MNE downloads the dataset when the notebook is run. EEG recordings are not stored in this repository; local dataset files should remain outside version control.

## Analysis workflow

The primary notebook follows this workflow:

1. **Load recordings** — download EDF files, read the individual runs, concatenate them, standardize EEG channel names, and assign a standard electrode montage.
2. **Explore signals** — inspect recording metadata, channel locations, raw traces, sampling frequency, and data dimensions.
3. **Preprocess** — apply a 7–30 Hz band-pass filter.
4. **Create epochs** — map annotations `T1` and `T2` to Hands and Feet, then create epochs from −1 to 4 seconds around each event.
5. **Visualize frequency activity** — calculate Welch power spectral density (PSD), scalp topographies, and Morlet time-frequency representations. Mu (8–13 Hz) and Beta (13–30 Hz) activity receive particular attention.
6. **Extract features** — integrate Mu and Beta band power and calculate statistical features such as mean, standard deviation, variance, RMS, skewness, and kurtosis.
7. **Perform statistical analysis** — compare conditions with Welch's independent-samples t-tests and apply Benjamini–Hochberg false-discovery-rate (FDR) correction across channel-wise tests.
8. **Train and evaluate classifiers** — compare logistic regression and a Common Spatial Patterns (CSP) + Linear Discriminant Analysis (LDA) baseline.
9. **Evaluate generalization** — use run-held-out grouped cross-validation and leave-one-participant-out cross-subject evaluation.

## Validation and currently observed results

Different validation strategies answer different questions and their scores should not be treated as interchangeable.

| Evaluation | What it measures | Observed result |
|---|---|---:|
| Random trial split | Trial-level prediction when trials are randomly divided | 77.8% accuracy in an early run; test set contained only 9 trials |
| Run-held-out evaluation | Generalization to a recording run not used for fitting | F1-score of 0.72 was reported in a recent run |
| Cross-subject evaluation | Generalization to participants not used for training | 51.6% mean accuracy and 51.3% mean balanced accuracy across 10 participants |

These are recorded observations from notebook runs, not guaranteed outputs. Re-run the notebook to reproduce them with the current code and dataset.

### Interpreting the results

- The 9-trial random test split is very small, so its accuracy has high uncertainty.
- Run-held-out validation is a stricter test of generalization across recording sessions. The notebook uses three run groups; its scores are exploratory because there are only three groups.
- The reported F1 score is calculated with Feet encoded as the positive class in the run-held-out logistic-regression evaluation. Also inspect the per-class precision, recall, and F1 values in the classification report.
- Cross-subject accuracy near 50% indicates that the current features and classifier do not yet generalize reliably to unseen participants. EEG signal distributions can vary substantially between individuals.
- The channel-wise Mu/Beta statistical comparisons did not produce FDR-adjusted significant electrodes in the documented analysis. Uncorrected channel-level p-values should not be presented as confirmed findings.

## Setup

Use Python 3 with Jupyter Notebook or JupyterLab.

Create and activate a virtual environment, then install the libraries used by the notebook:

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install mne numpy pandas matplotlib scipy scikit-learn statsmodels jupyter
```

Launch Jupyter from the repository root:

```bash
jupyter notebook
```

Open `notebooks/eeg_analysis.ipynb` and run the cells in order. The first run may download EEGMMIDB data through MNE and can take some time.

## Important implementation notes

- Run the notebook from top to bottom so that data, events, epochs, features, and labels are defined in the expected order.
- The run-aware evaluation saves each EDF run's sample count **before** calling `concatenate_raws`. MNE concatenation mutates the first Raw object, so computing run boundaries from the mutated list can assign incorrect groups.
- Keep scaling and learned feature transformations inside scikit-learn pipelines so they are fitted only on each training fold.
- For grouped validation, keep all epochs from a recording run in the same fold. For cross-subject validation, keep all epochs from a participant together.
- Do not compare a random-split score directly with a run-held-out or cross-subject score as though they measured the same generalization task.
- The notebook currently uses the `standard_1005` montage name. MNE has warned that this name is deprecated; use the recommended `colin27_1005` name when updating montage compatibility, and verify that the selected montage matches the electrode coordinate convention before changing analysis results.

## Limitations and next steps

The dataset and evaluation design impose important limitations: a small number of runs in the single-participant analysis, a limited participant sample in the cross-subject experiment, inter-participant signal variability, and possible sensitivity to preprocessing and feature choices.

Potential next steps include subject-wise normalization, careful frequency-band comparisons, CSP parameter evaluation, covariance/Riemannian feature methods, and more participants. Any improvement should be evaluated using the same held-out grouping strategy to avoid misleading comparisons.

## References

- [PhysioNet EEG Motor Movement/Imagery Database](https://physionet.org/content/eegmmidb/1.0.0/)
- [MNE-Python documentation](https://mne.tools/stable/)
- [MNE-Python on GitHub](https://github.com/mne-tools/mne-python)
