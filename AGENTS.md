# AGENTS.md

## Purpose

This repository is an exploratory EEG motor-imagery analysis project. Its primary goal is to investigate classification of **Hands** versus **Feet** imagery using the PhysioNet EEG Motor Movement/Imagery Database (EEGMMIDB), MNE-Python, and scikit-learn.

The primary source of truth for the analysis is `notebooks/eeg_analysis.ipynb`. Read the relevant notebook cells before changing the pipeline. The README describes the current workflow and known evaluation results.

## Repository map

- `notebooks/eeg_analysis.ipynb` — primary analysis notebook.
- `apply_eeg_improvements.py` — script that programmatically patches selected notebook cells and appends analysis sections.
- `README.md` — project overview, setup, workflow, results, and limitations.
- `.gitignore` — excludes local environments, downloaded EEG data, and common generated files.

## Dataset and experimental setup

- Dataset: PhysioNet EEGMMIDB, loaded using `mne.datasets.eegbci`.
- Main single-participant analysis: participant 1, runs 6, 10, and 14.
- Cross-subject analysis: currently participants 1–10, runs 6, 10, and 14.
- Event mapping in the notebook: `T1` → `hands`; `T2` → `feet`.
- EEG montage: currently `standard_1005` (MNE has issued a deprecation warning; verify electrode-coordinate compatibility before changing it).
- Main preprocessing: 7–30 Hz band-pass filtering; epochs initially span −1 to 4 seconds; task feature extraction uses the 1–4 second interval.
- Frequency bands: Mu 8–13 Hz and Beta 13–30 Hz.

Do not silently change participant IDs, run IDs, event mappings, epoch windows, filters, or class definitions. If a change is necessary, explain the reason and update the README and notebook documentation.

## Analysis and validation principles

1. **Prevent data leakage.** Fit scalers, feature selectors, dimensionality reduction, CSP, and other learned transforms only on training folds. Prefer scikit-learn pipelines.
2. **Respect groups.** For run-held-out validation, all epochs from one recording run must remain in one fold. For cross-subject validation, all epochs from one participant must remain in one fold.
3. **Preserve run boundaries correctly.** `mne.concatenate_raws(raw_list)` mutates the first Raw object in the list. Save each recording's `n_times` before concatenation, then calculate run boundaries from those saved lengths. Do not calculate boundaries from the mutated `raw_list`.
4. **Keep evaluation protocols distinct.** Random trial splits, run-held-out validation, and leave-one-participant-out evaluation measure different forms of generalization. Never present their scores as directly comparable.
5. **Report more than accuracy.** Include balanced accuracy, per-class precision/recall/F1, confusion matrices, and fold- or participant-level scores when appropriate. State which class is treated as the positive class for binary F1.
6. **Be cautious with small samples.** Three recording runs mean only three run groups/folds. A random test split containing nine trials is highly uncertain. Describe these results as exploratory.
7. **Correct for multiple comparisons.** When testing many electrodes, retain the FDR correction and distinguish uncorrected p-values from adjusted p-values. Do not call an electrode significant based only on its uncorrected p-value.
8. **No clinical claims.** This project is not a medical device and its results do not establish diagnostic or clinical utility.

## Coding conventions

- Use Python and the existing libraries already used by the notebook unless a new dependency is justified.
- Keep code readable and consistent with the notebook's existing style.
- Use descriptive names such as `epochs_task`, `run_groups`, `subject_groups`, `hands_id`, and `feet_id`.
- Add concise comments for non-obvious EEG processing decisions, group construction, and validation design.
- Check array dimensions explicitly when changing feature extraction or model inputs. Common shapes are epochs × channels × time for epoched EEG and epochs × features for tabular features.
- Preserve channel ordering when building feature arrays and when comparing them across participants.
- Avoid hard-coded result claims in code comments unless they are clearly labelled as outputs from a specific run.

## Notebook editing

- Keep markdown explanations synchronized with the code that follows them.
- Do not claim that a notebook section has been validated unless it has actually been executed against the dataset.
- When changing the run-group calculation, verify that exactly three expected groups are created for the current three-run experiment and inspect the number of epochs in each group.
- Avoid committing large generated outputs, downloaded EDF data, caches, or local environment files.
- The notebook maintenance script uses cell indices and edits the notebook in place. Review the script before running it; it creates a `.bak` backup next to the notebook. If notebook cell ordering changes, update the script carefully or replace index-based editing with stable cell identifiers.

## Validation checklist

For code changes, perform the checks that are practical in the available environment and report anything that could not be run:

- Check Python syntax for changed Python code.
- Parse the notebook JSON after programmatic edits.
- Confirm imports and expected variables are defined in execution order.
- Execute affected notebook cells, ideally from a clean kernel and with the required EEG data available.
- For validation changes, inspect group IDs and group counts before fitting models.
- Confirm that every cross-validation split keeps the relevant run or participant groups disjoint between train and test.
- Compare updated results with the previous results using the same validation protocol.
- Update README descriptions and reported metrics when the workflow or results materially change.

If the EEG dataset or a suitable runtime is unavailable, do not fabricate test results. State that execution remains to be done locally.

## Dependencies

The notebook currently relies on:

- MNE-Python
- NumPy
- Pandas
- Matplotlib
- SciPy
- scikit-learn
- statsmodels
- Jupyter

Install them with:

```bash
python -m pip install mne numpy pandas matplotlib scipy scikit-learn statsmodels jupyter
```

No pinned dependency lockfile is currently documented. Do not invent exact supported package versions.

## Working with Git

- Keep commits focused and use descriptive messages.
- Do not overwrite user work or revert unrelated notebook changes.
- Inspect the current branch and latest file contents before writing.
- Do not commit local EEG recordings, credentials, environment files, or large generated artifacts.
