#!/usr/bin/env python3
"""Patch notebooks/eeg_analysis.ipynb with five analysis improvements.

Run from the repository root:
    python apply_eeg_improvements.py
"""
import json
import shutil
from pathlib import Path

NOTEBOOK = Path("notebooks/eeg_analysis.ipynb")
if not NOTEBOOK.exists():
    raise FileNotFoundError(f"{NOTEBOOK} not found; run this script from the repository root.")

with NOTEBOOK.open("r", encoding="utf-8") as f:
    notebook = json.load(f)

def lines(text):
    return text.splitlines(keepends=True)

def replace_cell(index, source):
    notebook["cells"][index]["source"] = lines(source)

replace_cell(19, r'''# Compare Mu-band power across the scalp for hands and feet imagery.
# Use the Epochs Info object directly; eeg_info and mu_power were undefined here.

hands_mu_psd = hands.compute_psd(method="welch", fmin=8, fmax=13)
feet_mu_psd = feet.compute_psd(method="welch", fmin=8, fmax=13)

hands_mu_by_channel = hands_mu_psd.get_data().mean(axis=-1).mean(axis=0)
feet_mu_by_channel = feet_mu_psd.get_data().mean(axis=-1).mean(axis=0)
mu_difference = hands_mu_by_channel - feet_mu_by_channel

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

im0, _ = mne.viz.plot_topomap(
    hands_mu_by_channel, hands.info, axes=axes[0],
    cmap="viridis", contours=6, show=False
)
axes[0].set_title("Hands: Mu power")
fig.colorbar(im0, ax=axes[0], label="Power (V²/Hz)")

im1, _ = mne.viz.plot_topomap(
    feet_mu_by_channel, feet.info, axes=axes[1],
    cmap="viridis", contours=6, show=False
)
axes[1].set_title("Feet: Mu power")
fig.colorbar(im1, ax=axes[1], label="Power (V²/Hz)")

limit = np.max(np.abs(mu_difference))
im2, _ = mne.viz.plot_topomap(
    mu_difference, hands.info, axes=axes[2],
    cmap="RdBu_r", vlim=(-limit, limit), contours=6, show=False
)
axes[2].set_title("Hands − Feet")
fig.colorbar(im2, ax=axes[2], label="Power difference (V²/Hz)")

fig.suptitle("Mu-band (8–13 Hz) scalp power", y=1.03)
plt.tight_layout()
plt.show()''')

replace_cell(21, r'''# Compare baseline-normalized Mu/Beta activity for both imagery conditions.
# Compute single-trial TFRs first so baseline correction is applied per trial.

freqs = np.arange(8, 31, 1)
n_cycles = freqs / 2

hands_tfr = hands.compute_tfr(
    method="morlet",
    freqs=freqs,
    n_cycles=n_cycles,
    average=False,
    return_itc=False
)
feet_tfr = feet.compute_tfr(
    method="morlet",
    freqs=freqs,
    n_cycles=n_cycles,
    average=False,
    return_itc=False
)

hands_tfr.apply_baseline(baseline=(-1, 0), mode="logratio")
feet_tfr.apply_baseline(baseline=(-1, 0), mode="logratio")

hands_tfr_average = hands_tfr.average()
feet_tfr_average = feet_tfr.average()

hands_tfr_average.plot(picks=["C3", "C4"], title="Hands imagery: baseline-normalized power")
feet_tfr_average.plot(picks=["C3", "C4"], title="Feet imagery: baseline-normalized power")
plt.show()''')

cells = [
("markdown","run-aware-validation-intro",r'''## 12. Run-aware model validation

A random train/test split can place trials from the same recording run in both sets. Because trials within a run share recording conditions, this can make performance look more optimistic than it is.

The following evaluation holds out one complete run at a time using stratified group cross-validation. Features are scaled inside the model pipeline to prevent preprocessing leakage. With only three runs from one participant, treat these scores as exploratory rather than definitive.'''),
("code","run-aware-validation",r'''from sklearn.model_selection import StratifiedGroupKFold, cross_validate, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

run_boundaries = np.cumsum([recording.n_times for recording in raw_list[:-1]])
event_samples = epochs_task.events[:, 0] - raw.first_samp
run_groups = np.searchsorted(run_boundaries, event_samples, side="right")

X = df
labels = epochs_task.events[:, -1]
y = (labels == feet_id).astype(int)

run_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
logistic_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=3000, class_weight="balanced")
)

scores = cross_validate(
    logistic_model, X, y, groups=run_groups, cv=run_cv,
    scoring={"accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy", "f1": "f1"},
    return_train_score=False
)

print("Run-held-out accuracy by fold:", np.round(scores["test_accuracy"], 3))
print("Mean accuracy:", round(scores["test_accuracy"].mean(), 3))
print("Mean balanced accuracy:", round(scores["test_balanced_accuracy"].mean(), 3))
print("Mean F1:", round(scores["test_f1"].mean(), 3))

run_predictions = cross_val_predict(
    logistic_model, X, y, groups=run_groups, cv=run_cv
)
print(classification_report(y, run_predictions, target_names=["Hands", "Feet"]))
ConfusionMatrixDisplay.from_predictions(
    y, run_predictions, display_labels=["Hands", "Feet"]
)
plt.title("Run-held-out logistic regression")
plt.show()'''),
("markdown","csp-lda-intro",r'''## 13. Motor-imagery baseline: Common Spatial Patterns + LDA

Common Spatial Patterns (CSP) learns spatial filters that emphasize variance differences between two classes. CSP followed by Linear Discriminant Analysis (LDA) is a conventional baseline for motor-imagery EEG classification.

This uses the epoched EEG time series rather than the handcrafted feature DataFrame. Cross-validation still holds out complete runs, and CSP is fitted separately inside each fold.'''),
("code","csp-lda",r'''from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import cross_validate
from sklearn.pipeline import make_pipeline

X_eeg = epochs_task.get_data(picks="eeg")
y_eeg = (epochs_task.events[:, -1] == feet_id).astype(int)

csp_lda = make_pipeline(
    CSP(n_components=4, reg="ledoit_wolf", log=True, norm_trace=False),
    LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
)

csp_scores = cross_validate(
    csp_lda, X_eeg, y_eeg, groups=run_groups, cv=run_cv,
    scoring={"accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy"},
    return_train_score=False
)
print("CSP-LDA accuracy by held-out run:", np.round(csp_scores["test_accuracy"], 3))
print("Mean CSP-LDA accuracy:", round(csp_scores["test_accuracy"].mean(), 3))
print("Mean CSP-LDA balanced accuracy:", round(csp_scores["test_balanced_accuracy"].mean(), 3))'''),
("markdown","cross-subject-intro",r'''## 14. Cross-subject evaluation

A model trained and tested on trials from one participant may learn participant-specific patterns. This section evaluates generalization by leaving one PhysioNet EEGMMIDB participant out at a time.

For each participant, the same preprocessing is applied. Mu and Beta band power are integrated over the task interval. The scaler and classifier are fitted only on the training participants.

The dataset downloads additional participants the first time this cell runs. Start with the first ten participants, then expand the range after confirming it completes.'''),
("code","cross-subject-evaluation",r'''from sklearn.model_selection import LeaveOneGroupOut, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

subject_ids = range(1, 11)
motor_runs = [6, 10, 14]
montage = mne.channels.make_standard_montage("standard_1005")

all_subject_features = []
all_subject_labels = []
all_subject_groups = []
successful_subjects = []

for subject_id in subject_ids:
    print(f"Processing participant {subject_id}...")
    subject_files = eegbci.load_data(subject_id, motor_runs)
    subject_raws = [
        read_raw_edf(path, preload=True, verbose=False)
        for path in subject_files
    ]
    subject_raw = concatenate_raws(subject_raws)
    eegbci.standardize(subject_raw)
    subject_raw.set_montage(montage, on_missing="ignore")
    subject_raw.filter(
        l_freq=7, h_freq=30, fir_design="firwin",
        skip_by_annotation="edge", verbose=False
    )
    subject_raw.annotations.rename({"T1": "hands", "T2": "feet"})

    subject_events, subject_event_id = mne.events_from_annotations(
        subject_raw, verbose=False
    )
    if not {"hands", "feet"}.issubset(subject_event_id):
        print(f"Skipping participant {subject_id}: both event classes were not found.")
        continue

    subject_epochs = mne.Epochs(
        subject_raw, subject_events,
        event_id={
            "hands": subject_event_id["hands"],
            "feet": subject_event_id["feet"]
        },
        tmin=-1, tmax=4, baseline=None, preload=True, verbose=False
    ).crop(tmin=1, tmax=4)

    subject_data = subject_epochs.get_data(picks="eeg")
    subject_psd, subject_freqs = mne.time_frequency.psd_array_welch(
        subject_data, sfreq=subject_epochs.info["sfreq"],
        fmin=8, fmax=30, n_fft=256, n_per_seg=256,
        n_overlap=128, verbose=False
    )

    mu_mask = (subject_freqs >= 8) & (subject_freqs < 13)
    beta_mask = (subject_freqs >= 13) & (subject_freqs <= 30)
    subject_mu = np.trapezoid(
        subject_psd[..., mu_mask], subject_freqs[mu_mask], axis=-1
    )
    subject_beta = np.trapezoid(
        subject_psd[..., beta_mask], subject_freqs[beta_mask], axis=-1
    )

    subject_features = np.concatenate([subject_mu, subject_beta], axis=1)
    subject_labels = (
        subject_epochs.events[:, -1] == subject_event_id["feet"]
    ).astype(int)

    all_subject_features.append(subject_features)
    all_subject_labels.append(subject_labels)
    all_subject_groups.extend([subject_id] * len(subject_labels))
    successful_subjects.append(subject_id)

if len(successful_subjects) < 3:
    raise RuntimeError("At least three participants with both classes are required.")

X_subjects = np.vstack(all_subject_features)
y_subjects = np.concatenate(all_subject_labels)
subject_groups = np.asarray(all_subject_groups)

subject_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=3000, class_weight="balanced")
)
subject_cv = LeaveOneGroupOut()
subject_scores = cross_validate(
    subject_model, X_subjects, y_subjects,
    groups=subject_groups, cv=subject_cv,
    scoring={"accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy"},
    return_train_score=False
)

print("Participants evaluated:", successful_subjects)
print("Accuracy by held-out participant:", np.round(subject_scores["test_accuracy"], 3))
print("Mean cross-subject accuracy:", round(subject_scores["test_accuracy"].mean(), 3))
print("Mean cross-subject balanced accuracy:",
      round(subject_scores["test_balanced_accuracy"].mean(), 3))'''),
("markdown","analysis-limitations-summary",r'''## 15. Interpretation and limitations

- The current single-participant Mu and Beta comparisons did not survive false-discovery-rate correction across 64 electrodes.
- Run-held-out validation is more conservative than a random trial split, but three runs provide only three validation folds.
- CSP-LDA is a useful motor-imagery benchmark; compare it with run-held-out logistic regression rather than relying on the original random-split accuracy.
- Cross-subject evaluation is the stronger generalization test. Report per-participant scores as well as the mean.
- These analyses are exploratory, not evidence of clinical or diagnostic performance.''')
]

existing_ids = {c.get("id") for c in notebook["cells"]}
for cell_type, cell_id, source in cells:
    if cell_id in existing_ids:
        continue
    if cell_type == "code":
        compile(source, f"<{cell_id}>", "exec")
    cell = {
        "cell_type": cell_type,
        "id": cell_id,
        "metadata": {},
        "source": lines(source)
    }
    if cell_type == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    notebook["cells"].append(cell)

for index in (19, 21):
    compile("".join(notebook["cells"][index]["source"]), f"<cell-{index}>", "exec")

backup = NOTEBOOK.with_suffix(".ipynb.bak")
shutil.copy2(NOTEBOOK, backup)
with NOTEBOOK.open("w", encoding="utf-8") as f:
    json.dump(notebook, f, ensure_ascii=False, indent=1)
    f.write("\n")

print(f"Updated {NOTEBOOK}; backup: {backup}")
print(f"Notebook cells: {len(notebook['cells'])}")
print("Syntax checks passed. Execute the notebook top-to-bottom to validate with your local dataset and MNE version.")
