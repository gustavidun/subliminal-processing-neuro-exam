import mne
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from tqdm import tqdm
import pickle as pkl


from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from utils.argparser import setup_argparser
from utils.lobes import temporal_labels, frontal_labels, occipital_labels, parietal_labels
from utils.contrast import RegressOutContrast

from params import (
    fnames, L_FREQ, H_FREQ, FILT_METHOD,
    EVOKED_CONDS,
    EVOKED_REJECT 
)

NCV=10
parser = setup_argparser(description="Compute evoked responses for participants to prepare for stats", subject=True)
args = parser.parse_args()
subject = args.subject

# load sources
stcs_path = fnames.source_timeseries(subject=subject)
with open(stcs_path, "rb") as f:
    stcs = pkl.load(f)

# load epochs/trials
epochs_path = fnames.sub_filtered_ica_epochs(subject=subject, l_freq=L_FREQ, h_freq=H_FREQ, method=FILT_METHOD)
epochs = mne.read_epochs(epochs_path, preload=True).pick("meg")

# select trials of interest and create index
stim_epochs = epochs["stimulus_0", "stimulus_1"]
stim_epochs.metadata["index"] = range(len(stim_epochs))
metadata = stim_epochs.metadata

# sklearn classifier and pipeline
scaler = StandardScaler()
kfold = StratifiedKFold(NCV, shuffle=True)

clf = LogisticRegression(
    random_state=99,
    C=1.0,
    max_iter=1000,
)

#standard pipeline
pipeline = Pipeline([
    ("scaler", scaler),
    ("clf", clf)
])

#pipeline controlling for contrast
pipeline_regress_out = Pipeline([
    ("regress_out_contrast", RegressOutContrast()),
    ("scaler", scaler),
    ("clf", clf)
])

all_labels = mne.read_labels_from_annot('fsaverage', subjects_dir=fnames.subjects_dir)

def create_lobe_label(lobe_names, all_labels):
    """create one combined label from list of labels"""
    lobe_labels = [lbl for lbl in all_labels if lbl.name in lobe_names]
    
    combined_label = lobe_labels[0]
    for lbl in lobe_labels[1:]:
        combined_label += lbl
        
    return combined_label

def extract_label(label, stcs):
    """extract sources from label"""
    label_stcs = []
    for stc in stcs:
        label_stcs.append(stc.in_label(label).data) 
        
    return np.array(label_stcs)

def balance_labels(df, col, stcs, extract_contrast=False):
    """balance class labels so they each have equal amount of trials"""
    counts = df[col].value_counts()
    print(counts)

    # remove random trials from the subjective response with the largest number of trials
    n = counts.min()

    # Randomly select n trials from each response
    balanced_df = df.groupby(col).sample(
        n=n,
        random_state=99
    )

    # Get the epoch indices
    idx = balanced_df["index"]
    stcs = [stcs[i] for i in idx]

    # get contrast
    contrast = balanced_df["target_contrast"].to_numpy()

    return balanced_df[col].to_numpy(), np.array([stc.data for stc in stcs]), contrast
        

def fit_model(y, X, pipeline=pipeline, ncv=NCV, contrast=[]):
    """fit logistic regression for each time point on outcome and source data"""
    # create scores array based on number of CV folds (ncv)
    scores_source_space = np.empty((ncv, X.shape[-1]))

    for t in tqdm(range(X.shape[-1])): # loop over time points
        X_t = X[:, :, t]
        if len(contrast) > 0:
            X_t = np.column_stack([
                X_t,
                contrast
            ])
        scores_t = cross_val_score(pipeline, X_t, y, cv=kfold)
        scores_source_space[:, t] = scores_t

    return scores_source_space

def fit_model_time_range(y, stcs, pipeline=pipeline, ncv=NCV, contrast=[]):
    """fit two logistic regressions, one for VAN and one for P3a"""
    times = stim_epochs.times * 1000  
    van_idx = (times >= 132) & (times <= 312)
    p3a_idx = (times >= 324) & (times <= 512)

    X_source_space = np.array([stc.data for stc in stcs])

    scores_source_space = np.empty((ncv, 2))

    for i, time in enumerate((van_idx, p3a_idx)): # either van or p3a time range
        X_t = X_source_space[:, :, time]
        X_t = X_t.reshape(X_t.shape[0], -1) # flatten so it fits with scikit pipeline
        if len(contrast) > 0:
            X_t = np.column_stack([
                X_t,
                contrast
            ])
        scores_t = cross_val_score(pipeline, X_t, y, cv=kfold)
        scores_source_space[:, i] = scores_t

    return scores_source_space

if __name__ == "__main__":
    print(all_labels)

    print("Creating lobe labels...")
    # create labels for each lobe
    temporal_label = create_lobe_label(temporal_labels, all_labels)
    occipital_label = create_lobe_label(occipital_labels, all_labels)
    parietal_label = create_lobe_label(parietal_labels, all_labels)
    frontal_label = create_lobe_label(frontal_labels, all_labels)

    # extract sources
    stcs_temporal = extract_label(temporal_label, stcs)
    stcs_occipital = extract_label(occipital_label, stcs)
    stcs_parietal = extract_label(parietal_label, stcs)
    stcs_frontal = extract_label(frontal_label, stcs)

    # extract the pas contrast trials (i.e. pas1 vs pas2) used for prediction
    meta_pas12 = metadata[metadata["subjective_response"].isin([1, 2])].copy()
    meta_pas12["pas2_vs_pas1"] = np.where(meta_pas12["subjective_response"] == 1, 0, 1)

    meta_pas23 = metadata[metadata["subjective_response"].isin([2, 3])].copy()
    meta_pas23["pas3_vs_pas2"] = np.where(meta_pas23["subjective_response"] == 2, 0, 1)

    meta_pas34 = metadata[metadata["subjective_response"].isin([3, 4])].copy()
    meta_pas34["pas4_vs_pas3"] = np.where(meta_pas34["subjective_response"] == 3, 0, 1)

    conditions = {
        "pas2_vs_pas1": meta_pas12,
        "pas3_vs_pas2": meta_pas23,
        "pas4_vs_pas3": meta_pas34
    }

    lobe_data = {
        "temporal": stcs_temporal,
        "occipital": stcs_occipital,
        "parietal": stcs_parietal,
        "frontal": stcs_frontal
    }

    print("Fitting models...")

    pas_results = {}
    pas_results_reg_contrast = {}

    # fit models across time for each PAS cond + lobe
    for cond_name, cond_df in conditions.items():
        pas_results[cond_name] = {}
        pas_results_reg_contrast[cond_name] = {}

        for lobe_name, X_lobe in lobe_data.items():
            y, X_balanced, contrast = balance_labels(cond_df, cond_name, X_lobe)
            
            pas_results[cond_name][lobe_name] = fit_model_time_range(y, X_balanced)

            pas_results_reg_contrast[cond_name][lobe_name] = fit_model_time_range(
                y,
                X_balanced,
                pipeline=pipeline_regress_out,
                contrast=contrast
            )

    print("Saving...")
    for condition in pas_results.keys():
        for lobe in pas_results[condition].keys():

            file_standard = Path(fnames.mvpa(subject=subject, cond=condition, lobe=lobe))
            file_contrast = Path(fnames.mvpa_contrast_regress(subject=subject, cond=condition, lobe=lobe))
            
            file_standard.parent.mkdir(exist_ok=True, parents=True)
            file_contrast.parent.mkdir(exist_ok=True, parents=True)
            
            np.save(file_standard, pas_results[condition][lobe])
            np.save(file_contrast, pas_results_reg_contrast[condition][lobe])
