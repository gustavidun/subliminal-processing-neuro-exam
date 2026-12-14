from pathlib import Path
from utils.fnames import FileNames


# ------------------------------------------------------------------
# PREPROCESSING PARAMETERS
# ------------------------------------------------------------------

## list of bad channels for each subject
BAD_CHANNELS = {
    "0188": ["MEG0922", "MEG0541"],
    "0189": ["MEG2132", "MEG2142"],
    "0190": ["MEG0922"],
    "0193": ["MEG1933"],
    "0195": ["MEG0722"],
} 

DATES = {
    "0188": "20260908_000000",
    "0189": "20260908_000000",
    "0190": "20260909_000000",
    "0191": "20260909_000000",
    "0192": "20260909_000000",
    "0193": "20260910_000000",
    "0194": "20260910_000000",
    "0195": "20260910_000000",
}

## Filtering
L_FREQ = 0.1
H_FREQ = 40
ICA_L_FREQ = 1
FILT_METHOD = "fir"
ICA_DECIM = 10

## Epoching
EPOCHS_TMIN = -0.2
EPOCHS_TMAX = 0.7
BASELINE = (None, 0) # from tmin to time of stimulation
DOWNSAMPLE_RATE = 250

# EVENTS
EVENTS_MIN_DURATION = 0.002

EVENT_ID = { # found in 2026_advanced_cognitive_neuroscience/MEG_experiment/subjective_experience_v2.py
    'stimulus_0': 1,
    'stimulus_1': 3,
    'mask': 4,
    'response_stimulus_0': 6,
    'response_stimulus_1': 8,
    'response_PAS_1': 10,
    'response_PAS_2': 12,
    'response_PAS_3': 14,
    'response_PAS_4': 16
}

# EVOKED

EVOKED_CONDS = ["response_PAS_1", "response_PAS_2", "response_PAS_3", "response_PAS_4"] # whatever we are interested in
EVOKED_REJECT = dict( # rejection criteria
    mag=3000e-15,  # 3000 fT
    grad=3000e-13  # 3000 fT/cm
)  


EVOKED_TMIN = 0.132
EVOKED_TMAX = 0.312
EVOKED_SENSORS = ["MEG2511", "MEG2521", "MEG2531", "MEG2541",
    "MEG2321", "MEG2331", "MEG2341", "MEG2431",]

# ICA
N_ICA_COMPONENTS = 0.99
ICA_METHOD = "fastica"
RANDOM_STATE = 42


# ------------------------------------------------------------------
# SOURCE MODELLING
# ------------------------------------------------------------------
SRC_SPACING = "oct6"
VOL_SPACING = 10
SUBJECT_TO = "fsaverage"
MINIMUM_NORM_METHOD = "MNE"


# ------------------------------------------------------------------
# PATHS
# ------------------------------------------------------------------
# determining the user to find a nice place to save derivatives 
p = Path(__file__)

uCloud_user = next(
    (folder.name for folder in Path("/work").iterdir() 
     if "#" in folder.name and folder.name.split("#")[1].isdigit()),
)


fnames = FileNames()
fnames.add('root', '/work')
fnames.add('raw', '{root}/raw')


fnames.add('subjects_dir', '{root}/freesurfer')

fnames.add('ucloud_memberfiles', '{root}'+f'/{uCloud_user}')
fnames.add('derivatives', '{root}/group4/derivatives')
fnames.add('meg_derivatives', '{derivatives}/MEG')

fnames.add('sub_meg_derivatives', '{meg_derivatives}/{subject}')
fnames.add('sub_raw', '{raw}/{subject}/{date}/workshop_2026_raw.fif')


# subject level derivatives
fnames.add('sub_filtered', '{sub_meg_derivatives}/{subject}_filtered_{l_freq}-{h_freq}_{method}_meg.fif')
fnames.add('sub_filtered_ica', '{sub_meg_derivatives}/{subject}_filtered_{l_freq}-{h_freq}_{method}_ICA_meg.fif')
fnames.add('sub_ica', '{sub_meg_derivatives}/{subject}_ica.fif')
fnames.add('sub_filtered_ica_epochs', '{sub_meg_derivatives}/{subject}_filtered_{l_freq}-{h_freq}_{method}_ICA-epo.fif')

# evoked
fnames.add('sub_filtered_ica_evoked','{sub_meg_derivatives}/{subject}_filtered_{l_freq}-{h_freq}_{method}_ICA_{cond}-ave.fif')

# reports
fnames.add('reports', '{derivatives}/reports')
fnames.add('anatomy_report', '{reports}/{subject}/{subject}_anatomy_report.h5')
fnames.add('preproc_report', '{reports}/{subject}/{subject}_preproc_report.h5')

# bem
fnames.add('bem_model', '{sub_meg_derivatives}/{subject}_bem.fif')
fnames.add('bem_sol', '{sub_meg_derivatives}/{subject}_bem_solution.fif')

#figures
fnames.add('figures', '{reports}/figures/')

# SOURCE SPACE 
fnames.add('fwd', '{root}/fwd')
fnames.add('fwd_sub', '{fwd}/{subject}')

# forward model 
fnames.add('forward_model', '{fwd_sub}/{subject}_{src_info}-fwd.fif')
# morph
fnames.add('morph', '{fwd_sub}/{subject}_{src_info}_to_{subject_to}-morph.h5')

# src
fnames.add('src_surface', '{sub_meg_derivatives}/{subject}_surface-spacing-{surf_spacing}-src.fif')
fnames.add('src_volume', '{sub_meg_derivatives}/{subject}_volume-spacing-{vol_spacing}mm-src.fif')
fnames.add('src_combined', '{sub_meg_derivatives}/{subject}_combined-surface-spacing-{surf_spacing}-volume-spacing-{vol_spacing}mm-src.fif')

fnames.add('source_timeseries', '{sub_meg_derivatives}/{subject}_source-timeseries.pkl')

# head fmri
#trans
fnames.add('head_mri_t', '{subjects_dir}/trans/{subject}_head_mri-trans.fif')
# behavioral data
fnames.add('sub_behav', '{root}/behav/{subject}_experiment_data.csv')

#mvpa data
fnames.add('mvpa', '{sub_meg_derivatives}/mvpa/{subject}/raw/mvpa_{cond}_{lobe}_time_range.npy')
fnames.add('mvpa_contrast_regress', '{sub_meg_derivatives}/mvpa/{subject}/contrast_regress/mvpa_{cond}_{lobe}_time_range.npy')