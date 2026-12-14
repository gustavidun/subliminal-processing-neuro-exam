import mne
from pathlib import Path
import pickle
from joblib import Parallel, delayed

from params import SRC_SPACING, VOL_SPACING, L_FREQ, H_FREQ, FILT_METHOD, SUBJECT_TO, MINIMUM_NORM_METHOD, fnames, EVENT_ID
from utils.argparser import setup_argparser
from utils.logger import setup_report, save_report
 
  
if __name__ == "__main__":
    parser = setup_argparser(description="Compute source time courses from epochs", subject=True)
    args = parser.parse_args()
    subject = args.subject


    # ------------------------------------------------------------------
    # Prepare to load all the needed elements
    # ------------------------------------------------------------------

    # we focus on the surface space to match the 8,196 sources from the paper
    src_path = fnames.src_surface(subject=subject, surf_spacing=SRC_SPACING)

    # we also need the src_info - do the same as with script nr. 2
    src_info = src_path.name.replace("-src.fif", "")
    src_info = src_info.replace(f"{subject}_", "")

    # the other paths
    fwd_path = fnames.forward_model(subject=subject, src_info=src_info)
    morph_path = fnames.morph(subject=subject, src_info=src_info, subject_to=SUBJECT_TO)
    epochs_path = fnames.sub_filtered_ica_epochs(subject=subject, l_freq=L_FREQ, h_freq=H_FREQ, method=FILT_METHOD)


    # ------------------------------------------------------------------
    # Load epochs, and choose a subset of them
    # ------------------------------------------------------------------
    epochs = mne.read_epochs(epochs_path)

    stim_epochs = epochs[epochs.metadata["epoch_type"] == "target"] # we are using the metadata to get the targets
    #stim_epochs = epochs["stimulus_0", "stimulus_1"][:50] # try a subset

    # ------------------------------------------------------------------
    # Open a report
    # ------------------------------------------------------------------
    report_path = fnames.preproc_report(subject=subject).with_name(f"{subject}_source_report.h5")

    report = setup_report(
        report_path,
        title=f"Source Reconstruction Report | {subject}"
    )

    
    # ------------------------------------------------------------------
    # Compute covariance between sensors for whitening and add to report
    # ------------------------------------------------------------------    
    # Utilizing all available CPU cores (n_jobs=-1)
    noise_cov = mne.compute_covariance(inst=stim_epochs, tmin=None, tmax=0, n_jobs=-1)


    report.add_covariance(
        noise_cov,
        info=stim_epochs.info,
        title="Noise covariance",
        replace=True
    )


    # ------------------------------------------------------------------
    # Inverse
    # ------------------------------------------------------------------    
    fwd = mne.read_forward_solution(fwd_path)

    inv = mne.minimum_norm.make_inverse_operator(
        stim_epochs.info,
        fwd,
        noise_cov
    )


    # ------------------------------------------------------------------
    # Get source time courses
    # ------------------------------------------------------------------ 
    stcs = mne.minimum_norm.apply_inverse_epochs(
        stim_epochs, inv,
        method=MINIMUM_NORM_METHOD,
        lambda2=1.0 / 9.0
    )

    # ------------------------------------------------------------------
    # Morph to fsaverage so we can analyse at group level
    # ------------------------------------------------------------------ 
    morph = mne.read_source_morph(morph_path)
    
    # joblib consumes the stcs generator and morphs trials concurrently
    print("Morphing source time courses to fsaverage in parallel...")
    stcs_morphed = Parallel(n_jobs=-1)(
        delayed(morph.apply)(stc) for stc in stcs
    )

    # ------------------------------------------------------------------
    # Save morphed source time courses
    # ------------------------------------------------------------------ 
    stcs_path = fnames.source_timeseries(subject=subject)

    stcs_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(stcs_path, "wb") as f:
        pickle.dump(stcs_morphed, f)


    # ------------------------------------------------------------------
    # Save report
    # ------------------------------------------------------------------ 
    save_report(report, report_path)