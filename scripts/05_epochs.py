
import mne

from params import fnames, EPOCHS_TMIN, EPOCHS_TMAX, BASELINE, DOWNSAMPLE_RATE, EVENTS_MIN_DURATION, EVENT_ID, L_FREQ, H_FREQ, FILT_METHOD
from utils.argparser import setup_argparser
from utils.logger import setup_report, save_report
import pandas as pd 
  
from utils.photodiode import adjust_timing_of_events_photodiode


if __name__ == "__main__":
    parser = setup_argparser(description="Epoch the data", subject=True)
    args = parser.parse_args()
    subject = args.subject

    # ------------------------------------------------------------------
    # Open preprocessing report
    # ------------------------------------------------------------------
    report_path = fnames.preproc_report(subject=subject)
    report = setup_report(report_path, title=f"Preprocessing Report | {subject} ")

    # ------------------------------------------------------------------
    # Load the ICA preprocessed data
    # ------------------------------------------------------------------
    # TODO: Use fnames to define the filepath
    # TODO: Load the data
    raw_path = fnames.sub_filtered_ica(
        subject=subject,
        l_freq=L_FREQ,
        h_freq=H_FREQ,
        method=FILT_METHOD
    )

    raw = mne.io.read_raw_fif(
        raw_path,
        preload=True
    )

    # ---------------------------------------------------------
    # Find trigger events
    # ---------------------------------------------------------

    events = mne.find_events(raw, stim_channel="STI101", min_duration=EVENTS_MIN_DURATION)

    print(f"Found {len(events)} events")

    # ---------------------------------------------------------
    # Correct trigger timing using photodiode - from photodiode.ipynb
    # ---------------------------------------------------------

    # The photodiode showed a 36-sample delay relative to the trigger.
    # However NOT on subject 0188! But there was an issue with the photodiode, so we assume that it's consistent across participants.
    if subject == "0188":    
        events[:, 0] = events[:, 0] + 36
    else: 
         # we could use the adjust_timing_of_events function from the photodiode.py
        events = adjust_timing_of_events_photodiode(
            raw,
            events,
            EVENT_ID,
            photodiode_ch_name="MISC002",
            report=report,
            stim_trigs=[1, 3],
        )

    print("Applied photodiode timing correction")


    # ---------------------------------------------------------
    # Add corrected events to report
    # ---------------------------------------------------------

    # Add events to report
    report.add_events(
        events=events,
        title="Events",
        sfreq=raw.info["sfreq"],
        first_samp=raw.first_samp,
        replace=True
    )

    # ------------------------------------------------------------------
    # Create epochs
    # ------------------------------------------------------------------
    epochs = mne.Epochs(
        raw,
        events,
        event_id=EVENT_ID,
        tmin=EPOCHS_TMIN,
        tmax=EPOCHS_TMAX,
        baseline=BASELINE,
        preload=True,
        reject=None,
    )

    print(epochs)

    # ------------------------------------------------------------------
    # Downsample epochs
    # ------------------------------------------------------------------
    epochs.resample(
        DOWNSAMPLE_RATE,
        n_jobs=-1
    )


    # ------------------------------------------------------------------
    # Add behavioral metadata - from the add_epoch_metadata.ipynb
    # ------------------------------------------------------------------
    behav_path = fnames.sub_behav(subject=subject)
    behav_data = pd.read_csv(behav_path)

    behav_data_expanded = behav_data.loc[
        behav_data.index.repeat(4)
    ].reset_index(drop=True)

    behav_data_expanded["epoch_type"] = [
        epoch_type
        for _ in range(len(behav_data))
        for epoch_type in ["target", "mask", "response", "PAS_rating"]
    ]

    epochs.metadata = behav_data_expanded



    # ------------------------------------------------------------------
    # Add epochs to report
    # ------------------------------------------------------------------
    report.add_epochs(
        epochs,
        title=f"Epochs ({EPOCHS_TMIN} to {EPOCHS_TMAX} s)",
        replace=True
    )

    # ------------------------------------------------------------------
    # Save epochs
    # ------------------------------------------------------------------
    epochs_path = fnames.sub_filtered_ica_epochs(
        subject=subject,
        l_freq=L_FREQ,
        h_freq=H_FREQ,
        method=FILT_METHOD
    )

    epochs_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    epochs.save(
        epochs_path,
        overwrite=True
    )

    print("Epochs saved to:", epochs_path)

    # ------------------------------------------------------------------
    # Save report
    # ------------------------------------------------------------------
    print("Report will be saved to:", report_path)

    save_report(
        report,
        report_path
    )
