# To see or not to see: Investigating Individual Differences in Subliminal Visual Processing
--

This repo includes replication code for the report, *To see or not to see: Investigating Individual Differences in Subliminal Visual Processing*.

We conduct an experimental setup seen in [Andersen (2015)](https://doi.org/10.1093/cercor/bhv108) with 8 participants under MEG recording. Using multivariate decoding analysis and ERFs, we investigate the difference in neural signal between participants who exhibit blindsight-like performance (defined as above chance-level performance on PAS 1) and those who don't. 

## Replication

1. Create a virtual environment and install dependencies in `requirements.txt` with `pip install -r requirements.txt` 

2. Edit file paths in `scripts/params.py` to match your data and output paths.

3. Run `scripts/master.sh` to run preprocessing, source reconstruction, and ERF generation.

4. Run notebooks in `nbs/` for behavioral analysis, identification of blindsight groupings, and mixed effects modelling for decoding accuracy,  

## Overview
--

### Scripts

`scripts/master.sh` runs the following pipeline for every participant.

* `01_anatomy.py`
* `02_forward.py`
* `03_filter.py`
* `04_ica.py`
* `05_epochs.py`
* `06_stcs.py`
* `07_evoked.py`
* `08_MVPA.py` 
* `09_erf_stats.py`

### Notebooks
---

`nbs/` includes R and Jupyter notebooks for behavioral analysis, identification of blindsight groupings, and mixed effects modelling for decoding accuracy.

All mixed effects modelling is conducted with R. 

### Experiment
---

`experiment/` contains code for running the experiment and exporting behavioral data.


