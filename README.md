[![DOI](https://img.shields.io/badge/DOI-10.82901%2Fnemar.nm000595-blue)](https://doi.org/10.82901/nemar.nm000595)

# Human LFP recordings from STN during sequential conflict task

Derivative BIDS release (filtered and cue-epoched STN LFP) converted from the MRC BNDU Data Sharing Platform (University of Oxford) record 'Human LFP recordings from STN during sequential conflict task' (doi:10.5287/bodleian:DEj58DYPb). The record is released under CC BY-NC 4.0 behind the platform's login and download form.


## Citation and contact

Rafal Bogacz, Vladimir Litvak, Ashwini Oswal, Simon Little, David Pedrosa, Damian Herz, Viswas Dayal, E. Zita Patai. "Human LFP recordings from STN during sequential conflict task". https://data.mrc.ox.ac.uk/data-set/human-lfp-recordings-stn-during-sequential-conflict-task.

## Source and licence
- MRC BNDU Data Sharing Platform: "Human LFP recordings from STN during sequential conflict task", creators Rafal Bogacz,
  Vladimir Litvak, Ashwini Oswal, Simon Little, David Pedrosa, Damian Herz, Viswas Dayal, E. Zita Patai; publisher University
  of Oxford, published June 2020; doi:10.5287/bodleian:DEj58DYPb.
- Licence (release file dataset_description_MRCBDNU.txt): "LICENSE: CC BY-NC 4.0
  https://creativecommons.org/licenses/by-nc/4.0/legalcode.txt". Non-commercial use only.
- Release description: "LFP recordings from human subthalamic nucleus, filtered for beta and theta band oscillations, epoched
  around cue stimulus presentation, in a sequential decision making paradigm. STN-LFP signals recorded referenced to a common
  cephalic reference (right mastoid). Additional source files, with raw LFP for STN and raw source-reconstructed time courses
  from MEG source signals. Continuous data were downsampled at 150Hz, bandpass filtered 48-52 Hz, and then MEG signals were
  beamformed using LCMV and significant vertices extracted based on sensor level results, finally epoched around cue
  presentation." (The text says "bandpass filtered 48-52 Hz"; for line-noise removal this is presumably a band-stop.)

## Why this is a DERIVATIVE dataset
No continuous recording is released: every signal is an epoch around the cue. Each patient's epochs are concatenated in
release order into one run per signal view (`RecordingType` = epoched), so runs are discontinuous at every epoch boundary.

## Contents
- 13 patients (`sub-Pxx` = release `Pxx`), task `conflict`, 13622 cue-locked epochs, three views of the same epochs:
  - `acq-broadband`: STN channels of `SOURCE/Pxx_raw_source_timecourse.mat` ("raw LFP for STN": 150 Hz, -1 to +1 s, 301
    samples per epoch): 7.5930 h. This is the view counted as recording time.
  - `acq-beta`, `acq-theta`: `BETA_LFP` / `THETA_LFP/Pxx_allchans_cue.mat` (20 Hz, -0.5 to +0.8 s, 27 samples per epoch):
    5.1083 h and 5.1083 h; band-filtered versions of the same epochs (not additional time).
- Channels: `STN_<side><contact><contact>` as released (6 per patient; 5 for P08 and 3 for P11 as released), type DBS.
- Values: float32 BrainVision; each value equals the float32 cast of the release float64 value (read back for every run;
  code/conversion_report.json gives the count of values not exactly representable in float32). Units are not stated (`n/a`).
- `events.tsv`: per epoch an `epoch` row and a `cue_onset` row at time zero, with the release `trialinfo`, the `seq` struct
  (trial, sequence, index, response) and a flag for epochs listed in the release variable `bad` (meaning not documented;
  nothing removed). The trial order and `seq`/`trialinfo` of the three views are identical (checked per patient).
- MEG: the 6 MEG LCMV source time courses per patient (labelled by MNI coordinate) in the SOURCE files are not iEEG and
  BIDS-iEEG has no channel type for them, so they are NOT written as iEEG channels; they are kept only inside the release
  MAT files in `sourcedata/mrc-bndu-humanLFPconflicttask/SOURCE/` (with the sensor `grad` structures of the band files).
- `sourcedata/mrc-bndu-humanLFPconflicttask/`: all 39 release MAT files and the release description text (MAT files: only the
  text-header creation day set to 01; data bytes identical; in the text file only the day of the published date omitted).
- The release values are float32-representable: the runs hold exactly the release values (0 values differ).
- Analysis scripts: https://github.com/zits69/MOUSE_LFPMEG (not included).
- Related: the continuous MEG of the same study (13 patients, task `mouse`) is OpenNeuro ds002908 "Human MEG recordings
  during sequential conflict task" (NEMAR mirror on002908). Its sidecars list no EEG/LFP channels (EEGChannelCount 0;
  the CTF channel list of sub-01 ses-1 has none), so the STN LFP here is not available there.

## Ethics

United Kingdom National Research Ethics Service (NRES) Committee for South Central Oxford (patients) and University College London Ethics Committee (controls); written informed consent (Patai et al. 2022, Journal of Neuroscience, doi:10.1523/JNEUROSCI.0572-21.2022, PMC9186803).

## Licence and ethics status (2026-12-02)

- Licence recorded for this deposit: CC-BY-NC-4.0 (matching the open licence stated by the source record).
- Ethics approvals recorded in dataset_description.json: United Kingdom National Research Ethics Service (NRES) Committee for South Central Oxford (patients) and University College London Ethics Committee (controls); written informed consent (Patai et al. 2022, Journal of Neuroscience, doi:10.1523/JNEUROSCI.0572-21.2022, PMC9186803)..

## At a glance

- 13 participant(s); task(s): conflict.
