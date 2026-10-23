"""dep1023d (Bruno 2026-10-23 18:42 CEST "epoch data can count! if there is timeseries, count!!!"; 18:23 "private, and yes
preprocessed"): clip/epoch-only releases -> PRIVATE, never-published BIDS-iEEG DERIVATIVE trees.

  weiss : Zenodo 1242647 (Weiss 2018, intra-operative ECoG HFO detection, CC-BY-4.0). dsp_/meta_dsp_MSEL_<pt>_OR_bp_<n>.mat =
          DSP_data_bp structs with single-channel clips around detected ripples / fast ripples (ripple_clip, fripple_clip:
          cell channel x event; *_clip_abs_t = [first, last] sample time in the block, s; *_clip_event_t = 2 values as released).
          The block recordings themselves are NOT in the release. Distinct clip sets (dsp_ and meta_dsp_ copies of one block are
          usually identical; identical copies are written once) -> one run per (patient, block[, version], bipolar channel):
          that channel's clips concatenated in release order (ripple clips, then fast-ripple clips), events = one row per clip.
  mrc   : d3-mrc-conflict (Patai et al., MRC BNDU 'Human LFP recordings from STN during sequential conflict task',
          CC-BY-NC-4.0). FieldTrip rpt_chan_time arrays per patient: SOURCE/*_raw_source_timecourse.mat (6 MEG LCMV virtual
          channels + 6 STN LFP channels, 150 Hz, -1..1 s around the cue) and BETA_LFP / THETA_LFP/*_allchans_cue.mat (STN
          only, 20 Hz, -0.5..0.8 s). STN channels only -> runs acq-broadband / acq-beta / acq-theta (trials concatenated);
          MEG source channels stay in sourcedata/ (release MAT files) only.
Values: float32 BrainVision; every run is read back and compared with the float32 cast of the release float64 values; the
number of release values that are not exactly representable in float32 is reported; the release MAT files are kept in
sourcedata/ with data bytes identical (only the MAT text-header creation day set to 01), so nothing is lost.
Usage: python dep1023d_conv.py weiss|mrc <out_tree>     Prints CONVERT_DONE when every run reads back exactly.
"""
import glob, hashlib, json, os, re, shutil, sys

import numpy as np
import scipy.io as sio
import h5py

R = "/voyager/ceph/groups/sdp190/bpinto/ieeg-nemar-20261005"
sys.path.insert(0, f"{R}/harness")
from b3w3_common import wjson, wtsv, write_vhdr, scrub_mat_header, add_electrodes_na  # noqa: E402
import mne  # noqa: E402

mne.set_log_level("ERROR")
MODE, OUT = sys.argv[1], sys.argv[2]
COLS = ["name", "type", "units", "low_cutoff", "high_cutoff", "sampling_frequency", "reference", "group", "status", "status_description", "description"]


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def copy_scrubbed_mat(src, dst):
    b = open(src, "rb").read()
    nb, _ = scrub_mat_header(b)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    open(dst, "wb").write(nb)
    return len(nb) == len(b) and nb[116:] == b[116:]


def write_run(D, stem, X, fs, names, comment):
    """X: samples x channels float64 -> <stem>.eeg float32; returns (roundtrip_exact_vs_f32_cast, n_not_f32_exact, mne_ok)."""
    X32 = X.astype("<f4")
    n_inexact = int(np.sum(X32.astype(np.float64) != X)) - int(np.sum(np.isnan(X)))
    np.ascontiguousarray(X32).tofile(os.path.join(D, stem + ".eeg"))
    write_vhdr(os.path.join(D, stem), X.shape[1], fs, names, ["n/a"] * X.shape[1], comment=comment)
    back = np.fromfile(os.path.join(D, stem + ".eeg"), dtype="<f4").reshape(X.shape)
    rt = bool(np.array_equal(back, X32, equal_nan=True))
    raw = mne.io.read_raw_brainvision(os.path.join(D, stem + ".vhdr"), preload=True)
    g = raw.get_data().T
    mne_ok = raw.n_times == X.shape[0] and len(raw.ch_names) == X.shape[1] and any(
        np.allclose(g, X32.astype(np.float64) * k, rtol=1e-6, atol=0, equal_nan=True) for k in (1.0, 1e-6))
    fin = np.isfinite(X)
    QD.append(dict(stem=stem, max_abs_err_f32=float(np.max(np.abs(X32.astype(np.float64)[fin] - X[fin]))) if fin.any() else 0.0,
                   max_rel_err_f32=float(np.max(np.abs(X32.astype(np.float64)[fin] - X[fin]) / np.maximum(np.abs(X[fin]), 1e-300))) if fin.any() else 0.0,
                   quantum=quantum(X[fin])))
    return rt, n_inexact, bool(mne_ok)


QD = []


def quantum(x):
    """Is x an integer multiple of one step (ADC-like)? Returns dict(step, max_frac) from the smallest positive gap of the unique values."""
    u = np.unique(x)
    if len(u) < 3:
        return None
    dd = np.diff(u); dd = dd[dd > 0]
    st = float(dd.min())
    fr = float(np.max(np.abs(x / st - np.round(x / st))))
    return dict(step=st, max_frac=fr, n_unique=int(len(u)))


# ================================================================================================ weiss
WS = f"{R}/work/dep1023b/zen-1242647/sourcedata_zenodo"
WFS = 2000.0


def _h5s(o):
    a = np.asarray(o[()])
    if o.attrs.get("MATLAB_class", b"") == b"char":
        return "".join(chr(c) for c in a.ravel() if c)
    return a


def load_dsp(p):
    out = {"file": os.path.basename(p)}
    try:
        m = sio.loadmat(p, struct_as_record=True)
        D = m["DSP_data_bp"][0, 0]; md = D["metadata"][0, 0]
        out["patient"] = str(np.asarray(md["patient_id"]).ravel()[0])
        out["block"] = str(np.asarray(D["file_block"]).ravel()[0])
        out["dur"] = float(np.asarray(D["data_duration"]).ravel()[0])
        out["chans"] = [str(np.asarray(c).ravel()[0]) if np.asarray(c).size else "" for c in md["bp_chanlist"].ravel()]
        out["fmt"] = "v5"
        nch = len(out["chans"])
        for k in ("ripple", "fripple"):
            C = D[k + "_clip"]; A = D[k + "_clip_abs_t"]; E = D[k + "_clip_event_t"]
            if C.shape[0] != nch and C.shape[1] == nch:
                C, A, E = C.T, A.T, E.T
            out[k] = [[(np.asarray(C[i, j]).ravel(), np.asarray(A[i, j], dtype=float).ravel(), np.asarray(E[i, j], dtype=float).ravel(), j + 1)
                       for j in range(C.shape[1]) if np.asarray(C[i, j]).size] if i < C.shape[0] else [] for i in range(nch)]
    except NotImplementedError:
        f = h5py.File(p, "r"); D = f["DSP_data_bp"]; md = D["metadata"]
        out["patient"] = _h5s(md["patient_id"])
        fb = _h5s(D["file_block"]); out["block"] = fb if isinstance(fb, str) else str(int(np.asarray(fb).ravel()[0]))
        out["dur"] = float(np.asarray(D["data_duration"]).ravel()[0])
        out["chans"] = [_h5s(f[r]) for r in np.asarray(md["bp_chanlist"]).ravel()]
        out["fmt"] = "v7.3"
        nch = len(out["chans"])
        for k in ("ripple", "fripple"):
            C = np.asarray(D[k + "_clip"]); A = np.asarray(D[k + "_clip_abs_t"]); E = np.asarray(D[k + "_clip_event_t"])
            if C.shape[1] != nch and C.shape[0] == nch:
                C, A, E = C.T, A.T, E.T
            res = []
            for i in range(nch):
                row = []
                if i < C.shape[1]:
                    for j in range(C.shape[0]):
                        c = f[C[j, i]]
                        if c.attrs.get("MATLAB_empty", 0) or c.dtype.kind != "f":
                            continue
                        row.append((np.asarray(c).ravel(), np.asarray(f[A[j, i]], dtype=float).ravel(), np.asarray(f[E[j, i]], dtype=float).ravel(), j + 1))
                res.append(row)
            out[k] = res
    return out


def digest(d):
    h = hashlib.sha1()
    for k in ("ripple", "fripple"):
        for i, row in enumerate(d[k]):
            for c, a, e, j in row:
                h.update(np.asarray(c, dtype=np.float64).tobytes()); h.update(a.tobytes()); h.update(str(i).encode())
    return h.hexdigest()


def lab(s):
    return re.sub(r"[^A-Za-z0-9]", "", s)


def union_len(iv):
    iv = sorted(iv); tot = 0.0; cs = ce = None
    for s, e in iv:
        if cs is None or s > ce:
            if cs is not None: tot += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    if cs is not None: tot += ce - cs
    return tot


def weiss():
    files = sorted(glob.glob(f"{WS}/dsp_MSEL_*.mat")) + sorted(glob.glob(f"{WS}/meta_dsp_MSEL_*.mat"))
    sets = {}  # digest -> (repr data, [files])
    for p in files:
        d = load_dsp(p)
        k = digest(d)
        if k in sets:
            sets[k][1].append(d["file"])
            r = sets[k][0]
            assert r["patient"] == d["patient"] and r["block"] == d["block"], (p, r["file"])
        else:
            sets[k] = (d, [d["file"]])
        print("loaded", d["file"], d["patient"], d["block"], k[:10], flush=True)
    # versions per (patient, block)
    pb = {}
    for k, (d, fl) in sets.items():
        pb.setdefault((d["patient"], d["block"]), []).append(k)
    recs, runs_meta, subs = [], [], {}
    clip_len_bad = 0; nclips = 0; clip_secs = 0.0; covered = 0.0; block_secs = 0.0
    for (pt, blk), ks in sorted(pb.items()):
        m = re.match(r"^MSEL_(\d+)_OR$", pt); assert m, pt
        sub = f"sub-MSEL{m.group(1)}"
        subs.setdefault(sub, {"release_id": pt, "blocks": set(), "clips": 0, "runs": 0, "secs": 0.0})
        D = os.path.join(OUT, sub, "ieeg"); os.makedirs(D, exist_ok=True)
        for k in sorted(ks, key=lambda x: (not sets[x][1][0].startswith("dsp_"), sets[x][1][0])):
            d, fl = sets[k]
            ver = "" if len(ks) == 1 else ("dsp" if fl[0].startswith("dsp_") else "meta")
            subs[sub]["blocks"].add(blk if not ver else f"{blk}{ver}")
            block_secs += d["dur"]
            iv_all = []
            used = set()
            for ci, ch in enumerate(d["chans"]):
                clips = [("ripple", c, a, e, j) for c, a, e, j in d["ripple"][ci]] + [("fast_ripple", c, a, e, j) for c, a, e, j in d["fripple"][ci]]
                if not clips:
                    continue
                acq = lab(ch) + ver
                assert acq not in used, (pt, blk, ch); used.add(acq)
                stem = f"{sub}_task-intraop_acq-{acq}_run-{int(blk)}_ieeg"
                X = np.concatenate([np.asarray(c, dtype=np.float64) for _, c, _, _, _ in clips])[:, None]
                rt, ninex, mok = write_run(D, stem, X, WFS, [ch],
                                           f"dep1023d_conv.py: Zenodo 1242647 {fl[0]} channel {ch}: {len(clips)} HFO-centred clips concatenated (release order)")
                ev = []; p0 = 0
                for kind, c, a, e, j in clips:
                    n = len(c); nclips += 1
                    if len(a) == 2 and int(round((a[1] - a[0]) * WFS)) + 1 != n: clip_len_bad += 1
                    ev.append([round(p0 / WFS, 6), round(n / WFS, 6), f"{kind}_clip", j, ch,
                               round(float(a[0]), 6) if len(a) else "n/a", round(float(a[-1]), 6) if len(a) else "n/a",
                               round(float(e[0]), 6) if len(e) else "n/a", round(float(e[-1]), 6) if len(e) > 1 else "n/a", n, p0])
                    if len(a) == 2: iv_all.append((float(a[0]), float(a[1]) + 1 / WFS))
                    p0 += n
                wtsv(os.path.join(D, stem.replace("_ieeg", "_events") + ".tsv"),
                     ["onset", "duration", "trial_type", "clip_index", "channel", "release_clip_abs_start", "release_clip_abs_end",
                      "release_event_t_1", "release_event_t_2", "n_samples", "sample"], ev)
                wtsv(os.path.join(D, stem.replace("_ieeg", "_channels") + ".tsv"), COLS,
                     [[ch, "ECOG", "n/a", "n/a", "n/a", WFS, "bipolar (release bp_chanlist)", re.match(r"^([A-Za-z]+)", ch).group(1) if re.match(r"^[A-Za-z]", ch) else "n/a",
                       "good", "n/a", f"release bipolar channel {ch}; HFO-centred clips only (not a continuous recording)"]])
                dur = X.shape[0] / WFS
                wjson(os.path.join(D, stem + ".json"), {
                    "TaskName": "intraop",
                    "TaskDescription": "Intra-operative electrocorticography during epilepsy surgery (Weiss et al. 2018). Only short single-channel clips centred on automatically detected high-frequency oscillations (ripples, fast ripples) are released; the block recording is not.",
                    "SamplingFrequency": WFS, "PowerLineFrequency": "n/a", "SoftwareFilters": "n/a",
                    "iEEGReference": "bipolar montage (release field bp_chanlist)", "iEEGGround": "n/a",
                    "iEEGPlacementScheme": "intra-operative subdural electrocorticography (Weiss et al. 2018)",
                    "ECOGChannelCount": 1, "SEEGChannelCount": 0,
                    "RecordingType": "epoched", "RecordingDuration": round(dur, 6)})
                recs.append(dict(src=fl[0], identical_copies=fl[1:], patient=pt, block=blk, version=ver or "single", channel=ch, stem=stem,
                                 n_clips=len(clips), n_samples=int(X.shape[0]), dur_s=dur, block_duration_s=d["dur"],
                                 n_values_not_float32_exact=ninex, roundtrip_f32=rt, mne_ok=mok))
                subs[sub]["clips"] += len(clips); subs[sub]["runs"] += 1; subs[sub]["secs"] += dur
                clip_secs += dur
                print(stem, len(clips), X.shape[0], "rt", rt, "inexact", ninex, "mne", mok, flush=True)
            covered += union_len(iv_all)
            runs_meta.append(dict(patient=pt, block=blk, version=ver or "single", files=fl, block_duration_s=d["dur"], n_channels=len(d["chans"]),
                                  channels=d["chans"], n_ripple=sum(len(r) for r in d["ripple"]), n_fripple=sum(len(r) for r in d["fripple"]),
                                  time_covered_by_clips_s=union_len(iv_all)))
    # sourcedata: whole release
    add_electrodes_na(OUT, "No contact coordinates in the release (x, y, z = n/a); names are the release bipolar channel labels.",
                      group_fn=lambda n: (re.match(r"^([A-Za-z]+)", n).group(1) if re.match(r"^[A-Za-z]", n) else "n/a"),
                      spatial_ref="none: the release has no electrode coordinates")
    SD = os.path.join(OUT, "sourcedata", "zenodo-1242647"); os.makedirs(SD, exist_ok=True); src_ok = True
    code_dates = 0
    for p in sorted(glob.glob(f"{WS}/*")):
        if p.endswith(".mat"):
            src_ok &= copy_scrubbed_mat(p, os.path.join(SD, os.path.basename(p)))
        elif p.endswith(".m"):
            t = open(p, encoding="latin1").read()
            t2, n = re.subn(r"\b\d{1,2}/\d{1,2}/(\d{4})\b", r"[date omitted] \1", t)
            code_dates += n
            open(os.path.join(SD, os.path.basename(p)), "w", encoding="latin1").write(t2)
        else:
            shutil.copyfile(p, os.path.join(SD, os.path.basename(p)))
    wtsv(os.path.join(OUT, "participants.tsv"), ["participant_id", "release_id", "n_blocks", "n_clips", "clip_duration_s"],
         [[s, v["release_id"], len(v["blocks"]), v["clips"], round(v["secs"], 4)] for s, v in sorted(subs.items())])
    wjson(os.path.join(OUT, "participants.json"), {
        "release_id": {"Description": "patient_id in the release files (MSEL_<number>_OR)"},
        "n_blocks": {"Description": "number of distinct intra-operative recording blocks (clip sets) released for this patient"},
        "n_clips": {"Description": "number of HFO-centred clips (ripple + fast ripple) written for this patient"},
        "clip_duration_s": {"Description": "summed duration of the clips", "Units": "s"}})
    wjson(os.path.join(OUT, "task-intraop_events.json"), {
        "trial_type": {"Levels": {"ripple_clip": "one release ripple_clip (clip around a detected ripple on this channel)",
                                  "fast_ripple_clip": "one release fripple_clip (clip around a detected fast ripple on this channel)"}},
        "clip_index": {"Description": "1-based index of the clip in the release cell row of this channel (ripple_clip or fripple_clip)"},
        "channel": {"Description": "release bipolar channel of the clip"},
        "release_clip_abs_start": {"Description": "release *_clip_abs_t first value: time of the first clip sample in the block", "Units": "s"},
        "release_clip_abs_end": {"Description": "release *_clip_abs_t second value: time of the last clip sample in the block", "Units": "s"},
        "release_event_t_1": {"Description": "release *_clip_event_t first value, as released (meaning and time origin not documented in the record)"},
        "release_event_t_2": {"Description": "release *_clip_event_t second value, as released"},
        "n_samples": {"Description": "number of samples of the clip"},
        "sample": {"Description": "0-based first sample of the clip in this concatenated run"}})
    hrs = clip_secs / 3600
    rec = "10.5281/zenodo.1242647"
    priv = ("Private NEMAR copy of Zenodo record 10.5281/zenodo.1242647; do not publish. The record is openly released under "
            "CC-BY-4.0; this copy was deposited as a PRIVATE, never-published NEMAR dataset by decision of Bruno Aristimunha "
            "(October 2026: \"push everything to nemar private\"; 23 October: epoched/clip time series count). Publication, "
            "release or any change of visibility is not authorised for this copy.")
    wjson(os.path.join(OUT, "dataset_description.json"), {
        "Name": "Intra-operative ECoG HFO-centred clips (Weiss et al. 2018, Zenodo 1242647) - private NEMAR copy, derivative",
        "BIDSVersion": "1.10.0", "DatasetType": "derivative", "License": "CC-BY-4.0",
        "Authors": ["Shennan Weiss"],
        "HowToAcknowledge": "Cite the Zenodo record doi:10.5281/zenodo.1242647 (Weiss S, 2018) and Weiss SA et al., 'Visually validated semi-automatic high-frequency oscillation detection aides the delineation of epileptogenic regions during intra-operative electrocorticography', Clinical Neurophysiology 2018, doi:10.1016/j.clinph.2018.06.030.",
        "ReferencesAndLinks": ["https://doi.org/10.5281/zenodo.1242647", "https://doi.org/10.1016/j.clinph.2018.06.030"],
        "SourceDatasets": [{"DOI": "doi:10.5281/zenodo.1242647", "URL": "https://zenodo.org/records/1242647"}],
        "GeneratedBy": [{"Name": "Authors' HFO detection pipeline (release DSP_data_bp structs)", "Description": "Single-channel clips around detected ripples and fast ripples, bipolar montage, 2000 Hz, as released."},
                        {"Name": "dep1023d_conv.py", "Description": "Clips concatenated per (patient, block, channel) into BrainVision float32 runs; release files kept in sourcedata/. Code in code/."}]})
    ndup = sum(len(fl) - 1 for _, fl in sets.values())
    open(os.path.join(OUT, "README"), "w").write(f"""# Intra-operative ECoG: HFO-centred clips (Weiss et al. 2018) - PRIVATE NEMAR COPY, DERIVATIVE

{priv}

## THESE ARE HFO-CENTRED CLIPS, NOT CONTINUOUS RECORDINGS
The release contains only short single-channel clips (median about 0.6 s; 2000 Hz) cut around automatically detected
high-frequency oscillations (ripples and fast ripples), plus the detection tables and analysis code. The intra-operative
block recordings the clips were cut from (blocks of 111-600 s) are NOT in the release and are NOT in this dataset. Each run
here is one bipolar channel of one block: that channel's clips concatenated one after another, so every run is
discontinuous at every clip boundary (`RecordingType` = epoched); clips of one channel can overlap in time in the block (for
example a ripple clip and a fast-ripple clip of the same event), and the gaps between clips are not recorded anywhere. Do
not analyse a run as a continuous signal, and do not compute rates, background statistics or connectivity from it.

## Source and licence
- Zenodo: Shennan Weiss (Thomas Jefferson University), "Visually validated semi-automatic high-frequency oscillation
  detection aides the delineation of epileptogenic regions during intra-operative electrocorticography." (2018),
  doi:{rec}. Record text: "Processed data necessary and sufficient to reproduce manuscript findings."
- Licence stated by the record: "Creative Commons Attribution 4.0 International" (CC-BY-4.0).
- Paper: Weiss SA et al., Clinical Neurophysiology 2018, doi:10.1016/j.clinph.2018.06.030.

## Contents
- {len(subs)} patients (`sub-MSEL<number>` = release `MSEL_<number>_OR`), {len(runs_meta)} distinct clip sets (patient x block),
  {len(recs)} runs (one per block and bipolar channel with at least one clip), {nclips} clips, {hrs:.4f} h of clip signal in
  total (sum of clip durations). The clips cover {covered / 3600:.4f} h of block time (union of clip windows over all channels);
  the released blocks lasted {block_secs / 3600:.3f} h in total, but only the clips are available.
- File names: `sub-<pt>_task-intraop_acq-<channel>_run-<block>_ieeg`; `<channel>` = release bipolar channel label without
  the underscore; `<block>` = release `file_block`. Where the dsp_ and meta_dsp_ copies of one block hold DIFFERENT clip sets
  (MSEL_00792 block 2, MSEL_00962 block 1), both are written, with `dsp` or `meta` appended to the acq label. Identical copies
  ({ndup} files) are written once; code/conversion_report.json lists every source file per run.
- Values: float32 BrainVision. Each value equals the float32 cast of the release float64 value (read back for every run).
  The release values are not float32-representable and not ADC-quantized (code/precision_report.json), so the runs differ
  from the release by at most {{MAXREL}} relative (float32 rounding). The EXACT float64 values are kept, byte for byte, in
  the release files in `sourcedata/zenodo-1242647/`, so nothing is lost. Units, filtering and the bipolar pairing are not
  stated in the record (`n/a`).
- `events.tsv`: one row per clip: `ripple_clip` / `fast_ripple_clip`, release clip index, channel, the release
  `*_clip_abs_t` (time of the first and last clip sample in the block, s) and the two `*_clip_event_t` values as released.
- `sourcedata/zenodo-1242647/`: the complete release (146 files): dsp_/meta_dsp_ clip structs, the detection tables
  (cMSEL_, ezTop_: RonO / TRonS / FRonS event start/finish/frequency/power), SVM models, resected/unresected CSV tables and
  the MATLAB analysis code. MAT files: only the MAT text-header creation day set to 01; data bytes identical. In the
  MATLAB code copies, full dates in comments are written as `[date omitted] <year>` ({{CODE_DATES}} occurrence(s)); nothing else changed.
- No electrode coordinates and no demographic data are in the release. `PowerLineFrequency` is not stated (`n/a`).
""")
    rp = os.path.join(OUT, "README"); txt = open(rp).read()
    mre = max((q["max_rel_err_f32"] for q in QD), default=0.0)
    txt = txt.replace("{CODE_DATES}", str(code_dates)).replace("{MAXREL}", f"{mre:.2e}")
    open(rp, "w").write(txt)
    open(os.path.join(OUT, ".bidsignore"), "w").write("code/\n")
    json.dump(runs_meta, open(os.path.join(OUT, "..", "weiss_sets.json"), "w"), indent=0, default=str)
    extra = dict(n_clips=nclips, clip_len_mismatch=clip_len_bad, clip_hours=hrs, covered_hours=covered / 3600, block_hours=block_secs / 3600,
                 n_sets=len(runs_meta), duplicate_files=ndup)
    return recs, sorted(subs), hrs, src_ok, extra


# ================================================================================================ mrc
MB = f"{R}/work/d3-mrc-conflict/extracted/humanLFPconflicttask/humanLFPconflicttask"


def ft_load(p):
    m = sio.loadmat(p, struct_as_record=True)
    D = m["data"][0, 0]
    labels = [str(np.asarray(x).ravel()[0]) for x in D["label"].ravel()]
    assert str(np.asarray(D["dimord"]).ravel()[0]) == "rpt_chan_time"
    seq = []
    for s in m["seq"].ravel():
        s0 = s[0, 0]
        seq.append({k: np.asarray(s0[k]).ravel().tolist() for k in s0.dtype.names})
    bad = [int(x) for x in np.asarray(m["bad"]).ravel()]
    return dict(trial=np.asarray(D["trial"], dtype=np.float64), time=D["time"].ravel().astype(np.float64), labels=labels,
                trialinfo=np.asarray(D["trialinfo"]).ravel().tolist(), seq=seq, bad=bad)


def mrc():
    recs, subs = [], []
    hrs_bb = 0.0; hrs_band = {"beta": 0.0, "theta": 0.0}
    for pf in sorted(glob.glob(f"{MB}/SOURCE/P*_raw_source_timecourse.mat")):
        pt = re.match(r"^(P\d+)_", os.path.basename(pf)).group(1)
        sub = f"sub-{pt}"; subs.append(sub)
        D = os.path.join(OUT, sub, "ieeg"); os.makedirs(D, exist_ok=True)
        S = ft_load(pf)
        stn = [i for i, n in enumerate(S["labels"]) if n.startswith("STN_")]
        meg = [n for n in S["labels"] if not n.startswith("STN_")]
        views = [("broadband", pf, S, stn)]
        for band, dname in (("beta", "BETA_LFP"), ("theta", "THETA_LFP")):
            bp = f"{MB}/{dname}/{pt}_allchans_cue.mat"
            B = ft_load(bp)
            views.append((band, bp, B, list(range(len(B["labels"])))))
        for acq, src, F, idx in views:
            tr = F["trial"][:, idx, :]; ntr, nch, ns = tr.shape
            names = [F["labels"][i] for i in idx]
            t = F["time"]; dt = np.diff(t); fs = float(round(1.0 / float(np.median(dt)), 6))
            assert np.allclose(dt, 1 / fs, atol=1e-6), (src, fs)
            z = int(np.argmin(np.abs(t))); assert abs(t[z]) < 0.5 / fs, (src, t[z])
            X = np.ascontiguousarray(np.transpose(tr, (0, 2, 1)).reshape(ntr * ns, nch))
            stem = f"{sub}_task-conflict_acq-{acq}_ieeg"
            rt, ninex, mok = write_run(D, stem, X, fs, names, f"dep1023d_conv.py: MRC BNDU humanLFPconflicttask {os.path.relpath(src, MB)} STN channels, trials concatenated")
            back = np.fromfile(os.path.join(D, stem + ".eeg"), dtype="<f4").reshape(ntr, ns, nch)
            rt = rt and bool(np.array_equal(np.transpose(back, (0, 2, 1)), tr.astype("<f4")))
            badset = set(F["bad"])
            ev = []
            for i in range(ntr):
                p0 = i * ns; sq = F["seq"][i] if i < len(F["seq"]) else {}
                common = [i + 1, F["trialinfo"][i], sq.get("trial", ["n/a"])[0] if sq else "n/a",
                          "".join(str(x) for x in sq.get("seq", [])) or "n/a", sq.get("ind", ["n/a"])[0] if sq else "n/a",
                          (sq.get("resp") or ["n/a"])[0] if sq else "n/a", int((i + 1) in badset)]
                ev.append([round(p0 / fs, 6), round(ns / fs, 6), "epoch"] + common + [p0])
                ev.append([round((p0 + z) / fs, 6), 0.0, "cue_onset"] + common + [p0 + z])
            wtsv(os.path.join(D, stem.replace("_ieeg", "_events") + ".tsv"),
                 ["onset", "duration", "trial_type", "epoch", "trialinfo", "seq_trial", "seq", "seq_ind", "response", "in_release_bad_list", "sample"], ev)
            desc = {"broadband": "STN LFP as released in SOURCE/*_raw_source_timecourse.mat: downsampled to 150 Hz, 48-52 Hz band-stop (release description), epoched -1 to +1 s around the cue",
                    "beta": "STN LFP beta-band signal as released in BETA_LFP/*_allchans_cue.mat ('filtered for beta ... band oscillations'); sampled every 0.05 s (20 Hz), so a band-limited amplitude/power time course rather than the oscillation itself; epoched -0.5 to +0.8 s around the cue",
                    "theta": "STN LFP theta-band signal as released in THETA_LFP/*_allchans_cue.mat ('filtered for ... theta band oscillations'); sampled every 0.05 s (20 Hz); epoched -0.5 to +0.8 s around the cue"}[acq]
            rows = []
            for n in names:
                m = re.match(r"^STN_([LR])(\d)(\d)$", n)
                d_ = f"{'left' if m.group(1) == 'L' else 'right'} STN, contacts {m.group(2)}-{m.group(3)} (release label); {desc}" if m else f"release label; {desc}"
                rows.append([n, "DBS", "n/a", "n/a", "n/a", fs, "bipolar between neighbouring contacts (label); recorded against a common cephalic reference (right mastoid) per the release description",
                             f"STN_{m.group(1)}" if m else "n/a", "good", "n/a", d_])
            wtsv(os.path.join(D, stem.replace("_ieeg", "_channels") + ".tsv"), COLS, rows)
            wjson(os.path.join(D, stem + ".json"), {
                "TaskName": "conflict",
                "TaskDescription": "Sequential conflict (decision) task with visual cues (Patai et al.; bioRxiv 10.1101/2020.06.09.141713); epochs around cue presentation",
                "SamplingFrequency": fs, "PowerLineFrequency": 50,
                "SoftwareFilters": {"broadband": {"Downsampling": {"SamplingFrequencyHz": 150},
                                                  "LineNoiseFilter": {"BandHz": [48, 52], "Description": "release description: 'bandpass filtered 48-52 Hz' (line-noise removal)"}},
                                    "beta": {"BetaBandFilter": {"Description": "beta-band filtering as released (parameters not stated in the release)"}},
                                    "theta": {"ThetaBandFilter": {"Description": "theta-band filtering as released (parameters not stated in the release)"}}}[acq],
                "iEEGReference": "STN-LFP recorded against a common cephalic reference (right mastoid) per the release description; channel labels indicate bipolar pairs of neighbouring contacts",
                "iEEGGround": "n/a", "iEEGPlacementScheme": "bilateral subthalamic nucleus DBS electrodes, externalised leads (MRC BNDU / Patai et al.)",
                "DBSChannelCount": nch, "ECOGChannelCount": 0, "SEEGChannelCount": 0,
                "RecordingType": "epoched", "EpochLength": round(ns / fs, 6), "RecordingDuration": round(ntr * ns / fs, 6)})
            dur = ntr * ns / fs
            if acq == "broadband": hrs_bb += dur / 3600
            else: hrs_band[acq] += dur / 3600
            recs.append(dict(src=os.path.relpath(src, MB), md5=md5(src), stem=stem, acq=acq, nch=nch, channels=names, n_trials=ntr, samples_per_trial=ns,
                             fs=fs, dur_s=dur, n_bad_listed=len(F["bad"]), n_values_not_float32_exact=ninex, roundtrip_f32=rt, mne_ok=mok,
                             meg_source_channels_left_in_sourcedata=meg if acq == "broadband" else []))
            print(stem, ntr, nch, ns, fs, "rt", rt, "inexact", ninex, "mne", mok, flush=True)
        # trial correspondence between views
        s_seq = [json.dumps(x, sort_keys=True) for x in S["seq"]]
        for acq, src, F, idx in views[1:]:
            recs[-1 if acq == "theta" else -2]["seq_equal_to_broadband"] = s_seq == [json.dumps(x, sort_keys=True) for x in F["seq"]] and S["trialinfo"] == F["trialinfo"]
    add_electrodes_na(OUT, "No contact coordinates in the release (x, y, z = n/a); names are the release STN channel labels (bipolar pairs).",
                      group_fn=lambda n: n[:5] if n.startswith("STN_") else "n/a",
                      spatial_ref="none: the release has no electrode coordinates")
    SD = os.path.join(OUT, "sourcedata", "mrc-bndu-humanLFPconflicttask"); src_ok = True
    for p in sorted(glob.glob(f"{MB}/*/*.mat")):
        src_ok &= copy_scrubbed_mat(p, os.path.join(SD, os.path.relpath(p, MB)))
    t = open(f"{MB}/dataset_description_MRCBDNU.txt", encoding="utf-8").read()
    t2 = t.replace("PUBLISHED DATE: 17/06/2020", "PUBLISHED DATE: 06/2020 [day omitted in this copy]")
    assert t2 != t
    open(os.path.join(SD, "dataset_description_MRCBDNU.txt"), "w", encoding="utf-8").write(t2)
    wtsv(os.path.join(OUT, "participants.tsv"), ["participant_id", "release_id", "n_trials", "n_stn_channels"],
         [[s, s[4:], r["n_trials"], r["nch"]] for s, r in zip(subs, [x for x in recs if x["acq"] == "broadband"])])
    wjson(os.path.join(OUT, "participants.json"), {"release_id": {"Description": "patient code in the release file names"},
                                                   "n_trials": {"Description": "number of cue-locked epochs"},
                                                   "n_stn_channels": {"Description": "number of STN LFP channels released"}})
    wjson(os.path.join(OUT, "task-conflict_events.json"), {
        "trial_type": {"Levels": {"epoch": "one release epoch (trial)", "cue_onset": "time zero of the epoch (release time vector = 0): cue presentation"}},
        "epoch": {"Description": "1-based index of the epoch in the release array (first dimension of data.trial)"},
        "trialinfo": {"Description": "release data.trialinfo value of the epoch (coding not documented in the release)"},
        "seq_trial": {"Description": "release seq{i}.trial"}, "seq": {"Description": "release seq{i}.seq, digits joined"},
        "seq_ind": {"Description": "release seq{i}.ind"}, "response": {"Description": "release seq{i}.resp (e.g. Left_correct)"},
        "in_release_bad_list": {"Description": "1 when the epoch index is listed in the release variable 'bad' of this file (meaning not documented); epochs are not removed"},
        "sample": {"Description": "0-based sample in the concatenated run"}})
    priv = ("Private NEMAR copy of the MRC BNDU Data Sharing Platform (University of Oxford) record 'Human LFP recordings from STN "
            "during sequential conflict task' (doi:10.5287/bodleian:DEj58DYPb); do not publish. The record is released under "
            "CC BY-NC 4.0 behind the platform's login and download form; this copy was deposited as a PRIVATE, never-published "
            "NEMAR dataset by decision of Bruno Aristimunha (October 2026: \"push everything to nemar private\"; 23 October: "
            "epoched time series count). Publication, release or any change of visibility is not authorised for this copy.")
    wjson(os.path.join(OUT, "dataset_description.json"), {
        "Name": "STN LFP epochs during a sequential conflict task (Patai, Litvak, Bogacz et al.; MRC BNDU) - private NEMAR copy, derivative",
        "BIDSVersion": "1.10.0", "DatasetType": "derivative", "License": "CC-BY-NC-4.0",
        "Authors": ["Rafal Bogacz", "Vladimir Litvak", "Ashwini Oswal", "Simon Little", "David Pedrosa", "Damian Herz", "Viswas Dayal", "E. Zita Patai"],
        "HowToAcknowledge": "Cite the MRC BNDU record doi:10.5287/bodleian:DEj58DYPb and Patai EZ et al., bioRxiv doi:10.1101/2020.06.09.141713 (and its journal version).",
        "Funding": ["MRC, UKRI: MC_UU_12024/5", "MRC, UKRI: MC_UU_00003/1", "BBSRC, UKRI: BB/S006338/1", "Wellcome Trust 203147/Z/16/Z", "MRC, UKRI: MR/K005464/1"],
        "ReferencesAndLinks": ["https://data.mrc.ox.ac.uk/data-set/human-lfp-recordings-stn-during-sequential-conflict-task", "https://doi.org/10.5287/bodleian:DEj58DYPb",
                               "https://www.biorxiv.org/content/10.1101/2020.06.09.141713v1", "https://github.com/zits69/MOUSE_LFPMEG"],
        "SourceDatasets": [{"DOI": "doi:10.5287/bodleian:DEj58DYPb", "URL": "https://data.mrc.ox.ac.uk/data-set/human-lfp-recordings-stn-during-sequential-conflict-task"}],
        "GeneratedBy": [{"Name": "Authors' FieldTrip pipeline", "Description": "Downsampled to 150 Hz, 48-52 Hz band-stop, MEG LCMV beamforming, epoched around the cue; beta/theta band signals (release description)."},
                        {"Name": "dep1023d_conv.py", "Description": "STN channels of each release array: trials concatenated into BrainVision float32 runs; release MAT files kept in sourcedata/. Code in code/."}]})
    bb = [r for r in recs if r["acq"] == "broadband"]
    ntr = sum(r["n_trials"] for r in bb)
    open(os.path.join(OUT, "README"), "w").write(f"""# STN LFP epochs during a sequential conflict task (MRC BNDU) - PRIVATE NEMAR COPY, DERIVATIVE

{priv}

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
- {len(subs)} patients (`sub-Pxx` = release `Pxx`), task `conflict`, {ntr} cue-locked epochs, three views of the same epochs:
  - `acq-broadband`: STN channels of `SOURCE/Pxx_raw_source_timecourse.mat` ("raw LFP for STN": 150 Hz, -1 to +1 s, 301
    samples per epoch): {hrs_bb:.4f} h. This is the view counted as recording time.
  - `acq-beta`, `acq-theta`: `BETA_LFP` / `THETA_LFP/Pxx_allchans_cue.mat` (20 Hz, -0.5 to +0.8 s, 27 samples per epoch):
    {hrs_band['beta']:.4f} h and {hrs_band['theta']:.4f} h; band-filtered versions of the same epochs (not additional time).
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
""")
    open(os.path.join(OUT, ".bidsignore"), "w").write("code/\n")
    eq = all(r.get("seq_equal_to_broadband", True) for r in recs)
    extra = dict(hours_broadband=hrs_bb, hours_beta=hrs_band["beta"], hours_theta=hrs_band["theta"], n_trials=ntr, views_trial_aligned=eq)
    return recs, subs, hrs_bb, src_ok, extra


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fn = {"weiss": weiss, "mrc": mrc}[MODE]
    recs, subs, hrs, src_ok, extra = fn()
    os.makedirs(os.path.join(OUT, "code"), exist_ok=True)
    for f in (os.path.abspath(__file__), f"{R}/harness/b3w3_common.py"):
        shutil.copy(f, os.path.join(OUT, "code", os.path.basename(f)))
    json.dump(recs, open(os.path.join(OUT, "code", "conversion_report.json"), "w"), indent=0, default=str)
    json.dump(QD, open(os.path.join(OUT, "code", "precision_report.json"), "w"), indent=0, default=str)
    extra["max_rel_err_f32"] = max((q["max_rel_err_f32"] for q in QD), default=0.0)
    qs = [q["quantum"] for q in QD if q["quantum"]]
    extra["quantized_runs"] = sum(1 for q in qs if q["max_frac"] < 1e-6); extra["runs_checked_quantum"] = len(qs)
    ok = all(r["roundtrip_f32"] and r.get("mne_ok", True) for r in recs) and src_ok and extra.get("views_trial_aligned", True)
    summ = dict(mode=MODE, runs=len(recs), subjects=subs, n_subjects=len(subs), hours=hrs, rt_all=ok, sourcedata_identical_after_header=src_ok,
                n_values_not_float32_exact=sum(r["n_values_not_float32_exact"] for r in recs), **extra)
    json.dump(summ, open(os.path.join(OUT, "code", "summary.json"), "w"), indent=1)
    print(json.dumps(summ))
    print("CONVERT_DONE" if ok else "CONVERT_RT_FAIL")
