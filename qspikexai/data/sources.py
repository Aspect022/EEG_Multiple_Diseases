"""
Per-dataset discovery + raw loading.

Each source exposes
    discover(root) -> list[Recording]
    load(rec)      -> (signal (C, N) float array, fs_original, sec_labels | None)

`sec_labels` is an int8 vector with one entry per second of the recording
(-1 = unscored, 0 = normal, 1 = event) for segment-labelled tasks.

Channel order always follows TaskSpec.channels; missing channels are returned
as NaN rows and later zero-filled + masked by prepare.py.
"""
from __future__ import annotations

import csv
import glob
import os
import re
import shutil
import tempfile
from dataclasses import dataclass, field

import numpy as np

from ..config import CHANNEL_ALIASES, STANDARD_1020


@dataclass
class Recording:
    rec_id: str
    subject: str          # grouping key: never split across train/val/test
    label: int            # subject-level label (or -1 for segment tasks)
    strat: int            # label used to stratify subject folds
    path: str
    info: dict = field(default_factory=dict)


# ----------------------------------------------------------------- utilities
def _canon(name: str) -> str:
    """Normalise an EEG channel label to a 10-20 name if possible."""
    n = name.strip()
    n = re.sub(r"^(EEG|ECG|EKG)\s+(?=\S)", "", n, flags=re.I)
    n = re.split(r"[-_ ](?:REF|LE|RE|AVG|A1|A2|M1|M2|AR)$", n, flags=re.I)[0]
    n = n.split("-")[0].strip()
    up = n.upper()
    if up in CHANNEL_ALIASES:
        return CHANNEL_ALIASES[up]
    for std in STANDARD_1020:
        if up == std.upper():
            return std
    return n


def pick_channels(data: np.ndarray, ch_names: list[str], wanted: tuple) -> np.ndarray:
    canon = [_canon(c) for c in ch_names]
    out = np.full((len(wanted), data.shape[1]), np.nan, dtype=np.float64)
    for i, w in enumerate(wanted):
        if w in canon:
            out[i] = data[canon.index(w)]
    return out


def _mne():
    import mne
    mne.set_log_level("ERROR")
    return mne


def _read_edf(path: str):
    mne = _mne()
    if path.lower().endswith(".edf"):
        return mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    # MNE insists on the .edf extension (UCDDB ships .rec files)
    tmpdir = tempfile.mkdtemp(prefix="qsx_edf_")
    link = os.path.join(tmpdir, os.path.basename(path) + ".edf")
    try:
        try:
            os.symlink(os.path.abspath(path), link)
        except OSError:
            shutil.copyfile(path, link)
        return mne.io.read_raw_edf(link, preload=True, verbose="ERROR")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _ahi_grade(ahi: float) -> int:
    return 0 if ahi < 5 else 1 if ahi < 15 else 2 if ahi < 30 else 3


# ======================================================= Apnea-ECG (PhysioNet)
def _apnea_info(root: str) -> dict:
    """Parse additional-information.txt -> {record: {ahi, person, ...}}."""
    info = {}
    path = os.path.join(root, "additional-information.txt")
    if not os.path.exists(path):
        return info
    for line in open(path, encoding="latin-1"):
        p = line.split()
        if len(p) >= 12 and re.fullmatch(r"[abcx]\d\d", p[0]):
            info[p[0]] = {
                "minutes": int(p[1]), "apnea_minutes": int(p[3]), "ahi": float(p[7]),
                # identical demographics => same person recorded on several nights
                "person": "P_" + "_".join(p[8:12]),
            }
    return info


def apnea_ecg_discover(root: str) -> list[Recording]:
    info = _apnea_info(root)
    recs = []
    for hea in sorted(glob.glob(os.path.join(root, "*.hea"))):
        rid = os.path.splitext(os.path.basename(hea))[0]
        if not re.fullmatch(r"[abcx]\d\d", rid):
            continue
        if not (os.path.exists(os.path.join(root, rid + ".apn"))
                and os.path.exists(os.path.join(root, rid + ".dat"))):
            continue
        meta = info.get(rid, {})
        ahi = meta.get("ahi", 0.0 if rid.startswith("c") else 30.0)
        recs.append(Recording(rid, meta.get("person", rid), -1, _ahi_grade(ahi),
                              os.path.join(root, rid), {"ahi": ahi, **meta}))
    return recs


def apnea_ecg_load(rec: Recording, channels):
    import wfdb
    r = wfdb.rdrecord(rec.path)
    sig = r.p_signal.T[:1].astype(np.float64)              # single ECG lead
    ann = wfdb.rdann(rec.path, "apn")
    n_sec = int(np.ceil(sig.shape[1] / r.fs))
    lab = np.full(n_sec, -1, dtype=np.int8)
    for start, sym in zip(ann.sample, ann.symbol):
        s0 = int(round(start / r.fs))
        if sym in ("N", "A"):
            lab[s0:s0 + 60] = 1 if sym == "A" else 0
    return sig, float(r.fs), lab


# =========================================================== UCDDB (PhysioNet)
_RESP_LINE = re.compile(r"^\s*(\d{1,2}):(\d\d):(\d\d)\s+(\S+)\s+(.*)$")


def parse_respevt(path: str) -> list[tuple[int, str, float]]:
    """Return [(clock_seconds, type, duration_s)] for apnea/hypopnea events."""
    events = []
    for line in open(path, encoding="latin-1"):
        m = _RESP_LINE.match(line)
        if not m:
            continue
        hh, mm, ss, typ, rest = m.groups()
        if not typ.upper().startswith(("APNEA", "HYP")):
            continue
        toks = rest.split()
        if toks and toks[0].upper() in ("PB", "CS"):
            toks = toks[1:]
        try:
            dur = float(toks[0])
        except (IndexError, ValueError):
            continue
        events.append((int(hh) * 3600 + int(mm) * 60 + int(ss), typ.upper(), dur))
    return events


def _edf_start_clock(path: str) -> int | None:
    try:
        with open(path, "rb") as f:
            hdr = f.read(256)
        hh, mm, ss = hdr[176:184].decode("ascii").strip().split(".")
        return int(hh) * 3600 + int(mm) * 60 + int(ss)
    except Exception:  # noqa: BLE001
        return None


def ucddb_discover(root: str) -> list[Recording]:
    recs = []
    for rec in sorted(glob.glob(os.path.join(root, "ucddb*.rec"))):
        rid = os.path.splitext(os.path.basename(rec))[0]
        ev = os.path.join(root, rid + "_respevt.txt")
        if not os.path.exists(ev):
            continue
        events = parse_respevt(ev)
        # rough AHI (events / ~7 h of recording) used only to stratify folds
        recs.append(Recording(rid, rid, -1, _ahi_grade(len(events) / 7.0), rec,
                              {"n_events": len(events), "respevt": ev}))
    return recs


def ucddb_load(rec: Recording, channels):
    raw = _read_edf(rec.path)
    fs = float(raw.info["sfreq"])
    data = raw.get_data()
    names = []
    for c in raw.ch_names:
        u = c.upper()
        names.append("C3" if "C3" in u else "C4" if "C4" in u else
                     "ECG" if ("ECG" in u or "EKG" in u) else c)
    sig = pick_channels(data, names, channels)
    n_sec = int(np.ceil(data.shape[1] / fs))
    events = parse_respevt(rec.info["respevt"])
    start = _edf_start_clock(rec.path)

    def place(offset_fn):
        lab = np.zeros(n_sec, dtype=np.int8)
        inside = 0
        for clock, _, dur in events:
            t0 = offset_fn(clock)
            if 0 <= t0 < n_sec:
                inside += 1
                lab[int(t0):int(np.ceil(t0 + dur))] = 1
        return lab, inside

    # respevt times are wall-clock (verified on ucddb003: start 23:07:50, events
    # after midnight).  Fall back to "relative to start" only if that places
    # strictly more events (e.g. a header without a start time).
    cands = []
    if start is not None:
        cands.append(place(lambda c: (c - start) % 86400))
    cands.append(place(lambda c: c))
    lab, inside = max(cands, key=lambda x: x[1])       # max() keeps the first on ties
    if events and inside < 0.8 * len(events):
        print(f"[sources] WARNING {rec.rec_id}: only {inside}/{len(events)} events "
              f"fall inside the recording; check respevt timing")
    rec.info["events_placed"] = inside
    return sig, fs, lab


# ================================================= Schizophrenia (RepOD EDFs)
def schizophrenia_discover(root: str) -> list[Recording]:
    recs = []
    for f in sorted(glob.glob(os.path.join(root, "**", "*.edf"), recursive=True)):
        stem = os.path.splitext(os.path.basename(f))[0].lower()
        m = re.fullmatch(r"([hs])(\d+)", stem)
        if not m:
            continue
        label = 1 if m.group(1) == "s" else 0
        recs.append(Recording(stem, stem, label, label, f))
    return recs


def eeg_edf_load(rec: Recording, channels):
    raw = _read_edf(rec.path)
    return pick_channels(raw.get_data(), raw.ch_names, channels), float(raw.info["sfreq"]), None


# ============================================== Depression (Mumtaz, figshare)
_MUMTAZ = re.compile(r"^(H|MDD)\s+S(\d+)\s+(EC|EO)", re.I)


def depression_discover(root: str) -> list[Recording]:
    recs = []
    for f in sorted(glob.glob(os.path.join(root, "*.edf"))):
        m = _MUMTAZ.match(os.path.basename(f))
        if not m:
            continue
        grp, num, cond = m.group(1).upper(), int(m.group(2)), m.group(3).upper()
        label = 1 if grp == "MDD" else 0
        subj = f"{grp}{num:02d}"
        recs.append(Recording(f"{subj}_{cond}", subj, label, label, f, {"condition": cond}))
    return recs


# ================================================ Dementia (OpenNeuro ds004504)
def dementia_discover(root: str) -> list[Recording]:
    part = os.path.join(root, "participants.tsv")
    if not os.path.exists(part):
        return []
    groups = {"C": 0, "A": 1, "F": 2}
    recs = []
    with open(part, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            sid = row.get("participant_id")
            grp = (row.get("Group") or row.get("group") or "").strip().upper()[:1]
            if not sid or grp not in groups:
                continue
            files = sorted(glob.glob(os.path.join(root, sid, "eeg", "*_eeg.set")))
            if files:
                recs.append(Recording(sid, sid, groups[grp], groups[grp], files[0],
                                      {"mmse": row.get("MMSE"), "age": row.get("Age")}))
    return recs


def eeglab_load(rec: Recording, channels):
    raw = _mne().io.read_raw_eeglab(rec.path, preload=True, verbose="ERROR")
    return pick_channels(raw.get_data(), raw.ch_names, channels), float(raw.info["sfreq"]), None


SOURCES = {
    "sleep_apnea": (apnea_ecg_discover, apnea_ecg_load),
    "sleep_apnea_eeg": (ucddb_discover, ucddb_load),
    "schizophrenia": (schizophrenia_discover, eeg_edf_load),
    "depression": (depression_discover, eeg_edf_load),
    "dementia": (dementia_discover, eeglab_load),
}
