"""
Dataset downloader for every QSpikeXAI task.

    python -m qspikexai.data.download --tasks all
    python -m qspikexai.data.download --tasks sleep_apnea,depression

Properties
* Idempotent: files that already exist with the right size/checksum are skipped,
  so the command can be re-run (or resumed after a network failure) at no cost.
* Verified: PhysioNet files are checked against SHA256SUMS.txt, figshare files
  against their published MD5, OpenNeuro files against the S3 object size.
* Fault tolerant: one dataset failing never stops the others.  A DOWNLOAD_STATUS
  json is written to data/ so the experiment runner knows what is usable.
* Pure standard library (urllib) – no extra dependency for the critical path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..config import TASKS, data_root

USER_AGENT = "Mozilla/5.0 (compatible; research-dataset-downloader/2.0)"
TIMEOUT = 120
RETRIES = 6


# --------------------------------------------------------------------- helpers
def _log(msg: str) -> None:
    print(f"[download] {msg}", flush=True)


def _open(url: str, headers: dict | None = None):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    return urllib.request.urlopen(req, timeout=TIMEOUT)


def fetch_bytes(url: str) -> bytes:
    last = None
    for attempt in range(RETRIES):
        try:
            with _open(url) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001 - network errors are many types
            last = e
            time.sleep(min(60, 2 ** attempt))
    raise RuntimeError(f"GET {url} failed after {RETRIES} attempts: {last}")


def file_digest(path: str, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: str, size: int | None = None,
                  sha256: str | None = None, md5: str | None = None) -> str:
    """Download with resume + verification. Returns 'skipped' | 'downloaded'."""
    if os.path.exists(dest) and _valid(dest, size, sha256, md5):
        return "skipped"
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    tmp = dest + ".part"
    last = None
    for attempt in range(RETRIES):
        try:
            pos = os.path.getsize(tmp) if os.path.exists(tmp) else 0
            headers = {"Range": f"bytes={pos}-"} if pos else {}
            try:
                resp = _open(url, headers)
            except urllib.error.HTTPError as e:
                if e.code == 416:          # range not satisfiable -> restart
                    os.remove(tmp)
                    continue
                raise
            with resp:
                mode = "ab" if pos and resp.status == 206 else "wb"
                with open(tmp, mode) as f:
                    shutil.copyfileobj(resp, f, length=1 << 20)
            os.replace(tmp, dest)
            if not _valid(dest, size, sha256, md5):
                os.remove(dest)
                raise RuntimeError("checksum/size mismatch")
            return "downloaded"
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(min(60, 2 ** attempt))
    raise RuntimeError(f"failed to download {url}: {last}")


def _valid(path: str, size, sha256, md5) -> bool:
    if size is not None and os.path.getsize(path) != int(size):
        return False
    if sha256 and file_digest(path, "sha256") != sha256.lower():
        return False
    if md5 and file_digest(path, "md5") != md5.lower():
        return False
    return os.path.getsize(path) > 0


def _parallel(jobs, workers=8) -> dict:
    stats = {"downloaded": 0, "skipped": 0, "failed": 0, "errors": []}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(download_file, *j[:2], **j[2]): j for j in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                stats[fut.result()] += 1
            except Exception as e:  # noqa: BLE001
                stats["failed"] += 1
                stats["errors"].append(str(e)[:300])
            if i % 25 == 0 or i == len(futs):
                _log(f"  {i}/{len(futs)} files  (new={stats['downloaded']} "
                     f"skipped={stats['skipped']} failed={stats['failed']})")
    return stats


# ------------------------------------------------------------------ PhysioNet
def physionet(slug: str, version: str, dest: str, keep) -> dict:
    base = f"https://physionet.org/files/{slug}/{version}/"
    sums = fetch_bytes(base + "SHA256SUMS.txt").decode()
    jobs = []
    for line in sums.splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            continue
        sha, rel = parts[0], parts[1].strip().lstrip("*")
        if keep(rel):
            jobs.append((base + urllib.parse.quote(rel), os.path.join(dest, rel), {"sha256": sha}))
    _log(f"{slug}: {len(jobs)} files listed")
    return _parallel(jobs)


def get_apnea_ecg(dest: str) -> dict:
    # Seed from the copy that ships with this repository to save bandwidth.
    legacy = os.path.join(data_root(), "apnea-ecg-database-1.0.0")
    if os.path.isdir(legacy) and not os.path.isdir(dest):
        _log("seeding apnea-ecg from data/apnea-ecg-database-1.0.0")
        shutil.copytree(legacy, dest)

    def keep(rel: str) -> bool:
        name = os.path.basename(rel)
        if "/" in rel:
            return False
        if name in ("additional-information.txt", "RECORDS", "list"):
            return True
        stem, ext = os.path.splitext(name)
        # a01..a20, b01..b05, c01..c10, x01..x35 (skip the *r / *er respiration subsets)
        return (len(stem) == 3 and stem[0] in "abcx" and stem[1:].isdigit()
                and ext in (".dat", ".hea", ".apn"))
    stats = physionet("apnea-ecg", "1.0.0", dest, keep)
    # The x01-x35 labels were released in 2020 and are NOT in SHA256SUMS.txt.
    base = "https://physionet.org/files/apnea-ecg/1.0.0/"
    extra = _parallel([(base + f"x{i:02d}.apn", os.path.join(dest, f"x{i:02d}.apn"), {})
                       for i in range(1, 36)])
    for k in ("downloaded", "skipped", "failed"):
        stats[k] += extra[k]
    stats["errors"] += extra["errors"]
    return stats


def get_ucddb(dest: str) -> dict:
    def keep(rel: str) -> bool:
        return rel.endswith((".rec", "_respevt.txt", "_stage.txt")) or rel == "RECORDS"
    return physionet("ucddb", "1.0.0", dest, keep)


# -------------------------------------------------------------------- figshare
def get_figshare(article_id: int, dest: str, name_filter=None) -> dict:
    files, page = [], 1
    while True:
        url = f"https://api.figshare.com/v2/articles/{article_id}/files?page_size=500&page={page}"
        batch = json.loads(fetch_bytes(url))
        if not batch:
            break
        files.extend(batch)
        if len(batch) < 500:
            break
        page += 1
    seen, jobs = set(), []
    for f in files:
        name = f["name"]
        if name in seen or (name_filter and not name_filter(name)):
            continue                       # figshare lists 'H S15 EO.edf' twice
        seen.add(name)
        md5 = f.get("computed_md5") or f.get("supplied_md5") or None
        jobs.append((f["download_url"], os.path.join(dest, name),
                     {"size": f.get("size"), "md5": md5}))
    _log(f"figshare {article_id}: {len(jobs)} files listed")
    return _parallel(jobs)


def get_mumtaz(dest: str) -> dict:
    # Resting state only (EC / EO); the TASK (P300) recordings are skipped.
    return get_figshare(4244171, dest, name_filter=lambda n: "TASK" not in n.upper())


# ------------------------------------------------------------------- OpenNeuro
def get_openneuro(ds: str, dest: str, include: str | None = None) -> dict:
    """List the public openneuro.org S3 bucket over HTTPS; raw data only."""
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    jobs, token = [], None
    try:
        while True:
            q = {"list-type": "2", "prefix": f"{ds}/"}
            if token:
                q["continuation-token"] = token
            xml = fetch_bytes("https://s3.amazonaws.com/openneuro.org?" + urllib.parse.urlencode(q))
            root = ET.fromstring(xml)
            for c in root.findall("s3:Contents", ns):
                key = c.find("s3:Key", ns).text
                size = int(c.find("s3:Size", ns).text)
                rel = key[len(ds) + 1:]
                if not rel or rel.endswith("/") or rel.startswith("derivatives/"):
                    continue
                if include and not re.search(include, rel):
                    continue
                url = "https://s3.amazonaws.com/openneuro.org/" + urllib.parse.quote(key)
                jobs.append((url, os.path.join(dest, rel), {"size": size}))
            if root.findtext("s3:IsTruncated", namespaces=ns) == "true":
                token = root.findtext("s3:NextContinuationToken", namespaces=ns)
            else:
                break
    except Exception as e:  # noqa: BLE001
        _log(f"S3 listing failed ({e}); trying fallbacks")
        return _openneuro_fallback(ds, dest)
    _log(f"{ds}: {len(jobs)} files listed")
    return _parallel(jobs)


def _openneuro_fallback(ds: str, dest: str) -> dict:
    os.makedirs(dest, exist_ok=True)
    cmds = []
    if shutil.which("aws"):
        cmds.append(["aws", "s3", "sync", "--no-sign-request", f"s3://openneuro.org/{ds}",
                     dest, "--exclude", "derivatives/*"])
    cmds.append([sys.executable, "-m", "openneuro", "download", "--dataset", ds,
                 "--target-dir", dest, "--exclude", "derivatives"])
    for cmd in cmds:
        _log("running: " + " ".join(cmd))
        if subprocess.call(cmd) == 0:
            return {"downloaded": -1, "skipped": 0, "failed": 0, "errors": []}
    raise RuntimeError(f"all download methods failed for {ds}")


# ----------------------------------------------------------- RepOD (Dataverse)
REPOD = "https://repod.icm.edu.pl"
SCZ_DOI = "doi:10.18150/repod.0107441"


def get_schizophrenia(dest: str) -> dict:
    """Olejarczyk & Jernajczyk EEG in schizophrenia (h01..h14, s01..s14 .edf).

    Primary: Dataverse API on RepOD.  Override with QSX_SCHIZO_URL=<zip url>
    if you host a mirror.  Already-present EDFs are accepted as-is.
    """
    os.makedirs(dest, exist_ok=True)
    have = [f for f in os.listdir(dest) if f.lower().endswith(".edf")]
    if len(have) >= 28:
        _log(f"schizophrenia: {len(have)} EDF files already present")
        return {"downloaded": 0, "skipped": len(have), "failed": 0, "errors": []}

    mirror = os.environ.get("QSX_SCHIZO_URL")
    if mirror:
        z = os.path.join(dest, "mirror.zip")
        download_file(mirror, z)
        _extract(z, dest)
        return {"downloaded": 1, "skipped": 0, "failed": 0, "errors": []}

    meta_url = f"{REPOD}/api/datasets/:persistentId/?persistentId={SCZ_DOI}"
    meta = json.loads(fetch_bytes(meta_url))
    files = meta["data"]["latestVersion"]["files"]
    jobs = []
    for f in files:
        df = f["dataFile"]
        name = df.get("filename") or f.get("label")
        jobs.append((f"{REPOD}/api/access/datafile/{df['id']}?format=original",
                     os.path.join(dest, name),
                     {"md5": df.get("md5") if df.get("checksum", {}).get("type", "MD5") == "MD5" else None}))
    _log(f"schizophrenia (RepOD): {len(jobs)} files listed")
    stats = _parallel(jobs, workers=4)
    for f in os.listdir(dest):
        if f.lower().endswith(".zip"):
            _extract(os.path.join(dest, f), dest)
    return stats


def _extract(zpath: str, dest: str) -> None:
    with zipfile.ZipFile(zpath) as z:
        for m in z.namelist():
            if m.lower().endswith(".edf"):
                target = os.path.join(dest, os.path.basename(m))
                if not os.path.exists(target):
                    with z.open(m) as src, open(target, "wb") as out:
                        shutil.copyfileobj(src, out)


# ---------------------------------------------------------------------- main
def get_cinc2018(dest: str) -> dict:
    """994 training PSGs: signals (.mat/.hea) + annotations (.arousal).

    The per-sample '-arousal.mat' target vectors (~half the size) are skipped.
    """
    def keep(rel: str) -> bool:
        return rel.startswith("training/") and rel.endswith((".mat", ".hea", ".arousal")) \
            and not rel.endswith("-arousal.mat")
    return physionet("challenge-2018", "1.0.0", dest, keep)


def get_chbmit(dest: str) -> dict:
    def keep(rel: str) -> bool:
        return rel.endswith((".edf", "-summary.txt")) and rel.startswith("chb")
    return physionet("chbmit", "1.0.0", dest, keep)


def get_parkinsons(dest: str) -> dict:
    rest = r"(^participants\.tsv$|task-[Rr]est_eeg\.(set|fdt|bdf)$)"
    a = get_openneuro("ds003490", os.path.join(dest, "ds003490"), include=rest)
    b = get_openneuro("ds002778", os.path.join(dest, "ds002778"), include=rest)
    return {k: (a[k] + b[k]) for k in ("downloaded", "skipped", "failed", "errors")}


def _free_gb(path: str) -> float:
    p = path
    while not os.path.exists(p):
        p = os.path.dirname(p) or "."
    return shutil.disk_usage(p).free / 1e9


DOWNLOADERS = {
    "sleep_apnea": get_apnea_ecg,
    "sleep_apnea_eeg": get_ucddb,
    "schizophrenia": get_schizophrenia,
    "depression": get_mumtaz,
    "dementia": lambda d: get_openneuro("ds004504", d),
    "parkinsons": get_parkinsons,
    "depression_bdi": lambda d: get_openneuro(
        "ds003478", d, include=r"(^participants\.tsv$|task-Rest_run-01_eeg\.(set|fdt)$)"),
    "sleep_apnea_psg": get_cinc2018,
    "epilepsy": get_chbmit,
}

MANUAL_HELP = {
    "schizophrenia": "Download 'EEG in schizophrenia' (doi:10.18150/repod.0107441) from "
                     "https://repod.icm.edu.pl and put h01.edf..h14.edf, s01.edf..s14.edf in "
                     "data/eeg-schizophrenia/  (or set QSX_SCHIZO_URL to a zip mirror).",
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default="all")
    args = ap.parse_args(argv)
    tasks = list(DOWNLOADERS) if args.tasks == "all" else [t.strip() for t in args.tasks.split(",")]

    status_path = os.path.join(data_root(), "DOWNLOAD_STATUS.json")
    status = json.load(open(status_path)) if os.path.exists(status_path) else {}
    for t in tasks:
        spec = TASKS[t]
        dest = os.path.join(data_root(), spec.data_subdir)
        # plain (non-streaming) download keeps raw + cache; see data/stream.py for low-disk mode
        need = spec.extra.get("raw_gb", 0) + spec.extra.get("cache_gb", 0)
        if need and not os.path.isdir(dest) and _free_gb(data_root()) < need:
            msg = (f"needs ~{need} GB free disk, only {_free_gb(data_root()):.0f} GB available - skipped "
                   f"(use `python -m qspikexai.data.stream --tasks {t}` for low-disk batched mode)")
            _log(f"=== {t}: {msg}")
            status[t] = {"ok": False, "errors": [msg], "time": time.strftime("%F %T")}
            disk = json.load(open(status_path)) if os.path.exists(status_path) else {}
            disk[t] = status[t]
            os.makedirs(data_root(), exist_ok=True)
            json.dump(disk, open(status_path, "w"), indent=2)
            continue
        _log(f"=== {t}: {spec.dataset} -> {dest}")
        try:
            st = DOWNLOADERS[t](dest)
            ok = st["failed"] == 0
            status[t] = {"ok": ok, **{k: v for k, v in st.items() if k != "errors"},
                         "errors": st["errors"][:5], "time": time.strftime("%F %T")}
            _log(f"{t}: {'OK' if ok else 'INCOMPLETE'} {st['downloaded']} new, "
                 f"{st['skipped']} cached, {st['failed']} failed")
        except Exception as e:  # noqa: BLE001
            status[t] = {"ok": False, "errors": [str(e)[:500]], "time": time.strftime("%F %T")}
            _log(f"{t}: FAILED: {e}")
            if t in MANUAL_HELP:
                _log("  manual fallback: " + MANUAL_HELP[t])
        os.makedirs(data_root(), exist_ok=True)
        # merge with what other (parallel) download processes recorded meanwhile
        disk = json.load(open(status_path)) if os.path.exists(status_path) else {}
        disk[t] = status.get(t)
        with open(status_path + f".{os.getpid()}", "w") as f:
            json.dump(disk, f, indent=2)
        os.replace(status_path + f".{os.getpid()}", status_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
