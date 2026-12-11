"""
CPU test-suite for the QSpikeXAI v2 pipeline (no GPU, no real data needed).

    python -m pytest -q tests/test_qspikexai.py

Run automatically by run_everything.sh before any GPU time is spent.
"""
import json
import math
import os

import numpy as np
import pytest
import torch

from qspikexai.config import ALL_MODELS, TASKS, TaskSpec, STANDARD_1020
from qspikexai.data.dataset import make_folds, window_index
from qspikexai.data.sources import _canon, parse_respevt
from qspikexai.models import build_model
from qspikexai.models.quantum import VQC, _ring_cnot_perm
from qspikexai.models.spectral import MorletCWT

torch.set_num_threads(4)


# ------------------------------------------------------------------ quantum
def _kron_reference(angles, theta, n):
    """Naive dense-matrix simulation for one head."""
    def rz(a):
        return np.array([[np.exp(-1j * a / 2), 0], [0, np.exp(1j * a / 2)]])

    def ry(a):
        return np.array([[np.cos(a / 2), -np.sin(a / 2)], [np.sin(a / 2), np.cos(a / 2)]])

    def op(g, q):
        m = np.array([[1.0]])
        for i in range(n):
            m = np.kron(m, g if i == q else np.eye(2))
        return m

    def cnot(c, t):
        d = 2 ** n
        U = np.zeros((d, d))
        for i in range(d):
            bits = [(i >> (n - 1 - k)) & 1 for k in range(n)]
            if bits[c]:
                bits[t] ^= 1
            j = sum(b << (n - 1 - k) for k, b in enumerate(bits))
            U[j, i] = 1
        return U

    psi = np.zeros(2 ** n, complex)
    psi[0] = 1
    L = angles.shape[0]
    for l in range(L):
        for q in range(n):
            phi, th, om = theta[l, q]
            g = rz(om) @ ry(th) @ rz(phi) @ ry(angles[l, q])
            psi = op(g, q) @ psi
        for q in range(n):
            psi = cnot(q, (q + 1) % n) @ psi
    p = np.abs(psi) ** 2
    z = np.array([[1 - 2 * ((i >> (n - 1 - k)) & 1) for k in range(n)] for i in range(2 ** n)])
    return np.concatenate([p @ z, p @ (z * np.roll(z, -1, 1))])


def test_vqc_matches_dense_reference():
    torch.manual_seed(0)
    n, L = 3, 2
    vqc = VQC(n_qubits=n, n_layers=L, n_heads=1)
    with torch.no_grad():
        vqc.theta.normal_(0, 1.0)
    ang = torch.randn(4, 1, L, n)
    out = vqc(ang).detach().numpy()
    for b in range(4):
        ref = _kron_reference(ang[b, 0].numpy(), vqc.theta[0].detach().numpy(), n)
        np.testing.assert_allclose(out[b, 0], ref, atol=1e-5)


def test_cnot_perm_is_permutation():
    p = _ring_cnot_perm(5)
    assert sorted(p.tolist()) == list(range(32))


def test_vqc_gradients_nonzero():
    vqc = VQC(4, 3, 2)
    out = vqc(torch.randn(8, 2, 3, 4, requires_grad=True))
    out.sum().backward()
    assert vqc.theta.grad is not None and vqc.theta.grad.abs().sum() > 0
    assert (out.abs() <= 1 + 1e-5).all()


# -------------------------------------------------------------------- CWT
def test_cwt_peaks_at_signal_frequency():
    fs = 128.0
    t = torch.arange(int(10 * fs)) / fs
    x = torch.sin(2 * math.pi * 10.0 * t)[None, None]
    cwt = MorletCWT(fs, 0.5, 45, 40, time_bins=16)
    raw_power = cwt(x)[0, 0].mean(-1)
    f = cwt.freqs.numpy()
    assert abs(f[int(raw_power.argmax())] - 10.0) < 1.5


# ----------------------------------------------------------------- models
@pytest.mark.parametrize("task", list(TASKS))
def test_all_models_forward_backward(task):
    spec = TASKS[task]
    for name in ALL_MODELS:
        model = build_model(name, spec)
        x = torch.randn(2, spec.n_channels, spec.n_samples)
        y = model(x)
        assert y.shape == (2, spec.n_classes), (task, name)
        assert torch.isfinite(y).all()
        y.sum().backward()


def test_gate_sums_to_one():
    spec = TASKS["depression"]
    m = build_model("qspikexai", spec).eval()
    _, g = m(torch.randn(3, spec.n_channels, spec.n_samples), return_gate=True)
    torch.testing.assert_close(g.sum(-1), torch.ones(3))


# ----------------------------------------------------------------- data
def test_channel_canonicalisation():
    assert _canon("EEG Fp1-LE") == "Fp1"
    assert _canon("FP2") == "Fp2"
    assert _canon("T7") == "T3"
    assert _canon("EEG P8-REF") == "T6"
    assert _canon("Cz") == "Cz"
    assert _canon("ECG") == "ECG"          # regression: was stripped to ""


def test_respevt_parser(tmp_path):
    p = tmp_path / "x_respevt.txt"
    p.write_text("""                              Respiratory Event List
        Respiratory Event           Desaturation   Snore Arousal     B/T
 Time       Type   PB/CS  Duration  Low    %Drop                 Rate  Change
00:29:13  HYP-C             16       89.9    4.1     -     -      64.7   -5.7
01:40:48  APNEA-O           15       90.8    5.2     -     -      66.9   -7.1
01:41:00  APNEA-M   PB      12       90.8    5.2     -     -
""")
    ev = parse_respevt(str(p))
    assert ev == [(29 * 60 + 13, "HYP-C", 16.0), (6048, "APNEA-O", 15.0), (6060, "APNEA-M", 12.0)]


def test_window_labels_center_and_overlap():
    spec = TASKS["sleep_apnea"]
    labels = np.zeros(600, np.int8)
    labels[120:180] = 1                                       # minute 2 is apnea
    e = {"n_samples": int(600 * spec.fs), "label": -1}
    starts, y = window_index(e, spec, labels)
    centre_min = (starts / spec.fs + 90) // 60
    assert (y == (centre_min == 2)).all()

    spec2 = TASKS["sleep_apnea_eeg"]
    lab2 = np.zeros(120, np.int8)
    lab2[40:52] = 1                                           # 12 s event
    e2 = {"n_samples": int(120 * spec2.fs), "label": -1}
    s2, y2 = window_index(e2, spec2, lab2)
    for s, yy in zip(s2, y2):
        a = int(s / spec2.fs)
        assert yy == int(lab2[a:a + 30].sum() >= 10)


def _fake_entries(n_subj=20, recs_per_subj=2, n_classes=2):
    out = []
    for i in range(n_subj):
        for r in range(recs_per_subj):
            out.append({"rec_id": f"s{i}_r{r}", "subject": f"s{i}", "label": i % n_classes,
                        "strat": i % n_classes, "n_samples": 10000})
    return out


def test_folds_have_no_subject_leakage_and_cover_everyone():
    entries = _fake_entries()
    folds = make_folds(entries, n_folds=5, seed=3)
    tested = []
    for f in folds:
        tr, va, te = set(f.train), set(f.val), set(f.test)
        assert not (tr & va) and not (tr & te) and not (va & te)
        assert len(va) >= 2
        tested += f.test
    assert sorted(tested) == sorted({e["subject"] for e in entries})


# -------------------------------------------------------- end-to-end (CPU)
@pytest.fixture()
def synthetic_task(tmp_path, monkeypatch):
    """12 fake subjects of 19-channel EEG with a class-dependent alpha rhythm."""
    monkeypatch.setenv("QSX_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setenv("QSX_OUTPUT_ROOT", str(tmp_path / "out"))
    monkeypatch.setenv("QSX_RESULTS_ROOT", str(tmp_path / "results"))
    monkeypatch.setenv("WANDB_MODE", "disabled")
    spec = TASKS["schizophrenia"]
    d = tmp_path / "cache" / spec.name
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    recs = []
    fs = int(spec.fs)
    for i in range(12):
        lab = i % 2
        t = np.arange(40 * fs) / fs
        sig = rng.standard_normal((spec.n_channels, len(t))) + (1.5 * lab) * np.sin(2 * np.pi * 10 * t)
        np.save(d / f"r{i}.npy", sig.astype(np.float32))
        recs.append({"rec_id": f"r{i}", "subject": f"sub{i}", "label": lab, "strat": lab,
                     "n_samples": len(t), "channel_mask": [1] * spec.n_channels, "file": f"r{i}.npy",
                     "labels_file": None})
    json.dump({"task": spec.name, "recordings": recs, "n_subjects": 12, "failed": []},
              open(d / "manifest.json", "w"))
    return spec


@pytest.mark.parametrize("model", ["qspikexai", "eegnet"])
def test_trainer_end_to_end(synthetic_task, model, tmp_path):
    from qspikexai.training.trainer import TrainConfig, Trainer
    from qspikexai.summarize import main as summarize
    cfg = TrainConfig(epochs=2, batch_size=16, device="cpu", wandb=False, num_workers=0,
                      n_folds=3, min_epochs=1, warmup_epochs=1, smoke=True, max_steps_per_epoch=3)
    res = Trainer(synthetic_task.name, model, fold=0, seed=0, cfg=cfg).fit()
    assert "subject" in res["test"] and 0 <= res["test"]["window"]["macro_f1"] <= 1
    # rerun is a no-op (resume logic)
    assert Trainer(synthetic_task.name, model, fold=0, seed=0, cfg=cfg).fit()["finished"] == res["finished"]
    summarize([])
    assert (tmp_path / "results" / "qspikexai_summary.md").exists()


def test_xai_on_untrained_model():
    from qspikexai.xai.quantum_xai import qubit_knockout, quantum_gate_attribution
    from qspikexai.xai.signal_xai import integrated_gradients, scalogram_attribution
    spec = TASKS["dementia"]
    m = build_model("qspikexai", spec)
    x = torch.randn(2, spec.n_channels, spec.n_samples)
    ig = integrated_gradients(m, x, steps=4)
    assert ig.shape == x.shape
    sa = scalogram_attribution(m, x)
    assert sa.shape[:3] == (2, spec.n_channels, spec.n_freqs)
    qa = quantum_gate_attribution(m, x)
    assert qa["theta_attribution"].shape == tuple(m.quantum_stream.vqc.theta.shape)
    assert qa["theta_attribution"].sum() > 0
    assert qubit_knockout(m, x).shape == (m.quantum_stream.vqc.n_qubits,)


# ------------------------------------------------------ new dataset parsers
def test_chbmit_summary_parser(tmp_path):
    from qspikexai.data.sources import parse_chb_summary
    p = tmp_path / "chb12-summary.txt"
    p.write_text("""File Name: chb01_03.edf
File Start Time: 13:43:04
Number of Seizures in File: 1
Seizure Start Time: 2996 seconds
Seizure End Time: 3036 seconds

File Name: chb12_27.edf
Number of Seizures in File: 2
Seizure 1 Start Time: 916 seconds
Seizure 1 End Time:  951 seconds
Seizure 2 Start Time: 1097 seconds
Seizure 2 End Time: 1123 seconds

File Name: chb12_28.edf
Number of Seizures in File: 0
""")
    assert parse_chb_summary(str(p)) == {"chb01_03.edf": [(2996, 3036)],
                                         "chb12_27.edf": [(916, 951), (1097, 1123)], "chb12_28.edf": []}


def test_cinc_event_pairs():
    from qspikexai.data.sources import cinc_event_seconds
    notes = ["W", "(resp_hypopnea", "resp_hypopnea)", "(arousal_rera", "arousal_rera)",
             "(resp_obstructiveapnea", "resp_obstructiveapnea)"]
    fs = 200
    samples = [0, 10 * fs, 25 * fs, 30 * fs, 40 * fs, 50 * fs, 62 * fs]
    lab = cinc_event_seconds(notes, samples, fs, 100)
    assert lab[10:25].all() and lab[50:62].all()
    assert lab.sum() == 15 + 12                     # RERA arousals are not respiratory events


def test_bipolar_channel_picking():
    from qspikexai.data.sources import pick_bipolar
    data = np.arange(4)[:, None] * np.ones((4, 5))
    out = pick_bipolar(data, ["FP1-F7", "T8-P8-0", "T8-P8-1", "CZ-PZ"], ("CZ-PZ", "T8-P8", "FZ-CZ"))
    assert out[0, 0] == 3 and out[1, 0] == 1 and np.isnan(out[2]).all()


# ------------------------------------------------- memory / disk fallbacks
def test_cwt_chunked_equals_full(monkeypatch):
    x = torch.randn(3, 2, 2000)
    cwt = MorletCWT(128.0)
    full = cwt(x)
    monkeypatch.setenv("QSX_CWT_BUDGET_GB", "0.0000001")    # forces 1 frequency per chunk
    torch.testing.assert_close(cwt(x), full, atol=1e-5, rtol=1e-5)
    xg = x.clone().requires_grad_(True)
    cwt(xg).sum().backward()                                  # checkpointed path
    assert torch.isfinite(xg.grad).all()


def test_trainer_recovers_from_cuda_oom(synthetic_task, monkeypatch):
    """A model that 'runs out of memory' above 4 windows must still train (micro-batching)."""
    from qspikexai.training import trainer as T
    from qspikexai.models import registry

    real = registry.MODEL_FACTORIES["eegnet"]

    class Picky(torch.nn.Module):
        def __init__(self, spec):
            super().__init__()
            self.m = real(spec)

        def forward(self, x):
            if x.shape[0] > 4:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory (simulated)")
            return self.m(x)

    monkeypatch.setitem(registry.MODEL_FACTORIES, "picky", Picky)
    cfg = T.TrainConfig(epochs=1, batch_size=16, device="cpu", wandb=False, num_workers=0, n_folds=3,
                        min_epochs=1, warmup_epochs=1, smoke=True, max_steps_per_epoch=2)
    tr = T.Trainer(synthetic_task.name, "picky", 0, 0, cfg)
    res = tr.fit()
    assert tr.micro is not None and tr.micro <= 4
    assert tr.eval_micro is not None and tr.eval_micro <= 4
    assert 0 <= res["test"]["window"]["macro_f1"] <= 1


def test_manifest_keeps_recordings_whose_raw_was_deleted(tmp_path, monkeypatch):
    """Streaming mode deletes raw files after caching; the manifest must still list them."""
    from qspikexai.data import prepare
    monkeypatch.setenv("QSX_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setenv("QSX_DATA_ROOT", str(tmp_path / "data"))
    d = tmp_path / "cache" / "epilepsy"
    d.mkdir(parents=True)
    for i in range(3):
        np.save(d / f"chb01_0{i}.npy", np.zeros((18, 1280), np.float16))
        json.dump({"rec_id": f"chb01_0{i}", "subject": "chb01", "label": -1, "strat": 0, "n_samples": 1280,
                   "file": f"chb01_0{i}.npy", "labels_file": None, "channel_mask": [1] * 18},
                  open(d / f"chb01_0{i}.json", "w"))
    (d / "half_written.json.tmp").write_text("{")
    m = prepare.prepare_task("epilepsy", workers=2)        # no raw data on disk at all
    assert [e["rec_id"] for e in m["recordings"]] == ["chb01_00", "chb01_01", "chb01_02"]


def test_prepare_falls_back_to_sequential_when_pool_dies(tmp_path, monkeypatch):
    from concurrent.futures.process import BrokenProcessPool
    from qspikexai.data import prepare
    from qspikexai.data.sources import Recording
    monkeypatch.setenv("QSX_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setenv("QSX_DATA_ROOT", str(tmp_path))
    (tmp_path / "eeg-schizophrenia").mkdir()
    recs = [Recording(f"h0{i}", f"h0{i}", 0, 0, "x") for i in range(3)]
    monkeypatch.setitem(prepare.SOURCES, "schizophrenia",
                        (lambda root: recs, lambda r, ch: (np.random.randn(19, 128 * 30), 128.0, None)))

    class DeadPool:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            raise BrokenProcessPool("worker killed by OOM killer (simulated)")

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(prepare, "ProcessPoolExecutor", DeadPool)
    monkeypatch.setattr(prepare, "workers_for", lambda *a, **k: 4)
    m = prepare.prepare_task("schizophrenia", workers=4)
    assert len(m["recordings"]) == 3 and not m["failed"]


def test_resource_probes_are_sane():
    from qspikexai.resources import available_ram_gb, cpu_count, free_disk_gb, workers_for
    assert cpu_count() >= 1 and available_ram_gb() > 0 and free_disk_gb(".") > 0
    assert workers_for(1e9) == 1                      # absurd per-worker need -> sequential
