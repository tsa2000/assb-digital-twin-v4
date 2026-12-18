"""Structured + Sobol 4D design-of-experiments generator (160 trajectories, exact v4.3 120/20/20 split)."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import qmc

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))



def make_original_specs():
    specs = []
    P_train_pool  = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0]
    C_train_pool  = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
    Gc_train_pool = [0.25, 0.50, 0.75, 1.00, 1.50, 2.00]
    for i in range(70):
        el = "LPSC" if i < 46 else "LLZO"
        P  = float(P_train_pool[i % len(P_train_pool)])
        C  = float(C_train_pool[(i * 3 + i // 9) % len(C_train_pool)])
        Gc = float(Gc_train_pool[(i * 5 + i // 7) % len(Gc_train_pool)])
        specs.append({"split": "train", "P": P, "C": C, "el": el, "Gc": Gc})
    cal_cases = [
        (2.5,  0.10, "LPSC", 1.00), (17.5, 0.10, "LPSC", 0.60), (32.5, 0.25, "LPSC", 1.25),
        (7.5,  0.35, "LPSC", 0.40), (22.5, 0.15, "LPSC", 1.75), (37.5, 0.45, "LPSC", 0.85),
        (10.0, 0.12, "LLZO", 1.00), (25.0, 0.20, "LLZO", 0.50), (35.0, 0.30, "LLZO", 1.50),
        (5.0,  0.08, "LLZO", 1.25),
    ]
    for P, C, el, Gc in cal_cases:
        specs.append({"split": "cal", "P": P, "C": C, "el": el, "Gc": Gc})
    test_cases = [
        (12.5, 0.10, "LPSC", 1.00), (27.5, 0.18, "LPSC", 0.70), (20.0, 0.32, "LPSC", 1.40),
        (45.0, 0.10, "LPSC", 1.00), (45.0, 0.25, "LPSC", 0.50),
        (12.5, 0.10, "LLZO", 1.00), (27.5, 0.22, "LLZO", 0.80), (45.0, 0.10, "LLZO", 1.00),
        (0.0,  0.10, "LPSC", 0.20), (40.0, 0.10, "LPSC", 2.00),
    ]
    for P, C, el, Gc in test_cases:
        specs.append({"split": "test", "P": P, "C": C, "el": el, "Gc": Gc})
    return specs


def make_sobol_augment_specs():
    """32 Sobol LPSC + 32 Sobol LLZO + 6 boundary corners = 70 augmentation trajectories."""
    new_specs = []
    for el, seed in [("LPSC", 101), ("LLZO", 202)]:
        sampler = qmc.Sobol(d=3, scramble=True, seed=seed)
        pts = sampler.random_base2(m=5)
        for u_p, u_c, u_g in pts:
            P  = round(float(0.0  + u_p * 40.0), 2)
            C  = round(float(0.05 + u_c * 0.45), 3)
            Gc = round(float(0.25 + u_g * 1.75), 3)
            new_specs.append({"split": "train", "P": P, "C": C, "el": el, "Gc": Gc})
    corners = [
        (40.0, 0.10, "LPSC", 1.00), (0.0,  0.10, "LPSC", 1.00), (40.0, 0.50, "LPSC", 0.50),
        (40.0, 0.10, "LLZO", 1.00), (0.0,  0.10, "LLZO", 1.00), (40.0, 0.40, "LLZO", 1.50),
    ]
    for P, C, el, Gc in corners:
        new_specs.append({"split": "train", "P": P, "C": C, "el": el, "Gc": Gc})
    return new_specs


def v43_cell9_split(specs):
    """Exact deterministic 120 train / 20 cal / 20 test split (17 in-dist, 3 OOD 45 MPa)
    used to train and evaluate 2D FNO v4.3 and 5-Member DeepONet v4.3 (Cell 9).
    """
    extra_cal  = [90, 96, 102, 108, 114, 122, 128, 134, 140, 146]
    extra_test = [93, 99, 105, 111, 117, 125, 131, 137, 143, 149]
    cal_idx   = list(range(70, 80)) + extra_cal
    test_idx  = list(range(80, 90)) + extra_test
    train_idx = [i for i in range(len(specs)) if i not in set(cal_idx) and i not in set(test_idx)]

    assert len(train_idx) == 120 and len(cal_idx) == 20 and len(test_idx) == 20
    # Verify zero parameter-tuple leakage across train / cal / test
    def _key(s):
        return (s["el"], round(float(s["P"]), 4), round(float(s["C"]), 4), round(float(s["Gc"]), 4))
    tr_keys = {_key(specs[i]) for i in train_idx}
    ca_keys = {_key(specs[i]) for i in cal_idx}
    te_keys = {_key(specs[i]) for i in test_idx}
    assert len(tr_keys & ca_keys) == 0, "Train/Cal parameter leakage detected!"
    assert len(tr_keys & te_keys) == 0, "Train/Test parameter leakage detected!"
    assert len(ca_keys & te_keys) == 0, "Cal/Test parameter leakage detected!"
    return train_idx, cal_idx, test_idx


if __name__ == "__main__":
    from src.solver_fenicsx import solve_4field_trajectory
    out_dir = REPO_ROOT / "results"
    os.makedirs(out_dir, exist_ok=True)
    specs = make_original_specs() + make_sobol_augment_specs()
    train_idx, cal_idx, test_idx = v43_cell9_split(specs)
    snaps, taus4, V_all, cap_all, crack_all = [], [], [], [], []
    tau_uni = None
    t0 = time.perf_counter()
    for idx, sp in enumerate(specs):
        res = solve_4field_trajectory(sp["P"], sp["C"], sp["el"], sp["Gc"])
        if tau_uni is None:
            tau_uni = res["tau_uni"]
        snaps.append(res["snaps_4"])
        taus4.append(res["taus_4"])
        V_all.append(res["V_uni"])
        cap_all.append(res["cap_uni"])
        crack_all.append(res["crack_uni"])
        if (idx + 1) % 10 == 0 or (idx + 1) == len(specs):
            print(f"[{idx+1:3d}/{len(specs)}] {sp['el']} P={sp['P']:.1f} C={sp['C']:.2f} Gc={sp['Gc']:.2f} ({(time.perf_counter()-t0)/60:.1f} min)")
    np.savez_compressed(
        out_dir / "v4_dataset_160.npz",
        all_snaps=np.array(snaps, dtype=np.float32),
        all_taus4=np.array(taus4, dtype=np.float32),
        tau_uni=np.asarray(tau_uni, dtype=np.float32),
        all_V=np.array(V_all, dtype=np.float32),
        all_cap=np.array(cap_all, dtype=np.float32),
        all_crack=np.array(crack_all, dtype=np.float32),
        train_idx=np.array(train_idx, dtype=np.int32),
        cal_idx=np.array(cal_idx, dtype=np.int32),
        test_idx=np.array(test_idx, dtype=np.int32),
        specs_json=json.dumps(specs),
    )
