"""Re-evaluate Fair POD(24)+ARD-GPR on the deterministic Cell 9 120/20/20 split."""

import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.generate_dataset import make_original_specs, v43_cell9_split
from src.baseline_pod_gpr import fit_predict_pod_ard_gpr, fit_predict_stratified_pod_ard_gpr


def run_exact_cell9_pod_audit(
    dataset_or_orig_path: str,
    summary_json_path: str,
    sobol_ckpt_path: Optional[str] = None,
):
    if sobol_ckpt_path is None:
        ds = np.load(dataset_or_orig_path, allow_pickle=True)
        all_snaps = ds["all_snaps"]
        all_taus4 = ds["all_taus4"]
        specs = json.loads(str(ds["specs_json"]))
    else:
        ck0 = np.load(dataset_or_orig_path, allow_pickle=True)
        ck1 = np.load(sobol_ckpt_path, allow_pickle=True)
        all_snaps = np.concatenate([ck0["all_snaps"], ck1["new_snaps"]], axis=0)
        all_taus4 = np.concatenate([ck0["all_taus4"], ck1["new_taus4"]], axis=0)
        specs = make_original_specs() + json.loads(str(ck1["new_specs_json"]))

    # Verify expected (N_traj, 4_taus, 4_channels, 96, 80) layout before transposing
    assert all_snaps.ndim == 5 and all_snaps.shape[2:] == (4, 96, 80), f"Unexpected shape: {all_snaps.shape}"

    train_idx, cal_idx, test_idx = v43_cell9_split(specs)
    test_ood_local = [k for k, i in enumerate(test_idx) if specs[i]["P"] > 40.0]

    def build_params(indices):
        rows = []
        for i in indices:
            sp = specs[i]
            el_id = 0.0 if sp["el"] == "LPSC" else 1.0
            for k in range(4):
                rows.append([sp["P"] / 45.0, sp["C"] / 0.50, float(all_taus4[i, k]), el_id, sp["Gc"] / 2.0])
        return np.array(rows, dtype=np.float64)

    P_tr = build_params(train_idx)
    P_te = build_params(test_idx)
    # Transpose (N, 4_taus, 4_ch, 96, 80) -> (N, 4_taus, 96, 80, 4_ch) before flattening
    Y_tr = np.transpose(all_snaps[train_idx], (0, 1, 3, 4, 2)).reshape(-1, 96, 80, 4)
    Y_te = np.transpose(all_snaps[test_idx],  (0, 1, 3, 4, 2)).reshape(-1, 96, 80, 4)

    ch_names = ["vm_MPa", "xi", "x_Li", "Phi_el_mV"]
    with open(summary_json_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    print("=== EXACT CELL 9 SPLIT (120 train / 20 test) POD(24)+ARD-GPR AUDIT ===")
    for c, name in enumerate(ch_names):
        ytr_c = Y_tr[..., c]
        yte_c = Y_te[..., c]
        pred_g, energy = fit_predict_pod_ard_gpr(P_tr, ytr_c, P_te, n_modes=24)
        rel_g = float(np.linalg.norm(pred_g - yte_c) / np.linalg.norm(yte_c) * 100.0)
        r2_g = float(1.0 - np.sum((pred_g - yte_c) ** 2) / np.sum((yte_c - yte_c.mean()) ** 2))

        pred_s = fit_predict_stratified_pod_ard_gpr(P_tr, ytr_c, P_te, n_modes=24)
        rel_s = float(np.linalg.norm(pred_s - yte_c) / np.linalg.norm(yte_c) * 100.0)
        r2_s = float(1.0 - np.sum((pred_s - yte_c) ** 2) / np.sum((yte_c - yte_c.mean()) ** 2))

        ood_snap_idx = [k * 4 + s for k in test_ood_local for s in range(4)]
        rel_s_ood = float(
            np.linalg.norm(pred_s[ood_snap_idx] - yte_c[ood_snap_idx])
            / np.linalg.norm(yte_c[ood_snap_idx]) * 100.0
        )

        fm = summary["fno_metrics"][name]
        fm.pop("pod_rel_l2_pct", None)
        fm.pop("pod_r2", None)
        fm["pod_ard24_rel_l2_pct"] = round(rel_g, 2)
        fm["pod_ard24_r2"] = round(r2_g, 4)
        fm["pod_strat24_rel_l2_pct"] = round(rel_s, 2)
        fm["pod_strat24_r2"] = round(r2_s, 4)
        fm["pod_strat24_ood45_pct"] = round(rel_s_ood, 2)
        fm["pod24_energy_pct"] = round(energy, 2)
        print(
            f"  {name:10s} | Global={rel_g:5.2f}% (R2={r2_g:.4f}) | "
            f"Strat={rel_s:5.2f}% (R2={r2_s:.4f}, OOD45={rel_s_ood:5.2f}%) | Energy={energy:.2f}%"
        )

    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Updated {summary_json_path}")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        run_exact_cell9_pod_audit(sys.argv[1], sys.argv[2])
    elif len(sys.argv) == 4:
        run_exact_cell9_pod_audit(sys.argv[1], sys.argv[3], sobol_ckpt_path=sys.argv[2])
    else:
        print("Usage:")
        print("  python scripts/recompute_pod_cell9.py <results/v4_dataset_160.npz> <v4_results_summary.json>")
        print("  python scripts/recompute_pod_cell9.py <v4_dataset_checkpoint.npz> <v4_dataset_sobol_checkpoint.npz> <v4_results_summary.json>")
        sys.exit(1)
