# ASSB Electro-Chemo-Mechanical Digital Twin (`v4.3`)

[[https://img.shields.io/badge/Live_Demo-Streamlit_App-154C79?style=flat-square]](https://digitalassb-v4.streamlit.app/)
[[https://img.shields.io/badge/Technical_Report-PDF-B43E2B?style=flat-square]](docs/ASSB_v4_3_Technical_Report.pdf)
[[https://img.shields.io/badge/Reference-JMPS_2025-4B5563?style=flat-square]](https://doi.org/10.1016/j.jmps.2025.106060)
[[https://img.shields.io/badge/License-Apache_2.0-2E7D32?style=flat-square]](LICENSE)

Open-source 4-field **electro-chemo-mechanical** Scientific Machine Learning (SciML) surrogate digital twin for All-Solid-State Battery (ASSB) composite cathodes (`NMC811 / Li6PS5Cl` and `NMC811 / LLZO`), adapted from **Taghikhani, Huber, Weddle, Asle Zaeem, Berger, and Kee (2025)**, *Journal of the Mechanics and Physics of Solids* **198**, 106060.

- **Interactive Digital Twin:** [digitalassb-v4.streamlit.app](https://digitalassb-v4.streamlit.app/) *(pure-NumPy CPU inference, `~1.2 s` per sweep, no GPU required)*
- **Technical Report:** [docs/ASSB_v4_3_Technical_Report.pdf](docs/ASSB_v4_3_Technical_Report.pdf) *(full weak-form derivation, equation-to-code mapping, benchmarks, and limitations)*

## Overview

The framework couples a staggered 2D plane-strain `FEniCSx` (`DOLFINx`) solver (Amor strain split, `AT-1` phase-field fracture with Eq. 37 dissipation correction, mass-lumped stress-assisted Li diffusion, and Butler-Volmer kinetics) with `JAX/Flax` neural operators exported to standalone `NumPy` arrays (`~11 MB` total):

- **4-Channel `2D FNO v4.3`** (`2.62M` parameters): predicts full-field von Mises stress (`vm_MPa`), phase-field damage (`xi`), lithium fraction (`x_Li`), and electrolyte potential (`Phi_el_mV`) on a `96 x 80` grid.
- **5-Member `Parametric DeepONet v4.3`** (`21,333` parameters/member): predicts 1D charging curves for cell voltage (`V_cell_V`), nodal fracture fraction (`xi > 0.5`), and specific capacity (`cap_mAhg`).
- **Uncertainty Quantification:** distribution-free Split Conformal Prediction calibrated on `N_cal = 20` held-out trajectories (`95%` marginal coverage target, reported with `MPIW`).

## Verified Benchmarks (`120 train / 20 cal / 20 test`)

All surrogates and baselines are evaluated on the exact same deterministic `120 / 20 / 20` split (`17` in-distribution `0-40 MPa`, `3` exterior OOD `45 MPa`) via `scripts/recompute_pod_cell9.py`.

### 2D Spatial Fields (`2D FNO v4.3` vs. `POD(24) + ARD-GPR`)

| Field | `2D FNO v4.3` Rel-L2 ($R^2$) | In-Dist / OOD 45 MPa | `POD(24)+ARD-GPR` Global / Per-Electrolyte | Conformal `Cov95` (`MPIW`) |
| :--- | :---: | :---: | :---: | :---: |
| `xi` (AT-1 Damage) | **8.08%** (`0.9917`) | `8.25%` / **7.42%** | `10.83%` / `9.63%` (OOD45: `9.22%`) | `97.8%` (`0.0216`) |
| `vm_MPa` (Von Mises Stress) | `5.36%` (`0.9938`) | `5.23%` / `5.85%` | `4.90%` / **4.25%** (OOD45: `4.62%`) | `98.4%` (`31.5 MPa`) |
| `x_Li` (Li Fraction) | `0.99%` (`0.9976`) | `0.94%` / `1.21%` | `0.39%` / **0.35%** (OOD45: `0.24%`) | `95.6%` (`0.0256`) |
| `Phi_el_mV` (Electrolyte Potential) | `2.22%` (`0.9991`) | `2.11%` / `4.72%` | **0.36%** / `0.43%` (OOD45: `0.44%`) | `95.3%` (`0.445 mV`) |

*Key takeaway:* On this fixed 12-particle geometry, `POD(24)+ARD-GPR` leads on smooth, low-rank fields (`x_Li`, `Phi_el_mV`, where 24 modes capture `99.99%-100.0%` of variance) and edges out `vm_MPa`, but is locked to a fixed pixel basis and cannot generalize to new microstructures. `2D FNO v4.3` outperforms on localized nonlinear fracture `xi` (`8.08%` vs. `10.83%`/`9.63%`) and achieves `~20%` lower `45 MPa` OOD error (`7.42%` vs. `9.22%`), while accepting geometry channels natively for multi-microstructure extension (`v5`).

### 1D Trajectories (`5-Member DeepONet v4.3`)

| Scalar Output | Overall MAE | $R^2$ | In-Dist / OOD 45 MPa MAE | Conformal `Cov95` (`MPIW`) |
| :--- | :---: | :---: | :---: | :---: |
| `V_cell_V` | **6.7 mV** | `0.9944` | `6.4` / `8.0 mV` | `99.8%` (`48.9 mV`) |
| `crack_pct` (Nodal `xi > 0.5`) | **0.118%** | `0.9581` | `0.116%` / `0.126%` | `99.1%` (`0.854%`) |
| `cap_mAhg` | **1.23 mAh/g** | `0.9984` | `1.15` / `1.63 mAh/g` | `96.9%` (`5.56 mAh/g`) |

*Measured inference speedup:* `~25-75x` over the `FEniCSx` solver (`30-90 s` per trajectory) at `~1.2 s` on pure-NumPy CPU.

## Repository Structure

```text
.
├── app.py                              # Pure-NumPy interactive Streamlit + Plotly digital twin
├── docs/
│   └── ASSB_v4_3_Technical_Report.pdf  # Complete technical report (equations, benchmarks, limitations)
├── src/
│   ├── constants.py                    # Table 1 material constants & digitized Fig. A.1 PCHIP curves
│   ├── mesh.py                         # 12-particle conformal Gmsh/DOLFINx mesh & grid evaluator
│   ├── solver_fenicsx.py               # 4-field staggered electro-chemo-mechanical FEniCSx solver
│   ├── fno2d.py                        # 4-channel 2D Fourier Neural Operator (JAX/Flax)
│   ├── deeponet.py                     # 5-member Parametric DeepONet ensemble (JAX/Flax)
│   └── baseline_pod_gpr.py             # Fair POD(24) + ARD Matérn-3/2 GPR baseline
├── scripts/
│   ├── generate_dataset.py             # 160-trajectory DoE generator & deterministic 120/20/20 split
│   └── recompute_pod_cell9.py          # Exact Cell-9 split POD(24)+ARD-GPR audit runner
├── v4_fno_bundle.pkl                   # Trained 2D FNO v4.3 weights (2.62M params, 10.6 MB)
├── v4_deeponet_bundle.pkl              # Trained 5-member DeepONet v4.3 weights (0.43 MB)
├── v4_results_summary.json             # Verified v4.3 test metrics & Split Conformal UQ
├── .streamlit/config.toml              # Dark scientific UI theme
└── requirements.txt                    # Pure-NumPy Streamlit inference dependencies
```

## Scope and Modeling Limitations

- **Fixed Idealized Microstructure:** 12 circular `NMC811` particles (`9,701` linear CG1 cells, `0%` porosity vs. `15%` SEM porosity in Taghikhani et al.). Surrogates generalize across `(P_stack, C, Gc_iface, electrolyte, tau)` for first-cycle charging, not across unseen microstructures.
- **Numerical Phase-Field Width and Mesh Ratio:** `ell_0^num = 1.0 um` (`10x` the `0.1 um` reference value), lowering `AT-1` nucleation strength by `~3.2x` (`sigma_c ~ 1/sqrt(L_0)`), with interface element size `h = 0.6 um` (`h/ell_0 = 0.6`).
- **1C Definition and Stabilization:** `I_1C` is defined from theoretical `NMC811` capacity (`275 mAh/g`) rather than practical `~186-200 mAh/g` (`~38-48%` higher current per nominal C-rate), contributing to reaching `4.20 V` near `~160 mAh/g` vs. `~186 mAh/g` in the reference paper. Residual floors (`k_res = 1e-2`, `D_min = 0.05 D`), a two-cell `DG0` interfacial `Gc` band, uniform `Phi_ed(t)`, and numerical clamps are used. Validation is against this `FEniCSx` solver only.

## Local Installation and Usage

```bash
git clone [https://github.com/tsa2000/assb-digital-twin-v4.git](https://github.com/tsa2000/assb-digital-twin-v4.git)
cd assb-digital-twin-v4
pip install -r requirements.txt
streamlit run app.py
```

## Reference

> K. Taghikhani, W. Huber, P. J. Weddle, M. Asle Zaeem, J. R. Berger, and R. J. Kee, "Modeling coupled electro-chemo-mechanical phenomena within all-solid-state battery composite cathodes," *Journal of the Mechanics and Physics of Solids*, vol. 198, p. 106060, 2025. https://doi.org/10.1016/j.jmps.2025.106060
