# ASSB Electro-Chemo-Mechanical Digital Twin (`v4.3`)

Interactive 4-field Scientific Machine Learning (SciML) surrogate digital twin for All-Solid-State Battery (ASSB) composite cathodes (`NMC811 / Li6PS5Cl` and `NMC811 / LLZO`), adapted from **Taghikhani, Huber, Weddle, Asle Zaeem, Berger, and Kee (2025)**, *Journal of the Mechanics and Physics of Solids* **198**, 106060 (`doi:10.1016/j.jmps.2025.106060`).

## Repository Structure

```text
.
├── app.py                        # Pure-NumPy interactive Streamlit + Plotly digital twin
├── src/
│   ├── constants.py              # Material parameters (Table 1) and digitized Fig. A.1 curves
│   ├── mesh.py                   # 12-particle conformal Gmsh/DOLFINx mesh & grid evaluator
│   ├── solver_fenicsx.py         # 4-field staggered electro-chemo-mechanical FEniCSx solver
│   ├── fno2d.py                  # 4-channel 2D Fourier Neural Operator (JAX/Flax)
│   ├── deeponet.py               # 5-member Parametric DeepONet ensemble (JAX/Flax)
│   └── baseline_pod_gpr.py       # Fair POD(24) + ARD Matérn-3/2 GPR baseline
├── scripts/
│   ├── generate_dataset.py       # 160-trajectory DoE generator & exact v4.3 120/20/20 split
│   └── recompute_pod_cell9.py    # Exact Cell-9 split POD(24)+ARD-GPR audit runner
├── v4_fno_bundle.pkl             # Trained 2D FNO v4.3 weights (2.62M params, 10.6 MB)
├── v4_deeponet_bundle.pkl        # Trained 5-member DeepONet v4.3 weights (0.43 MB)
├── v4_results_summary.json       # Verified v4.3 test metrics & Split Conformal UQ
├── .streamlit/config.toml        # Dark scientific UI theme
└── requirements.txt              # Pure-NumPy Streamlit inference dependencies
```

## Verified `v4.3` Benchmarks (`120 train / 20 cal / 20 test`, `17 In-Dist + 3 OOD 45 MPa`)

| 2D Field | `2D FNO v4.3` Rel-L2 ($R^2$) | In-Dist / OOD 45 MPa | Fair `POD(24)+ARD-GPR` Global / Per-Electrolyte | Conformal `Cov95` (`MPIW`) |
| :--- | :---: | :---: | :---: | :---: |
| `xi` (AT-1 Damage) | **8.08%** (`0.9917`) | `8.25%` / **7.42%** | `10.83%` / `9.63%` (OOD45: `9.22%`) | `97.8%` (`0.0216`) |
| `vm_MPa` (Stress) | `5.36%` (`0.9938`) | `5.23%` / `5.85%` | `4.90%` / **4.25%** (OOD45: `4.62%`) | `98.4%` (`31.5 MPa`) |
| `x_Li` (Smooth) | `0.99%` (`0.9976`) | `0.94%` / `1.21%` | `0.39%` / **0.35%** (OOD45: `0.24%`) | `95.6%` (`0.0256`) |
| `Phi_el_mV` (Smooth) | `2.22%` (`0.9991`) | `2.11%` / `4.72%` | **0.36%** / `0.43%` (OOD45: `0.44%`) | `95.3%` (`0.445 mV`) |

*Note: All models above are evaluated on the exact same `120 / 20 / 20` split (`scripts/recompute_pod_cell9.py`). On this fixed 12-particle geometry, `POD(24)+ARD-GPR` leads on smooth fields (`x_Li`, `Phi_el`) and edges out `vm_MPa` (24 modes capture 99.66%–100% of variance), but cannot generalize to unseen microstructures, whereas `2D FNO` clearly outperforms on localized nonlinear fracture `xi` (`8.08%` vs. `10.83%`/`9.63%`, and `7.42%` vs. `9.22%` at OOD 45 MPa).*

| `DeepONet v4.3` Output (5-Member Ensemble) | MAE | $R^2$ | In-Dist / OOD 45 MPa MAE | Conformal `Cov95` (`MPIW`) |
| :--- | :---: | :---: | :---: | :---: |
| `V_cell_V` | **6.7 mV** | `0.9944` | `6.4` / `8.0 mV` | `99.8%` (`48.9 mV`) |
| `crack_pct` (Nodal `ξ > 0.5`) | **0.118%** | `0.9581` | `0.116%` / `0.126%` | `99.1%` (`0.854%`) |
| `cap_mAhg` | **1.23 mAh/g** | `0.9984` | `1.15` / `1.63 mAh/g` | `96.9%` (`5.56 mAh/g`) |

*Measured surrogate inference speedup: ~25–75× over the `FEniCSx` solver (`30–90 s` per trajectory) at `~1.2 s` on pure-NumPy CPU.*

## Scope & Honest Modeling Limitations
- **Fixed Idealized Microstructure**: 12 circular NMC811 particles (`9,701` linear CG1 cells, 0% porosity vs. 15% SEM porosity in Taghikhani et al.). Surrogates generalize across `(P, C, Gc_iface, electrolyte, tau)` for first-cycle charging, not across unseen microstructures.
- **Numerical Phase-Field Width & Mesh Ratio**: `ell_0^num = 1.0 um` (10× the `0.1 um` paper value), lowering AT-1 nucleation strength by `~3.2x` (`sigma_c ~ 1/sqrt(L0)`), with interface element size `h = 0.6 um` (`h/ell_0 = 0.6`).
- **1C Definition & Numerical Stabilization**: `I_1C` is defined from theoretical NMC811 capacity (`275 mAh/g`) rather than practical `~186–200 mAh/g` (~38–48% higher current per nominal C-rate); residual floors (`k_res = 1e-2`, `D_min = 0.05 D`), two-cell `DG0` interfacial `Gc` band, uniform `Phi_ed`, and stability clamps are used. The surrogate is validated against this `FEniCSx` solver only, not quantitatively calibrated to Figs. 7–10 (`~160` vs. `~186 mAh/g` at `0.1C, 40 MPa`).

## Local Run

```bash
pip install -r requirements.txt
streamlit run app.py
```
