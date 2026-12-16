# ASSB Chemo-Mechanical Digital Twin (`v4.3`)

Interactive 4-field Scientific Machine Learning (SciML) surrogate digital twin for All-Solid-State Battery (ASSB) composite cathodes (`NMC811 / Li₆PS₅Cl` and `NMC811 / LLZO`), grounded verbatim in **Taghikhani et al. (2025)**, *Journal of the Mechanics and Physics of Solids* **198**, 106060.

## Key Capabilities
- **4-Field Coupled Spatial Surrogate (`2D FNO v4.3`)**: Predicts `von Mises stress`, `AT-1 phase-field damage ξ`, `Li intercalation x_Li`, and `electrolyte potential Φ_el` on a `96×80` grid over a 12-particle polydisperse composite cathode + separator (`[-10, 40] × [0, 40] μm`).
- **5-Member `ScalarDeepONet` Ensemble**: Predicts continuous `Voltage–Capacity` and `Fracture–Capacity` curves with **Split Conformal 95% Confidence Intervals**.
- **Pure-NumPy Inference**: Runs exact `FNO` (`rfft2`/`irfft2`) and `DeepONet` forward passes in pure NumPy with **zero JAX/PyTorch/FEniCSx runtime dependencies** (`< 200 ms` on CPU).
- **COMSOL-Matched Visualization**: Default `COMSOL Style (Taghikhani 2025)` colormaps matching Figs. 8–10 and A.2, with instant toggle to perceptually uniform colormaps.

## Verified `v4.3` Benchmarks (`120 train / 20 cal / 20 test` Sobol 4D Split)

| 2D FNO Field | Rel-L2 (%) | $R^2$ | In-Dist / OOD 45 MPa (%) | `POD+GPR` Rel-L2 (%) | Conformal `Cov95` | `MPIW` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `vm_MPa` | **5.36%** | `0.9938` | `5.23%` / `5.85%` | 47.08% | `98.4%` | `31.5 MPa` |
| `xi` (Damage) | **8.08%** | `0.9917` | `8.25%` / `7.42%` | 78.56% | `97.8%` | `0.0216` |
| `x_Li` | **0.99%** | `0.9976` | `0.94%` / `1.21%` | 9.77% | `95.6%` | `0.0256` |
| `Phi_el_mV` | **2.22%** | `0.9991` | `2.11%` / `4.72%` | 64.13% | `95.3%` | `0.445 mV` |

| DeepONet Output | MAE | $R^2$ | In-Dist / OOD 45 MPa MAE | Conformal `Cov95` | `MPIW` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `V_cell_V` | **6.7 mV** | `0.9944` | `6.4` / `8.0 mV` | `99.8%` | `48.9 mV` (`±24.5 mV`) |
| `crack_pct` | **0.118%** | `0.9581` | `0.116%` / `0.126%` | `99.1%` | `0.854%` |
| `cap_mAhg` | **1.23 mAh/g** | `0.9984` | `1.15` / `1.63 mAh/g` | `96.9%` | `5.56 mAh/g` |

## Scope & Modeling Assumptions
- Grounded in Taghikhani et al. (2025) Eqs. (5)–(40), Table 1, Fig. A.1, and Sec. 2.6.2 (plane strain with $\varepsilon^{\text{ch}}_{zz} = 0$).
- Trained on a fixed 12-particle polydisperse conformal microstructure (`9,701` FEM cells, numerical phase-field width $\ell_0^{\text{num}} = 1.0\,\mu\text{m}$); generalizes across operating and material parameters $(P, C, \mathscr{G}_{c,\text{iface}}, \text{electrolyte}, \tau)$ for first-cycle charging.

## Local Run
```bash
pip install -r requirements.txt
streamlit run app.py
