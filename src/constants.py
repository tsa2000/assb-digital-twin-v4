"""Material parameters and digitized NMC811 curves (Taghikhani et al., 2025, Table 1 & Fig. A.1)."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from dolfinx.fem import petsc as fem_petsc


def create_linear_problem(a_form, L_form, bcs, u_target=None, petsc_options=None):
    opts = petsc_options or {"ksp_type": "preonly", "pc_type": "lu"}
    kwargs = {"bcs": bcs, "petsc_options": opts}
    if u_target is not None:
        kwargs["u"] = u_target
    try:
        return fem_petsc.LinearProblem(a_form, L_form, petsc_options_prefix="assb_v4_", **kwargs)
    except TypeError:
        return fem_petsc.LinearProblem(a_form, L_form, **kwargs)

# Physical constants (Table 1, Taghikhani et al. 2025, JMPS 198, 106060)
L_ref     = 40.0e-6       # 40 um cathode thickness
F_const   = 96485.33      # C/mol
R_gas     = 8.3145        # J/(mol*K)
T_K       = 300.0         # K
c_max_NMC = 51554.0       # mol/m^3 ([Li]_max = 51.554 kmol/m^3)
rho_NMC   = 4770.0        # kg/m^3
x0_init   = 0.9729        # Initial intercalation fraction
V_cutoff  = 4.200         # V
beta_iso  = 1.5759e-7     # m^3/mol (Table 1)

# Mechanical & fracture properties (stresses in GPa, coords scaled by L_ref)
E_NMC, nu_NMC, Gc_NMC = 175.27, 0.2819, 2.50   # E in GPa, Gc in J/m^2
ell_num_tilde = 1.0e-6 / L_ref                  # 0.025 dimensionless (1.0 um)
L0_tilde      = 2.0 * ell_num_tilde             # 0.050 dimensionless
k_res         = 1.0e-2
eq37_factor   = 15.0 / (8.0 * np.sqrt(2.0))
GC_SCALE      = 1.0 / (1.0e9 * L_ref)           # Gc_tilde = Gc / (1e9 * L_ref)
CAP_FACTOR    = (c_max_NMC * F_const) / (3600.0 * rho_NMC)  # ~289.64 mAh/g per unit delta_x

ELECTROLYTES = {
    "LPSC": {"E": 22.1,  "nu": 0.370, "Gc": 2.785,  "K_el": 0.07,  "id": 0.0},
    "LLZO": {"E": 149.8, "nu": 0.257, "Gc": 9.7416, "K_el": 0.033, "id": 1.0},
}

# Digitized concentration-dependent NMC811 curves (Fig. A.1)
x_D_pts  = np.array([0.22, 0.28, 0.35, 0.42, 0.50, 0.58, 0.65, 0.72, 0.80, 0.88, 0.94, 1.00])
y_D_pts  = np.array([0.20, 3.50, 3.60, 6.40, 6.75, 3.60, 3.30, 3.70, 1.80, 0.35, 0.15, 0.15]) * 1e-16

x_i0_pts = np.array([0.24, 0.32, 0.40, 0.50, 0.60, 0.68, 0.76, 0.84, 0.92, 0.97, 1.00])
y_i0_pts = np.array([3.5,  8.5, 12.6, 14.5, 15.5, 14.2, 11.0,  6.5,  3.2,  1.8,  1.6]) * 0.10  # A/m^2

x_E_pts  = np.array([0.22, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.97, 0.985, 1.00])
y_E_pts  = np.array([4.20, 4.12, 4.00, 3.89, 3.80, 3.74, 3.68, 3.62, 3.59, 3.00,  2.75])

D_interp   = PchipInterpolator(x_D_pts, y_D_pts)
i0_interp  = PchipInterpolator(x_i0_pts, y_i0_pts)
Eeq_interp = PchipInterpolator(x_E_pts, y_E_pts)
Eeq_deriv  = Eeq_interp.derivative()

def D_func(x):   return np.clip(D_interp(np.clip(x, 0.22, 1.0)), 1.5e-17, 1e-15)
def i0_func(x):  return np.clip(i0_interp(np.clip(x, 0.24, 1.0)), 0.10, 2.0)
def Eeq_func(x): return np.clip(Eeq_interp(np.clip(x, 0.22, 1.0)), 2.75, 4.25)
def dEeq_dx(x):  return np.clip(Eeq_deriv(np.clip(x, 0.22, 0.98)), -15.0, -0.05)
