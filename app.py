"""
ASSB Electro-Chemo-Mechanical Digital Twin v4.3 — Dark-Theme Interactive Plotly + Pure-NumPy Edition
Adapted from Taghikhani, Huber, Weddle, Asle Zaeem, Berger, & Kee (2025), J. Mech. Phys. Solids 198, 106060.
Features:
- Pure-NumPy exact 4-Channel 2D FNO + 5-Member Parametric DeepONet Ensemble (zero JAX/PyTorch)
- Default Dark Theme with authentic COMSOL colorscales & interactive Plotly 2D/3D/1D Line-Cut views
- Derived physical diagnostics: Interface vs. Bulk debonding, P99 stress & SCF, hotspot (x*, y*),
  Li heterogeneity index, electrolyte ohmic drop, Specific Energy (Wh/kg), & CSV export
- Safe Operating Window Optimizer (LPSC vs. LLZO) + Fair POD(24)+ARD-GPR Benchmark Audit
"""

import io
import json
import pickle
import time
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ── Page Configuration ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="ASSB Digital Twin v4.3 | Electro-Chemo-Mechanical Surrogate",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Dark Scientific CSS ──────────────────────────────────────────────────────
DARK_BG = "#0B0F19"
CARD_BG = "#111827"
GRID_COL = "#1F2937"
TEXT_COL = "#E5E7EB"
MUTED_COL = "#9CA3AF"
ACCENT = "#38BDF8"

st.markdown(
    f"""
    <style>
    .stApp {{
        background-color: {DARK_BG};
        color: {TEXT_COL};
    }}
    section[data-testid="stSidebar"] {{
        background-color: {CARD_BG};
        border-right: 1px solid {GRID_COL};
    }}
    div[data-testid="stMetric"] {{
        background-color: {CARD_BG};
        border: 1px solid {GRID_COL};
        border-radius: 10px;
        padding: 12px 14px;
    }}
    .status-badge {{
        display: inline-block;
        padding: 5px 12px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.84rem;
        letter-spacing: 0.02em;
        margin-right: 8px;
    }}
    .badge-safe {{ background: rgba(16, 185, 129, 0.16); color: #34D399; border: 1px solid #059669; }}
    .badge-warn {{ background: rgba(245, 158, 11, 0.16); color: #FBBF24; border: 1px solid #D97706; }}
    .badge-crit {{ background: rgba(239, 68, 68, 0.18);  color: #F87171; border: 1px solid #DC2626; }}
    .badge-ood  {{ background: rgba(168, 85, 247, 0.18); color: #C084FC; border: 1px solid #9333EA; }}
    .diag-box {{
        background-color: {CARD_BG};
        border: 1px solid {GRID_COL};
        border-radius: 10px;
        padding: 14px 16px;
        margin-top: 8px;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Authentic COMSOL Colorscales (Taghikhani et al., JMPS 2025) ──────────────
COMSOL_RAINBOW_LIGHT = [
    [0.00, "#1d2f8f"],
    [0.20, "#2b7de9"],
    [0.38, "#5fc7d8"],
    [0.52, "#d8ead2"],
    [0.68, "#f7c948"],
    [0.84, "#e85d24"],
    [1.00, "#8f0e14"],
]

COMSOL_STRESS_WAVE = [
    [0.00, "#153678"],
    [0.22, "#3581d8"],
    [0.45, "#a6d8f5"],
    [0.58, "#f5f5f0"],
    [0.74, "#f5a631"],
    [0.88, "#d9381e"],
    [1.00, "#7a0912"],
]

ELECTROLYTE_INFO = {
    "LPSC (Li₆PS₅Cl — Sulfide)": {
        "short": "LPSC",
        "id": 0.0,
        "E": "22.1 GPa",
        "nu": "0.370",
        "Gc": "2.785 J/m²",
        "K_el": "0.70 mS/cm",
    },
    "LLZO (Garnet Oxide)": {
        "short": "LLZO",
        "id": 1.0,
        "E": "149.8 GPa",
        "nu": "0.257",
        "Gc": "9.742 J/m²",
        "K_el": "0.33 mS/cm",
    },
}

PAPER_PRESETS = {
    "LPSC 0 MPa (Severe Debonding)": {"el": "LPSC (Li₆PS₅Cl — Sulfide)", "P": 0.0, "C": 0.20, "Gc": 0.50, "tau": 1.00},
    "LPSC 20 MPa (Optimal Window)":  {"el": "LPSC (Li₆PS₅Cl — Sulfide)", "P": 20.0, "C": 0.20, "Gc": 1.00, "tau": 1.00},
    "LLZO 10 MPa (Stiff Garnet)":    {"el": "LLZO (Garnet Oxide)",       "P": 10.0, "C": 0.20, "Gc": 1.00, "tau": 1.00},
    "OOD 45 MPa (Stress Test)":      {"el": "LPSC (Li₆PS₅Cl — Sulfide)", "P": 45.0, "C": 0.25, "Gc": 0.50, "tau": 1.00},
}


# ── Pure-NumPy Exact Flax Inference Helpers ──────────────────────────────────
def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _gelu_approx(x: np.ndarray) -> np.ndarray:
    c = np.sqrt(2.0 / np.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * (x ** 3))))


def _dense(x: np.ndarray, layer: dict) -> np.ndarray:
    return x @ layer["kernel"] + layer["bias"]


def _spectral_conv2d(x: np.ndarray, layer: dict, modes1: int, modes2: int) -> np.ndarray:
    B, H, W, _ = x.shape
    w1 = layer["w1_r"] + 1j * layer["w1_i"]
    w2 = layer["w2_r"] + 1j * layer["w2_i"]
    out_c = w1.shape[1]
    x_ft = np.fft.rfft2(x, axes=(1, 2))
    out_ft = np.zeros((B, H, W // 2 + 1, out_c), dtype=np.complex64)
    out_ft[:, :modes1, :modes2, :] = np.einsum("bxyc,coxy->bxyo", x_ft[:, :modes1, :modes2, :], w1)
    out_ft[:, -modes1:, :modes2, :] = np.einsum("bxyc,coxy->bxyo", x_ft[:, -modes1:, :modes2, :], w2)
    return np.fft.irfft2(out_ft, s=(H, W), axes=(1, 2)).astype(np.float32)


def _apply_dropout(x: np.ndarray, rate: float, rng: np.random.Generator | None) -> np.ndarray:
    if rng is None or rate <= 0.0:
        return x
    keep = 1.0 - rate
    mask = (rng.random(x.shape, dtype=np.float32) < keep).astype(np.float32)
    return (x * mask) / keep


def _fno_forward(params_dict: dict, x: np.ndarray, cfg: dict, rng: np.random.Generator | None = None) -> np.ndarray:
    p = params_dict["params"] if "params" in params_dict else params_dict
    m1 = int(cfg.get("modes1", 14))
    m2 = int(cfg.get("modes2", 12))
    drop = float(cfg.get("dropout_rate", 0.025))

    h = _dense(x, p["Dense_0"])
    for i in range(3):
        x1 = _spectral_conv2d(h, p[f"SpectralConv2d_{i}"], m1, m2)
        x2 = _dense(h, p[f"Dense_{i + 1}"])
        h = _gelu_approx(x1 + x2)
        h = _apply_dropout(h, drop, rng)
    h = _gelu_approx(_dense(h, p["Dense_4"]))
    h = _apply_dropout(h, drop, rng)
    return _dense(h, p["Dense_5"]).astype(np.float32)


def predict_fno_4field(
    fno_bundle: dict,
    P_mpa: float,
    C_rate: float,
    el_id: float,
    Gc_iface: float,
    tau: float,
    n_mc: int = 16,
    compute_uq: bool = False,
):
    NX, NY = fno_bundle["grid_shape"]
    ch_in = np.stack(
        [
            fno_bundle["in_nmc_grid"],
            fno_bundle["sdf_iface_grid"],
            np.full((NX, NY), P_mpa / 45.0, dtype=np.float32),
            np.full((NX, NY), C_rate / 0.50, dtype=np.float32),
            np.full((NX, NY), tau, dtype=np.float32),
            np.full((NX, NY), el_id, dtype=np.float32),
            np.full((NX, NY), Gc_iface / 2.0, dtype=np.float32),
            fno_bundle["x_norm_grid"],
        ],
        axis=-1,
    )[None, ...]

    cfg = fno_bundle.get("model_config", {"width": 36, "modes1": 14, "modes2": 12, "dropout_rate": 0.025})
    y_mean = fno_bundle["y_mean"]
    y_std = fno_bundle["y_std"]
    q95 = fno_bundle["q95"]

    if not compute_uq:
        pred_norm = _fno_forward(fno_bundle["params"], ch_in, cfg, rng=None)
        mu = (pred_norm * y_std + y_mean)[0]
        mu[..., 1] = np.clip(mu[..., 1], 0.0, 1.0)
        mu[..., 2] = np.clip(mu[..., 2], 0.22, 1.0)
        return mu, None

    rng = np.random.default_rng(123)
    preds = []
    for _ in range(n_mc):
        p_norm = _fno_forward(fno_bundle["params"], ch_in, cfg, rng=rng)
        preds.append((p_norm * y_std + y_mean)[0])
    preds = np.stack(preds, axis=0)
    mu = preds.mean(axis=0)
    mu[..., 1] = np.clip(mu[..., 1], 0.0, 1.0)
    mu[..., 2] = np.clip(mu[..., 2], 0.22, 1.0)
    ci95 = np.maximum(preds.std(axis=0), 1e-6) * q95[None, None, :]
    return mu, ci95


def _don_member_forward(params_dict: dict, x: np.ndarray) -> np.ndarray:
    p = params_dict["params"] if "params" in params_dict else params_dict
    b = _silu(_dense(x[:, :4], p["Dense_0"]))
    t = _silu(_dense(x[:, 4:5], p["Dense_1"]))
    b = _silu(_dense(b, p["Dense_2"]))
    t = _silu(_dense(t, p["Dense_3"]))
    h = np.concatenate([b * t, b, t], axis=-1)
    h = _silu(_dense(h, p["Dense_4"]))
    return _dense(h, p["Dense_5"]) + _dense(x, p["Dense_6"])


def _predict_deeponet_batch(don_bundle: dict, X: np.ndarray):
    ys_mean = don_bundle["ys_mean"]
    ys_std = don_bundle["ys_std"]
    raw_std = don_bundle["raw_std"]
    q95 = don_bundle["q95"]
    floor_frac = float(don_bundle.get("model_config", {}).get("epistemic_floor_frac", 0.008))

    preds = []
    for p in don_bundle["ens_params"]:
        yt = _don_member_forward(p, X) * ys_std + ys_mean
        yt[:, 1] = np.maximum(0.0, np.expm1(yt[:, 1]))
        preds.append(yt)
    preds = np.stack(preds, axis=0)
    mu = preds.mean(axis=0)
    std_eff = np.sqrt(preds.var(axis=0) + (floor_frac * raw_std) ** 2)
    ci95 = std_eff * q95[None, :]
    return mu, ci95


def predict_deeponet_curves(
    don_bundle: dict, P_mpa: float, C_rate: float, el_id: float, Gc_iface: float, n_pts: int = 40
):
    taus = np.linspace(0.025, 1.0, n_pts, dtype=np.float32)
    X = np.column_stack(
        [
            np.full(n_pts, P_mpa / 45.0),
            np.full(n_pts, C_rate / 0.50),
            np.full(n_pts, el_id),
            np.full(n_pts, Gc_iface / 2.0),
            taus,
        ]
    ).astype(np.float32)
    return _predict_deeponet_batch(don_bundle, X), taus


# ── Derived Physics & Engineering Diagnostics (Zero Retraining) ──────────────
def compute_spatial_diagnostics(
    mu: np.ndarray, in_nmc_grid: np.ndarray, sdf_iface_grid: np.ndarray, C_rate: float
) -> dict:
    """Compute physical indicators directly from the 4 predicted fields on (NX, NY)."""
    NX, NY = mu.shape[0], mu.shape[1]
    vm = mu[..., 0]
    xi = mu[..., 1]
    xli = mu[..., 2]
    phi = mu[..., 3]

    nmc_mask = in_nmc_grid > 0.5
    se_mask = ~nmc_mask
    # Interface band: |sdf| <= 0.04 in L_ref=40 um units (~1.6 um band around NMC/SE boundary)
    iface_mask = np.abs(sdf_iface_grid) <= 0.04
    bulk_se_mask = se_mask & (~iface_mask)

    vm_max = float(np.max(vm))
    vm_p99 = float(np.percentile(vm, 99.0))
    vm_mean = float(np.mean(vm))
    scf = vm_p99 / max(vm_mean, 1e-6)

    ix_max, iy_max = np.unravel_index(int(np.argmax(vm)), vm.shape)
    x_star_um = float(-10.0 + ix_max / max(NX - 1, 1) * 50.0)
    y_star_um = float(iy_max / max(NY - 1, 1) * 40.0)

    iface_debond_pct = float(np.mean(xi[iface_mask] > 0.5) * 100.0) if np.any(iface_mask) else 0.0
    bulk_se_crack_pct = float(np.mean(xi[bulk_se_mask] > 0.5) * 100.0) if np.any(bulk_se_mask) else 0.0
    total_crack_pct = float(np.mean(xi > 0.5) * 100.0)

    xli_nmc = xli[nmc_mask] if np.any(nmc_mask) else xli.ravel()
    xli_mean = float(np.mean(xli_nmc))
    xli_std = float(np.std(xli_nmc))
    xli_delta = float(np.max(xli_nmc) - np.min(xli_nmc))

    phi_se = phi[se_mask] if np.any(se_mask) else phi.ravel()
    phi_drop_mV = float(np.max(phi_se) - np.min(phi_se))

    # Effective areal electrolyte resistance proxy R_eff = Delta_Phi / j_app (Ohm*cm^2)
    # Using Taghikhani Table 1: rho_NMC=4770 kg/m^3, 1C=275 mAh/g, cathode thickness=40 um (x in [0, 40] um only)
    x_um_grid = np.linspace(-10.0, 40.0, NX)
    nmc_frac_cathode = float(np.mean(nmc_mask[x_um_grid >= 0.0, :]))
    j_1C_A_m2 = 275.0 * 4770.0 * (40e-6) * nmc_frac_cathode  # A/m^2 at 1C
    j_app_A_m2 = max(C_rate * j_1C_A_m2, 1e-6)
    r_eff_ohm_cm2 = (phi_drop_mV * 1e-3 / j_app_A_m2) * 1e4  # Ohm*m^2 -> Ohm*cm^2

    return {
        "vm_max": vm_max,
        "vm_p99": vm_p99,
        "vm_mean": vm_mean,
        "scf": scf,
        "x_star_um": x_star_um,
        "y_star_um": y_star_um,
        "iface_debond_pct": iface_debond_pct,
        "bulk_se_crack_pct": bulk_se_crack_pct,
        "total_crack_pct": total_crack_pct,
        "xli_mean": xli_mean,
        "xli_std": xli_std,
        "xli_delta": xli_delta,
        "phi_drop_mV": phi_drop_mV,
        "r_eff_ohm_cm2": r_eff_ohm_cm2,
    }


def compute_electrochem_diagnostics(mu_c: np.ndarray, ci_c: np.ndarray, taus: np.ndarray) -> dict:
    """Compute charging specific energy (Wh/kg_NMC), average voltage, and CSV table."""
    V = mu_c[:, 0]
    crack = mu_c[:, 1]
    cap = mu_c[:, 2]
    # Enforce monotonic capacity order for trapezoidal integration (mAh/g == Ah/kg)
    cap_mono = np.maximum.accumulate(np.maximum(cap, 0.0))
    energy_wh_kg = float(np.trapezoid(V, cap_mono)) if hasattr(np, "trapezoid") else float(np.trapz(V, cap_mono))
    v_avg = energy_wh_kg / max(float(cap_mono[-1]), 1e-6)

    buf = io.StringIO()
    buf.write("tau,V_cell_V,V_ci95_V,crack_pct,crack_ci95_pct,cap_mAhg,cap_ci95_mAhg\n")
    for k in range(len(taus)):
        buf.write(
            f"{taus[k]:.4f},{V[k]:.5f},{ci_c[k,0]:.5f},{crack[k]:.5f},{ci_c[k,1]:.5f},{cap[k]:.3f},{ci_c[k,2]:.3f}\n"
        )

    return {
        "energy_wh_kg": energy_wh_kg,
        "v_avg": v_avg,
        "v_end": float(V[-1]),
        "v_ci_end": float(ci_c[-1, 0]),
        "crack_end": float(crack[-1]),
        "crack_ci_end": float(ci_c[-1, 1]),
        "cap_end": float(cap[-1]),
        "cap_ci_end": float(ci_c[-1, 2]),
        "csv_text": buf.getvalue(),
    }


def run_safe_window_optimizer(
    don_bundle: dict, C_rate: float, Gc_iface: float, max_crack_pct: float
) -> dict:
    """Fast 81-point pressure sweep for BOTH LPSC and LLZO to find P_min and optimal P*."""
    P_grid = np.linspace(0.0, 40.0, 81, dtype=np.float32)
    results = {}
    for el_name, el_id in (("LPSC", 0.0), ("LLZO", 1.0)):
        X = np.column_stack(
            [
                P_grid / 45.0,
                np.full_like(P_grid, C_rate / 0.50),
                np.full_like(P_grid, el_id),
                np.full_like(P_grid, Gc_iface / 2.0),
                np.ones_like(P_grid),
            ]
        ).astype(np.float32)
        mu, ci = _predict_deeponet_batch(don_bundle, X)
        safe_mask = mu[:, 1] <= max_crack_pct
        if np.any(safe_mask):
            safe_idx = np.where(safe_mask)[0]
            i_min = int(safe_idx[0])
            i_best = int(safe_idx[np.argmax(mu[safe_idx, 2])])
            results[el_name] = {
                "feasible": True,
                "P_min": float(P_grid[i_min]),
                "P_opt": float(P_grid[i_best]),
                "cap_opt": float(mu[i_best, 2]),
                "crack_opt": float(mu[i_best, 1]),
                "V_opt": float(mu[i_best, 0]),
                "safe_frac_pct": float(np.mean(safe_mask) * 100.0),
                "P_grid": P_grid,
                "mu": mu,
            }
        else:
            i_low = int(np.argmin(mu[:, 1]))
            results[el_name] = {
                "feasible": False,
                "P_min": None,
                "P_opt": float(P_grid[i_low]),
                "cap_opt": float(mu[i_low, 2]),
                "crack_opt": float(mu[i_low, 1]),
                "V_opt": float(mu[i_low, 0]),
                "safe_frac_pct": 0.0,
                "P_grid": P_grid,
                "mu": mu,
            }
    return results


# ── Artifact Loader ──────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading v4.3 surrogate weights...")
def load_bundles():
    here = Path(__file__).resolve().parent
    base_dirs = [here, here / "models", here / "results", here.parent, here.parent / "models", here.parent / "results", Path(".")]

    def find_file(name: str) -> Path | None:
        for d in base_dirs:
            cand = d / name
            if cand.exists():
                return cand
        return None

    fno_path = find_file("v4_fno_bundle.pkl")
    don_path = find_file("v4_deeponet_bundle.pkl")
    sum_path = find_file("v4_results_summary.json")

    if fno_path is None or don_path is None:
        return None, None, None

    with open(fno_path, "rb") as f:
        fno_b = pickle.load(f)
    with open(don_path, "rb") as f:
        don_b = pickle.load(f)
    summary = json.loads(sum_path.read_text(encoding="utf-8")) if sum_path else None
    return fno_b, don_b, summary


# ── Interactive Dark Plotly Builders ─────────────────────────────────────────
def _dark_layout(fig: go.Figure, **kwargs):
    base = dict(
        template="plotly_dark",
        paper_bgcolor=DARK_BG,
        plot_bgcolor=CARD_BG,
        font=dict(color=TEXT_COL, size=12),
    )
    base.update(kwargs)
    fig.update_layout(**base)
    return fig


def _particle_outline_traces(particles: list, color: str = "rgba(255,255,255,0.75)", width: float = 1.15):
    th = np.linspace(0, 2 * np.pi, 48)
    xs, ys = [], []
    for p in particles:
        xs.extend((p["cx"] * 40.0 + p["R"] * 40.0 * np.cos(th)).tolist() + [None])
        ys.extend((p["cy"] * 40.0 + p["R"] * 40.0 * np.sin(th)).tolist() + [None])
    return go.Scatter(
        x=xs,
        y=ys,
        mode="lines",
        line=dict(color=color, width=width),
        hoverinfo="skip",
        showlegend=False,
    )


def build_interactive_4field_figure(
    mu: np.ndarray,
    particles: list,
    theme: str,
    ci95: np.ndarray | None = None,
    hotspot_xy: tuple[float, float] | None = None,
    linecut_y_um: float | None = None,
):
    NX, NY = mu.shape[0], mu.shape[1]
    x_um = np.linspace(-10.0, 40.0, NX)
    y_um = np.linspace(0.0, 40.0, NY)

    if theme == "COMSOL Rainbow":
        cscales = [COMSOL_STRESS_WAVE, "Hot", COMSOL_RAINBOW_LIGHT, "RdBu_r"]
        edge_cols = [
            "rgba(255,255,255,0.70)",
            "rgba(56,189,248,0.65)",
            "rgba(255,255,255,0.65)",
            "rgba(255,255,255,0.65)",
        ]
    else:
        cscales = ["Inferno", "Magma", "Viridis", "RdBu_r"]
        edge_cols = [
            "rgba(255,255,255,0.65)",
            "rgba(56,189,248,0.60)",
            "rgba(255,255,255,0.65)",
            "rgba(255,255,255,0.65)",
        ]

    titles = [
        "1. Von Mises Stress σ_vM (MPa)",
        "2. Phase-Field Fracture ξ (0=intact, 1=crack)",
        "3. Li Intercalation Fraction x_Li (—)",
        "4. Electrolyte Potential Φ_el (mV)",
    ]
    units = ["MPa", "", "", "mV"]
    zranges = [
        (0.0, max(float(np.percentile(mu[..., 0], 99.5)), 80.0)),
        (0.0, 1.0),
        (0.25, 1.00),
        (min(float(np.percentile(mu[..., 3], 1)), -1.0), max(float(np.percentile(mu[..., 3], 99)), 1.0)),
    ]

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=titles,
        horizontal_spacing=0.14,
        vertical_spacing=0.14,
    )

    cb_pos = [
        dict(x=0.440, y=0.785, len=0.39),
        dict(x=1.012, y=0.785, len=0.39),
        dict(x=0.440, y=0.205, len=0.39),
        dict(x=1.012, y=0.205, len=0.39),
    ]

    for c in range(4):
        r, col = (c // 2) + 1, (c % 2) + 1
        z_mat = mu[..., c].T
        if ci95 is not None:
            custom = ci95[..., c].T
            htemp = (
                "x = %{x:.2f} μm<br>y = %{y:.2f} μm<br>"
                f"<b>Value = %{{z:.3f}} {units[c]}</b><br>"
                f"±95% CI = ±%{{customdata:.3f}} {units[c]}<extra></extra>"
            )
        else:
            custom = None
            htemp = (
                "x = %{x:.2f} μm<br>y = %{y:.2f} μm<br>"
                f"<b>Value = %{{z:.3f}} {units[c]}</b><extra></extra>"
            )

        fig.add_trace(
            go.Heatmap(
                x=x_um,
                y=y_um,
                z=z_mat,
                customdata=custom,
                colorscale=cscales[c],
                zmin=zranges[c][0],
                zmax=zranges[c][1],
                hovertemplate=htemp,
                colorbar=dict(
                    x=cb_pos[c]["x"],
                    y=cb_pos[c]["y"],
                    len=cb_pos[c]["len"],
                    thickness=12,
                    tickfont=dict(size=10, color=TEXT_COL),
                    outlinecolor=GRID_COL,
                ),
            ),
            row=r,
            col=col,
        )
        fig.add_trace(_particle_outline_traces(particles, color=edge_cols[c]), row=r, col=col)
        fig.add_trace(
            go.Scatter(
                x=[0.0, 0.0],
                y=[0.0, 40.0],
                mode="lines",
                line=dict(color="rgba(156,163,175,0.45)", width=1.1, dash="dot"),
                hoverinfo="skip",
                showlegend=False,
            ),
            row=r,
            col=col,
        )

        if linecut_y_um is not None:
            fig.add_trace(
                go.Scatter(
                    x=[-10.0, 40.0],
                    y=[linecut_y_um, linecut_y_um],
                    mode="lines",
                    line=dict(color="rgba(56,189,248,0.85)", width=1.4, dash="dash"),
                    hoverinfo="skip",
                    showlegend=False,
                ),
                row=r,
                col=col,
            )

        if c == 0 and hotspot_xy is not None:
            fig.add_trace(
                go.Scatter(
                    x=[hotspot_xy[0]],
                    y=[hotspot_xy[1]],
                    mode="markers",
                    marker=dict(symbol="star", size=13, color="#FDE047", line=dict(color="#111827", width=1.4)),
                    name="Peak Stress Hotspot",
                    hovertemplate=f"<b>Peak Stress Hotspot</b><br>x* = {hotspot_xy[0]:.2f} μm, y* = {hotspot_xy[1]:.2f} μm<extra></extra>",
                    showlegend=False,
                ),
                row=r,
                col=col,
            )

        fig.update_xaxes(title_text="x (μm)" if r == 2 else "", range=[-10, 40], gridcolor=GRID_COL, row=r, col=col)
        fig.update_yaxes(
            title_text="y (μm)" if col == 1 else "",
            range=[0, 40],
            scaleanchor=f"x{'' if c == 0 else c + 1}",
            scaleratio=1,
            gridcolor=GRID_COL,
            row=r,
            col=col,
        )

    _dark_layout(fig, height=780, margin=dict(l=52, r=58, t=48, b=46))
    return fig


def build_interactive_linecut(mu: np.ndarray, y_um_sel: float, in_nmc_grid: np.ndarray):
    """Interactive 1D COMSOL Line-Cut Profiler at y = y_um_sel across x in [0, 40 um]."""
    NX, NY = mu.shape[0], mu.shape[1]
    x_um = np.linspace(-10.0, 40.0, NX)
    iy = int(np.clip(round(y_um_sel / 40.0 * (NY - 1)), 0, NY - 1))
    nmc_1d = in_nmc_grid[:, iy] > 0.5

    titles = [
        f"Von Mises σ_vM (MPa) at y = {y_um_sel:.1f} μm",
        f"Phase-Field ξ at y = {y_um_sel:.1f} μm",
        f"Li Fraction x_Li at y = {y_um_sel:.1f} μm",
        f"Electrolyte Φ_el (mV) at y = {y_um_sel:.1f} μm",
    ]
    colors = ["#F97316", "#EF4444", "#38BDF8", "#A78BFA"]

    fig = make_subplots(rows=2, cols=2, subplot_titles=titles, horizontal_spacing=0.09, vertical_spacing=0.18)

    # Identify contiguous NMC particle intervals along the cut
    intervals = []
    in_seg, start_i = False, 0
    for i, val in enumerate(nmc_1d):
        if val and not in_seg:
            in_seg, start_i = True, i
        elif not val and in_seg:
            in_seg = False
            intervals.append((float(x_um[start_i]), float(x_um[i - 1])))
    if in_seg:
        intervals.append((float(x_um[start_i]), float(x_um[-1])))

    for c in range(4):
        r, col = (c // 2) + 1, (c % 2) + 1
        y_vals = mu[:, iy, c]
        for x0, x1 in intervals:
            fig.add_vrect(
                x0=x0, x1=x1, fillcolor="rgba(56, 189, 248, 0.10)", line_width=0, row=r, col=col
            )
        fig.add_trace(
            go.Scatter(
                x=x_um,
                y=y_vals,
                mode="lines",
                line=dict(color=colors[c], width=2.4),
                showlegend=False,
                hovertemplate="x = %{x:.2f} μm<br><b>%{y:.3f}</b><extra></extra>",
            ),
            row=r,
            col=col,
        )
        fig.update_xaxes(title_text="x (μm)" if r == 2 else "", range=[-10, 40], gridcolor=GRID_COL, row=r, col=col)
        fig.update_yaxes(gridcolor=GRID_COL, row=r, col=col)

    _dark_layout(fig, height=460, margin=dict(l=46, r=24, t=42, b=36))
    return fig


def build_interactive_3d_surface(mu: np.ndarray, field_idx: int, theme: str, camera_view: str = "Isometric"):
    NX, NY = mu.shape[0], mu.shape[1]
    x_um = np.linspace(-10.0, 40.0, NX)
    y_um = np.linspace(0.0, 40.0, NY)
    names = ["Von Mises Stress (MPa)", "Phase-Field Fracture ξ", "Li Fraction x_Li", "Electrolyte Potential Φ_el (mV)"]
    cscales = (
        [COMSOL_STRESS_WAVE, "Hot", COMSOL_RAINBOW_LIGHT, "RdBu_r"]
        if theme == "COMSOL Rainbow"
        else ["Inferno", "Magma", "Viridis", "RdBu_r"]
    )

    fig = go.Figure(
        data=[
            go.Surface(
                x=x_um,
                y=y_um,
                z=mu[..., field_idx].T,
                colorscale=cscales[field_idx],
                contours=dict(z=dict(show=True, usecolormap=True, highlightcolor="#38BDF8", project_z=True)),
                hovertemplate="x=%{x:.1f} μm<br>y=%{y:.1f} μm<br><b>z=%{z:.3f}</b><extra></extra>",
            )
        ]
    )
    _dark_layout(
        fig,
        title=dict(text=f"Interactive 3D Surface — {names[field_idx]} (Drag to Rotate, Scroll to Zoom)", font=dict(size=14)),
        scene=dict(
            xaxis=dict(title="x (μm)", backgroundcolor=CARD_BG, gridcolor=GRID_COL),
            yaxis=dict(title="y (μm)", backgroundcolor=CARD_BG, gridcolor=GRID_COL),
            zaxis=dict(title=names[field_idx], backgroundcolor=CARD_BG, gridcolor=GRID_COL),
            camera=dict(
                eye=(
                    dict(x=1.55, y=-1.60, z=1.15) if camera_view == "Isometric"
                    else dict(x=0.0, y=-0.01, z=2.35) if camera_view == "Top-Down"
                    else dict(x=0.0, y=-2.35, z=0.45)
                )
            ),
        ),
        height=620,
        margin=dict(l=0, r=0, t=48, b=0),
    )
    return fig


def build_interactive_charge_curves(
    don_bundle, P_mpa, C_rate, el_id, el_short, Gc_iface, compare_el: bool, sweep_gc: bool
):
    (mu_c, ci_c), taus = predict_deeponet_curves(don_bundle, P_mpa, C_rate, el_id, Gc_iface, n_pts=40)

    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=[
            "Cell Voltage vs. Capacity (V–Cap)",
            "Nodal Fracture Fraction Evolution (ξ > 0.5)",
            "Specific Capacity vs. Charge Progress τ",
        ],
        horizontal_spacing=0.075,
    )

    def add_curve(x_arr, y_arr, ci_arr, name, color, col_idx, dash="solid", show_band=True, legend_show=True):
        if show_band and ci_arr is not None:
            y_hi = y_arr + ci_arr
            y_lo = np.maximum(0.0, y_arr - ci_arr) if col_idx >= 2 else (y_arr - ci_arr)
            rgba = color.replace("rgb", "rgba").replace(")", ", 0.18)")
            fig.add_trace(
                go.Scatter(
                    x=np.concatenate([x_arr, x_arr[::-1]]),
                    y=np.concatenate([y_hi, y_lo[::-1]]),
                    fill="toself",
                    fillcolor=rgba,
                    line=dict(color="rgba(0,0,0,0)"),
                    hoverinfo="skip",
                    showlegend=False,
                ),
                row=1,
                col=col_idx,
            )
        fig.add_trace(
            go.Scatter(
                x=x_arr,
                y=y_arr,
                mode="lines",
                name=name,
                line=dict(color=color, width=2.7, dash=dash),
                showlegend=legend_show,
                hovertemplate=f"<b>{name}</b><br>x=%{{x:.2f}}<br>y=%{{y:.3f}}<extra></extra>",
            ),
            row=1,
            col=col_idx,
        )

    add_curve(mu_c[:, 2], mu_c[:, 0], ci_c[:, 0], f"{el_short} (Gc={Gc_iface:.2f})", "rgb(56, 189, 248)", 1)
    add_curve(taus, mu_c[:, 1], ci_c[:, 1], f"{el_short} (Gc={Gc_iface:.2f})", "rgb(248, 113, 113)", 2, legend_show=False)
    add_curve(taus, mu_c[:, 2], ci_c[:, 2], f"{el_short} (Gc={Gc_iface:.2f})", "rgb(52, 211, 153)", 3, legend_show=False)

    if compare_el:
        other_id = 1.0 - el_id
        other_short = "LLZO" if el_short == "LPSC" else "LPSC"
        (mu_o, ci_o), _ = predict_deeponet_curves(don_bundle, P_mpa, C_rate, other_id, Gc_iface, n_pts=40)
        add_curve(mu_o[:, 2], mu_o[:, 0], ci_o[:, 0], f"{other_short} (same P, C, Gc)", "rgb(192, 132, 252)", 1, dash="dash")
        add_curve(taus, mu_o[:, 1], ci_o[:, 1], f"{other_short}", "rgb(192, 132, 252)", 2, dash="dash", legend_show=False)
        add_curve(taus, mu_o[:, 2], ci_o[:, 2], f"{other_short}", "rgb(192, 132, 252)", 3, dash="dash", legend_show=False)

    if sweep_gc:
        for gc_val, col_rgb in [(0.35, "rgb(251, 191, 36)"), (1.75, "rgb(148, 163, 184)")]:
            (mu_g, _), _ = predict_deeponet_curves(don_bundle, P_mpa, C_rate, el_id, gc_val, n_pts=40)
            add_curve(mu_g[:, 2], mu_g[:, 0], None, f"Gc = {gc_val:.2f} J/m²", col_rgb, 1, dash="dot", show_band=False)
            add_curve(taus, mu_g[:, 1], None, f"Gc = {gc_val:.2f}", col_rgb, 2, dash="dot", show_band=False, legend_show=False)
            add_curve(taus, mu_g[:, 2], None, f"Gc = {gc_val:.2f}", col_rgb, 3, dash="dot", show_band=False, legend_show=False)

    fig.add_hline(y=4.20, line_dash="dash", line_color="#9CA3AF", opacity=0.7, row=1, col=1)
    fig.update_xaxes(title_text="Specific Capacity (mAh/g)", gridcolor=GRID_COL, row=1, col=1)
    fig.update_xaxes(title_text="Normalized Charge τ", gridcolor=GRID_COL, row=1, col=2)
    fig.update_xaxes(title_text="Normalized Charge τ", gridcolor=GRID_COL, row=1, col=3)
    fig.update_yaxes(title_text="Cell Voltage V (V)", gridcolor=GRID_COL, row=1, col=1)
    fig.update_yaxes(title_text="Nodal Fracture Fraction (%)", gridcolor=GRID_COL, row=1, col=2)
    fig.update_yaxes(title_text="Capacity (mAh/g)", gridcolor=GRID_COL, row=1, col=3)

    _dark_layout(
        fig,
        height=430,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="center", x=0.5),
        margin=dict(l=46, r=24, t=72, b=42),
    )
    return fig, mu_c, ci_c, taus


def build_interactive_design_map(don_bundle, C_rate, el_id, el_short, cur_P, cur_Gc, theme):
    Ps = np.linspace(0.0, 40.0, 26, dtype=np.float32)
    Gcs = np.linspace(0.25, 2.00, 26, dtype=np.float32)
    PP, GG = np.meshgrid(Ps, Gcs)
    X_grid = np.column_stack(
        [
            PP.ravel() / 45.0,
            np.full(PP.size, C_rate / 0.50),
            np.full(PP.size, el_id),
            GG.ravel() / 2.0,
            np.ones(PP.size),
        ]
    ).astype(np.float32)

    t0 = time.perf_counter()
    mu_g, _ = _predict_deeponet_batch(don_bundle, X_grid)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    crack_map = mu_g[:, 1].reshape(PP.shape)
    cap_map = mu_g[:, 2].reshape(PP.shape)

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=[
            f"End-of-Charge Fracture (%) — {el_short} @ {C_rate:.2f}C",
            f"End-of-Charge Capacity (mAh/g) — {el_short} @ {C_rate:.2f}C",
        ],
        horizontal_spacing=0.13,
    )

    c1 = "Hot_r" if theme == "COMSOL Rainbow" else "Magma_r"
    c2 = COMSOL_RAINBOW_LIGHT if theme == "COMSOL Rainbow" else "Viridis"

    fig.add_trace(
        go.Contour(
            x=Ps, y=Gcs, z=crack_map, colorscale=c1, contours=dict(showlabels=True, labelfont=dict(size=10, color="white")),
            colorbar=dict(x=0.45, thickness=12, title="Crack %"),
            hovertemplate="P = %{x:.1f} MPa<br>Gc = %{y:.2f} J/m²<br><b>Crack = %{z:.2f}%</b><extra></extra>",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Contour(
            x=Ps, y=Gcs, z=cap_map, colorscale=c2, contours=dict(showlabels=True, labelfont=dict(size=10, color="white")),
            colorbar=dict(x=1.01, thickness=12, title="mAh/g"),
            hovertemplate="P = %{x:.1f} MPa<br>Gc = %{y:.2f} J/m²<br><b>Cap = %{z:.1f} mAh/g</b><extra></extra>",
        ),
        row=1, col=2,
    )

    for col_idx in (1, 2):
        fig.add_trace(
            go.Scatter(
                x=[min(cur_P, 40.0)], y=[cur_Gc], mode="markers",
                marker=dict(symbol="star", size=15, color="#38BDF8", line=dict(color="#0B0F19", width=1.6)),
                name="Current Design", showlegend=(col_idx == 1),
                hovertemplate=f"<b>Current Point</b><br>P = {cur_P:.1f} MPa<br>Gc = {cur_Gc:.2f} J/m²<extra></extra>",
            ),
            row=1, col=col_idx,
        )
        fig.update_xaxes(title_text="Stack Pressure P (MPa)", gridcolor=GRID_COL, row=1, col=col_idx)
        fig.update_yaxes(title_text="Interfacial Toughness Gc (J/m²)" if col_idx == 1 else "", gridcolor=GRID_COL, row=1, col=col_idx)

    _dark_layout(
        fig,
        height=470,
        margin=dict(l=46, r=46, t=46, b=42),
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="right", x=1.0),
    )
    return fig, elapsed_ms


def build_benchmark_bar_chart(summary: dict):
    """Fair Benchmark Comparison: 2D FNO v4.3 vs. Fair POD(24)+ARD-GPR (and Stratified POD24 if available)."""
    fm = summary["fno_metrics"]
    fields = ["xi", "vm_MPa", "x_Li", "Phi_el_mV"]
    labels = ["Phase-Field ξ\n(Nonlinear Crack)", "Von Mises σ_vM\n(Stress)", "Li Fraction x_Li\n(Smooth)", "Electrolyte Φ_el\n(Smooth)"]

    fno_vals = [fm[k]["fno_rel_l2_pct"] for k in fields]
    has_fair = "pod_ard24_rel_l2_pct" in fm["xi"]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="4-Ch 2D FNO v4.3 (2.62M params)",
            x=labels,
            y=fno_vals,
            marker_color="#38BDF8",
            text=[f"{v:.2f}%" for v in fno_vals],
            textposition="outside",
        )
    )

    if has_fair:
        ard_vals = [fm[k]["pod_ard24_rel_l2_pct"] for k in fields]
        fig.add_trace(
            go.Bar(
                name="Fair POD(24) + ARD-GPR (Global)",
                x=labels,
                y=ard_vals,
                marker_color="#F59E0B",
                text=[f"{v:.2f}%" for v in ard_vals],
                textposition="outside",
            )
        )
        if "pod_strat24_rel_l2_pct" in fm["xi"]:
            strat_vals = [fm[k]["pod_strat24_rel_l2_pct"] for k in fields]
            fig.add_trace(
                go.Bar(
                    name="Fair POD(24) + ARD-GPR (Per-Electrolyte)",
                    x=labels,
                    y=strat_vals,
                    marker_color="#A78BFA",
                    text=[f"{v:.2f}%" for v in strat_vals],
                    textposition="outside",
                )
            )
        title_txt = "Fair Benchmark: 4-Ch 2D FNO vs. Tuned POD(24)+ARD-GPR (Test Rel-L2 %, Lower is Better)"
    else:
        title_txt = "4-Ch 2D FNO v4.3 Test Rel-L2 Error (%)"

    _dark_layout(
        fig,
        barmode="group",
        title=title_txt,
        yaxis=dict(title="Relative L2 Error (%)", gridcolor=GRID_COL),
        xaxis=dict(gridcolor=GRID_COL),
        height=400,
        margin=dict(l=46, r=24, t=55, b=42),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


# ── Main App ─────────────────────────────────────────────────────────────────
def main():
    fno_bundle, don_bundle, summary = load_bundles()

    # Initialize session state for presets
    defaults = {"el_choice": "LPSC (Li₆PS₅Cl — Sulfide)", "P_mpa": 15.0, "C_rate": 0.20, "Gc_iface": 1.00, "tau": 1.00}
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    st.title("🔋 All-Solid-State Battery Electro-Chemo-Mechanical Digital Twin (`v4.3`)")
    st.caption(
        "Coupled 4-Field Surrogate (`σ_vM`, `ξ`, `x_Li`, `Φ_el`) + `V–Cap–Crack` Ensemble • "
        "Adapted from Taghikhani et al. (*JMPS* 2025) • Interactive Plotly Dark Edition • Pure-NumPy CPU"
    )

    if fno_bundle is None or don_bundle is None:
        st.error(
            "Model bundles not found! Place `v4_fno_bundle.pkl`, `v4_deeponet_bundle.pkl`, "
            "and `v4_results_summary.json` in the repository root or `models/`."
        )
        st.stop()

    # ── Sidebar Controls ─────────────────────────────────────────────────────
    with st.sidebar:
        st.header("⚡ Quick Paper Presets")
        p_cols = st.columns(2)
        for idx, (pname, pvals) in enumerate(PAPER_PRESETS.items()):
            short_lbl = pname.split("(")[0].strip()
            if p_cols[idx % 2].button(short_lbl, use_container_width=True, help=pname):
                st.session_state["el_choice"] = pvals["el"]
                st.session_state["P_mpa"] = pvals["P"]
                st.session_state["C_rate"] = pvals["C"]
                st.session_state["Gc_iface"] = pvals["Gc"]
                st.session_state["tau"] = pvals["tau"]
                st.rerun()

        st.divider()
        st.header("⚙️ Operating & Material Parameters")
        el_keys = list(ELECTROLYTE_INFO.keys())
        el_choice = st.selectbox("Solid Electrolyte", el_keys, index=el_keys.index(st.session_state["el_choice"]))
        st.session_state["el_choice"] = el_choice
        el_meta = ELECTROLYTE_INFO[el_choice]
        el_id, el_short = el_meta["id"], el_meta["short"]

        P_mpa = st.slider("External Stack Pressure P (MPa)", 0.0, 45.0, float(st.session_state["P_mpa"]), 0.5)
        C_rate = st.slider("Charging C-rate (C)", 0.05, 0.50, float(st.session_state["C_rate"]), 0.01)
        Gc_iface = st.slider("Interfacial Toughness Gc,iface (J/m²)", 0.25, 2.00, float(st.session_state["Gc_iface"]), 0.05)
        tau = st.slider("Normalized Charge Progress τ", 0.10, 1.00, float(st.session_state["tau"]), 0.05)
        st.session_state.update({"P_mpa": P_mpa, "C_rate": C_rate, "Gc_iface": Gc_iface, "tau": tau})

        st.divider()
        st.subheader("🎨 Display & Uncertainty")
        theme = st.radio("Colorscale Theme", ["COMSOL Rainbow", "Publication"], index=0, horizontal=True)
        compute_uq = st.checkbox("Compute 2D FNO ±95% CI (16 MC passes)", value=False)
        show_linecut = st.checkbox("Show 1D COMSOL Line-Cut Profiler", value=True)
        linecut_y = st.slider("Line-Cut Position y₀ (μm)", 2.0, 38.0, 20.0, 1.0) if show_linecut else None

        st.divider()
        st.markdown(f"**{el_short} Properties (Table 1)**")
        st.caption(f"E = {el_meta['E']} | ν = {el_meta['nu']} | Gc = {el_meta['Gc']} | κ = {el_meta['K_el']}")

    # ── Live Surrogate Inference ─────────────────────────────────────────────
    t0 = time.perf_counter()
    mu_4, ci_4 = predict_fno_4field(fno_bundle, P_mpa, C_rate, el_id, Gc_iface, tau, n_mc=16, compute_uq=compute_uq)
    fno_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    (mu_c, ci_c), taus = predict_deeponet_curves(don_bundle, P_mpa, C_rate, el_id, Gc_iface, n_pts=40)
    don_ms = (time.perf_counter() - t1) * 1000.0

    sp_diag = compute_spatial_diagnostics(mu_4, fno_bundle["in_nmc_grid"], fno_bundle["sdf_iface_grid"], C_rate)
    ec_diag = compute_electrochem_diagnostics(mu_c, ci_c, taus)

    # ── Status Badge Strip ───────────────────────────────────────────────────
    if ec_diag["crack_end"] < 0.5:
        badge_html = '<span class="status-badge badge-safe">● SAFE MECHANICAL REGIME (Crack &lt; 0.5%)</span>'
    elif ec_diag["crack_end"] < 2.0:
        badge_html = '<span class="status-badge badge-warn">▲ MODERATE INTERFACIAL DAMAGE (0.5–2.0%)</span>'
    else:
        badge_html = '<span class="status-badge badge-crit">✖ CRITICAL FRACTURE RISK (Crack ≥ 2.0%)</span>'

    if P_mpa > 40.0:
        badge_html += '<span class="status-badge badge-ood">⚡ NEAR-BOUNDARY EXTRAPOLATION (OOD &gt; 40 MPa)</span>'

    st.markdown(badge_html, unsafe_allow_html=True)

    # ── Executive KPI Strip ──────────────────────────────────────────────────
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("End Voltage V", f"{ec_diag['v_end']:.3f} V", f"±{ec_diag['v_ci_end']*1e3:.1f} mV (95% CI)")
    k2.metric("Specific Capacity", f"{ec_diag['cap_end']:.1f} mAh/g", f"E = {ec_diag['energy_wh_kg']:.0f} Wh/kg")
    k3.metric(f"Nodal Fracture (τ={tau:.2f})", f"{sp_diag['total_crack_pct']:.2f}%", f"End τ=1: {ec_diag['crack_end']:.2f}% | Iface: {sp_diag['iface_debond_pct']:.1f}%")
    k4.metric("P99 Von Mises", f"{sp_diag['vm_p99']:.0f} MPa", f"SCF = {sp_diag['scf']:.2f}×")
    k5.metric("Li Spread Δx_Li", f"{sp_diag['xli_delta']:.3f}", f"Mean x_Li = {sp_diag['xli_mean']:.3f}")
    k6.metric("Ohmic Drop ΔΦ_el", f"{sp_diag['phi_drop_mV']:.2f} mV", f"FNO {fno_ms:.0f} ms | DON {don_ms:.1f} ms")

    # ── 6 Clean Engineering Tabs (Dedicated 3D Explorer Tab) ─────────────────
    tab1, tab_3d, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "🗺️ 4-Field 2D Maps",
            "🧊 3D Surface Explorer",
            "📈 Electrochemistry & Energy",
            "🎯 Inverse Design & Optimizer",
            "📊 Fair Benchmarks & UQ",
            "📐 Physics & Honest Limits",
        ]
    )

    with tab1:
        fig_4 = build_interactive_4field_figure(
            mu_4,
            fno_bundle["particles"],
            theme=theme,
            ci95=ci_4,
            hotspot_xy=(sp_diag["x_star_um"], sp_diag["y_star_um"]),
            linecut_y_um=linecut_y,
        )
        st.plotly_chart(fig_4, use_container_width=True)

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Peak Stress Hotspot (x*, y*)", f"({sp_diag['x_star_um']:.1f}, {sp_diag['y_star_um']:.1f}) μm", f"Max = {sp_diag['vm_max']:.0f} MPa")
        d2.metric("Interface Debonding (|sdf|≤1.6μm)", f"{sp_diag['iface_debond_pct']:.2f}%", "NMC811 / SE boundary")
        d3.metric("Bulk SE Cracking", f"{sp_diag['bulk_se_crack_pct']:.2f}%", "Matrix outside interface")
        d4.metric("Eff. Electrolyte Resistance", f"{sp_diag['r_eff_ohm_cm2']:.2f} Ω·cm²", f"ΔΦ_el / j_app @ {C_rate:.2f}C")

        if show_linecut and linecut_y is not None:
            st.markdown(f"#### 📏 1D COMSOL Line-Cut Profiler (`y = {linecut_y:.1f} μm`, shaded = NMC811 particles)")
            st.plotly_chart(build_interactive_linecut(mu_4, linecut_y, fno_bundle["in_nmc_grid"]), use_container_width=True)

    with tab_3d:
        st.caption("Drag to rotate 360°, scroll to zoom, and double-click to reset view. Domain spans x ∈ [-10, 40] μm (Separator + 12-Particle Cathode).")
        c3d_1, c3d_2 = st.columns([2, 1])
        f3d_idx = c3d_1.radio(
            "Select Physical Field",
            [0, 1, 2, 3],
            format_func=lambda i: ["Von Mises Stress σ_vM (MPa)", "Phase-Field Fracture ξ", "Li Fraction x_Li", "Electrolyte Potential Φ_el (mV)"][i],
            horizontal=True,
        )
        cam_view = c3d_2.radio("Camera Angle", ["Isometric", "Top-Down", "Side Profile"], horizontal=True)
        st.plotly_chart(build_interactive_3d_surface(mu_4, f3d_idx, theme, camera_view=cam_view), use_container_width=True)

    with tab2:
        c_opt1, c_opt2, c_opt3 = st.columns([1, 1, 1])
        compare_el = c_opt1.checkbox("Compare LPSC vs. LLZO", value=True)
        sweep_gc = c_opt2.checkbox("Overlay Toughness Sweep (Gc = 0.35 & 1.75)", value=False)
        c_opt3.download_button(
            "⬇️ Download Charge Curve CSV",
            data=ec_diag["csv_text"],
            file_name=f"assb_v43_{el_short}_P{P_mpa:.0f}_C{C_rate:.2f}_Gc{Gc_iface:.2f}.csv",
            mime="text/csv",
            use_container_width=True,
        )

        fig_c, _, _, _ = build_interactive_charge_curves(
            don_bundle, P_mpa, C_rate, el_id, el_short, Gc_iface, compare_el, sweep_gc
        )
        st.plotly_chart(fig_c, use_container_width=True)

        e1, e2, e3 = st.columns(3)
        e1.metric("Charging Specific Energy", f"{ec_diag['energy_wh_kg']:.1f} Wh/kg_NMC", "Numerical integral ∫ V dQ")
        e2.metric("Average Charging Voltage", f"{ec_diag['v_avg']:.3f} V", "E_spec / Q_end")
        e3.metric("Ensemble Inference Time", f"{don_ms:.2f} ms", "5-member pure-NumPy batch")

    with tab3:
        st.subheader("🎯 Safe Operating Window Optimizer (LPSC vs. LLZO)")
        max_crack = st.slider("Maximum Allowable End-of-Charge Fracture (%)", 0.1, 3.0, 0.5, 0.1)
        opt_res = run_safe_window_optimizer(don_bundle, C_rate, Gc_iface, max_crack)

        oc1, oc2 = st.columns(2)
        for col_box, ename in ((oc1, "LPSC"), (oc2, "LLZO")):
            r = opt_res[ename]
            with col_box:
                if r["feasible"]:
                    st.success(
                        f"**{ename} — Feasible ({r['safe_frac_pct']:.0f}% of 0–40 MPa window safe)**\n\n"
                        f"- Minimum Safe Pressure **$P_{{\\min}}$**: **`{r['P_min']:.1f} MPa`**\n"
                        f"- Optimal Pressure **$P^*$** (max capacity): **`{r['P_opt']:.1f} MPa`** → "
                        f"**`{r['cap_opt']:.1f} mAh/g`**, Crack **`{r['crack_opt']:.2f}%`**, V = `{r['V_opt']:.3f} V`"
                    )
                else:
                    st.warning(
                        f"**{ename} — No pressure in 0–40 MPa achieves Crack ≤ {max_crack:.1f}%**\n\n"
                        f"- Lowest fracture occurs at **`{r['P_opt']:.1f} MPa`** "
                        f"(Crack **`{r['crack_opt']:.2f}%`**, Capacity **`{r['cap_opt']:.1f} mAh/g`**). "
                        f"Increase $G_{{c,\\text{{iface}}}}$ or lower C-rate."
                    )

        fig_map, map_ms = build_interactive_design_map(don_bundle, C_rate, el_id, el_short, P_mpa, Gc_iface, theme)
        st.plotly_chart(fig_map, use_container_width=True)
        st.caption(f"676 coupled `(P, Gc)` operating points evaluated live in **{map_ms:.1f} ms** on CPU.")

    with tab4:
        if summary:
            st.plotly_chart(build_benchmark_bar_chart(summary), use_container_width=True)
            fm = summary["fno_metrics"]
            if "pod_ard24_rel_l2_pct" in fm["xi"]:
                st.info(
                    "**Honest Benchmark Takeaway (Exact Matched `120 / 20 / 20` Split, `17 In-Dist + 3 OOD 45 MPa`)**:\n"
                    "- On **nonlinear localized phase-field fracture (`ξ`)**, `2D FNO` clearly beats tuned `POD(24)+ARD-GPR` "
                    f"(`{fm['xi']['fno_rel_l2_pct']:.2f}%` vs `{fm['xi']['pod_ard24_rel_l2_pct']:.2f}%` global / "
                    f"`{fm['xi']['pod_strat24_rel_l2_pct']:.2f}%` per-electrolyte, and **~20% lower error at OOD 45 MPa**: "
                    f"`{fm['xi']['fno_ood45_rel_l2_pct']:.2f}%` vs `{fm['xi']['pod_strat24_ood45_pct']:.2f}%`).\n"
                    "- On **smooth fields (`x_Li`, `Φ_el`) and stress (`σ_vM`)** over this fixed 12-particle geometry, "
                    f"24 linear POD modes capture `99.66%–100%` of variance, so `POD(24)+ARD-GPR` achieves lower error "
                    f"(`x_Li`: `{fm['x_Li']['pod_ard24_rel_l2_pct']:.2f}%`, `Φ_el`: `{fm['Phi_el_mV']['pod_ard24_rel_l2_pct']:.2f}%`, "
                    f"`σ_vM`: `{fm['vm_MPa']['pod_ard24_rel_l2_pct']:.2f}%` global / `{fm['vm_MPa']['pod_strat24_rel_l2_pct']:.2f}%` per-electrolyte vs `{fm['vm_MPa']['fno_rel_l2_pct']:.2f}%`), "
                    "but POD cannot generalize to unseen microstructures."
                )

            dm = summary["deeponet_metrics"]
            st.markdown("#### 5-Member Parametric DeepONet Ensemble (`v4.3` Test Metrics & Pointwise Conformal UQ)")
            rows = [
                {
                    "Output": name,
                    "MAE (All)": f"{m['mae']:.4f}",
                    "R²": f"{m['r2']:.4f}",
                    "In-Dist MAE": f"{m['in_dist_mae']:.4f}",
                    "OOD 45 MPa MAE (n=3)": f"{m['ood45_mae']:.4f}",
                    "Conformal Cov95": f"{m['conformal_cov95_pct']:.1f}%",
                    "MPIW (95% Width)": f"{m['mpiw']:.4f}",
                    "q95 Scale": f"{m['q95']:.3f}",
                }
                for name, m in dm.items()
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)

    with tab5:
        st.markdown(
            r"""
            ### Coupled Electro-Chemo-Mechanical Governing Equations
            *Adapted from Taghikhani, Huber, Weddle, Asle Zaeem, Berger, & Kee, J. Mech. Phys. Solids 198 (2025) 106060.*
            1. **Mechanical Equilibrium (`Eqs. 27–30`, `Sec. 2.6.2`)**: $\nabla \cdot \boldsymbol{\sigma} = \mathbf{0}$ under 2D plane strain ($\varepsilon^{\text{chem}}_{zz}=0$) with smooth Amor volumetric–deviatoric energy split and degradation $g(\xi)=(1-\xi)^2+k_{\text{res}}$.
            2. **AT-1 Phase-Field Fracture (`Eqs. 31–37`)**: Irreversible crack evolution driven by tension/shear history field $\mathcal{H}=\max(\mathcal{H},\psi^+)$ with $\frac{15}{8\sqrt{2}}$ dissipation calibration factor.
            3. **Stress-Assisted Li Diffusion (`Eq. 24`, `Fig. A.1`)**: Concentration-dependent $D(x_{\text{Li}})$ coupled with in-plane stress drift $x_{\text{Li}}(1-x_{\text{Li}})\frac{\beta_{\text{iso}}}{RT}\nabla\sigma_{\text{ip}}$ (where $\sigma_{\text{ip}}=\sigma_{xx}+\sigma_{yy}$) and crack-degraded diffusivity.
            4. **Electrolyte Potential & Butler–Volmer Kinetics (`Eqs. 38–40`)**: $\nabla\cdot(g(\xi)K_{\text{el},0}\nabla\Phi_{\text{el}})=0$ with nonlinear Butler–Volmer flux $\eta = \Phi_{\text{ed}} - \Phi_{\text{el}} - E_{\text{eq}}(x_{\text{Li}}) - \frac{\beta_{\text{iso}}\sigma_{\text{ip}}}{F}$.

            ### Transparent Scientific & Modeling Limitations
            - **Fixed Idealized Microstructure**: 12 polydisperse circular NMC811 particles (`9,701` linear CG1 cells, 0% porosity vs. 15% SEM porosity in the 3.5M-DOF COMSOL reference). The surrogates generalize across `(P, C, Gc, electrolyte, τ)`, **not** to unseen microstructures.
            - **Numerical Phase-Field Width & Mesh Ratio**: $\ell_0^{\text{num}} = 1.0\,\mu\text{m}$ (10× the `0.1 μm` paper value), which lowers AT-1 nucleation strength by $\sim 3.2\times$ ($\sigma_c \propto 1/\sqrt{L_0}$); interface element size is $h = 0.6\,\mu\text{m}$ ($h/\ell_0 = 0.6$, coarser than $h \le 0.5\ell_0$).
            - **Theoretical 1C Definition & Solver Calibration**: $I_{1\text{C}}$ is defined from full theoretical NMC811 capacity (`275 mAh/g`) rather than practical `~186–200 mAh/g` (~38–48% higher current per nominal C-rate). Residual floors (`k_res = 1e-2`, `D_min = 0.05 D`), a two-cell `DG0` interfacial `Gc` band, and stability clamps (`[-8, 8]` BV exponent, `0.5` relaxation on $\Phi_{\text{el}}$, `x_Li` clip `[0.22, 1.0]`) are used. The surrogate is validated against this `FEniCSx` solver only, not quantitatively calibrated to Figs. 7–10 (`~160` vs. `~186 mAh/g` at `0.1C, 40 MPa`).
            - **Staggered Coupling & Uniform $\Phi_{\text{ed}}$**: Sequential electrochemistry/diffusion (`4` implicit iterations) + mechanics/fracture (`2` iterations) with spatially uniform electrode potential solved via bisection.
            - **Conformal UQ, OOD & First-Charge Scope**: `Cov95` represents pointwise marginal coverage calibrated on `N_cal = 20` trajectories; `OOD 45 MPa` (`n = 3`) tests near-boundary extrapolation (`+12.5%` beyond `40 MPa`); galvanostatic first charge to `4.20 V` only (no cyclic fatigue).
            """
        )


if __name__ == "__main__":
    main()
