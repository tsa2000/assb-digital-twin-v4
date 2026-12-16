"""
ASSB Chemo-Mechanical Digital Twin v4.3 — Interactive 4-Field SciML Surrogate
Grounded in Taghikhani et al. (2025), J. Mech. Phys. Solids 198, 106060.
Pure-NumPy inference engine for 4-Channel 2D FNO + 5-Member ScalarDeepONet Ensemble
with Split Conformal UQ and authentic COMSOL colormaps.
"""

import json
import pickle
import time
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
import numpy as np
import streamlit as st

# ── Page Configuration ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="ASSB Digital Twin v4.3 | 4-Field Chemo-Mechanical Surrogate",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Authentic COMSOL Colormaps (Taghikhani et al., JMPS 2025 Figs. 8–10, A.2) ─
COMSOL_RAINBOW_LIGHT = LinearSegmentedColormap.from_list(
    "comsol_rainbow_light",
    [
        (0.00, "#1d2f8f"),  # deep royal blue (COMSOL 0.0)
        (0.20, "#2b7de9"),  # vivid blue
        (0.38, "#5fc7d8"),  # cyan
        (0.52, "#d8ead2"),  # light silver-mint transition (Fig. A.2)
        (0.68, "#f7c948"),  # warm yellow-amber
        (0.84, "#e85d24"),  # vivid orange-red
        (1.00, "#8f0e14"),  # deep crimson (COMSOL 1.0)
    ],
    N=256,
)

COMSOL_STRESS_WAVE = LinearSegmentedColormap.from_list(
    "comsol_stress_wave",
    [
        (0.00, "#153678"),
        (0.22, "#3581d8"),
        (0.45, "#a6d8f5"),
        (0.58, "#f5f5f0"),
        (0.74, "#f5a631"),
        (0.88, "#d9381e"),
        (1.00, "#7a0912"),
    ],
    N=256,
)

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


# ── Pure-NumPy Exact Flax Inference Helpers ──────────────────────────────────
def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _gelu_approx(x: np.ndarray) -> np.ndarray:
    # Exact match to flax.linen.gelu (approximate=True default)
    c = np.sqrt(2.0 / np.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * (x ** 3))))


def _dense(x: np.ndarray, layer: dict) -> np.ndarray:
    return x @ layer["kernel"] + layer["bias"]


def _spectral_conv2d(x: np.ndarray, layer: dict, modes1: int, modes2: int) -> np.ndarray:
    # x: (B, H, W, C)
    B, H, W, C = x.shape
    w1 = layer["w1_r"] + 1j * layer["w1_i"]  # (C, O, m1, m2)
    w2 = layer["w2_r"] + 1j * layer["w2_i"]
    out_c = w1.shape[1]
    x_ft = np.fft.rfft2(x, axes=(1, 2))
    out_ft = np.zeros((B, H, W // 2 + 1, out_c), dtype=np.complex64)
    out_ft[:, :modes1, :modes2, :] = np.einsum(
        "bxyc,coxy->bxyo", x_ft[:, :modes1, :modes2, :], w1
    )
    out_ft[:, -modes1:, :modes2, :] = np.einsum(
        "bxyc,coxy->bxyo", x_ft[:, -modes1:, :modes2, :], w2
    )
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
    n_mc: int = 12,
    compute_uq: bool = False,
):
    """Run exact 4-Channel 2D FNO inference in pure NumPy."""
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
    )[None, ...]  # (1, NX, NY, 8)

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


def predict_deeponet_curves(
    don_bundle: dict,
    P_mpa: float,
    C_rate: float,
    el_id: float,
    Gc_iface: float,
    n_pts: int = 40,
):
    """Run exact 5-Member ScalarDeepONet Ensemble + Split Conformal 95% CI in pure NumPy."""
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


# ── Artifact Loader ──────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading v4.3 surrogate weights...")
def load_bundles():
    base_dirs = [Path(__file__).parent, Path(__file__).parent / "models", Path(".")]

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


# ── Plotting Functions ───────────────────────────────────────────────────────
def plot_4field_grid(mu: np.ndarray, particles: list, theme: str, ci95: np.ndarray | None = None, title_suffix: str = ""):
    titles = [
        r"von Mises Stress $\sigma_{\mathrm{vm}}$ (MPa)",
        r"AT-1 Phase-Field Damage $\xi$ (-)",
        r"Li Intercalation Fraction $x_{\mathrm{Li}}$ (-)",
        r"Electrolyte Potential $\Phi_{\mathrm{el}}$ (mV)",
    ]
    if theme == "COMSOL Style (Taghikhani 2025)":
        cmaps = [COMSOL_STRESS_WAVE, COMSOL_RAINBOW_LIGHT, COMSOL_RAINBOW_LIGHT, "RdBu_r"]
        edge_cols = ["#1e293b", "#ffffff", "#1e293b", "#1e293b"]
    else:
        cmaps = ["turbo", "inferno", "viridis", "RdBu_r"]
        edge_cols = ["#ffffff", "#ffffff", "#ffffff", "#1e293b"]

    nrows = 2 if ci95 is None else 4
    fig_h = 8.4 if ci95 is None else 15.2
    fig, axes = plt.subplots(nrows, 2, figsize=(13.0, fig_h), dpi=180)
    axes_flat = axes.ravel()

    fixed_bounds = [
        (0.0, max(120.0, float(np.percentile(mu[..., 0], 99.5)))),
        (0.0, 1.0),
        (0.25, 0.98),
        (0.0, max(1.0, float(np.percentile(mu[..., 3], 99.5)))),
    ]

    for c in range(4):
        ax = axes_flat[c]
        vmin, vmax = fixed_bounds[c]
        im = ax.imshow(
            mu[..., c].T,
            origin="lower",
            extent=[-10.0, 40.0, 0.0, 40.0],
            cmap=cmaps[c],
            vmin=vmin,
            vmax=vmax,
            aspect="equal",
            interpolation="bicubic",
        )
        ax.axvline(0.0, color="#ffffff", ls="--", lw=1.0, alpha=0.8)
        for p in particles:
            ax.add_patch(
                Circle(
                    (p["cx"] * 40.0, p["cy"] * 40.0),
                    p["R"] * 40.0,
                    fill=False,
                    ec=edge_cols[c],
                    lw=0.75,
                    alpha=0.8,
                )
            )
        ax.set_title(titles[c], fontsize=11.5, fontweight="bold", pad=6)
        ax.set_xlabel(r"$x\ (\mu\mathrm{m})$  [Separator: $-10\text{ to }0$ | Cathode: $0\text{ to }40$]", fontsize=9)
        ax.set_ylabel(r"$y\ (\mu\mathrm{m})$", fontsize=9)
        cb = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.025)
        cb.ax.tick_params(labelsize=8.5)

    if ci95 is not None:
        uq_titles = [
            r"95% Conformal Half-Width: $\sigma_{\mathrm{vm}}$ (MPa)",
            r"95% Conformal Half-Width: Damage $\xi$ (-)",
            r"95% Conformal Half-Width: $x_{\mathrm{Li}}$ (-)",
            r"95% Conformal Half-Width: $\Phi_{\mathrm{el}}$ (mV)",
        ]
        for c in range(4):
            ax = axes_flat[4 + c]
            im = ax.imshow(
                ci95[..., c].T,
                origin="lower",
                extent=[-10.0, 40.0, 0.0, 40.0],
                cmap="magma",
                aspect="equal",
                interpolation="bilinear",
            )
            ax.axvline(0.0, color="#ffffff", ls="--", lw=0.9, alpha=0.75)
            for p in particles:
                ax.add_patch(
                    Circle((p["cx"] * 40.0, p["cy"] * 40.0), p["R"] * 40.0, fill=False, ec="#ffffff", lw=0.65, alpha=0.7)
                )
            ax.set_title(uq_titles[c], fontsize=10.5, fontweight="bold", pad=6)
            ax.set_xlabel(r"$x\ (\mu\mathrm{m})$", fontsize=9)
            ax.set_ylabel(r"$y\ (\mu\mathrm{m})$", fontsize=9)
            fig.colorbar(im, ax=ax, fraction=0.042, pad=0.025)

    fig.suptitle(f"Coupled 4-Field Microstructure Response — {title_suffix}", fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    return fig


def plot_charge_curves(don_bundle, P_mpa, C_rate, el_id, el_short, Gc_iface, compare_el: bool, sweep_gc: bool):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=170)

    def add_curve(P, C, e_id, gc, label, color, ls="-", alpha_band=0.16):
        (mu, ci), _ = predict_deeponet_curves(don_bundle, P, C, e_id, gc, n_pts=40)
        cap = mu[:, 2]
        V, V_ci = mu[:, 0], ci[:, 0]
        cr, cr_ci = mu[:, 1], ci[:, 1]
        axes[0].plot(cap, V, ls=ls, color=color, lw=2.3, label=label)
        axes[0].fill_between(cap, V - V_ci, V + V_ci, color=color, alpha=alpha_band)
        axes[1].plot(cap, cr, ls=ls, color=color, lw=2.3, label=label)
        axes[1].fill_between(cap, np.maximum(0.0, cr - cr_ci), cr + cr_ci, color=color, alpha=alpha_band)
        return mu, ci

    mu_main, ci_main = add_curve(
        P_mpa, C_rate, el_id, Gc_iface,
        f"{el_short} (P={P_mpa:.1f} MPa, {C_rate:.2f}C, Gc={Gc_iface:.2f})",
        "#2563eb",
    )

    if compare_el:
        other_id = 1.0 - el_id
        other_name = "LLZO" if el_id == 0.0 else "LPSC"
        add_curve(
            P_mpa, C_rate, other_id, Gc_iface,
            f"{other_name} (same P, C, Gc)",
            "#dc2626", ls="--", alpha_band=0.12,
        )

    if sweep_gc:
        for gc_v, col in [(0.25, "#d97706"), (1.00, "#64748b"), (2.00, "#059669")]:
            if abs(gc_v - Gc_iface) > 0.08:
                add_curve(P_mpa, C_rate, el_id, gc_v, f"{el_short} Gc={gc_v:.2f} J/m²", col, ls=":", alpha_band=0.07)

    axes[0].axhline(4.20, color="#64748b", ls=":", lw=1.0, alpha=0.7, label="Cutoff 4.20 V")
    axes[0].set_xlabel("Specific Capacity (mAh/g)", fontsize=10.5)
    axes[0].set_ylabel("Cell Voltage vs. Li⁺/Li (V)", fontsize=10.5)
    axes[0].set_title("Charge Voltage–Capacity Curve (±95% Conformal CI)", fontsize=11.5, fontweight="bold")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8.5, loc="upper left")

    axes[1].set_xlabel("Specific Capacity (mAh/g)", fontsize=10.5)
    axes[1].set_ylabel("Damaged Area Fraction (%)", fontsize=10.5)
    axes[1].set_title("Interfacial & Cathode Fracture Evolution (±95% CI)", fontsize=11.5, fontweight="bold")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8.5, loc="upper left")

    fig.tight_layout()
    return fig, mu_main, ci_main


def plot_design_heatmap(don_bundle, C_rate, el_id, el_short, cur_P, cur_Gc, theme):
    Ps = np.linspace(0.0, 45.0, 26, dtype=np.float32)
    Gcs = np.linspace(0.25, 2.00, 26, dtype=np.float32)
    PP, GG = np.meshgrid(Ps, Gcs, indexing="ij")
    X_grid = np.column_stack(
        [
            PP.ravel() / 45.0,
            np.full(PP.size, C_rate / 0.50),
            np.full(PP.size, el_id),
            GG.ravel() / 2.0,
            np.ones(PP.size),
        ]
    ).astype(np.float32)
    mu, _ = _predict_deeponet_batch(don_bundle, X_grid)
    cap_map = mu[:, 2].reshape(PP.shape)
    cr_map = mu[:, 1].reshape(PP.shape)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.7), dpi=170)
    cm_cap = "viridis"
    cm_cr = COMSOL_RAINBOW_LIGHT if theme == "COMSOL Style (Taghikhani 2025)" else "inferno"

    im0 = axes[0].contourf(PP, GG, cap_map, levels=20, cmap=cm_cap)
    axes[0].axvline(40.0, color="w", ls="--", lw=1.1, alpha=0.85, label="40 MPa train bound")
    axes[0].scatter([cur_P], [cur_Gc], color="#ef4444", edgecolor="w", s=90, zorder=5, label="Current design")
    axes[0].set_title(f"{el_short} @ {C_rate:.2f}C — End-of-Charge Capacity (mAh/g)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("External Stack Pressure P (MPa)")
    axes[0].set_ylabel(r"Interfacial Toughness $\mathscr{G}_{c,\mathrm{iface}}$ (J/m²)")
    axes[0].legend(fontsize=8.5, loc="lower right")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.03)

    im1 = axes[1].contourf(PP, GG, cr_map, levels=20, cmap=cm_cr)
    axes[1].axvline(40.0, color="w", ls="--", lw=1.1, alpha=0.85)
    axes[1].scatter([cur_P], [cur_Gc], color="#22c55e", edgecolor="k", s=90, zorder=5)
    axes[1].set_title(f"{el_short} @ {C_rate:.2f}C — Final Damaged Area (%)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("External Stack Pressure P (MPa)")
    axes[1].set_ylabel(r"Interfacial Toughness $\mathscr{G}_{c,\mathrm{iface}}$ (J/m²)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.03)

    fig.tight_layout()
    return fig


# ── Main App ─────────────────────────────────────────────────────────────────
def main():
    fno_bundle, don_bundle, summary = load_bundles()

    st.title("🔋 All-Solid-State Battery Chemo-Mechanical Digital Twin (`v4.3`)")
    st.caption(
        "Real-time 4-field coupled SciML surrogate (`von Mises σ_vm`, `AT-1 damage ξ`, `Li x_Li`, `Φ_el`) "
        "trained on 160 `FEniCSx` trajectories grounded in **Taghikhani et al. (2025), *J. Mech. Phys. Solids* 198, 106060**."
    )

    if fno_bundle is None or don_bundle is None:
        st.error(
            "Model weight bundles (`v4_fno_bundle.pkl` and `v4_deeponet_bundle.pkl`) were not found. "
            "Place them in the app directory or inside `./models/`."
        )
        st.stop()

    # ── Sidebar Controls ─────────────────────────────────────────────────────
    with st.sidebar:
        st.header("Operating & Material Parameters")
        el_label = st.selectbox("Solid Electrolyte", list(ELECTROLYTE_INFO.keys()), index=0)
        el_meta = ELECTROLYTE_INFO[el_label]
        el_id = el_meta["id"]
        el_short = el_meta["short"]

        P_mpa = st.slider("External Stack Pressure P (MPa)", 0.0, 45.0, 20.0, step=0.5)
        if P_mpa > 40.0:
            st.warning("Extrapolation regime (P > 40 MPa): outside the 0–40 MPa training hull.")

        C_rate = st.slider("Charging C-Rate (C)", 0.05, 0.50, 0.10, step=0.01)
        Gc_iface = st.slider("Interfacial Toughness Gc_iface (J/m²)", 0.25, 2.00, 1.00, step=0.05)
        tau = st.slider("Normalized Charge Progress τ", 0.25, 1.00, 1.00, step=0.05)

        st.divider()
        st.header("Visualization & UQ")
        cmap_theme = st.radio(
            "2D Colormap Style",
            ["COMSOL Style (Taghikhani 2025)", "Perceptually Uniform (Scientific)"],
            index=0,
        )
        show_uq_maps = st.checkbox("Show 4-Field Conformal 95% CI Maps (MC-Dropout)", value=False)
        n_mc = st.slider("MC Passes (if UQ maps enabled)", 8, 32, 16, step=4) if show_uq_maps else 12

        st.divider()
        st.markdown(
            f"**Selected Electrolyte ({el_short})**\n"
            f"- Young's Modulus: `{el_meta['E']}`\n"
            f"- Poisson's Ratio: `{el_meta['nu']}`\n"
            f"- Bulk Toughness: `{el_meta['Gc']}`\n"
            f"- Ionic Conductivity: `{el_meta['K_el']}`"
        )

    # ── Run Inference ────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    mu_4f, ci_4f = predict_fno_4field(
        fno_bundle, P_mpa, C_rate, el_id, Gc_iface, tau, n_mc=n_mc, compute_uq=show_uq_maps
    )
    (mu_sc, ci_sc), taus_sc = predict_deeponet_curves(don_bundle, P_mpa, C_rate, el_id, Gc_iface, n_pts=40)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Interpolate scalar metrics at current tau
    V_now = float(np.interp(tau, taus_sc, mu_sc[:, 0]))
    V_ci_now = float(np.interp(tau, taus_sc, ci_sc[:, 0]))
    cr_now = float(np.interp(tau, taus_sc, mu_sc[:, 1]))
    cr_ci_now = float(np.interp(tau, taus_sc, ci_sc[:, 1]))
    cap_now = float(np.interp(tau, taus_sc, mu_sc[:, 2]))
    cap_ci_now = float(np.interp(tau, taus_sc, ci_sc[:, 2]))

    # ── Top KPI Strip ────────────────────────────────────────────────────────
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Cell Voltage", f"{V_now:.3f} V", f"±{V_ci_now*1e3:.1f} mV (95% CI)", delta_color="off")
    k2.metric("Specific Capacity", f"{cap_now:.1f} mAh/g", f"±{cap_ci_now:.1f} mAh/g", delta_color="off")
    k3.metric("Damaged Area", f"{cr_now:.2f}%", f"±{cr_ci_now:.2f}%", delta_color="off")
    k4.metric("Peak von Mises", f"{float(mu_4f[..., 0].max()):.1f} MPa")
    k5.metric("Peak ΔΦ_el", f"{float(mu_4f[..., 3].max()):.2f} mV")
    k6.metric("Surrogate Latency", f"{elapsed_ms:.0f} ms", "Pure-NumPy CPU", delta_color="off")

    # ── Tabs ─────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🔬 4-Field Microstructure",
            "📈 Voltage & Fracture Curves",
            "🗺️ Design-Space Map",
            "📊 v4.3 Verification & Limits",
        ]
    )

    with tab1:
        title_sfx = f"{el_short} | P={P_mpa:.1f} MPa | {C_rate:.2f}C | Gc={Gc_iface:.2f} J/m² | τ={tau:.2f}"
        fig_4f = plot_4field_grid(mu_4f, fno_bundle["particles"], cmap_theme, ci95=ci_4f, title_suffix=title_sfx)
        st.pyplot(fig_4f, use_container_width=True)
        buf = BytesIO()
        fig_4f.savefig(buf, format="png", dpi=240, bbox_inches="tight")
        plt.close(fig_4f)
        st.download_button(
            "Download 4-Field Figure (PNG)",
            data=buf.getvalue(),
            file_name=f"assb_v43_{el_short}_P{P_mpa:.0f}_C{C_rate:.2f}_Gc{Gc_iface:.2f}.png",
            mime="image/png",
        )

    with tab2:
        c_opt1, c_opt2 = st.columns(2)
        compare_el = c_opt1.checkbox("Overlay LPSC vs. LLZO Comparison (Taghikhani Fig. 11)", value=True)
        sweep_gc = c_opt2.checkbox("Overlay Coating Toughness Sweep (Taghikhani Fig. 12)", value=False)
        fig_vc, _, _ = plot_charge_curves(
            don_bundle, P_mpa, C_rate, el_id, el_short, Gc_iface, compare_el=compare_el, sweep_gc=sweep_gc
        )
        st.pyplot(fig_vc, use_container_width=True)
        plt.close(fig_vc)

    with tab3:
        st.markdown(
            "Instant **26 × 26 (676-point)** parametric sweep over external stack pressure $P$ and interfacial "
            "fracture toughness $\\mathscr{G}_{c,\\text{iface}}$ using the 5-member `ScalarDeepONet` ensemble."
        )
        t_hm = time.perf_counter()
        fig_hm = plot_design_heatmap(don_bundle, C_rate, el_id, el_short, P_mpa, Gc_iface, cmap_theme)
        st.pyplot(fig_hm, use_container_width=True)
        plt.close(fig_hm)
        st.caption(f"676 coupled trajectories evaluated in {(time.perf_counter() - t_hm)*1000:.1f} ms.")

    with tab4:
        st.subheader("Unseen Test Benchmarks — `v4.3` (120 Train / 20 Cal / 20 Test Sobol 4D Split)")
        if summary:
            st.markdown("**1. Spatial 4-Channel `2D FNO` vs. `POD (16 modes) + Matérn GPR` (20 Unseen Test Trajectories = 614,400 Pixels/Field)**")
            fno_rows = []
            for ch, m in summary["fno_metrics"].items():
                fno_rows.append(
                    {
                        "Field": ch,
                        "2D FNO Rel-L2 (%)": m["fno_rel_l2_pct"],
                        "2D FNO R²": m["fno_r2"],
                        "In-Dist (17) Rel-L2 (%)": m["fno_in_dist_rel_l2_pct"],
                        "OOD 45 MPa (3) Rel-L2 (%)": m["fno_ood45_rel_l2_pct"],
                        "POD+GPR Rel-L2 (%)": m["pod_rel_l2_pct"],
                        "Conformal Cov95 (%)": m["conformal_cov95_pct"],
                        "MPIW (95% Width)": m["mpiw"],
                    }
                )
            st.dataframe(fno_rows, use_container_width=True, hide_index=True)

            st.markdown("**2. 5-Member `ScalarDeepONet` Ensemble (20 Unseen Test Trajectories = 800 Curve Points)**")
            don_rows = []
            for sc, m in summary["deeponet_metrics"].items():
                don_rows.append(
                    {
                        "Quantity": sc,
                        "Overall MAE": m["mae"],
                        "Overall R²": m["r2"],
                        "In-Dist (17) MAE": m["in_dist_mae"],
                        "OOD 45 MPa (3) MAE": m["ood45_mae"],
                        "Conformal Cov95 (%)": m["conformal_cov95_pct"],
                        "MPIW (95% Width)": m["mpiw"],
                        "Conformal q95": m["q95"],
                    }
                )
            st.dataframe(don_rows, use_container_width=True, hide_index=True)

        st.subheader("Transparent Scope & Modeling Assumptions")
        st.info(
            "- **Governing Physics:** Implements Taghikhani et al. (2025) Eqs. (5)–(40), Table 1, Fig. A.1, and Sec. 2.6.2 "
            "(2D plane strain with $\\varepsilon^{\\text{ch}}_{zz} = 0$, AT-1 phase-field fracture with Eq. 37 correction, "
            "stress-assisted Li diffusion, electrolyte potential $\\Phi_{\\text{el}}$, and stress-coupled Butler–Volmer kinetics).\n"
            "- **Microstructure Generalization:** Trained on a fixed 12-particle polydisperse conformal microstructure (`9,701` FEM cells); "
            "generalizes across operating & material parameters $(P, C, \\mathscr{G}_{c,\\text{iface}}, \\text{electrolyte}, \\tau)$, not arbitrary new SEM geometries.\n"
            "- **Phase-Field Length Scale:** Uses numerical width $\\ell_0^{\\text{num}} = 1.0\\,\\mu\\text{m}$ (vs. $0.1\\,\\mu\\text{m}$ in COMSOL 3.5M-DOF reference) for Colab tractability.\n"
            "- **First-Charge Scope:** Captures first-cycle charging where Taghikhani et al. (Sec. 3.6, Fig. 13) show primary fracture occurs; cyclic fatigue degradation is not modeled.\n"
            "- **UQ Calibration:** Split Conformal Prediction (`N_cal = 20`) corrects raw 5-member ensemble under-dispersion (`q95 = 3.74–6.03`), achieving tight practical intervals (e.g., `±24.5 mV` on cell voltage)."
        )


if __name__ == "__main__":
    main()
