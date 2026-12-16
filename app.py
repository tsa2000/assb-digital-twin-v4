"""
ASSB Electro-Chemo-Mechanical Digital Twin v4.3 — Fully Interactive Plotly + Pure-NumPy Edition
Grounded in Taghikhani et al. (2025), J. Mech. Phys. Solids 198, 106060.
Features:
- Pure-NumPy exact 4-Channel 2D FNO + 5-Member ScalarDeepONet Ensemble (zero JAX/PyTorch)
- Interactive Plotly 2D/3D microstructure maps (hover tooltips, zoom/pan, COMSOL colorscales)
- Interactive Plotly Voltage–Capacity & Fracture curves with Split Conformal 95% CI
- Interactive Plotly 2D Design-Space Contour Explorer (676 coupled points in ~10 ms)
"""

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
    page_title="ASSB Digital Twin v4.3 | Interactive 4-Field Surrogate",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Authentic COMSOL Colorscales (Taghikhani et al., JMPS 2025 Figs. 8–10, A.2) ─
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


# ── Interactive Plotly Builders ──────────────────────────────────────────────
def _particle_outline_traces(particles: list, color: str = "rgba(255,255,255,0.8)"):
    """Build single combined scatter trace for all 12 NMC811 particle circles (fast vector rendering)."""
    th = np.linspace(0.0, 2.0 * np.pi, 48)
    xs, ys = [], []
    for p in particles:
        xs.extend((p["cx"] * 40.0 + p["R"] * 40.0 * np.cos(th)).tolist() + [None])
        ys.extend((p["cy"] * 40.0 + p["R"] * 40.0 * np.sin(th)).tolist() + [None])
    return go.Scatter(
        x=xs,
        y=ys,
        mode="lines",
        line=dict(color=color, width=1.2),
        hoverinfo="skip",
        showlegend=False,
    )


def build_interactive_4field_figure(
    mu: np.ndarray,
    particles: list,
    theme: str,
    ci95: np.ndarray | None = None,
    title_suffix: str = "",
):
    NX, NY = mu.shape[:2]
    x_um = np.linspace(-10.0, 40.0, NX)
    y_um = np.linspace(0.0, 40.0, NY)

    titles = [
        "von Mises Stress σ_vm (MPa)",
        "AT-1 Phase-Field Damage ξ (-)",
        "Li Intercalation x_Li (-)",
        "Electrolyte Potential Φ_el (mV)",
    ]
    units = ["MPa", "", "", "mV"]
    if theme == "COMSOL Style (Taghikhani 2025)":
        cscales = [COMSOL_STRESS_WAVE, COMSOL_RAINBOW_LIGHT, COMSOL_RAINBOW_LIGHT, "RdBu_r"]
        edge_cols = ["rgba(15,23,42,0.75)", "rgba(255,255,255,0.85)", "rgba(15,23,42,0.75)", "rgba(15,23,42,0.75)"]
    else:
        cscales = ["Turbo", "Inferno", "Viridis", "RdBu_r"]
        edge_cols = ["rgba(255,255,255,0.85)"] * 3 + ["rgba(15,23,42,0.75)"]

    bounds = [
        (0.0, max(120.0, float(np.percentile(mu[..., 0], 99.5)))),
        (0.0, 1.0),
        (0.25, 0.98),
        (0.0, max(1.0, float(np.percentile(mu[..., 3], 99.5)))),
    ]

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=titles,
        horizontal_spacing=0.11,
        vertical_spacing=0.13,
    )

    cb_positions = [(0.455, 0.78), (1.015, 0.78), (0.455, 0.22), (1.015, 0.22)]
    for c in range(4):
        r, col = (1, 1) if c == 0 else (1, 2) if c == 1 else (2, 1) if c == 2 else (2, 2)
        z = mu[..., c].T
        vmin, vmax = bounds[c]
        if ci95 is not None:
            cd = ci95[..., c].T
            htemp = (
                f"x = %{{x:.1f}} μm, y = %{{y:.1f}} μm<br>"
                f"<b>{titles[c]}</b>: %{{z:.3f}} {units[c]}<br>"
                f"95% CI Half-Width: ±%{{customdata:.3f}} {units[c]}<extra></extra>"
            )
        else:
            cd = None
            htemp = (
                f"x = %{{x:.1f}} μm, y = %{{y:.1f}} μm<br>"
                f"<b>{titles[c]}</b>: %{{z:.3f}} {units[c]}<extra></extra>"
            )

        fig.add_trace(
            go.Heatmap(
                x=x_um,
                y=y_um,
                z=z,
                customdata=cd,
                zsmooth="best",
                colorscale=cscales[c],
                zmin=vmin,
                zmax=vmax,
                hovertemplate=htemp,
                colorbar=dict(
                    x=cb_positions[c][0],
                    y=cb_positions[c][1],
                    len=0.40,
                    thickness=14,
                    title=dict(text=units[c], side="top", font=dict(size=10)),
                ),
            ),
            row=r,
            col=col,
        )
        fig.add_trace(_particle_outline_traces(particles, color=edge_cols[c]), row=r, col=col)
        # Separator/cathode interface line x = 0 um
        fig.add_trace(
            go.Scatter(
                x=[0.0, 0.0],
                y=[0.0, 40.0],
                mode="lines",
                line=dict(color="rgba(255,255,255,0.85)", width=1.2, dash="dash"),
                hoverinfo="skip",
                showlegend=False,
            ),
            row=r,
            col=col,
        )
        fig.update_xaxes(title_text="x (μm)  [Sep: −10..0 | Cathode: 0..40]", range=[-10, 40], row=r, col=col)
        fig.update_yaxes(title_text="y (μm)", range=[0, 40], scaleanchor=f"x{'' if c == 0 else c + 1}", scaleratio=1, row=r, col=col)

    fig.update_layout(
        title=dict(text=f"Interactive 4-Field Microstructure — {title_suffix}", x=0.5, font=dict(size=15)),
        height=760,
        margin=dict(l=55, r=60, t=70, b=50),
        hovermode="closest",
    )
    return fig


def build_interactive_3d_surface(mu: np.ndarray, field_idx: int, theme: str):
    titles = ["von Mises Stress (MPa)", "AT-1 Damage ξ (-)", "Li Intercalation x_Li (-)", "Electrolyte Potential Φ_el (mV)"]
    cscales = (
        [COMSOL_STRESS_WAVE, COMSOL_RAINBOW_LIGHT, COMSOL_RAINBOW_LIGHT, "RdBu_r"]
        if theme == "COMSOL Style (Taghikhani 2025)"
        else ["Turbo", "Inferno", "Viridis", "RdBu_r"]
    )
    NX, NY = mu.shape[:2]
    x_um = np.linspace(-10.0, 40.0, NX)
    y_um = np.linspace(0.0, 40.0, NY)
    fig = go.Figure(
        data=[
            go.Surface(
                x=x_um,
                y=y_um,
                z=mu[..., field_idx].T,
                colorscale=cscales[field_idx],
                colorbar=dict(title=titles[field_idx], thickness=16),
                hovertemplate="x=%{x:.1f} μm<br>y=%{y:.1f} μm<br>val=%{z:.3f}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=f"Interactive 3D Surface — {titles[field_idx]} (Drag to Rotate / Scroll to Zoom)",
        scene=dict(
            xaxis_title="x (μm)",
            yaxis_title="y (μm)",
            zaxis_title=titles[field_idx],
            aspectratio=dict(x=1.25, y=1.0, z=0.55),
        ),
        height=560,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig


def build_interactive_charge_curves(
    don_bundle, P_mpa, C_rate, el_id, el_short, Gc_iface, compare_el: bool, sweep_gc: bool
):
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Charge Voltage–Capacity Curve (±95% Conformal CI)",
            "Interfacial & Cathode Fracture Evolution (±95% CI)",
        ),
        horizontal_spacing=0.09,
    )

    def add_curve(P, C, e_id, gc, name, hex_col, fill_rgba, dash="solid"):
        (mu, ci), _ = predict_deeponet_curves(don_bundle, P, C, e_id, gc, n_pts=40)
        cap = mu[:, 2]
        V, V_ci = mu[:, 0], ci[:, 0]
        cr, cr_ci = mu[:, 1], ci[:, 1]

        # Voltage CI band
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([cap, cap[::-1]]),
                y=np.concatenate([V + V_ci, (V - V_ci)[::-1]]),
                fill="toself",
                fillcolor=fill_rgba,
                line=dict(color="rgba(0,0,0,0)"),
                hoverinfo="skip",
                showlegend=False,
                legendgroup=name,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=cap,
                y=V,
                customdata=V_ci * 1e3,
                mode="lines",
                name=name,
                legendgroup=name,
                line=dict(color=hex_col, width=2.8, dash=dash),
                hovertemplate=f"<b>{name}</b><br>Cap: %{{x:.1f}} mAh/g<br>Voltage: %{{y:.4f}} V (±%{{customdata:.1f}} mV)<extra></extra>",
            ),
            row=1,
            col=1,
        )

        # Fracture CI band
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([cap, cap[::-1]]),
                y=np.concatenate([cr + cr_ci, np.maximum(0.0, cr - cr_ci)[::-1]]),
                fill="toself",
                fillcolor=fill_rgba,
                line=dict(color="rgba(0,0,0,0)"),
                hoverinfo="skip",
                showlegend=False,
                legendgroup=name,
            ),
            row=1,
            col=2,
        )
        fig.add_trace(
            go.Scatter(
                x=cap,
                y=cr,
                customdata=cr_ci,
                mode="lines",
                name=name,
                legendgroup=name,
                showlegend=False,
                line=dict(color=hex_col, width=2.8, dash=dash),
                hovertemplate=f"<b>{name}</b><br>Cap: %{{x:.1f}} mAh/g<br>Damaged Area: %{{y:.2f}}% (±%{{customdata:.2f}}%)<extra></extra>",
            ),
            row=1,
            col=2,
        )
        return mu, ci

    mu_main, ci_main = add_curve(
        P_mpa, C_rate, el_id, Gc_iface,
        f"{el_short} (P={P_mpa:.1f} MPa, {C_rate:.2f}C, Gc={Gc_iface:.2f})",
        "#2563eb", "rgba(37,99,235,0.16)",
    )

    if compare_el:
        other_id = 1.0 - el_id
        other_name = "LLZO" if el_id == 0.0 else "LPSC"
        add_curve(
            P_mpa, C_rate, other_id, Gc_iface,
            f"{other_name} (same P, C, Gc)",
            "#dc2626", "rgba(220,38,38,0.14)", dash="dash",
        )

    if sweep_gc:
        for gc_v, col, rgba in [
            (0.25, "#d97706", "rgba(217,119,6,0.10)"),
            (1.00, "#64748b", "rgba(100,116,139,0.10)"),
            (2.00, "#059669", "rgba(5,150,105,0.10)"),
        ]:
            if abs(gc_v - Gc_iface) > 0.08:
                add_curve(P_mpa, C_rate, el_id, gc_v, f"{el_short} Gc={gc_v:.2f} J/m²", col, rgba, dash="dot")

    fig.add_hline(y=4.20, line_dash="dot", line_color="#64748b", annotation_text="Cutoff 4.20 V", row=1, col=1)
    fig.update_xaxes(title_text="Specific Capacity (mAh/g)", row=1, col=1)
    fig.update_yaxes(title_text="Cell Voltage vs. Li⁺/Li (V)", row=1, col=1)
    fig.update_xaxes(title_text="Specific Capacity (mAh/g)", row=1, col=2)
    fig.update_yaxes(title_text="Damaged Area Fraction (%)", row=1, col=2)
    fig.update_layout(
        height=470,
        hovermode="closest",
        legend=dict(orientation="h", yanchor="bottom", y=-0.26, xanchor="center", x=0.5),
        margin=dict(l=50, r=30, t=55, b=80),
    )
    return fig, mu_main, ci_main


def build_interactive_design_map(don_bundle, C_rate, el_id, el_short, cur_P, cur_Gc, theme):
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
    cap_map = mu[:, 2].reshape(PP.shape).T
    cr_map = mu[:, 1].reshape(PP.shape).T

    cm_cr = COMSOL_RAINBOW_LIGHT if theme == "COMSOL Style (Taghikhani 2025)" else "Inferno"

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"{el_short} @ {C_rate:.2f}C — End-of-Charge Capacity (mAh/g)",
            f"{el_short} @ {C_rate:.2f}C — Final Damaged Area (%)",
        ),
        horizontal_spacing=0.12,
    )

    fig.add_trace(
        go.Contour(
            x=Ps,
            y=Gcs,
            z=cap_map,
            colorscale="Viridis",
            contours=dict(coloring="heatmap", showlabels=True, labelfont=dict(size=10, color="white")),
            colorbar=dict(x=0.455, thickness=14, title="mAh/g"),
            hovertemplate="P = %{x:.1f} MPa<br>Gc = %{y:.2f} J/m²<br><b>Capacity</b>: %{z:.1f} mAh/g<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Contour(
            x=Ps,
            y=Gcs,
            z=cr_map,
            colorscale=cm_cr,
            contours=dict(coloring="heatmap", showlabels=True, labelfont=dict(size=10, color="white")),
            colorbar=dict(x=1.015, thickness=14, title="%"),
            hovertemplate="P = %{x:.1f} MPa<br>Gc = %{y:.2f} J/m²<br><b>Damaged Area</b>: %{z:.2f}%<extra></extra>",
        ),
        row=1,
        col=2,
    )

    for col in (1, 2):
        fig.add_vline(x=40.0, line_dash="dash", line_color="white", line_width=1.4, row=1, col=col)
        fig.add_trace(
            go.Scatter(
                x=[cur_P],
                y=[cur_Gc],
                mode="markers",
                marker=dict(size=12, color="#ef4444" if col == 1 else "#22c55e", line=dict(color="white", width=2)),
                name="Current Design",
                showlegend=(col == 1),
                hovertemplate=f"<b>Current Design</b><br>P={cur_P:.1f} MPa, Gc={cur_Gc:.2f} J/m²<extra></extra>",
            ),
            row=1,
            col=col,
        )
        fig.update_xaxes(title_text="External Stack Pressure P (MPa)", row=1, col=col)
        fig.update_yaxes(title_text="Interfacial Toughness Gc (J/m²)", row=1, col=col)

    fig.update_layout(height=490, margin=dict(l=50, r=55, t=55, b=55))
    return fig


def build_benchmark_bar_chart(summary: dict):
    fields = list(summary["fno_metrics"].keys())
    fno_vals = [summary["fno_metrics"][k]["fno_rel_l2_pct"] for k in fields]
    pod_vals = [summary["fno_metrics"][k]["pod_rel_l2_pct"] for k in fields]

    fig = go.Figure(
        data=[
            go.Bar(name="4-Ch 2D FNO v4.3", x=fields, y=fno_vals, marker_color="#2563eb", text=[f"{v:.2f}%" for v in fno_vals], textposition="outside"),
            go.Bar(name="POD(16) + Matérn GPR", x=fields, y=pod_vals, marker_color="#94a3b8", text=[f"{v:.1f}%" for v in pod_vals], textposition="outside"),
        ]
    )
    fig.update_layout(
        title="Unseen Test Error (20 Trajectories): 2D FNO v4.3 vs. POD+GPR (Lower is Better)",
        yaxis_title="Relative L2 Error (%)",
        barmode="group",
        height=380,
        margin=dict(l=50, r=20, t=55, b=40),
    )
    return fig


# ── Main App ─────────────────────────────────────────────────────────────────
def main():
    fno_bundle, don_bundle, summary = load_bundles()

    st.title("🔋 All-Solid-State Battery Chemo-Mechanical Digital Twin (`v4.3`)")
    st.caption(
        "Interactive 4-field coupled SciML surrogate (`von Mises σ_vm`, `AT-1 damage ξ`, `Li x_Li`, `Φ_el`) "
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
            "Colormap Style",
            ["COMSOL Style (Taghikhani 2025)", "Perceptually Uniform (Scientific)"],
            index=0,
        )
        show_uq_hover = st.checkbox("Compute Conformal 95% CI in Hover Tooltips (MC-Dropout)", value=False)
        n_mc = st.slider("MC Passes", 8, 24, 12, step=4) if show_uq_hover else 12

        st.divider()
        st.markdown(
            f"**Selected Electrolyte ({el_short})**\n"
            f"- Young's Modulus: `{el_meta['E']}`\n"
            f"- Poisson's Ratio: `{el_meta['nu']}`\n"
            f"- Bulk Toughness: `{el_meta['Gc']}`\n"
            f"- Ionic Conductivity: `{el_meta['K_el']}`"
        )

    # ── Run Pure-NumPy Inference ─────────────────────────────────────────────
    t0 = time.perf_counter()
    mu_4f, ci_4f = predict_fno_4field(
        fno_bundle, P_mpa, C_rate, el_id, Gc_iface, tau, n_mc=n_mc, compute_uq=show_uq_hover
    )
    (mu_sc, ci_sc), taus_sc = predict_deeponet_curves(don_bundle, P_mpa, C_rate, el_id, Gc_iface, n_pts=40)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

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

    # ── Interactive Tabs ─────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🔬 Interactive 4-Field Microstructure",
            "📈 Interactive Voltage & Fracture Curves",
            "🗺️ Interactive Design-Space Map",
            "📊 v4.3 Benchmarks & Limits",
        ]
    )

    with tab1:
        view_mode = st.radio("View Mode", ["2D Interactive 4-Field Grid", "3D Rotatable Surface Explorer"], horizontal=True)
        title_sfx = f"{el_short} | P={P_mpa:.1f} MPa | {C_rate:.2f}C | Gc={Gc_iface:.2f} J/m² | τ={tau:.2f}"
        if view_mode == "2D Interactive 4-Field Grid":
            fig_4f = build_interactive_4field_figure(
                mu_4f, fno_bundle["particles"], cmap_theme, ci95=ci_4f, title_suffix=title_sfx
            )
            st.plotly_chart(fig_4f, use_container_width=True)
        else:
            f_names = ["von Mises Stress (MPa)", "AT-1 Damage ξ (-)", "Li Intercalation x_Li (-)", "Electrolyte Potential Φ_el (mV)"]
            f_sel = st.selectbox("Select Field for 3D Interactive Surface", f_names, index=1)
            fig_3d = build_interactive_3d_surface(mu_4f, f_names.index(f_sel), cmap_theme)
            st.plotly_chart(fig_3d, use_container_width=True)

    with tab2:
        c_opt1, c_opt2 = st.columns(2)
        compare_el = c_opt1.checkbox("Overlay LPSC vs. LLZO Comparison (Taghikhani Fig. 11)", value=True)
        sweep_gc = c_opt2.checkbox("Overlay Coating Toughness Sweep (Taghikhani Fig. 12)", value=False)
        fig_vc, _, _ = build_interactive_charge_curves(
            don_bundle, P_mpa, C_rate, el_id, el_short, Gc_iface, compare_el=compare_el, sweep_gc=sweep_gc
        )
        st.plotly_chart(fig_vc, use_container_width=True)

    with tab3:
        st.markdown(
            "Hover anywhere across this **26 × 26 (676-point)** parametric sweep over external stack pressure $P$ and "
            "interfacial fracture toughness $\\mathscr{G}_{c,\\text{iface}}$ evaluated in milliseconds."
        )
        t_hm = time.perf_counter()
        fig_hm = build_interactive_design_map(don_bundle, C_rate, el_id, el_short, P_mpa, Gc_iface, cmap_theme)
        st.plotly_chart(fig_hm, use_container_width=True)
        st.caption(f"676 coupled trajectories evaluated in {(time.perf_counter() - t_hm)*1000:.1f} ms.")

    with tab4:
        st.subheader("Unseen Test Benchmarks — `v4.3` (120 Train / 20 Cal / 20 Test Sobol 4D Split)")
        if summary:
            st.plotly_chart(build_benchmark_bar_chart(summary), use_container_width=True)

            st.markdown("**1. Spatial 4-Channel `2D FNO` vs. `POD (16 modes) + Matérn GPR` (20 Unseen Test Trajectories = 614,400 Pixels/Field)**")
            fno_rows = [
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
                for ch, m in summary["fno_metrics"].items()
            ]
            st.dataframe(fno_rows, use_container_width=True, hide_index=True)

            st.markdown("**2. 5-Member `ScalarDeepONet` Ensemble (20 Unseen Test Trajectories = 800 Curve Points)**")
            don_rows = [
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
                for sc, m in summary["deeponet_metrics"].items()
            ]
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
            "- **UQ Calibration:** Split Conformal Prediction (`N_cal = 20`) corrects raw 5-member ensemble under-dispersion (`q95 = 3.74–6.03`), achieving tight practical intervals (`±24.5 mV` on cell voltage)."
        )


if __name__ == "__main__":
    main()
