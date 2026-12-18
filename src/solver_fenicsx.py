"""4-field staggered electro-chemo-mechanical FEniCSx solver (Taghikhani et al., 2025, Eqs. 5-40)."""

import time
import numpy as np
import ufl
from dolfinx import fem, mesh
from dolfinx.fem import petsc as fem_petsc
from petsc4py import PETSc

from .constants import (
    L_ref, F_const, R_gas, T_K, c_max_NMC, rho_NMC, x0_init, V_cutoff, beta_iso,
    E_NMC, nu_NMC, Gc_NMC, L0_tilde, k_res, eq37_factor,
    GC_SCALE, CAP_FACTOR, ELECTROLYTES,
    D_func, i0_func, Eeq_func, dEeq_dx,
)
from .mesh import build_12particle_mesh, build_grid_evaluator

def create_linear_problem(a_form, L_form, bcs, u_target=None, petsc_options=None):
    opts = petsc_options or {"ksp_type": "preonly", "pc_type": "lu"}
    kwargs = {"bcs": bcs, "petsc_options": opts}
    if u_target is not None:
        kwargs["u"] = u_target
    try:
        return fem_petsc.LinearProblem(a_form, L_form, petsc_options_prefix="assb_v4_", **kwargs)
    except TypeError:
        return fem_petsc.LinearProblem(a_form, L_form, **kwargs)


_DOMAIN = None
_CELL_TAGS = None
_FACET_TAGS = None
_EVAL_ON_GRID = None


def _ensure_mesh():
    global _DOMAIN, _CELL_TAGS, _FACET_TAGS, _EVAL_ON_GRID
    if _DOMAIN is None:
        _DOMAIN, _CELL_TAGS, _FACET_TAGS = build_12particle_mesh()
        _EVAL_ON_GRID, _, _, _ = build_grid_evaluator(_DOMAIN)
    return _DOMAIN, _CELL_TAGS, _FACET_TAGS, _EVAL_ON_GRID


def solve_4field_trajectory(
    P_mpa: float,
    C_rate: float,
    electrolyte: str = "LPSC",
    Gc_iface: float = 1.0,
    n_steps: int = 44,
    split_mode: str = "amor",
    n_curve_pts: int = 40,
):
    domain, cell_tags, facet_tags, eval_on_grid = _ensure_mesh()
    t0 = time.perf_counter()
    el_props = ELECTROLYTES[electrolyte]
    E_el, nu_el, Gc_el, K_el_0 = el_props["E"], el_props["nu"], el_props["Gc"], el_props["K_el"]

    V_u  = fem.functionspace(domain, ("Lagrange", 1, (2,)))
    V_s  = fem.functionspace(domain, ("Lagrange", 1))
    V_dg = fem.functionspace(domain, ("DG", 0))

    E_f = fem.Function(V_dg); nu_f = fem.Function(V_dg); Gc_t = fem.Function(V_dg)
    is_nmc_dg = fem.Function(V_dg)

    nmc_cells = cell_tags.find(1)
    el_cells  = cell_tags.find(2)
    E_f.x.array[nmc_cells]  = E_NMC;            E_f.x.array[el_cells]  = E_el
    nu_f.x.array[nmc_cells] = nu_NMC;           nu_f.x.array[el_cells] = nu_el
    Gc_t.x.array[nmc_cells] = Gc_NMC * GC_SCALE; Gc_t.x.array[el_cells] = Gc_el * GC_SCALE
    is_nmc_dg.x.array[nmc_cells] = 1.0;         is_nmc_dg.x.array[el_cells] = 0.0

    domain.topology.create_connectivity(1, 2)
    f_to_c = domain.topology.connectivity(1, 2)
    iface_facets = facet_tags.find(10)
    iface_cells  = np.unique(np.concatenate([f_to_c.links(f) for f in iface_facets]))
    Gc_t.x.array[iface_cells] = np.minimum(Gc_t.x.array[iface_cells], Gc_iface * GC_SCALE)

    lam_f = E_f * nu_f / ((1.0 + nu_f) * (1.0 - 2.0 * nu_f))
    mu_f  = E_f / (2.0 * (1.0 + nu_f))
    K_f   = lam_f + (2.0 / 3.0) * mu_f

    dx      = ufl.Measure("dx", domain=domain, subdomain_data=cell_tags)
    dx_lump = ufl.Measure("dx", domain=domain, subdomain_data=cell_tags,
                          metadata={"quadrature_rule": "vertex", "quadrature_degree": 1})
    dS      = ufl.Measure("dS", domain=domain, subdomain_data=facet_tags)

    fdim = 1
    left_facets   = mesh.locate_entities_boundary(domain, fdim, lambda x: np.isclose(x[0], -0.25, atol=1e-6))
    right_facets  = mesh.locate_entities_boundary(domain, fdim, lambda x: np.isclose(x[0],  1.00, atol=1e-6))
    bottom_facets = mesh.locate_entities_boundary(domain, fdim, lambda x: np.isclose(x[1],  0.00, atol=1e-6))
    top_facets    = mesh.locate_entities_boundary(domain, fdim, lambda x: np.isclose(x[1],  1.00, atol=1e-6))
    ds_left = ufl.Measure("ds", domain=domain, subdomain_data=mesh.meshtags(domain, fdim, left_facets, np.full(len(left_facets), 21, dtype=np.int32)))

    bcs_u = [
        fem.dirichletbc(PETSc.ScalarType(0.0), fem.locate_dofs_topological(V_u.sub(0), fdim, right_facets), V_u.sub(0)),
        fem.dirichletbc(PETSc.ScalarType(0.0), fem.locate_dofs_topological(V_u.sub(1), fdim, bottom_facets), V_u.sub(1)),
        fem.dirichletbc(PETSc.ScalarType(0.0), fem.locate_dofs_topological(V_u.sub(1), fdim, top_facets), V_u.sub(1)),
    ]
    bcs_phi = [fem.dirichletbc(PETSc.ScalarType(0.0), fem.locate_dofs_topological(V_s, fdim, left_facets), V_s)]

    u_h     = fem.Function(V_u, name="u_tilde")
    xi_h    = fem.Function(V_s, name="xi");      xi_h.x.array[:]    = 0.0
    xli_h   = fem.Function(V_s, name="x_Li");    xli_h.x.array[:]   = x0_init
    xli_n   = fem.Function(V_s, name="x_Li_n");  xli_n.x.array[:]   = x0_init
    phi_h   = fem.Function(V_s, name="Phi_el");  phi_h.x.array[:]   = 0.0
    sig_h_f = fem.Function(V_s, name="sigma_ip"); sig_h_f.x.array[:] = 0.0
    H_f     = fem.Function(V_dg, name="H")
    H_f.x.array[:] = (3.0 * (Gc_t.x.array / eq37_factor)) / (8.0 * L0_tilde)

    A_nmc_tilde = float(fem.assemble_scalar(fem.form(fem.Constant(domain, 1.0) * dx(1))))
    m_NMC_per_m = rho_NMC * A_nmc_tilde * (L_ref**2)
    I_1C        = 275.0 * m_NMC_per_m
    I_app       = C_rate * I_1C
    dt_val      = (3600.0 / C_rate) / n_steps

    # Following Taghikhani et al. (2025) Sec. 2.6.2: plane strain with eps_ch_zz = 0
    g_xi    = (1.0 - xi_h)**2 + k_res
    eps_tot = ufl.sym(ufl.grad(u_h))
    eps_ch  = beta_iso * c_max_NMC * (xli_h - x0_init) * is_nmc_dg
    eps_e2d = eps_tot - eps_ch * ufl.Identity(2)
    tr_e    = ufl.tr(eps_e2d)

    delta_reg = 1.0e-4
    I1_pos = 0.5 * (tr_e + ufl.sqrt(tr_e**2 + delta_reg**2))
    H_I1   = 0.5 * (1.0 + ufl.tanh(tr_e / delta_reg))

    e_dev_2d = eps_e2d - (1.0 / 3.0) * tr_e * ufl.Identity(2)
    e_dev_zz = -(1.0 / 3.0) * tr_e
    J2_val   = 0.5 * (ufl.inner(e_dev_2d, e_dev_2d) + e_dev_zz**2)

    gate_dev = g_xi if split_mode == "amor" else (g_xi * H_I1 + (1.0 - H_I1))
    gate_vol = g_xi * H_I1 + (1.0 - H_I1)

    du, vu = ufl.TrialFunction(V_u), ufl.TestFunction(V_u)
    eps_du, eps_vu = ufl.sym(ufl.grad(du)), ufl.sym(ufl.grad(vu))
    tr_du, tr_vu   = ufl.tr(eps_du), ufl.tr(eps_vu)
    dev_du_2d = eps_du - (1.0 / 3.0) * tr_du * ufl.Identity(2)
    dev_vu_2d = eps_vu - (1.0 / 3.0) * tr_vu * ufl.Identity(2)

    a_u = (
        gate_vol * K_f * tr_du * tr_vu
        + 2.0 * mu_f * gate_dev * (ufl.inner(dev_du_2d, dev_vu_2d) + (1.0 / 9.0) * tr_du * tr_vu)
    ) * ufl.dx
    traction_left = fem.Constant(domain, PETSc.ScalarType((P_mpa * 1.0e-3, 0.0)))
    L_u = (
        (2.0 * gate_vol * K_f + (2.0 / 3.0) * gate_dev * mu_f) * eps_ch * tr_vu * ufl.dx
        + ufl.dot(traction_left, vu) * ds_left(21)
    )
    prob_u = create_linear_problem(a_u, L_u, bcs_u, u_target=u_h)

    dxi, vxi = ufl.TrialFunction(V_s), ufl.TestFunction(V_s)
    Gc_eff = Gc_t / eq37_factor
    a_xi = ((3.0 * Gc_eff * L0_tilde / 8.0) * ufl.dot(ufl.grad(dxi), ufl.grad(vxi)) + 2.0 * H_f * dxi * vxi) * ufl.dx
    L_xi = (2.0 * H_f - 3.0 * Gc_eff / (4.0 * L0_tilde)) * vxi * ufl.dx
    prob_xi = create_linear_problem(a_xi, L_xi, [], u_target=xi_h)

    psi_plus_expr = 0.5 * K_f * (I1_pos**2) + mu_f * (2.0 * J2_val) * (1.0 if split_mode == "amor" else H_I1)
    sig_xx_expr = gate_vol * K_f * tr_e + 2.0 * mu_f * gate_dev * e_dev_2d[0, 0]
    sig_yy_expr = gate_vol * K_f * tr_e + 2.0 * mu_f * gate_dev * e_dev_2d[1, 1]
    sig_zz_expr = gate_vol * K_f * tr_e + 2.0 * mu_f * gate_dev * e_dev_zz
    sig_xy_expr = 2.0 * mu_f * gate_dev * eps_tot[0, 1]
    sig_ip_expr = sig_xx_expr + sig_yy_expr
    vm_expr     = ufl.sqrt(0.5 * ((sig_xx_expr - sig_yy_expr)**2 + (sig_yy_expr - sig_zz_expr)**2 + (sig_zz_expr - sig_xx_expr)**2 + 6.0 * sig_xy_expr**2) + 1e-12)

    w_dg, v_dg = ufl.TrialFunction(V_dg), ufl.TestFunction(V_dg)
    psi_cur_f = fem.Function(V_dg)
    prob_psi  = create_linear_problem(w_dg * v_dg * ufl.dx, psi_plus_expr * v_dg * ufl.dx, [], u_target=psi_cur_f)

    w_cg, v_cg = ufl.TrialFunction(V_s), ufl.TestFunction(V_s)
    prob_sigh = create_linear_problem(w_cg * v_cg * ufl.dx, sig_ip_expr * v_cg * ufl.dx, [], u_target=sig_h_f)

    vm_f = fem.Function(V_s)
    prob_vm = create_linear_problem(w_cg * v_cg * ufl.dx, vm_expr * v_cg * ufl.dx, [], u_target=vm_f)

    i_bv_f   = fem.Function(V_s); s_bv_f = fem.Function(V_s); rhs_bv_f = fem.Function(V_s)
    s_bv_f.x.array[:] = 0.0; rhs_bv_f.x.array[:] = 0.0
    D_tilde  = fem.Function(V_dg)
    D_tilde.x.array[:] = 1.5e-17 * dt_val / (L_ref**2)

    dphi, vphi = ufl.TrialFunction(V_s), ufl.TestFunction(V_s)
    a_phi = (g_xi * K_el_0 * ufl.dot(ufl.grad(dphi), ufl.grad(vphi)) * dx(2)
             + (1.0e-5 * K_el_0) * ufl.dot(ufl.grad(dphi), ufl.grad(vphi)) * dx(1))
    L_phi = (L_ref * ufl.avg(i_bv_f)) * ufl.avg(vphi) * dS(10)
    prob_phi = create_linear_problem(a_phi, L_phi, bcs_phi, u_target=phi_h)

    dc, vc = ufl.TrialFunction(V_s), ufl.TestFunction(V_s)
    D_eff_t = ((1.0 - xi_h)**2 + 0.05) * D_tilde
    v_drift_t = D_eff_t * (1.0 - xli_h) * ((beta_iso * 1.0e9) / (R_gas * T_K)) * ufl.grad(sig_h_f)
    flux_scale = dt_val / (c_max_NMC * F_const * L_ref)

    domain.topology.create_connectivity(1, 0)
    V_s_dofs_ifc = fem.locate_dofs_topological(V_s, 1, iface_facets)
    nmc_dofs     = fem.locate_dofs_topological(V_s, 2, nmc_cells)
    all_dofs     = np.arange(V_s.dofmap.index_map.size_local, dtype=np.int32)
    bc_c_el      = fem.dirichletbc(PETSc.ScalarType(x0_init), np.setdiff1d(all_dofs, nmc_dofs), V_s)
    ibv_int_form = fem.form(ufl.avg(i_bv_f) * dS(10))
    xli_mean_form = fem.form(xli_h * dx(1))

    a_c = (
        dc * vc * dx_lump(1)
        + D_eff_t * ufl.dot(ufl.grad(dc), ufl.grad(vc)) * dx(1)
        - dc * ufl.dot(v_drift_t, ufl.grad(vc)) * dx(1)
        + (flux_scale * ufl.avg(s_bv_f)) * ufl.avg(dc) * ufl.avg(vc) * dS(10)
        + 1.0e-12 * dc * vc * dx_lump(2)
    )
    L_c = (
        xli_n * vc * dx_lump(1)
        + 1.0e-12 * xli_n * vc * dx_lump(2)
        - (flux_scale * ufl.avg(rhs_bv_f)) * ufl.avg(vc) * dS(10)
    )
    prob_c = create_linear_problem(a_c, L_c, [bc_c_el], u_target=xli_h)

    for _ in range(3):
        prob_u.solve()
    prob_sigh.solve()

    cell_dofs = V_s.dofmap.list
    cap_hist, V_hist, crack_hist, field_snaps = [], [], [], []
    Phi_ed = float(Eeq_func(x0_init)) + 0.01

    for step in range(1, n_steps + 1):
        g_ifc  = (1.0 - xi_h.x.array[V_s_dofs_ifc])**2 + k_res
        sh_ifc = sig_h_f.x.array[V_s_dofs_ifc] * 1.0e9

        for _ in range(4):
            x_ifc   = xli_h.x.array[V_s_dofs_ifc]
            i0_loc  = i0_func(x_ifc) * g_ifc
            Eeq_loc = Eeq_func(x_ifc)
            phi_prev = phi_h.x.array.copy()
            phi_ifc  = phi_prev[V_s_dofs_ifc]

            def eval_ibv(phi_ed_val):
                eta = phi_ed_val - phi_ifc - Eeq_loc - (beta_iso * sh_ifc) / F_const
                arg = np.clip(0.5 * F_const * eta / (R_gas * T_K), -8.0, 8.0)
                ibv = i0_loc * (np.exp(arg) - np.exp(-arg))
                i_bv_f.x.array[:] = 0.0
                i_bv_f.x.array[V_s_dofs_ifc] = ibv
                return float(fem.assemble_scalar(ibv_int_form)) * L_ref, ibv, arg

            lo, hi = 3.0, 4.8
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                I_mid, _, _ = eval_ibv(mid)
                if I_mid < I_app:
                    lo = mid
                else:
                    hi = mid
            Phi_ed = 0.5 * (lo + hi)
            _, ibv_cur, arg_cur = eval_ibv(Phi_ed)

            prob_phi.solve()
            phi_h.x.array[:] = np.clip(0.5 * phi_prev + 0.5 * phi_h.x.array, -0.25, 0.25)

            s_loc = i0_loc * (F_const / (R_gas * T_K)) * np.cosh(arg_cur) * (-dEeq_dx(x_ifc))
            s_bv_f.x.array[:] = 0.0; s_bv_f.x.array[V_s_dofs_ifc] = s_loc
            rhs_bv_f.x.array[:] = 0.0; rhs_bv_f.x.array[V_s_dofs_ifc] = ibv_cur - s_loc * x_ifc

            x_mid = 0.5 * (xli_n.x.array + xli_h.x.array)
            x_cell_mean = np.mean(x_mid[cell_dofs], axis=1)
            D_tilde.x.array[nmc_cells] = D_func(x_cell_mean[nmc_cells]) * dt_val / (L_ref**2)
            prob_c.solve()
            xli_h.x.array[:] = np.clip(xli_h.x.array, 0.22, 1.0)

        xli_n.x.array[:] = xli_h.x.array[:]

        for _ in range(2):
            prob_u.solve()
            prob_psi.solve()
            H_f.x.array[:] = np.maximum(H_f.x.array, psi_cur_f.x.array)
            prob_xi.solve()
            xi_h.x.array[:] = np.clip(xi_h.x.array, 0.0, 1.0)
        prob_sigh.solve()
        prob_vm.solve()

        x_nmc_avg = float(fem.assemble_scalar(xli_mean_form)) / A_nmc_tilde
        cap_cum   = CAP_FACTOR * (x0_init - x_nmc_avg)
        crack_pct = float(np.mean(xi_h.x.array > 0.5) * 100.0)
        cap_hist.append(cap_cum)
        V_hist.append(Phi_ed)
        crack_hist.append(crack_pct)

        snap = np.stack([
            eval_on_grid(vm_f) * 1e3,
            np.clip(eval_on_grid(xi_h), 0.0, 1.0),
            eval_on_grid(xli_h),
            eval_on_grid(phi_h) * 1e3,
        ], axis=0)
        field_snaps.append(snap)

        if Phi_ed >= V_cutoff:
            break

    M = len(field_snaps)
    idx_4 = [max(0, min(M - 1, int(round(f * M)) - 1)) for f in (0.25, 0.50, 0.75, 1.00)]
    snaps_4 = np.stack([field_snaps[k] for k in idx_4], axis=0)
    taus_4  = np.array([(k + 1) / M for k in idx_4], dtype=np.float32)

    tau_raw = np.linspace(1.0 / M, 1.0, M)
    tau_uni = np.linspace(0.025, 1.0, n_curve_pts, dtype=np.float32)
    V_uni     = np.interp(tau_uni, tau_raw, V_hist).astype(np.float32)
    cap_uni   = np.interp(tau_uni, tau_raw, cap_hist).astype(np.float32)
    crack_uni = np.interp(tau_uni, tau_raw, crack_hist).astype(np.float32)

    return {
        "snaps_4": snaps_4, "taus_4": taus_4,
        "tau_uni": tau_uni, "V_uni": V_uni, "cap_uni": cap_uni, "crack_uni": crack_uni,
        "final_cap": float(cap_hist[-1]), "final_crack": float(crack_hist[-1]),
        "elapsed_s": time.perf_counter() - t0,
    }
