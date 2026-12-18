"""Conformal 12-particle composite cathode mesh (x in [-10, 40] um, y in [0, 40] um) and grid evaluator."""

import gmsh
import numpy as np
from mpi4py import MPI
from dolfinx import geometry
try:
    from dolfinx.io import gmsh as gmshio
except ImportError:
    from dolfinx.io import gmshio


particles = [
    {"cx": 0.14, "cy": 0.18, "R": 0.100},
    {"cx": 0.16, "cy": 0.48, "R": 0.085},
    {"cx": 0.15, "cy": 0.80, "R": 0.110},
    {"cx": 0.38, "cy": 0.30, "R": 0.120},
    {"cx": 0.36, "cy": 0.64, "R": 0.092},
    {"cx": 0.42, "cy": 0.88, "R": 0.072},
    {"cx": 0.60, "cy": 0.14, "R": 0.092},
    {"cx": 0.62, "cy": 0.46, "R": 0.115},
    {"cx": 0.58, "cy": 0.77, "R": 0.096},
    {"cx": 0.84, "cy": 0.24, "R": 0.110},
    {"cx": 0.86, "cy": 0.58, "R": 0.088},
    {"cx": 0.82, "cy": 0.84, "R": 0.100},
]

def build_12particle_mesh(lc_iface=0.015, lc_bulk=0.038):
    if gmsh.isInitialized():
        gmsh.finalize()
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("assb_v4_12p")
    occ = gmsh.model.occ

    rect = occ.addRectangle(-0.25, 0.0, 0.0, 1.25, 1.0)
    disks = [(2, occ.addDisk(p["cx"], p["cy"], 0.0, p["R"], p["R"])) for p in particles]
    ov, _ = occ.fragment([(2, rect)], disks)
    occ.synchronize()

    nmc_surfs, el_surfs = [], []
    for dim, tag in ov:
        cx, cy, _ = occ.getCenterOfMass(dim, tag)
        is_part = any((cx - p["cx"])**2 + (cy - p["cy"])**2 < (p["R"] * 0.99)**2 for p in particles)
        (nmc_surfs if is_part else el_surfs).append(tag)

    gmsh.model.addPhysicalGroup(2, nmc_surfs, 1, name="NMC")
    gmsh.model.addPhysicalGroup(2, el_surfs, 2, name="Electrolyte")

    iface_curves = sorted(set(
        ctag for s in nmc_surfs for _, ctag in gmsh.model.getBoundary([(2, s)], oriented=False)
    ))
    gmsh.model.addPhysicalGroup(1, iface_curves, 10, name="Interface")

    f_dist = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(f_dist, "CurvesList", iface_curves)
    f_th = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(f_th, "InField", f_dist)
    gmsh.model.mesh.field.setNumber(f_th, "SizeMin", lc_iface)
    gmsh.model.mesh.field.setNumber(f_th, "SizeMax", lc_bulk)
    gmsh.model.mesh.field.setNumber(f_th, "DistMin", 0.008)
    gmsh.model.mesh.field.setNumber(f_th, "DistMax", 0.10)
    gmsh.model.mesh.field.setAsBackgroundMesh(f_th)

    gmsh.model.mesh.generate(2)
    mdata = gmshio.model_to_mesh(gmsh.model, MPI.COMM_WORLD, 0, gdim=2)
    if isinstance(mdata, tuple):
        domain, cell_tags, facet_tags = mdata[0], mdata[1], mdata[2]
    else:
        domain, cell_tags, facet_tags = mdata.mesh, mdata.cell_tags, mdata.facet_tags
    gmsh.finalize()
    return domain, cell_tags, facet_tags



def build_grid_evaluator(domain, nx=96, ny=80):
    gx = np.linspace(-0.25 + 1e-5, 1.0 - 1e-5, nx)
    gy = np.linspace(0.0 + 1e-5, 1.0 - 1e-5, ny)
    GX, GY = np.meshgrid(gx, gy, indexing="ij")
    pts_3d = np.column_stack([GX.ravel(), GY.ravel(), np.zeros(GX.size)])

    bb_tree = geometry.bb_tree(domain, domain.topology.dim)
    cand_cells = geometry.compute_collisions_points(bb_tree, pts_3d)
    coll_cells = geometry.compute_colliding_cells(domain, cand_cells, pts_3d)
    eval_cells = np.array([coll_cells.links(i)[0] for i in range(len(pts_3d))], dtype=np.int32)

    def eval_on_grid(fn):
        return fn.eval(pts_3d, eval_cells).reshape(nx, ny).astype(np.float32)

    sdf_list = [np.sqrt((GX - p["cx"])**2 + (GY - p["cy"])**2) - p["R"] for p in particles]
    sdf_iface_grid = np.min(np.stack(sdf_list, axis=0), axis=0).astype(np.float32)
    in_nmc_grid = (sdf_iface_grid <= 0.0).astype(np.float32)
    x_norm_grid = ((GX + 0.25) / 1.25).astype(np.float32)
    return eval_on_grid, in_nmc_grid, sdf_iface_grid, x_norm_grid
