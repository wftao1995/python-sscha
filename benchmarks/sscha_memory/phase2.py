"""Synthetic minimizer hot paths, independent of force calculators. Linux RSS in MiB."""

import contextlib
import io
import os
import resource
import sys
import time
import numpy as np
import cellconstructor as cc
from cellconstructor import Phonons, symmetries
from sscha.Ensemble import Ensemble
from sscha.SchaMinimizer import SSCHA_Minimizer

side = int(os.getenv("SIDE", 8))
rng = np.random.default_rng(177)
s = cc.Structure.Structure(2)
s.unit_cell = np.eye(3) * 4
s.atoms[:] = ["Au", "Ag"]
s.coords[1] = [2.2, 2.1, 1.8]
s.build_masses()
grid = symmetries.GetQGrid(s.unit_cell, (side,) * 3)
dyn = Phonons.Phonons(s, len(grid))
dyn.q_tot = list(grid)
dyn.q_stars = [[q] for q in grid]
a = rng.standard_normal((6, 6))
for i, q in enumerate(grid):
    dyn.dynmats[i] = a.T @ a + np.eye(6) * (
        1 + np.cos(2 * np.pi * (s.unit_cell @ q)).sum() ** 2
    )
e = Ensemble(dyn, 300)
m = SSCHA_Minimizer(e)


def measure(name, func, count=5):
    times = []
    for _ in range(count):
        t = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            result = func()
        times.append((time.perf_counter() - t) * 1000)
    print(
        name,
        round(float(np.median(times)), 3),
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        flush=True,
    )
    return result


e.N = 64
shape = (e.N, 6, len(grid))
e.u_disps_original_qspace = np.asfortranarray(
    (rng.normal(size=shape) + 1j * rng.normal(size=shape)) * 0.0001
)
e.u_disps_qspace = np.empty_like(e.u_disps_original_qspace)
e.sscha_energies = np.empty(e.N)
masks = measure("check", m.check_imaginary_frequencies)
fe = measure(
    "free_energy",
    lambda: dyn.GetHarmonicFreeEnergy(300, w_pols=(e.current_w, e.current_pols)),
)
rv = rng.normal(size=(8, len(e.current_w))) * 0.001
en, forces = measure(
    "real_forces",
    lambda: dyn.get_energy_forces(
        None, displacement=rv, w_pols=(e.current_w, e.current_pols)
    ),
)
measure("print_info", m.print_info, 2)
e.update_weights_fourier(dyn, 301)
measure("reweight", lambda: e.update_weights_fourier(dyn, 301), 10)
np.savez(
    sys.argv[1],
    fe=fe,
    check=masks,
    energies=en,
    forces=forces,
    rho=e.rho,
    fourier=e.sscha_forces_qspace,
)
