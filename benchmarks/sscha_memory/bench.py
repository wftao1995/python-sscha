"""Run in the sscha conda environment. Fixture adapted from SSCHA test_fourier_gradient."""

import os, sys, time, gc, ctypes, statistics, resource

mode = sys.argv[1]
os.environ["SSCHA_JULIA_BACKEND"] = "none" if mode == "legacy" else "juliacall"
for key in (
    "JULIA_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[key] = (
        os.getenv("JTHREADS", "1")
        if key == "JULIA_NUM_THREADS"
        else os.getenv("BENCH_THREADS", "1")
    )
import cellconstructor as CC, cellconstructor.Phonons
import sscha.Ensemble
import ase.calculators.emt
import numpy as np

np.random.seed(0)
s = CC.Structure.Structure(2)
s.unit_cell = np.eye(3) * 4
s.atoms[:] = ["Au", "Ag"]
s.coords[1, :] = 2.2
s.build_masses()
calc = ase.calculators.emt.EMT()
dyn = CC.Phonons.compute_phonons_finite_displacements(
    s, calc, supercell=(int(os.getenv("SIDE", "4")),) * 3
)
dyn.AdjustQStar()
dyn.Symmetrize()
dyn.ForcePositiveDefinite()
e = sscha.Ensemble.Ensemble(dyn, 0)
e.generate(int(os.getenv("CONFIGS", "50")))
e.compute_ensemble(calc)
if mode != "legacy":
    import sscha.JuliaExt as J

    jl = J.get_main()
    print("Julia", jl.eval("string(VERSION)"), "threads", jl.eval("Threads.nthreads()"))
    grad = e.get_fourier_gradient
    update = e.update_weights_fourier
else:
    grad = lambda: e.get_preconditioned_gradient(return_error=True)
    update = e.update_weights


def rss():
    return round(
        int(open("/proc/self/statm").read().split()[1])
        * os.sysconf("SC_PAGE_SIZE")
        / 2**20,
        2,
    )


def clean():
    gc.collect()
    if mode != "legacy":
        jl.eval("GC.gc(true)")
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)


alt = dyn.Copy()
for mat in alt.dynmats:
    mat *= 1.001
step = 0
if os.getenv("CACHE"):
    from functools import lru_cache

    original = CC.Methods.get_min_dist_into_cell

    @lru_cache(maxsize=8192)
    def distance(cell, a, b):
        return original(
            np.frombuffer(cell).reshape(3, 3), np.frombuffer(a), np.frombuffer(b)
        )

    def lookup(unit_cell, v1, v2):
        if (unit_cell.shape, v1.shape, v2.shape) == (
            (3, 3),
            (3,),
            (3,),
        ) and unit_cell.dtype == v1.dtype == v2.dtype == np.float64:
            return distance(unit_cell.tobytes(), v1.tobytes(), v2.tobytes())
        return original(unit_cell, v1, v2)

    CC.Methods.get_min_dist_into_cell = lookup


def run():
    a = time.perf_counter()
    global step
    step += 1
    update(alt if os.getenv("CHANGE") and step % 2 else dyn, 0)
    b = time.perf_counter()
    g = grad()[0]
    return (b - a) * 1000, (time.perf_counter() - b) * 1000, g


for i in range(5):
    run()
clean()
print("BASE", rss())
blocks = int(os.getenv("BLOCKS", "10"))
for block in range(blocks):
    u = []
    v = []
    for i in range(int(os.getenv("BLOCK", "50"))):
        a, b, g = run()
        u.append(a)
        v.append(b)
    if block == 0:
        np.savez(
            mode,
            grad=g,
            rho=e.rho,
            forces=e.forces,
            energies=e.sscha_energies,
            w=e.current_w,
            pols=e.current_pols,
        )
    del g
    raw = rss()
    if block == blocks - 1 or (block == 4 and not os.getenv("LONG")):
        clean()
    print(
        "BLOCK",
        block + 1,
        "update_ms",
        round(statistics.median(u), 3),
        "grad_ms",
        round(statistics.median(v), 3),
        "rss_MiB",
        raw,
        "after",
        rss(),
        "peak",
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        flush=True,
    )
if os.getenv("PROFILE"):
    import cProfile, pstats

    p = cProfile.Profile()
    p.enable()
    for i in range(30):
        run()
    p.disable()
    pstats.Stats(p).strip_dirs().sort_stats("cumtime").print_stats(16)
if os.getenv("CACHE"):
    print(distance.cache_info())
