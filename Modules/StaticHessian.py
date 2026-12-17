"""Streaming free-energy Hessian on primitive momentum sectors."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace
import warnings

import numpy as np
from cellconstructor.Fourier import FourierModes, SupercellFourier
from cellconstructor.Units import A_TO_BOHR
from scipy.linalg import cho_factor, cho_solve, solve

from sscha.QSpace import _adjoint, _center_vertex, _sector_pairs, _symmetry_operators
from sscha.QuarticHessian import QuarticResponse


def _reciprocal_cosets(matrix, count):
    """Integer shifts generating the primitive momenta folded into one input q."""
    generators = np.rint(np.linalg.inv(matrix).T * count).astype(int)
    unit_shifts = np.eye(3, dtype=int)
    shifts = [(0, 0, 0)]
    seen = {(0, 0, 0)}
    for shift in shifts:
        for unit in unit_shifts:
            new = tuple(np.asarray(shift) + unit)
            key = tuple((new @ generators) % count)
            if key not in seen:
                seen.add(key)
                shifts.append(new)
    return np.asarray(shifts)


def _primitive_grid(dyn, supercell, atom_map, transform):
    """Unfold the input q grid if its auxiliary matrix has primitive translations."""
    import spglib

    structure = dyn.structure
    data = spglib.get_symmetry_dataset(structure.get_spglib_cell(), symprec=1e-5)
    if data is None:
        return dyn, transform, None
    if isinstance(data, dict):
        sites, primitive_lattice = data["mapping_to_primitive"], data["primitive_lattice"]
    else:
        sites, primitive_lattice = data.mapping_to_primitive, data.primitive_lattice
    _, first, site = np.unique(sites, return_index=True, return_inverse=True)
    count = structure.N_atoms // len(first)
    if count <= 1 or count * len(first) != structure.N_atoms:
        return dyn, transform, None

    primitive = structure.copy()
    primitive.N_atoms = len(first)
    primitive.coords = structure.coords[first].copy()
    primitive.atoms = [structure.atoms[i] for i in first]
    primitive.unit_cell = np.asarray(primitive_lattice)
    matrix = structure.unit_cell @ np.linalg.inv(primitive.unit_cell)
    lattice = np.rint(matrix).astype(int)
    if not np.allclose(matrix, lattice, atol=1e-8, rtol=0):
        return dyn, transform, None
    shifts = _reciprocal_cosets(lattice, count)
    if len(shifts) != count:
        return dyn, transform, None

    offsets = shifts @ np.linalg.inv(structure.unit_cell).T
    q_points = (np.asarray(dyn.q_tot)[:, None, :] + offsets).reshape(-1, 3)
    try:
        unfolded = SupercellFourier(primitive, supercell, q_points, site[atom_map])
    except ValueError:
        return dyn, transform, None

    # Map primitive Fourier components back to the input atomic basis.
    delta = structure.coords - primitive.coords[site]
    phase = np.exp(2j * np.pi * (q_points @ delta.T)) / np.sqrt(count)
    embedding = np.zeros((unfolded.nq, transform.ndof, unfolded.ndof), dtype=complex)
    dofs = (3 * site[:, None] + np.arange(3)).ravel()
    embedding[:, np.arange(transform.ndof), dofs] = np.repeat(phase, 3, axis=1)

    matrices = np.repeat(np.asarray(dyn.dynmats), count, axis=0)
    action = matrices @ embedding
    blocks = _adjoint(embedding) @ action
    if not np.allclose(action, embedding @ blocks, atol=1e-10, rtol=1e-7):
        return dyn, transform, None
    return SimpleNamespace(structure=primitive, dynmats=blocks), unfolded, embedding


def _sector_actions(transform, requested, operations):
    """Choose one representative for each requested q star, including time reversal."""
    actions = {}
    minus = transform.minus_q
    for iq in np.unique(requested):
        if iq in actions:
            continue
        targets = [destination[iq] for destination, _ in operations]
        representative = min(min(j, minus[j]) for j in targets)
        for destination, matrices in operations:
            j = destination[representative]
            matrix = matrices[representative] if matrices is not None else None
            actions.setdefault(j, (representative, matrix, False))
            actions.setdefault(minus[j], (representative, matrix, True))
    return actions


def _project_batch(
    ensemble, sl, weights, coords, tolerance, modes, matrices, mass, inverse,
    include_v4,
):
    """Project force moments, using even forces for D3 and odd forces for D4."""
    u = ensemble.xats[sl] - coords
    forces = ensemble.forces[sl]
    even = np.arange(len(u) // 2) * 2
    paired = even[
        (weights[even] == weights[even + 1])
        & np.all(np.abs(u[even] + u[even + 1]) <= tolerance, axis=(1, 2))
    ]
    unpaired = np.ones(len(u), dtype=bool)
    odd_forces = None
    if len(paired):
        keep = np.ones(len(u), dtype=bool)
        keep[paired + 1] = False
        unpaired[paired] = False
        if include_v4:
            odd_forces = forces.copy()
            odd_forces[paired] = (forces[paired] - forces[paired + 1]) * 0.5
            odd_forces = odd_forces[keep]
        even_forces = forces.copy()
        even_forces[paired] = (forces[paired] + forces[paired + 1]) * 0.5
        u[paired] = (u[paired] - u[paired + 1]) * 0.5
        u, forces, unpaired = u[keep], even_forces[keep], unpaired[keep]
        weights = weights[keep].copy()
        weights[~unpaired] *= 2

    transform = modes.transform
    size = transform.nq * transform.ndof
    uq = transform.forward(u.reshape(-1, size)) * A_TO_BOHR
    fq = transform.forward(forces.reshape(-1, size)) / (2 * A_TO_BOHR)
    # The harmonic force cancels in the even average and survives in the odd one.
    if odd_forces is not None:
        harmonic = np.einsum("qij,sqj->sqi", matrices, uq)
        fq[unpaired] += harmonic[unpaired]
    elif np.any(unpaired):
        fq[unpaired] += np.einsum("qij,sqj->sqi", matrices, uq[unpaired])
    vectors = modes.eigenvectors.conj()
    z = np.einsum("qij,sqi->sqj", vectors, uq * mass) * inverse
    f = np.einsum("qij,sqi->sqj", vectors, fq / mass)
    quartic_force = f
    if odd_forces is not None:
        odd_q = transform.forward(odd_forces.reshape(-1, size)) / (2 * A_TO_BOHR)
        quartic_force = np.einsum("qij,sqi->sqj", vectors, (odd_q + harmonic) / mass)
    return z, f, quartic_force, weights


def _rotate_batch(z, f, weights, operations):
    """Share a mode-major batch containing all point operations."""
    frames, nq, ndof = z.shape
    shape = (nq * ndof, frames * len(operations))
    projected_z = np.empty(shape, dtype=complex)
    projected_f = np.empty_like(projected_z)
    for index, (sources, rotation) in enumerate(operations):
        sl = slice(index * frames, (index + 1) * frames)
        if rotation is None:
            zs, fs = z, f
        else:
            zs = np.einsum("qij,sqj->sqi", rotation, z[:, sources])
            fs = np.einsum("qij,sqj->sqi", rotation, f[:, sources])
        projected_z[:, sl] = zs.reshape(frames, -1).T
        projected_f[:, sl] = fs.reshape(frames, -1).T
    return projected_z, projected_f, np.tile(weights / len(operations), len(operations))


def _accumulate_vertex(sector, z, f, rho, batch_size):
    """Accumulate one cubic vertex without forming an array of all mode triples."""
    vertex, h, i, j, _ = sector
    for start in range(0, len(rho), batch_size):
        sl = slice(start, start + batch_size)
        zi, zj = z[i, sl], z[j, sl]
        vertex -= (f[h, sl].conj() * rho[sl]) @ (zi * zj).T
        zi *= f[j, sl]
        zj *= f[i, sl]
        zi += zj
        vertex -= (z[h, sl].conj() * rho[sl]) @ zi.T


def static_curvature(
    ensemble, supercell, atom_map, transform, requested, weights, use_symmetries,
    batch_size, workers, include_v4,
):
    """Stream sample blocks into vertices and solve the selected momentum sectors."""
    input_grid = (ensemble.current_dyn.structure, transform)
    dyn = ensemble.current_dyn
    if use_symmetries:
        dyn, transform, embedding = _primitive_grid(dyn, supercell, atom_map, transform)
    else:
        embedding = None
    modes = FourierModes(dyn, transform)
    temperature = ensemble.current_T
    w = modes.frequencies.ravel() / 2
    excluded = np.abs(w) < 3e-9 if ensemble.ignore_small_w else modes.translations.ravel()
    if np.any(w[~excluded] <= 0):
        raise ValueError("Nonpositive auxiliary frequencies outside the excluded modes")
    widths = np.zeros_like(w)
    widths[~excluded] = ensemble.w_to_a(w[~excluded], temperature)
    inverse = np.zeros_like(widths)
    np.divide(1, widths**2, out=inverse, where=~excluded)
    inverse = inverse.reshape(modes.frequencies.shape)
    mass = modes.sqrt_mass * np.sqrt(2)

    cartesian = [(np.arange(transform.nq), None)]
    if use_symmetries:
        cartesian = list(_symmetry_operators(
            dyn.structure, transform, input_grid=input_grid if embedding is not None else None,
        ))
    operations = []
    for destination, action in cartesian:
        if action is None:
            operations.append((None, None))
            continue
        vectors = modes.eigenvectors
        rotation = _adjoint(vectors[destination]) @ action @ vectors
        if not np.allclose(
            rotation * inverse[:, None, :],
            inverse[destination, :, None] * rotation,
            atol=1e-8, rtol=1e-6,
        ):
            raise ValueError("Auxiliary matrix must respect the requested symmetries")
        sources = np.argsort(destination)
        operations.append((sources, rotation[sources]))

    fold = 1 if embedding is None else embedding.shape[1] // transform.ndof
    selected = (requested[:, None] * fold + np.arange(fold)).ravel()
    actions = _sector_actions(transform, selected, cartesian)
    sectors = {}
    for iq in sorted({action[0] for action in actions.values()}):
        h, i, j, scale = _sector_pairs(iq, transform, w, widths, temperature)
        sectors[iq] = (np.zeros((len(h), len(i)), dtype=complex), h, i, j, scale)

    quartic = None
    if include_v4:
        quartic = QuarticResponse(transform, sectors, operations, w, widths, temperature)
    matrices = np.asarray(dyn.dynmats) / 2
    mean = np.zeros(len(w), dtype=complex)
    step = max(1, batch_size - batch_size % 2)
    tolerance = 32 * np.finfo(float).eps * max(1, np.abs(supercell.coords).max())
    workers = min(workers, len(quartic.pairs) if quartic is not None else len(sectors))
    with ThreadPoolExecutor(max_workers=workers) if workers > 1 else nullcontext() as pool:
        for start in range(0, ensemble.N, step):
            sl = slice(start, start + step)
            z, f, f4, rho = _project_batch(
                ensemble, sl, weights[sl], supercell.coords, tolerance, modes,
                matrices, mass, inverse, include_v4,
            )
            if quartic is not None:
                quartic.accumulate(z, f4, rho, pool)
            z, f, rho = _rotate_batch(z, f, rho, operations)
            mean += f @ rho
            if pool is None:
                for sector in sectors.values():
                    _accumulate_vertex(sector, z, f, rho, batch_size)
            else:
                pending = [
                    pool.submit(_accumulate_vertex, sector, z, f, rho, batch_size)
                    for sector in sectors.values()
                ]
                for task in pending:
                    task.result()

    results = {}
    covariance = inverse.ravel()
    for iq, (vertex, h, i, j, scale) in sectors.items():
        vertex = vertex.conj()
        _center_vertex(vertex, h, i, j, scale, mean, covariance, transform)
        vectors = modes.eigenvectors[iq] * mass[:, None]
        response = vectors @ vertex
        if quartic is None:
            solution = _adjoint(response)
        else:
            system = quartic.system(iq)
            rhs = _adjoint(response)
            if len(rhs):
                try:
                    factor = cho_factor(system, lower=True, check_finite=False)
                except np.linalg.LinAlgError:
                    warnings.warn(
                        f"Quartic response at q index {iq} is not positive definite",
                        RuntimeWarning, stacklevel=2,
                    )
                    solution = solve(system, rhs, assume_a="her", lower=True,
                                     overwrite_a=True, check_finite=False)
                else:
                    solution = cho_solve(factor, rhs, check_finite=False)
            else:
                solution = rhs
        results[iq] = -2 * (response @ solution)

    blocks = []
    for iq in selected:
        rep, action, conjugate = actions[iq]
        correction = results[rep]
        if action is not None:
            correction = action @ correction @ _adjoint(action)
        if conjugate:
            correction = correction.conj()
        correction = (correction + _adjoint(correction)) * 0.5
        if iq == transform.minus_q[iq]:
            correction = correction.real
        blocks.append(correction)

    blocks = np.asarray(blocks, dtype=complex)
    if embedding is not None:
        basis = embedding[selected]
        blocks = basis @ blocks @ _adjoint(basis)
        blocks = blocks.reshape(len(requested), fold, embedding.shape[1], embedding.shape[1]).sum(axis=1)
    return blocks
