"""Static SSCHA free-energy curvature in translation sectors."""

import warnings

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve
from scipy.spatial import cKDTree

from cellconstructor.Fourier import FourierModes, SupercellFourier
from cellconstructor.Units import A_TO_BOHR


def _adjoint(matrix):
    return matrix.conj().swapaxes(-1, -2)


def _symmetry_operators(structure, transform, symprec=1e-5, *, input_grid=None):
    """Yield q permutations and Cartesian actions of compatible space-group operations."""
    import spglib

    cell = structure.unit_cell
    inverse_cell = np.linalg.inv(cell)
    fractional = structure.coords @ inverse_cell
    species = np.asarray(structure.atoms)
    input_structure = structure if input_grid is None else input_grid[0]
    operations = spglib.get_symmetry(input_structure.get_spglib_cell(), symprec=symprec)
    if operations is None:
        raise ValueError(
            "spglib could not determine the symmetry of the reference structure"
        )
    # Match within each species in fractional coordinates, then verify in Cartesian space.
    trees = {}
    for label in np.unique(species):
        sites = np.flatnonzero(species == label)
        trees[label] = sites, cKDTree(fractional[sites] % 1, boxsize=1)
    if input_grid is not None:
        input_transform = input_grid[1]
        basis = input_structure.unit_cell @ inverse_cell
        inverse_basis = np.linalg.inv(basis)
        seen = set()
    for rotation, translation in zip(
        operations["rotations"], operations["translations"]
    ):
        if input_grid is not None:
            try:
                input_transform.q_indices(
                    input_transform.q_keys @ np.rint(np.linalg.inv(rotation)).astype(int)
                )
            except KeyError:
                continue
            # Operations with the same rotation differ by a primitive translation.
            # Its phase is already accounted for by momentum conservation.
            key = tuple(rotation.ravel())
            if key in seen:
                continue
            seen.add(key)
            rotation = np.rint(basis.T @ rotation @ inverse_basis.T).astype(int)
            translation = translation @ basis
        q_dest = transform.q_keys @ np.rint(np.linalg.inv(rotation)).astype(int)
        try:
            q_order = transform.q_indices(q_dest)
        except KeyError:
            continue  # This operation does not preserve the finite q grid.
        moved = fractional @ rotation.T + translation
        dest = np.empty(len(species), dtype=int)
        for sites, tree in trees.values():
            _, local = tree.query(moved[sites] % 1)
            dest[sites] = sites[local]
        shifts = moved - fractional[dest]
        if (
            np.unique(dest).size != species.size
            or np.max(np.linalg.norm((shifts - np.rint(shifts)) @ cell, axis=1))
            > 2 * symprec
        ):
            raise ValueError("Could not map atoms under a space-group operation")
        cartesian = cell.T @ rotation @ inverse_cell.T
        phase = np.exp(-2j * np.pi * (q_dest @ np.rint(shifts).T) / transform.nq)
        action = np.zeros((transform.nq, transform.ndof, transform.ndof), dtype=complex)
        for i, j in enumerate(dest):
            action[:, 3 * j : 3 * j + 3, 3 * i : 3 * i + 3] = (
                phase[:, i, None, None] * cartesian
            )
        yield q_order, action


def symmetrize_blocks(dyn, blocks, transform):
    """Average over operations that preserve the q grid and enforce the ASR."""
    projected = np.zeros_like(blocks, dtype=complex)
    count = 0
    for q_order, action in _symmetry_operators(dyn.structure, transform):
        projected[q_order] += action @ blocks @ _adjoint(action)
        count += 1
    projected /= count
    projected = (projected + _adjoint(projected)) * 0.5
    projected = (projected + projected[transform.minus_q].conj()) * 0.5
    projector = np.kron(np.eye(transform.nat) - 1 / transform.nat, np.eye(3))
    gamma = transform.gamma
    projected[gamma] = projector @ projected[gamma] @ projector
    return projected


def _g_for_pairs(wi, wj, ai, aj, temperature):
    """The Fortran get_g kernel evaluated only on the selected pairs."""

    def equal_frequency(w, a):
        if temperature == 0:
            return -0.5 / (w * w * a * a)
        x = w * 315774.65221921849 / temperature
        ratio = np.zeros_like(x)
        np.divide(x, np.sinh(np.minimum(x, 700)), out=ratio, where=x <= 700)
        return -0.5 * (1 + ratio) / (w * w * a * a)

    # The legacy kernel uses a relative cutoff and the derivative at the
    # first frequency. Average both orders to obtain the symmetric kernel.
    diff = wi - wj
    close_i = np.abs(diff / wj) < 1e-5
    close_j = np.abs(diff / wi) < 1e-5
    off_diag = np.zeros_like(diff)
    np.divide(
        ai**2 - aj**2,
        diff * (wi + wj) * ai**2 * aj**2,
        out=off_diag,
        where=~(close_i & close_j),
    )
    return (
        np.where(close_i, equal_frequency(wi, ai), off_diag)
        + np.where(close_j, equal_frequency(wj, aj), off_diag)
    ) * 0.5


def _sector_pairs(iq, transform, w, widths, temperature):
    ndof = transform.ndof
    nmode = transform.nq * ndof
    h = np.arange(iq * ndof, (iq + 1) * ndof)
    partner = transform.q_indices(transform.q_keys[iq] - transform.q_keys)
    i = np.repeat(np.arange(nmode), ndof)
    j = (np.repeat(partner, ndof**2) * ndof) + np.tile(np.arange(ndof), nmode)
    kept = (i <= j) & (widths[i] > 0) & (widths[j] > 0)
    i, j = i[kept], j[kept]
    kernel = _g_for_pairs(w[i], w[j], widths[i], widths[j], temperature)
    scale = (
        np.sqrt(np.maximum(0, -0.5 * kernel) * np.where(i == j, 1, 2))
        * widths[i]
        * widths[j]
    )
    return h, i, j, scale


def _center_vertex(vertex, h, i, j, scale, mean_force, covariance_inverse, transform):
    ndof = transform.ndof
    # Contractions of the inverse covariance with the average residual force.
    conjugate = transform.minus_q[i // ndof] * ndof + i % ndof
    vertex += mean_force[h, None] * (conjugate == j) * covariance_inverse[i]
    vertex += (h[:, None] == i) * covariance_inverse[i] * mean_force[j].conj()
    vertex += (h[:, None] == j) * covariance_inverse[j] * mean_force[i].conj()
    vertex *= scale / 3


def _curvature_block(
    iq,
    transform,
    w,
    widths,
    z,
    force,
    weights,
    operations,
    include_v4,
    batch_size,
    temperature,
):
    """Accumulate the cubic vertex and, if requested, one quartic pair block."""
    ndof = transform.ndof
    nmode = transform.nq * ndof
    h, i, j, scale = _sector_pairs(iq, transform, w, widths, temperature)
    if not len(i):
        return np.zeros((ndof, ndof), dtype=complex)
    covariance_inverse = np.zeros_like(widths)
    np.divide(1, widths**2, out=covariance_inverse, where=widths > 0)
    vertex = np.zeros((ndof, len(i)), dtype=complex)
    quartic = np.zeros((len(i), len(i)), dtype=complex) if include_v4 else None
    mean_force = np.zeros(nmode, dtype=complex)

    for q_source, action in operations:
        for start in range(0, len(weights), batch_size):
            sl = slice(start, start + batch_size)
            if action is None:
                zs = z[sl].reshape(-1, nmode)
                fs = force[sl].reshape(-1, nmode)
            else:
                zs = np.einsum("qij,sqj->sqi", action, z[sl][:, q_source]).reshape(
                    -1, nmode
                )
                fs = np.einsum("qij,sqj->sqi", action, force[sl][:, q_source]).reshape(
                    -1, nmode
                )
            rho = weights[sl, None] / len(operations)
            mean_force += np.sum(rho * fs, axis=0)
            zi, zj = zs[:, i], zs[:, j]
            uu = zi * zj
            uf = zi * fs[:, j] + zj * fs[:, i]
            vertex -= (rho * fs[:, h]).T @ uu.conj() + (rho * zs[:, h]).T @ uf.conj()
            if include_v4:
                quartic -= (rho * (uu * scale)).T @ (uf * scale).conj()

    _center_vertex(vertex, h, i, j, scale, mean_force, covariance_inverse, transform)
    if include_v4:
        quartic = (quartic + _adjoint(quartic)) * 0.25
        quartic.flat[:: len(i) + 1] += 1
        try:
            solution = cho_solve(
                cho_factor(quartic, check_finite=False),
                _adjoint(vertex),
                check_finite=False,
            )
        except np.linalg.LinAlgError:
            warnings.warn(
                f"Quartic response at q index {iq} is not positive definite",
                RuntimeWarning,
                stacklevel=2,
            )
            solution = solve(quartic, _adjoint(vertex), assume_a="her")
        return -vertex @ solution
    return -vertex @ _adjoint(vertex)


def free_energy_hessian(
    ensemble,
    include_v4=False,
    q_indices=None,
    use_symmetries=True,
    get_full_hessian=True,
    batch_size=128,
    *,
    workers=1,
):
    """Compute q blocks in Ry/bohr², in the original input q order by default.

    Crystal translations and vertex index permutations are enforced. When
    use_symmetries is true, also average the vertices over space-group
    operations compatible with the supercell. The input ensemble is read-only.
    With fourth order disabled, batches of configurations are projected once
    and shared by workers contracting different external momentum sectors.
    """
    if ensemble.units != "default":
        raise ValueError("q-space Hessian requires the ensemble's default units")
    if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not isinstance(workers, (int, np.integer)) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if include_v4 and workers != 1:
        raise ValueError("Parallel q sectors are available for the cubic bubble only")
    if ensemble.current_dyn.structure.one_dim_axis is not None:
        raise ValueError("q-space Hessians currently require bulk acoustic modes")
    dyn = ensemble.current_dyn
    structure, atom_map = dyn.structure.generate_supercell(
        ensemble.supercell, get_itau=True
    )
    transform = SupercellFourier(dyn.structure, structure, dyn.q_tot, atom_map)
    requested = np.arange(transform.nq) if q_indices is None else np.asarray(q_indices)
    if (
        requested.ndim != 1
        or not np.issubdtype(requested.dtype, np.integer)
        or np.any((requested < 0) | (requested >= transform.nq))
    ):
        raise ValueError("q_indices must contain valid zero-based q indices")
    weights = np.asarray(ensemble.rho, dtype=float)
    if (
        weights.shape != (ensemble.N,)
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or weights.sum() <= 0
    ):
        raise ValueError(
            "A nonempty ensemble with finite nonnegative weights is required"
        )
    weights = weights / weights.sum()
    if np.shape(ensemble.forces) != (ensemble.N, structure.N_atoms, 3):
        raise ValueError("Ensemble forces must have shape (nconfig, N_supercell, 3)")

    if not len(requested):
        return np.empty((0, transform.ndof, transform.ndof), dtype=complex)

    if not include_v4:
        from sscha.StaticHessian import cubic_bubble

        correction = cubic_bubble(
            ensemble, structure, atom_map, transform, requested, weights,
            use_symmetries, batch_size, workers,
        )
        return correction + np.asarray(dyn.dynmats)[requested] if get_full_hessian else correction

    modes = FourierModes(dyn, transform)
    w = modes.frequencies.ravel() / 2
    # Measure displacements from the current reference structure. Recompute
    # residual harmonic forces because Fourier reweighting can leave the
    # real-space harmonic force buffer at the previous reference.
    temperature = ensemble.current_T
    excluded = (
        np.abs(w) < 3e-9 if ensemble.ignore_small_w else modes.translations.ravel()
    )
    if np.any(w[~excluded] <= 0):
        raise ValueError("Nonpositive auxiliary frequencies outside the excluded modes")
    widths = np.zeros_like(w)
    widths[~excluded] = ensemble.w_to_a(w[~excluded], temperature)
    sqrt_mass = modes.sqrt_mass * np.sqrt(2)
    invvar = np.zeros_like(widths)
    np.divide(1, widths**2, out=invvar, where=widths > 0)
    invvar = invvar.reshape(modes.frequencies.shape)
    z = np.empty((ensemble.N, transform.nq, transform.ndof), dtype=complex)
    force = np.empty_like(z)
    matrices = np.asarray(dyn.dynmats) / 2
    for start in range(0, ensemble.N, batch_size):
        sl = slice(start, start + batch_size)
        u = (ensemble.xats[sl] - structure.coords).reshape(
            -1, transform.nq * transform.ndof
        )
        uq = transform.forward(u) * A_TO_BOHR
        fq = transform.forward(ensemble.forces[sl].reshape(u.shape)) / (2 * A_TO_BOHR)
        fq += np.einsum("qij,sqj->sqi", matrices, uq)
        z[sl] = (
            np.einsum("qij,sqi->sqj", modes.eigenvectors.conj(), uq * sqrt_mass)
            * invvar
        )
        force[sl] = np.einsum("qij,sqi->sqj", modes.eigenvectors.conj(), fq / sqrt_mass)

    operations = [(None, None)]
    if use_symmetries:
        operations = []
        vectors = modes.eigenvectors
        for destination, action in _symmetry_operators(dyn.structure, transform):
            permutation = np.argsort(destination)
            action_mode = _adjoint(vectors[destination]) @ action @ vectors
            if not np.allclose(
                action_mode * invvar[:, None, :],
                invvar[destination, :, None] * action_mode,
                atol=1e-8,
                rtol=1e-6,
            ):
                raise ValueError(
                    "Auxiliary matrix must respect the requested symmetries"
                )
            operations.append((permutation, action_mode[permutation]))
    results = {}
    for iq in requested:
        representative = min(iq, transform.minus_q[iq])
        if representative in results:
            continue
        result = _curvature_block(
            representative,
            transform,
            w,
            widths,
            z,
            force,
            weights,
            operations,
            include_v4,
            batch_size,
            temperature,
        )
        vectors = modes.eigenvectors[representative] * sqrt_mass[:, None]
        result = 2 * (vectors @ result @ _adjoint(vectors))
        result = (result + _adjoint(result)) * 0.5
        minus = transform.minus_q[representative]
        if minus == representative:
            results[representative] = result.real
        else:
            results[representative] = result
            results[minus] = result.conj()
    correction = np.array([results[iq] for iq in requested], dtype=complex).reshape(
        -1, transform.ndof, transform.ndof
    )
    return (
        correction + np.asarray(dyn.dynmats)[requested]
        if get_full_hessian
        else correction
    )


def harmonic_response(dyn, displacements):
    """Harmonic energies in Ry and Fourier forces in Ry/angstrom."""
    forces = -np.einsum("qij,sqj->sqi", np.asarray(dyn.dynmats), displacements)
    forces *= A_TO_BOHR**2
    energies = -0.5 * (
        np.einsum("sqi,sqi->s", forces.real, displacements.real)
        + np.einsum("sqi,sqi->s", forces.imag, displacements.imag)
    )
    return energies, forces


def _precision(modes, temperature, ignore_small_w):
    w = modes.frequencies
    excluded = np.abs(w) < 3e-9 if ignore_small_w else modes.translations
    active = w[~excluded]
    if np.any(active <= 0):
        raise np.linalg.LinAlgError(
            "Nonpositive auxiliary frequencies outside the excluded modes"
        )
    values = np.zeros_like(w)
    values[~excluded] = 2 * active
    if temperature:
        values[~excluded] *= np.tanh(active / (2 * 6.336857346553283e-6 * temperature))
    eigenvectors = modes.eigenvectors * modes.sqrt_mass[:, None]
    return (eigenvectors * values[:, None, :]) @ _adjoint(eigenvectors), values


def sampling_exponent(modes, temperature, displacements, ignore_small_w):
    precision, values = _precision(modes, temperature, ignore_small_w)
    # Work in log space to avoid a spurious 0*inf normalization in large cells.
    frequencies = modes.frequencies[values > 0]
    normalization = frequencies.copy()
    if temperature:
        # The legacy importance prefactor uses the Hartree w_to_a constant,
        # which differs slightly from the convention in GetUpsilonMatrix.
        normalization *= np.tanh(frequencies * 315774.65221921849 / (4 * temperature))
    normalizer = 0.5 * np.log(normalization).sum()
    exponent = np.empty(len(displacements))
    for start in range(0, len(exponent), 128):
        sl = slice(start, start + 128)
        u = displacements[sl]
        contraction = np.einsum("qij,sqj->sqi", precision, u)
        exponent[sl] = (
            normalizer
            - 0.5 * A_TO_BOHR**2 * np.einsum("sqi,sqi->s", u.conj(), contraction).real
        )
    return exponent, np.count_nonzero(values)


def preconditioned_gradient(ensemble):
    modes = ensemble._q_modes
    precision, _ = _precision(modes, ensemble.current_T, ensemble.ignore_small_w)
    ndof = modes.transform.ndof
    shape = (modes.transform.nq, ndof, ndof)
    first = np.zeros(shape, dtype=complex)
    second = np.zeros(shape)
    for start in range(0, ensemble.N, 128):
        sl = slice(start, start + 128)
        u = ensemble.u_disps_qspace[sl].swapaxes(1, 2)
        f = (ensemble.forces_qspace[sl] - ensemble.sscha_forces_qspace[sl]).swapaxes(
            1, 2
        )
        z = np.einsum("qij,sqj->qsi", precision, u)
        f = f.transpose(1, 0, 2)
        rho = ensemble.rho[sl, None]
        first += (z * rho).transpose(0, 2, 1) @ f.conj()
        second += (np.abs(z) ** 2 * rho).transpose(0, 2, 1) @ np.abs(f) ** 2
    total = ensemble.rho.sum()
    gradient = (first + _adjoint(first)) / (2 * total)
    gradient = (gradient + gradient[modes.transform.minus_q].conj()) * 0.5
    # Match the existing Fourier gradient's aggregate error convention.
    error = np.sqrt(np.sum(second / total - gradient**2)) / np.sqrt(total)
    return gradient, error
