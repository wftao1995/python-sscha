"""Compare translation-sector methods with the installed dense implementation."""

import numpy as np
import pytest

from cellconstructor import Phonons, Structure
from cellconstructor.Fourier import FourierModes, SupercellFourier
from sscha.Ensemble import Ensemble
from sscha.QSpace import symmetrize_blocks


def crystal(nq):
    structure = Structure.Structure(2)
    structure.unit_cell = np.diag([3.1, 4.2, 5.3])
    structure.coords[1] = structure.unit_cell.diagonal() / 2
    structure.atoms = ["Na", "Cl"]
    structure.build_masses()
    dyn = Phonons.Phonons(structure, nq)
    dyn.q_tot = list(Phonons.symmetries.GetQGrid(structure.unit_cell, (nq, 1, 1)))
    dyn.q_stars = [[q] for q in dyn.q_tot]
    for i, q in enumerate(dyn.q_tot):
        k = 0.02 * (1 - np.cos(2 * np.pi * (q @ structure.unit_cell[0])))
        dyn.dynmats[i] = np.kron(
            [[1.0, -1.0], [-1.0, 1.0]], np.eye(3) * 0.09
        ) + k * np.eye(6)
    dyn.dynmats = list(
        symmetrize_blocks(
            dyn, np.asarray(dyn.dynmats), SupercellFourier.from_phonons(dyn)
        )
    )
    return dyn


@pytest.mark.parametrize("temperature", [0, 300])
def test_sample_covariance(temperature):
    dyn = crystal(3)
    modes = FourierModes(dyn)
    transform = modes.transform
    size = transform.nq * transform.ndof
    root = modes.sample_displacements(np.eye(size), temperature)
    w, vectors = dyn.DiagonalizeSupercell()
    structure = dyn.structure.generate_supercell(dyn.GetSupercell())
    active = ~structure.get_asr_modes(vectors)
    w = w[active]
    variance = Phonons.BOHR_TO_ANGSTROM**2 / (2 * w)
    if temperature:
        variance /= np.tanh(w / (2 * 6.336857346553283e-6 * temperature))
    vectors = vectors[:, active] / np.sqrt(
        np.repeat(structure.get_masses_array(), 3)[:, None]
    )
    np.testing.assert_allclose(
        root.T @ root, (vectors * variance) @ vectors.T, atol=1e-13
    )


@pytest.mark.parametrize("include_v4", [False, True])
def test_curvature_matches_dense(include_v4):
    np.random.seed(28)
    dyn = crystal(3)
    ens = Ensemble(dyn, 160)
    ens.generate(50, evenodd=False)
    energy, force = dyn.get_energy_forces(None, displacement=ens.u_disps)
    ens.energies[:] = energy
    rng = np.random.default_rng(55)
    ens.forces[:] = force + rng.normal(size=force.shape) * 0.002
    ens.sscha_forces[:] = force
    ens.rho[:] = rng.uniform(0.7, 1.4, len(force))
    qspace = ens.get_free_energy_hessian(
        method="qspace", include_v4=include_v4, get_full_hessian=False
    )
    selected = ens.get_free_energy_hessian_qspace(
        include_v4, [2, 0, 2], batch_size=9, get_full_hessian=False
    )
    dense = ens.get_free_energy_hessian(include_v4=include_v4, get_full_hessian=False)
    np.testing.assert_allclose(qspace.dynmats, dense.dynmats, atol=1e-11, rtol=2e-6)
    np.testing.assert_allclose(
        selected, np.array(qspace.dynmats)[[2, 0, 2]], atol=1e-12
    )


def test_qspace_ensemble_iteration_matches_dense(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    from sscha.SchaMinimizer import SSCHA_Minimizer

    np.random.seed(257)
    dyn = crystal(3)
    dense = Ensemble(dyn, 200)
    dense.generate(32)
    actual = Ensemble(dyn, 200, qspace=True)
    actual.init_from_structures(dense.structures)
    rng = np.random.default_rng(22)
    random_force = rng.normal(size=dense.forces.shape) * 0.02
    stress = rng.normal(size=dense.stresses.shape) * 0.01
    stress += stress.transpose(0, 2, 1).copy()
    for e in (dense, actual):
        e.forces[:] = random_force
        e.stresses[:] = stress
        e.energies[:] = 0.5
        e.force_computed[:] = True
        e.stress_computed[:] = True
        e.init()
    trial = dyn.Copy()
    trial.dynmats = [k * 1.01 for k in trial.dynmats]
    trial.structure.coords[1, 2] += 0.007
    dense.update_weights(trial, 210)
    np.testing.assert_allclose(
        actual.get_harmonic_free_energy(), dyn.GetHarmonicFreeEnergy(200), atol=1e-12
    )

    def fail(*args, **kwargs):
        raise AssertionError("The q-space run allocated a dense eigenbasis")

    original_gradient = dense.get_preconditioned_gradient()
    dense_stress = dense.get_stress_tensor()
    expected = dense.get_free_energy()
    with monkeypatch.context() as m:
        m.setattr(Phonons.Phonons, "DiagonalizeSupercell", fail)
        actual.update_weights_fourier(trial, 210)
        np.testing.assert_allclose(
            actual.sscha_energies, dense.sscha_energies, atol=1e-12
        )
        np.testing.assert_allclose(actual.sscha_forces, dense.sscha_forces, atol=1e-12)
        np.testing.assert_allclose(actual.rho, dense.rho, atol=1e-10)
        np.testing.assert_allclose(actual.get_free_energy(), expected, atol=1e-12)
        np.testing.assert_allclose(actual.get_stress_tensor(), dense_stress, atol=1e-12)
        np.testing.assert_allclose(
            actual.get_fourier_gradient()[0], original_gradient, atol=1e-10, rtol=1e-8
        )
        minim = SSCHA_Minimizer(actual)
        minim.use_spglib = True
        minim.minim_struct = False
        minim.init(init_timer=False)
        minim.max_ka = 1
        minim.set_minimization_step(1e-4)
        minim.run(verbose=0)
        assert actual.current_pols is None and not minim.check_imaginary_frequencies()


def test_batched_realspace_gradient_matches_fortran():
    import SCHAModules
    from sscha.Ensemble import _realspace_gradient

    rng = np.random.default_rng(31)
    freq = np.linspace(0.0008, 0.003, 6)
    pols, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    trans = np.array([True, False, False, True, False, False])
    mass = np.array([17.0, 35.0])
    kinds = np.array([2, 1], dtype=np.intc)
    r = rng.uniform(0.3, 1.7, 131)
    u, f = rng.normal(size=(2, 131, 2, 3))
    for T in (0, 340):
        ref = SCHAModules.get_gradient_supercell_new(
            r, u, f, freq, pols, trans, T, mass, kinds, "err_yesrho", 131, 2, 6, 2
        )
        result = _realspace_gradient(r, u, f, freq, pols, trans, T, mass[kinds - 1])
        np.testing.assert_allclose(result, ref, atol=1e-12)


@pytest.mark.parametrize("previously_computed", [0, 3])
def test_qspace_compute_ensemble_batches(previously_computed):
    class HarmonicBatch:
        def compute_ensemble(self, batch, calculator, get_stress):
            batch.energies[:], batch.forces[:] = calculator.get_energy_forces(
                None, displacement=batch.u_disps
            )
            batch.stresses[:] = 0
            batch.force_computed[:] = True
            batch.stress_computed[:] = get_stress

    dyn = crystal(3)
    ens = Ensemble(dyn, 150, qspace=True)
    ens.generate(8)
    reference_positions = ens.xats.copy()
    ens.energies[:], ens.forces[:] = dyn.get_energy_forces(
        None, displacement=ens.u_disps
    )
    ens.force_computed[:previously_computed] = True
    ens.stress_computed[:previously_computed] = True
    ens.compute_ensemble(dyn, cluster=HarmonicBatch(), verbose=False)

    np.testing.assert_array_equal(ens.xats, reference_positions)
    np.testing.assert_allclose(ens.forces, ens.sscha_forces, atol=1e-12)
    np.testing.assert_allclose(ens.rho, 1)
    assert ens.force_computed.all()
    assert ens.stress_computed.all()
    assert np.isfinite(ens.get_fourier_gradient()[0]).all()


@pytest.mark.parametrize("include_v4", [False, True])
def test_streamed_curvature_folds_centered_cell_with_mixed_pairs(monkeypatch, include_v4):
    from sscha import StaticHessian

    dyn = crystal(3)
    dyn.structure.atoms = ["Na", "Na"]
    dyn.structure.build_masses()
    for index, q in enumerate(dyn.q_tot):
        angle = 2 * np.pi * (q @ dyn.structure.unit_cell[0])
        diagonal = 0.18 + 0.05 * (1 - np.cos(angle))
        coupling = -0.09 * (1 + np.exp(-1j * angle))
        block = [[diagonal, coupling], [coupling.conjugate(), diagonal]]
        dyn.dynmats[index] = np.kron(block, np.eye(3))

    supercell, atom_map = dyn.structure.generate_supercell(dyn.GetSupercell(), get_itau=True)
    transform = SupercellFourier(dyn.structure, supercell, dyn.q_tot, atom_map)
    _, primitive, _ = StaticHessian._primitive_grid(dyn, supercell, atom_map, transform)
    assert (primitive.nq, primitive.nat) == (6, 1)

    # Exercise equal and unequal weights, broken pairing, and a partial batch.
    ens = Ensemble(dyn, 120)
    rng = np.random.default_rng(91)
    u = rng.normal(scale=0.04, size=(4, supercell.N_atoms, 3))
    displacements = np.stack((u, -u), axis=1).reshape(8, supercell.N_atoms, 3)[:-1]
    displacements[4, 0, 0] += 0.01
    structures = []
    for displacement in displacements:
        config = supercell.copy()
        config.coords += displacement
        structures.append(config)
    ens.init_from_structures(structures)
    ens.forces[:] = ens.sscha_forces + rng.normal(scale=0.01, size=ens.xats.shape)
    ens.rho = np.array([0.7, 0.7, 0.8, 1.2, 1.1, 1.1, 0.9])
    # One frame per batch and the conventional grid give an independent
    # contraction over both members of each antithetic pair.
    with monkeypatch.context() as patch:
        patch.setattr(StaticHessian, "_primitive_grid", lambda d, sc, mapping, grid: (d, grid, None))
        reference = ens.get_free_energy_hessian_qspace(include_v4, get_full_hessian=False, batch_size=1)
    before = [x.copy() for x in (ens.xats, ens.forces, ens.rho)]
    actual = ens.get_free_energy_hessian_qspace(
        include_v4, q_indices=[2, 0, 2, 1], get_full_hessian=False, batch_size=5, workers=2,
    )
    np.testing.assert_allclose(actual, reference[[2, 0, 2, 1]], atol=1e-13, rtol=1e-10)
    for original, after in zip(before, (ens.xats, ens.forces, ens.rho)):
        np.testing.assert_array_equal(original, after)
