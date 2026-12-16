import numpy as np
import pytest

from sscha import JuliaExt


@pytest.mark.julia
@pytest.mark.skipif(not JuliaExt.available(), reason="Julia backend disabled")
def test_quadratic_form_matches_separate_kernels():
    jl = JuliaExt.get_main()
    rng = np.random.default_rng(2026)
    scale = np.float64(1.889726)
    for n, modes, nq in [(1, 3, 1), (17, 6, 9)]:
        def sample(shape):
            return rng.normal(size=shape) + 1j * rng.normal(size=shape)

        y = sample((modes, modes, nq))
        u = sample((n, modes, nq))
        v = jl.multiply_matrix_vector_fourier(y, u)
        expected = jl.multiply_vector_vector_fourier(u * scale, v * scale)
        actual = jl.quadratic_form_fourier(y, u, scale)
        np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=1e-13)


@pytest.mark.julia
@pytest.mark.skipif(not JuliaExt.available(), reason="Julia backend disabled")
def test_harmonic_force_energy_reduction():
    from cellconstructor.Units import BOHR_TO_ANGSTROM, A_TO_BOHR

    jl = JuliaExt.get_main()
    rng = np.random.default_rng(25)
    dyn = rng.normal(size=(6, 6, 5)) + 1j * rng.normal(size=(6, 6, 5))
    u = rng.normal(size=(17, 6, 5)) + 1j * rng.normal(size=(17, 6, 5))
    expected = -jl.multiply_matrix_vector_fourier(dyn, u) / BOHR_TO_ANGSTROM
    energy = -0.5 * jl.multiply_vector_vector_fourier(expected / A_TO_BOHR, u)
    forces, actual = jl.harmonic_forces_energy_fourier(
        dyn, u, np.float64(BOHR_TO_ANGSTROM), np.float64(A_TO_BOHR))
    np.testing.assert_allclose(forces, expected, rtol=1e-13, atol=1e-12)
    np.testing.assert_allclose(actual, energy, rtol=1e-13, atol=1e-12)
