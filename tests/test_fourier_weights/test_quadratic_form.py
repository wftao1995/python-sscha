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
