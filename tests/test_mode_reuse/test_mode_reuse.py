import numpy as np
import pytest
from cellconstructor import Phonons, Structure
from sscha import JuliaExt
from sscha.Ensemble import Ensemble
from sscha.SchaMinimizer import SSCHA_Minimizer


@pytest.fixture
def ensemble():
    s = Structure.Structure(2)
    s.unit_cell = np.eye(3) * 4
    s.coords[1] = 2.0
    s.atoms[:] = ["Au", "Ag"]
    s.build_masses()
    dyn = Phonons.Phonons(s)
    dyn.dynmats[0] = np.diag(np.arange(1.0, 7.0))
    return Ensemble(dyn, 300)


def test_print_info_reuses_only_valid_spectra(ensemble, monkeypatch):
    m = SSCHA_Minimizer(ensemble)
    original = Phonons.Phonons.DiagonalizeSupercell
    calls = []

    def count(dyn):
        calls.append(dyn)
        return original(dyn)

    monkeypatch.setattr(Phonons.Phonons, "DiagonalizeSupercell", count)
    before = ensemble.current_w.copy()
    m.print_info()
    assert not calls
    np.testing.assert_array_equal(before, ensemble.current_w)
    m.dyn.dynmats[0][0, 0] += 1.0
    m.print_info()
    assert calls == [m.dyn]


@pytest.mark.parametrize("small", [True, False])
def test_frequency_checks(ensemble, small):
    m = SSCHA_Minimizer(ensemble)
    ensemble.ignore_small_w = small
    assert not m.check_imaginary_frequencies()
    ensemble.current_w[0] *= -1
    assert m.check_imaginary_frequencies()
    ensemble.current_w[:] = 0.0
    ensemble.ignore_small_w = True
    assert not m.check_imaginary_frequencies()


@pytest.mark.julia
@pytest.mark.skipif(not JuliaExt.available(), reason="Requires Julia")
def test_reference_invalidation(ensemble):
    e = ensemble
    e.u_disps_original_qspace = np.ones((4, 6, 1), dtype=complex)
    scale = np.float64(1.889726)
    ref = e._reference_uYu(scale)
    assert e._reference_uYu(scale) is ref
    e.u_disps_original_qspace[0] *= 2
    np.testing.assert_allclose(e._reference_uYu(scale)[0], 4 * ref[0])
    for field in ("T0", "mass", "frequency", "polarization", "population"):
        previous = e._reference_uYu(scale)
        if field == "T0":
            e.T0 = 900
        elif field == "mass":
            e.dyn_0.structure.masses["Ag"] *= 1.2
        elif field == "frequency":
            e.w_q_0[0, 0] *= 1.1
        elif field == "polarization":
            e.pols_q_0[:, 0, :] *= 1.2
        else:
            e.u_disps_original_qspace = e.u_disps_original_qspace[::2]
        current = e._reference_uYu(scale)
        assert current is not previous
        e._reference_quadratic = None
        np.testing.assert_array_equal(current, e._reference_uYu(scale))
