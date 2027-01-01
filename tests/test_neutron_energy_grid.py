import numpy as np
from pytest import approx, mark, raises

from fusion_neutron_utils import neutron_energy_grid, neutron_energy_spectrum


@mark.parametrize("ion_temperature_kev", [0.1, 0.3, 1, 5, 20, 50, 100])
def test_interpolated_spectrum_follows_the_spectrum(ion_temperature_kev):
    energies = neutron_energy_grid(ion_temperature_kev, "keV")
    spectrum = neutron_energy_spectrum(energies, ion_temperature_kev, "keV")
    fine = np.concatenate([np.geomspace(1, 1e5, 2000), np.linspace(1e5, 14e6, 20000)])
    reference = np.array(neutron_energy_spectrum(fine, ion_temperature_kev, "keV"))
    error = np.abs(np.interp(fine, energies, spectrum, right=0.0) - reference)
    assert error.max() < 1e-3 * reference.max()
    assert np.trapezoid(spectrum, energies) == approx(1.0, abs=1e-4)


@mark.parametrize("reaction", ["D+T=n+a", "D+D=n+He3"])
@mark.parametrize("ion_temperature_kev", [0.1, 1, 20, 100])
def test_interpolated_peak_follows_the_peak(ion_temperature_kev, reaction):
    energies = neutron_energy_grid(ion_temperature_kev, "keV", reaction=reaction)
    spectrum = neutron_energy_spectrum(energies, ion_temperature_kev, "keV", reaction=reaction)
    fine = np.linspace(energies[0], energies[-1], 20000)
    reference = np.array(neutron_energy_spectrum(fine, ion_temperature_kev, "keV", reaction=reaction))
    assert np.abs(np.interp(fine, energies, spectrum) - reference).max() < 1e-3 * reference.max()
    assert spectrum[0] < 1e-5 * reference.max() and spectrum[-1] < 1e-5 * reference.max()
    assert np.trapezoid(spectrum, energies) == approx(1.0, abs=1e-3)


@mark.parametrize("num_points", [2, 3, 50, 1000])
def test_number_of_points_and_order(num_points):
    energies = np.array(neutron_energy_grid(10, "keV", num_points=num_points))
    assert len(energies) == num_points
    assert np.all(np.diff(energies) > 0)
    assert energies[0] == approx(1.0)


def test_grid_ends_where_the_spectrum_does():
    end = neutron_energy_grid(10e3)[-1]
    at_end, above_end = neutron_energy_spectrum([end, 1.001 * end], 10e3)
    assert at_end < 1e-6 * neutron_energy_spectrum([4e6], 10e3)[0]
    assert above_end == 0.0


def test_units():
    in_ev = neutron_energy_grid(10e3)
    assert neutron_energy_grid(10, "keV", "MeV") == approx([e / 1e6 for e in in_ev], rel=1e-12)


def test_invalid_inputs():
    with raises(ValueError, match="no neutron"):
        neutron_energy_grid(10e3, reaction="D+D=p+T")
    with raises(ValueError, match="T\\+T=2n\\+a"):
        neutron_energy_grid(10e3, reaction="DT")
    with raises(ValueError, match="positive"):
        neutron_energy_grid(0.0)
    with raises(ValueError, match="at least 2"):
        neutron_energy_grid(10e3, num_points=1)
    with raises(ValueError, match="energy units"):
        neutron_energy_grid(10e3, neutron_energy_units="J")
