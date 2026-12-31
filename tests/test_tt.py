import numpy as np
from pytest import approx, raises

from fusion_neutron_utils import (
    mean_neutron_energy,
    neutron_energy_spectrum,
    neutron_rate_from_fusion_power,
    reactivity,
    relative_neutron_rates,
    relative_reaction_rates,
)

# Hale T+T reactivity in m^3/s at tabulated temperatures, as given by NeSST reac_TT
hale_table = {1: 1.8436e-29, 10: 4.0283e-25, 100: 1.9340e-23}


def test_tt_reactivity_matches_hale_table():
    for ion_temperature_kev, expected in hale_table.items():
        result = reactivity(ion_temperature_kev, "keV", "m^3/s", "T+T=2n+a")
        assert result == approx(expected, rel=1e-4, abs=0)


def test_tt_reactivity_interpolates_between_table_points():
    low = reactivity(10, "keV", "m^3/s", "T+T=2n+a")
    high = reactivity(100, "keV", "m^3/s", "T+T=2n+a")
    middle = reactivity(30, "keV", "m^3/s", "T+T=2n+a")
    assert low < middle < high


def test_tt_reactivity_outside_table_raises():
    with raises(ValueError, match="tabulated"):
        reactivity(2000, "keV", "m^3/s", "T+T=2n+a")


def test_tt_reactivity_only_hale_equation():
    assert reactivity(10, "keV", "m^3/s", "T+T=2n+a", "Hale") == reactivity(10, "keV", "m^3/s", "T+T=2n+a")
    with raises(ValueError, match="Hale"):
        reactivity(10, "keV", "m^3/s", "T+T=2n+a", "Bosch-Hale")


def test_tt_spectrum_matches_nesst():
    # NeSST dNdE_TT at 10 keV, converted to per MeV
    nesst = {2: 0.12771561460611056, 4: 0.1318181805159505, 6: 0.12147579209254876, 8: 0.08710691182086254}
    result = neutron_energy_spectrum(list(nesst.keys()), 10, "keV", "MeV")
    assert result == approx(list(nesst.values()), rel=1e-3, abs=0)


def test_tt_spectrum_normalised():
    energies_ev = np.linspace(0, 12e6, 4000)
    for ion_temperature_kev in (1, 10, 50):
        spectrum = neutron_energy_spectrum(list(energies_ev), ion_temperature_kev, "keV", "eV")
        assert np.trapezoid(spectrum, energies_ev) == approx(1.0, rel=1e-3)


def test_tt_spectrum_units():
    in_ev = neutron_energy_spectrum([4e6], 10e3, "eV", "eV")[0]
    in_mev = neutron_energy_spectrum([4.0], 10, "keV", "MeV")[0]
    assert in_mev == approx(in_ev * 1e6, rel=1e-12, abs=0)


def test_tt_spectrum_invalid_inputs():
    with raises(ValueError, match="T\\+T=2n\\+a"):
        neutron_energy_spectrum([14e6], 10e3, reaction="D+T=n+a")
    with raises(ValueError, match="non-negative"):
        neutron_energy_spectrum([-1.0], 10e3)
    with raises(ValueError, match="positive"):
        neutron_energy_spectrum([1e6], 0.0)


def test_tt_relative_reaction_rate():
    # rate_TT / rate_DT = (f_T^2 / 2 * <sigma v>_TT) / (f_D * f_T * <sigma v>_DT)
    dt, _, _, tt = relative_reaction_rates(10, "keV", deuterium_fraction=0.5, tritium_fraction=0.5)
    expected = 0.5 * reactivity(10, "keV", "m^3/s", "T+T=2n+a") / reactivity(10, "keV", "m^3/s", "D+T=n+a")
    assert tt / dt == approx(expected, rel=1e-9, abs=0)


def test_tt_spectrum_accepts_numpy_array():
    energies = np.linspace(1e6, 5e6, 5)
    from_array = neutron_energy_spectrum(energies, 10e3)
    from_list = neutron_energy_spectrum(list(energies), 10e3)
    assert from_array == approx(from_list, rel=1e-12, abs=0)


def gamow_form(ion_temperature_kev):
    return ion_temperature_kev ** (-2 / 3) * np.exp(-21.519123 / ion_temperature_kev ** (1 / 3))


def test_gamow_form_reproduces_low_end_of_tt_table():
    # the form used below the table, checked where there is table data
    at_table_edge = reactivity(0.1, "keV", "m^3/s", "T+T=2n+a")
    for ion_temperature_kev in (0.12, 0.15, 0.2, 0.3):
        expected = at_table_edge * gamow_form(ion_temperature_kev) / gamow_form(0.1)
        assert reactivity(ion_temperature_kev, "keV", "m^3/s", "T+T=2n+a") == approx(expected, rel=5e-3, abs=0)


def test_tt_reactivity_below_table_is_extrapolated():
    at_table_edge = reactivity(0.1, "keV", "m^3/s", "T+T=2n+a")
    for ion_temperature_kev in (0.09, 0.05, 0.02):
        expected = at_table_edge * gamow_form(ion_temperature_kev) / gamow_form(0.1)
        assert reactivity(ion_temperature_kev, "keV", "m^3/s", "T+T=2n+a") == approx(expected, rel=1e-6, abs=0)


def test_tritium_rich_fuel_is_continuous_at_tt_table_edge():
    # T+T gives most of the neutrons for this fuel, so a step in its reactivity would show
    below, above = 0.1 * (1 - 1e-9), 0.1
    fuel = {"deuterium_fraction": 1e-4, "tritium_fraction": 1 - 1e-4}
    assert relative_neutron_rates(above, "keV", **fuel)[-1] == approx(0.836, abs=1e-3)
    assert relative_neutron_rates(below, "keV", **fuel) == approx(relative_neutron_rates(above, "keV", **fuel), rel=1e-6)
    for function in (mean_neutron_energy, lambda *args, **kwargs: neutron_rate_from_fusion_power(1e6, *args, **kwargs)):
        assert function(below, "keV", **fuel) == approx(function(above, "keV", **fuel), rel=1e-6)


def test_fuel_mix_rates_below_tt_table():
    assert 0 < relative_neutron_rates(0.09, "keV")[-1] < 1e-3
    assert sum(relative_reaction_rates(0.09, "keV")) == approx(1.0)
    assert neutron_rate_from_fusion_power(1e6, 0.09, "keV") > 0
    assert mean_neutron_energy(0.09, "keV") > 0


def test_pure_tritium_below_tt_table():
    result = relative_neutron_rates(0.09, "keV", deuterium_fraction=0.0, tritium_fraction=1.0)
    assert result == approx([0.0, 0.0, 0.0, 1.0])


def test_all_rates_zero_raises():
    # every reactivity underflows to zero at this temperature
    with raises(ValueError, match="zero"):
        relative_neutron_rates(1e-6, "keV")
