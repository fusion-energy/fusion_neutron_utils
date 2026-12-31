import numpy as np
import pytest
from pytest import approx

from fusion_neutron_utils import (
    neutron_emission_density,
    plasma_profile,
    reaction_rate_density,
    reactivity,
    relative_neutron_rates,
)

PEDESTAL = {
    "centre": 45.9, "peaking_factor": 8.06, "beta": 6, "pedestal_radius": 0.8, "pedestal": 6.09, "separatrix": 0.1
}


def test_parabolic_profile():
    assert plasma_profile(0.5, centre=8.0, peaking_factor=1.0) == 6.0
    assert plasma_profile(1, centre=8.0, peaking_factor=1.0) == 0.0
    assert isinstance(plasma_profile(0.5, centre=8.0, peaking_factor=1.0), float)


def test_pedestal_profile():
    values = plasma_profile([0.0, 0.8, 0.9, 1.0], **PEDESTAL)
    assert values == approx([45.9, 6.09, (6.09 + 0.1) / 2, 0.1])


def test_profile_keeps_the_shape_of_an_array():
    radius = np.linspace(0, 1, 6).reshape(2, 3)
    values = plasma_profile(radius, **PEDESTAL)
    assert values.shape == (2, 3)
    assert values[1, 0] == plasma_profile(float(radius[1, 0]), **PEDESTAL)


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"radius": 1.1, "centre": 1, "peaking_factor": 1}, "radius is normalised"),
        ({"radius": 0.5, "centre": -1, "peaking_factor": 1}, "centre must be"),
        ({"radius": 0.5, "centre": 1, "peaking_factor": 1, "pedestal": 0.5}, "given together"),
        ({"radius": 0.5, "centre": 1, "peaking_factor": 1, "beta": 6}, "only for a profile with a pedestal"),
        (dict(PEDESTAL, radius=0.5, pedestal_radius=233.8), "pedestal_radius is normalised"),
    ],
)
def test_profile_errors(arguments, message):
    with pytest.raises(ValueError, match=message):
        plasma_profile(**arguments)


def test_rates_over_a_plasma():
    radius = np.linspace(0, 1, 11)
    density = plasma_profile(radius, centre=1e20, peaking_factor=1)
    temperature = plasma_profile(radius, centre=20, peaking_factor=1.5)
    rates = reaction_rate_density(density, temperature, temperature_units="keV")
    assert rates.shape == (4, 11)
    assert rates[0, :-1] == approx(0.25 * density[:-1] ** 2 * reactivity(temperature[:-1], "keV"))
    assert (rates[:, -1] == 0).all()

    neutrons = neutron_emission_density(density, temperature, temperature_units="keV")
    assert neutrons == approx(rates * np.array([1, 1, 0, 2])[:, None])


def test_rates_match_the_relative_ones():
    fuel = {"deuterium_fraction": 0.7, "tritium_fraction": 0.3}
    neutrons = neutron_emission_density(1e20, 15e3, **fuel)
    assert neutrons.shape == (4,)
    assert neutrons / neutrons.sum() == approx(relative_neutron_rates(15e3, **fuel))


def test_one_number_goes_with_every_value_of_an_array():
    rates = reaction_rate_density(1e20, [5e3, 10e3])
    assert (rates == reaction_rate_density([1e20, 1e20], [5e3, 10e3])).all()
    assert reaction_rate_density([1e20, 2e20], 10e3)[:, 1] == approx(4 * rates[:, 1])


@pytest.mark.parametrize(
    "density, temperature, message",
    [
        (-1e20, 1e4, "ion_density must be finite"),
        (1e20, -1e4, "Ion temperature must be positive"),
        ([1e20, 1e20], [1e4, 1e4, 1e4], "same shape"),
    ],
)
def test_rate_errors(density, temperature, message):
    for function in (reaction_rate_density, neutron_emission_density):
        with pytest.raises(ValueError, match=message):
            function(density, temperature)
