import math

import numpy as np
import pytest

import fusion_neutron_utils as fnu

RHO = np.linspace(0, 1, 501)
DENSITY = fnu.plasma_profile(RHO, 1.09e20, 1.0, 2.0, 0.8, 1.09e20, 3e19)
TEMPERATURE = fnu.plasma_profile(RHO, 45.9e3, 8.06, 6.0, 0.8, 6.09e3, 0.1e3)
TOKAMAK = fnu.TokamakShape(906.0, 292.258, 1.557, 0.27, 20.0, 15.0)
STELLARATOR = fnu.StellaratorShape(
    5,
    [(0, 0, 0), (1, 1, 0), (1, 1, 1), (1, -1, -1)],
    [600.0, 150.0, 50.0, 50.0],
    [(1, -1, 0), (1, -1, 1), (1, 1, -1)],
    [150.0, -50.0, 50.0],
)


@pytest.mark.parametrize("shape", [TOKAMAK, STELLARATOR])
def test_neutrons_are_inside_the_plasma(shape):
    source = fnu.PlasmaSource(shape, RHO, DENSITY, TEMPERATURE)
    positions, energies = source.sample(20_000)
    assert positions.shape == (20_000, 3)
    assert energies.shape == (20_000,)
    assert energies.min() > 0
    _, r_mn, _, z_mn = shape.surface_modes(1.0)
    # The sum of the sizes of the terms is the furthest out that the boundary can be
    assert np.hypot(positions[:, 0], positions[:, 1]).max() < np.abs(r_mn).sum()
    assert np.abs(positions[:, 2]).max() < np.abs(z_mn).sum()


@pytest.mark.parametrize("points", [41, 101, 201, 333])
@pytest.mark.parametrize("peaking_factor", [1.0, 1.5, 4.2, 8.06])
def test_temperature_that_ends_at_zero(points, peaking_factor):
    """A profile without a pedestal is 0 on the plasma boundary"""
    rho = np.linspace(0, 1, points)
    density = fnu.plasma_profile(rho, 1.09e20, 1.0)
    temperature = fnu.plasma_profile(rho, 45.9e3, peaking_factor)
    assert temperature[-1] == 0
    assert fnu.PlasmaSource(TOKAMAK, rho, density, temperature).neutron_rate > 0


def test_rates_add_up():
    source = fnu.PlasmaSource(TOKAMAK, RHO, DENSITY, TEMPERATURE)
    rates = source.neutron_rates
    assert set(rates) == {"D+T=n+a", "D+D=n+He3", "T+T=2n+a"}
    assert sum(rates.values()) == pytest.approx(source.neutron_rate)
    # About 17.6 MeV a D+T neutron, and the other reactions have less power
    assert source.fusion_power == pytest.approx(rates["D+T=n+a"] * 17.59e6 * 1.602e-19, rel=0.01)


def test_a_uniform_plasma_has_the_rate_density_times_the_volume():
    source = fnu.PlasmaSource(STELLARATOR, [0, 1], [1e20, 1e20], [2e4, 2e4])
    density = fnu.neutron_emission_density(1e20, 2e4).sum()
    assert source.neutron_rate == pytest.approx(density * STELLARATOR.volume * 1e-6, rel=1e-9)


def test_samples_are_shared_between_the_reactions_by_rate():
    source = fnu.PlasmaSource(TOKAMAK, RHO, DENSITY, TEMPERATURE)
    _, energies = source.sample(200_000, seed=3)
    # D+T neutrons are the only ones above 11 MeV, and none are below
    fraction = source.neutron_rates["D+T=n+a"] / source.neutron_rate
    error = math.sqrt(fraction * (1 - fraction) / len(energies))
    assert np.mean(energies > 11e6) == pytest.approx(fraction, abs=5 * error)


def test_the_seed_sets_the_sample():
    source = fnu.PlasmaSource(TOKAMAK, RHO, DENSITY, TEMPERATURE)
    first, same, other = (source.sample(10, seed=seed)[0] for seed in (1, 1, 2))
    assert np.array_equal(first, same)
    assert not np.array_equal(first, other)


def test_a_sector_has_its_part_of_the_neutrons():
    whole = fnu.PlasmaSource(TOKAMAK, RHO, DENSITY, TEMPERATURE)
    part = fnu.PlasmaSource(TOKAMAK, RHO, DENSITY, TEMPERATURE, start_angle=0.5, rotation_angle=math.pi / 4)
    assert part.neutron_rate == pytest.approx(whole.neutron_rate / 8)
    positions, _ = part.sample(1000)
    angles = np.arctan2(positions[:, 1], positions[:, 0])
    assert angles.min() >= 0.5
    assert angles.max() <= 0.5 + math.pi / 4


def test_the_fuel_sets_the_reactions():
    source = fnu.PlasmaSource(
        TOKAMAK, RHO, DENSITY, TEMPERATURE, deuterium_fraction=1.0, tritium_fraction=0.0
    )
    assert set(source.neutron_rates) == {"D+D=n+He3"}


def test_shape_attributes():
    assert (TOKAMAK.major_radius, TOKAMAK.minor_radius, TOKAMAK.elongation) == (906.0, 292.258, 1.557)
    assert (TOKAMAK.triangularity, TOKAMAK.shafranov_factor, TOKAMAK.vertical_shift) == (0.27, 20.0, 15.0)
    assert TOKAMAK == fnu.TokamakShape(906.0, 292.258, 1.557, 0.27, 20.0, 15.0)
    assert TOKAMAK != fnu.TokamakShape(906.0, 292.258, 1.557, 0.27, 20.0)
    circle = fnu.TokamakShape(600.0, 150.0, 1.0, 0.0)
    assert circle.volume == pytest.approx(2 * math.pi**2 * 600 * 150**2)
    assert STELLARATOR.num_field_periods == 5
    assert STELLARATOR.fit_error is None
    assert STELLARATOR.r_modes.shape == (4, 3)
    assert sorted(STELLARATOR.r_lmn) == [50, 50, 150, 600]
    assert STELLARATOR.z_modes.shape == (3, 3)
    assert sorted(STELLARATOR.z_lmn) == [-50, 50, 150]
    assert "vertical_shift=15" in repr(TOKAMAK)
    assert "num_field_periods=5" in repr(STELLARATOR)
    assert "neutron_rate=" in repr(fnu.PlasmaSource(TOKAMAK, RHO, DENSITY, TEMPERATURE))


def test_shape_from_vmec():
    # R = 600 + 150 rho cos(t) + 50 rho cos(t - 5 phi), and Z the same with sines
    # and the sign of its last term changed, as in the coefficients of a wout file
    rho = np.sqrt(np.linspace(0, 1, 21))
    rmnc = np.stack([np.full(21, 600.0), 150 * rho, 50 * rho], axis=1)
    zmns = np.stack([np.zeros(21), 150 * rho, -50 * rho], axis=1)
    shape = fnu.StellaratorShape.from_vmec(5, [0, 1, 1], [0, 0, 5], rmnc, zmns)
    assert shape.fit_error < 1e-9
    assert shape.volume == pytest.approx(STELLARATOR.volume)
    zeros = np.zeros_like(rmnc)
    assert fnu.StellaratorShape.from_vmec(5, [0, 1, 1], [0, 0, 5], rmnc, zmns, zeros, zeros) == shape


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"rho": [0, 0.5]}, "rho must increase from 0 to 1"),
        ({"rho": [0, 0.5, 0.5, 1]}, "rho must increase from 0 to 1"),
        ({"rho": [[0, 1]]}, "rho must have 1 dimension, not 2"),
        ({"ion_density": [1e20]}, "ion_density must have a value for each rho, but there are 1 and 2"),
        ({"ion_density": [1e20, -1]}, "ion_density must be finite and not negative"),
        ({"ion_temperature": [float("nan"), 1e4]}, "ion_temperature must be finite and not negative"),
        ({"ion_temperature": [0, 0]}, "emits no neutrons"),
        ({"deuterium_fraction": 0.7}, "do not sum to 1.0"),
        ({"rotation_angle": 0.0}, "rotation_angle must be"),
        ({"shells": 0}, "shells must be at least 1"),
    ],
)
def test_bad_plasmas_are_refused(arguments, message):
    plasma = {"shape": TOKAMAK, "rho": [0, 1], "ion_density": [1e20, 1e19], "ion_temperature": [2e4, 1e3]}
    with pytest.raises(ValueError, match=message):
        fnu.PlasmaSource(**{**plasma, **arguments})


def test_bad_shapes_are_refused():
    with pytest.raises(ValueError, match="minor_radius must be less than major_radius"):
        fnu.TokamakShape(100, 200, 1.5, 0.3)
    with pytest.raises(ValueError, match="num_field_periods must be at least 1"):
        fnu.StellaratorShape(0, [(0, 0, 0)], [600.0], [(1, -1, 0)], [100.0])
    with pytest.raises(ValueError, match="rmnc must have 2 dimensions, not 1"):
        fnu.StellaratorShape.from_vmec(1, [0], [0], [1.0], [[0.0]])
    for shape in (TOKAMAK, STELLARATOR):
        with pytest.raises(ValueError, match="rho must be from 0"):
            shape.surface_modes(1.1)
