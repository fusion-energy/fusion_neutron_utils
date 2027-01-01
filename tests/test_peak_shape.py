"""The shape of the D+T and D+D peaks, against a calculation from the collisions of the ions"""

import numpy as np
from pytest import approx, mark

from fusion_neutron_utils import (
    neutron_energy_mean_and_std_dev,
    neutron_energy_spectrum,
)

# Rest energies of the bare nuclei in keV, CODATA 2018
NEUTRON, ALPHA, HELION = 939565.42052, 3727379.4066, 2808391.60743
DEUTERON, TRITON = 1875612.94257, 2808921.13298
# Bosch and Hale, Nucl. Fusion 32, 611 (1992), Table IV
CROSS_SECTION = {
    "D+T=n+a": (34.3827, (6.927e4, 7.454e8, 2.050e6, 5.2002e4, 0.0), (6.38e1, -9.95e-1, 6.981e-5, 1.728e-4)),
    "D+D=n+He3": (31.3970, (5.3701e4, 3.3027e2, -1.2706e-1, 2.9327e-5, -2.5151e-9), (0, 0, 0, 0)),
}


def exact_fractions(edges, temperature, reaction):
    """Fraction of the neutrons in each energy bin (keV), from two ions with the
    velocities of a Maxwellian, the fusion cross section and relativistic two-body
    kinematics. Neutrons go in all directions alike in the centre of mass frame."""
    target, residual = (TRITON, ALPHA) if reaction == "D+T=n+a" else (DEUTERON, HELION)
    total = DEUTERON + target
    gamow, a, b = CROSS_SECTION[reaction]
    relative = np.linspace(0.05, 150 + 20 * temperature, 400)  # kinetic energy in the centre of mass
    s_factor = np.polyval(a[::-1], relative) / (1 + relative * np.polyval(b[::-1], relative))
    weight = s_factor * np.exp(-gamow / np.sqrt(relative) - relative / temperature)
    weight /= weight.sum()
    x = np.linspace(0, 6.5, 401)[1:]  # speed of the centre of mass, in thermal speeds
    speed = x * np.sqrt(temperature / total)
    speed_weight = x**2 * np.exp(-(x**2) / 2)
    speed_weight /= speed_weight.sum()

    energy = total + relative
    neutron = (energy**2 + NEUTRON**2 - residual**2) / (2 * energy)
    momentum = np.sqrt(neutron**2 - NEUTRON**2)
    gamma = 1 / np.sqrt(1 - speed**2)
    below = np.zeros(len(edges))
    for w, e, p in zip(weight, neutron, momentum):
        # Uniform between the energies of a neutron sent straight backwards and forwards
        lowest, highest = gamma * (e - speed * p) - NEUTRON, gamma * (e + speed * p) - NEUTRON
        below += w * np.clip((edges[:, None] - lowest) / (highest - lowest), 0, 1) @ speed_weight
    return np.diff(below)


@mark.parametrize(
    "reaction, temperature, tolerance",
    [
        ("D+T=n+a", 10, 1e-3),
        ("D+T=n+a", 20, 1e-3),
        ("D+T=n+a", 50, 1e-3),
        ("D+D=n+He3", 2, 1e-3),
        ("D+D=n+He3", 10, 1e-3),
        ("D+D=n+He3", 20, 2e-3),
    ],
)
def test_peak_has_the_exact_shape(reaction, temperature, tolerance):
    mean, std_dev = neutron_energy_mean_and_std_dev(temperature, "keV", "keV", reaction)
    edges = np.linspace(mean - 5 * std_dev, mean + 5 * std_dev, 201)
    middle, width = (edges[1:] + edges[:-1]) / 2, edges[1] - edges[0]
    exact = exact_fractions(edges, temperature, reaction)
    assert exact.sum() == approx(1, abs=1e-5)
    # Simpson's rule in each bin
    ends, middles = (
        np.array(neutron_energy_spectrum(energies, temperature, "keV", "keV", reaction)) for energies in (edges, middle)
    )
    peak = (ends[1:] + ends[:-1] + 4 * middles) * width / 6
    gaussian = np.exp(-(((middle - mean) / std_dev) ** 2) / 2) * width / (std_dev * np.sqrt(2 * np.pi))

    error = np.abs(peak - exact).max() / exact.max()
    assert error < tolerance
    assert error < 0.15 * np.abs(gaussian - exact).max() / exact.max()
    # The far tails, where a Gaussian is off by tens of percent
    for tail in (middle > mean + 3 * std_dev, middle < mean - 3 * std_dev):
        assert peak[tail].sum() == approx(exact[tail].sum(), rel=0.03)


@mark.parametrize("reaction", ["D+T=n+a", "D+D=n+He3"])
def test_peak_has_the_mean_and_standard_deviation(reaction):
    mean, std_dev = neutron_energy_mean_and_std_dev(40, "keV", "keV", reaction)
    energies = np.linspace(mean - 8 * std_dev, mean + 8 * std_dev, 4001)
    spectrum = np.array(neutron_energy_spectrum(energies, 40, "keV", "keV", reaction))
    assert np.trapezoid(spectrum, energies) == approx(1, abs=1e-9)
    assert np.trapezoid(spectrum * energies, energies) == approx(mean, rel=1e-9)
    assert np.trapezoid(spectrum * (energies - mean) ** 2, energies) == approx(std_dev**2, rel=1e-7)
