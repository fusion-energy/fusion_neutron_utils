[![CI Python testing](https://github.com/fusion-energy/fusion_neutron_utils/actions/workflows/ci-python.yml/badge.svg)](https://github.com/fusion-energy/fusion_neutron_utils/actions/workflows/ci-python.yml) [![CI Rust testing](https://github.com/fusion-energy/fusion_neutron_utils/actions/workflows/ci-rust.yml/badge.svg)](https://github.com/fusion-energy/fusion_neutron_utils/actions/workflows/ci-rust.yml)

A package for calculating neutron properties from DT, DD and TT fusion reactions.

This package accurately calculates the neutron energies and distributions by accounting for the plasma temperature.

- mean neutron energy and standard deviation for D+T and D+D
- T+T neutron energy spectrum
- thermal reactivity for D+T, both D+D branches and T+T
- relative reaction rates and relative neutron rates for a D/T fuel mix
- energy released and neutrons emitted per reaction (Q-values)
- neutron emission rate for a fusion power, used to normalise OpenMC tallies
- mean energy of all emitted neutrons for a D/T fuel mix
- ion density and temperature profiles, and the reactions and neutrons per m^3 per second they give
- the positions and energies of the neutrons from a tokamak or stellarator plasma

A Python :snake: package with a Rust :crab: backend, which can also be [used from Rust](#use-from-rust).

The package makes use of the [Sadler-Van Belle formula](https://doi.org/10.1016/j.fusengdes.2012.02.025) and [Bosch-Hale](https://doi.org/10.1088/0029-5515%2F32%2F4%2FI07) parametrization for reactivity. For energy distributions [Ballabio](https://doi.org/10.1088/0029-5515/38/11/310) is used. The TT reactivity (Hale) and TT spectrum data are taken from [NeSST](https://github.com/aidancrilly/NeSST) (MIT license).

This package has been inspired by the [NeSST package](https://github.com/aidancrilly/NeSST).

## Install

```bash
pip install fusion_neutron_utils
```

## Usage

The functions take a single ion temperature and return Python floats or lists, except `reactivity`, `plasma_profile`, `reaction_rate_density` and `neutron_emission_density`, which also take arrays. Temperatures default to eV and energies to eV, use the `temperature_units` and `neutron_energy_units` arguments to change these. See the [Reference](#reference) section for all accepted values.

### Neutron energy for D+T and D+D

The mean neutron energy and its standard deviation, from the Ballabio fits.

```python
from fusion_neutron_utils import neutron_energy_mean_and_std_dev
neutron_energy_mean_and_std_dev(
    reaction='D+T=n+a',
    ion_temperature=30e3,
    temperature_units='eV',
    neutron_energy_units='eV'
)
>>>(14092196.942891473, 413861.375751198)
```

### Neutron energy spectrum

The spectrum dN/dE of the neutrons from one reaction, normalised to integrate to 1, at a list (or numpy array) of energies.

- D+T and D+D have a peak with the mean and standard deviation above. It is slightly lopsided, with more neutrons far above the mean than far below it, as the speed of the neutrons is a Gaussian rather than their energy. At 20 keV the D+T peak is within 0.05% of its height of an exact calculation from the collisions of the ions, and a Gaussian with the same mean and standard deviation is within 0.9%. A Gaussian has 14% too few neutrons more than 3 standard deviations above the mean.
- T+T has three bodies in the final state, so its neutrons have a continuous spectrum rather than a peak.

The spectrum can be used in an [openmc.stats.Tabular](https://docs.openmc.org/en/stable/pythonapi/generated/openmc.stats.Tabular.html) energy distribution.

```python
from fusion_neutron_utils import neutron_energy_spectrum
neutron_energy_spectrum(
    energies=[2.0, 4.0, 6.0],
    ion_temperature=10,
    temperature_units='keV',
    neutron_energy_units='MeV',
    reaction='T+T=2n+a',
)
>>>[0.12770960205659812, 0.1318122754001592, 0.12147037216888906]
```

`neutron_energy_grid` gives a good set of energies to tabulate the spectrum of any of the three reactions at. The points are closest together where the spectrum curves the most, so 200 points (the default) are enough to interpolate it to within 0.1% of its peak:

```python
from fusion_neutron_utils import neutron_energy_grid, neutron_energy_spectrum
energies = neutron_energy_grid(ion_temperature=10, temperature_units='keV', num_points=200)
spectrum = neutron_energy_spectrum(energies, ion_temperature=10, temperature_units='keV')
```

### Reactivity

The thermal reactivity <sigma v> for a single reaction.

```python
from fusion_neutron_utils import reactivity
reactivity(
    ion_temperature=30e3,
    temperature_units='eV',
    reactivity_units='m^3/s',
    reaction='D+D=p+T',
    equation='Bosch-Hale'
)
>>>4.728252714517674e-24
```

A list or numpy array of ion temperatures gives a numpy array of the same shape, for example for a plasma temperature profile:

```python
import numpy as np
from fusion_neutron_utils import reactivity
reactivity(np.array([5, 10, 20]), temperature_units='keV', reaction='D+T=n+a')
>>>array([1.36578332e-23, 1.13616547e-22, 4.33020190e-22])
```

For D+T the older Sadler-Van Belle fit can be used instead of Bosch-Hale. It is within a few percent of Bosch-Hale.

```python
from fusion_neutron_utils import reactivity
reactivity(
    ion_temperature=30,
    temperature_units='keV',
    reactivity_units='m^3/s',
    reaction='D+T=n+a',
    equation='Sadler-Van Belle'
)
>>>6.5695456075579885e-22
```

T+T uses a tabulated reactivity from Hale, so it takes `equation='Hale'` or no equation.

```python
from fusion_neutron_utils import reactivity
reactivity(
    ion_temperature=30,
    temperature_units='keV',
    reactivity_units='cm^3/s',
    reaction='T+T=2n+a',
)
>>>3.911718324197931e-18
```

### Relative reaction rates and relative neutron rates

For a fuel with the given fractions of deuterium and tritium ions, these return a list for the DT, DD (n+He3), DD (p+T) and TT reactions, in that order.

`relative_reaction_rates` gives the fraction of all **reactions**:

```python
from fusion_neutron_utils import relative_reaction_rates
relative_reaction_rates(
    ion_temperature=30e3,
    temperature_units='eV',
    deuterium_fraction=0.5,
    tritium_fraction=0.5,
)
>>>[0.9896963934218174, 0.0039039462139493744, 0.0035022352914826, 0.002897425072750721]
```

`relative_neutron_rates` gives the fraction of all **neutrons**. D+D=p+T emits no neutron and each T+T reaction emits two, so these differ from the reaction fractions. Use these as the relative strengths of each reaction in an OpenMC source.

```python
from fusion_neutron_utils import relative_neutron_rates
relative_neutron_rates(
    ion_temperature=10,
    temperature_units='keV',
    deuterium_fraction=0.5,
    tritium_fraction=0.5,
)
>>>[0.9938422010961021, 0.0026341092281159653, 0.0, 0.003523689675781927]
```

### Neutron emission rate from fusion power

The number of neutrons per second for a fusion power in W, including all four reactions for the given ion temperature and fuel composition:

```python
from fusion_neutron_utils import neutron_rate_from_fusion_power
neutron_rate_from_fusion_power(
    fusion_power=500e6,
    ion_temperature=10,
    temperature_units='keV',
    deuterium_fraction=0.5,
    tritium_fraction=0.5,
)
>>>1.781276864853604e+20
```

The energy released per reaction (Q-value, from the AME2020 atomic masses) and the neutrons emitted per reaction are also available:

```python
from fusion_neutron_utils import fusion_energy_per_reaction, neutrons_per_reaction
fusion_energy_per_reaction('D+T=n+a', energy_units='MeV')
>>>17.589299865
neutrons_per_reaction('T+T=2n+a')
>>>2
```

### Mean energy of all emitted neutrons

Averaged over the neutrons from all reactions, using the Ballabio means for D+T and D+D and the mean of the T+T spectrum:

```python
from fusion_neutron_utils import mean_neutron_energy
mean_neutron_energy(
    ion_temperature=10,
    temperature_units='keV',
    neutron_energy_units='MeV',
    deuterium_fraction=0.5,
    tritium_fraction=0.5,
)
>>>13.999459128872088
```

### Plasma profiles and neutron emission density

`plasma_profile` gives an ion density or ion temperature against normalised radius, which is 0 on the magnetic axis and 1 at the plasma edge. With a centre and a peaking factor it is the parabolic profile of low confinement mode (L). Adding a pedestal gives the profile of high (H) and advanced (A) confinement mode. The profiles are those of [Fausser et al.](https://doi.org/10.1016/j.fusengdes.2012.02.025)

`neutron_emission_density` then gives the neutrons per m^3 per second from the DT, DD (n+He3), DD (p+T) and TT reactions, in that order. `reaction_rate_density` gives the reactions instead of the neutrons.

```python
import numpy as np
from fusion_neutron_utils import neutron_emission_density, plasma_profile

radius = np.linspace(0, 1, 5)
ion_density = plasma_profile(
    radius, centre=1.09e20, peaking_factor=1, pedestal_radius=0.8, pedestal=1.09e20, separatrix=3e19
)
ion_temperature = plasma_profile(
    radius, centre=45.9, peaking_factor=8.06, beta=6, pedestal_radius=0.8, pedestal=6.09, separatrix=0.1
)
dt, dd, _, tt = neutron_emission_density(ion_density, ion_temperature, temperature_units='keV')
dt
>>>array([2.50751158e+18, 2.50217431e+18, 2.00255127e+18, 7.98497625e+16,
       6.12811279e+02])
```

These depend on the radius only, so they go with any shape of plasma that has nested flux surfaces.

### Neutrons from a tokamak or stellarator

`PlasmaSource` puts the profiles in a `TokamakShape` or a `StellaratorShape`. It gives the neutron emission rate and fusion power of the plasma, and samples neutrons from it. Lengths are in cm.

```python
import numpy as np
from fusion_neutron_utils import PlasmaSource, TokamakShape, plasma_profile

rho = np.linspace(0, 1, 501)
source = PlasmaSource(
    shape=TokamakShape(
        major_radius=906, minor_radius=292.258, elongation=1.557, triangularity=0.27, shafranov_factor=44.789
    ),
    rho=rho,
    ion_density=plasma_profile(
        rho, centre=1.09e20, peaking_factor=1, pedestal_radius=0.8, pedestal=1.09e20, separatrix=3e19
    ),
    ion_temperature=plasma_profile(
        rho, centre=45.9e3, peaking_factor=8.06, beta=6, pedestal_radius=0.8, pedestal=6.09e3, separatrix=100
    ),
)
source.neutron_rate  # neutrons per second
>>>1.969013065997953e+21
source.neutron_rates
>>>{'D+D=n+He3': 9.452405300798368e+18,
    'D+T=n+a': 1.9456908960827132e+21,
    'T+T=2n+a': 1.3869764614441509e+19}
source.fusion_power  # W
>>>5506131822.156329
positions, energies = source.sample(1_000_000)
```

Neutrons are born along the flux surfaces, and have the energy spectrum of D+T, D+D or T+T at the ion temperature where they are born. `rho` is 0 on the magnetic axis and 1 on the plasma boundary. Any profiles can be used, such as those from a transport code.

The shape of a stellarator is a Fourier-Zernike series in the conventions of [DESC](https://github.com/PlasmaControl/DESC), and can be read from the output files of equilibrium codes, without installing the codes or an HDF5 or NetCDF library:

```python
from fusion_neutron_utils import StellaratorShape

shape = StellaratorShape.from_desc_file('equilibrium.h5')  # DESC
shape = StellaratorShape.from_vmec_file('wout_example.nc')  # VMEC or VMEC++
```

[VMEC](https://github.com/PrincetonUniversity/STELLOPT) and [VMEC++](https://github.com/proximafusion/vmecpp) give separate flux surfaces, so the shape is a smooth fit to them and `shape.fit_error` is the furthest it is from them in cm. `StellaratorShape.from_vmec` makes the same fit from arrays. In Rust, the files need the `equilibrium-files` feature of the crate.

### Comparing fuel mixes and temperatures

Apart from `reactivity`, the functions for plasma profiles and `PlasmaSource`, the functions take a single temperature and fuel composition, so loop to compare several. The share of neutrons from D+D grows quickly as the fuel becomes deuterium rich:

```python
from fusion_neutron_utils import relative_neutron_rates

for deuterium_fraction in [0.5, 0.7, 0.9, 1.0]:
    dt, dd, _, tt = relative_neutron_rates(
        ion_temperature=10,
        temperature_units='keV',
        deuterium_fraction=deuterium_fraction,
        tritium_fraction=1 - deuterium_fraction,
    )
    print(f"D fraction {deuterium_fraction:.1f}: DT {dt:.4f} DD {dd:.4f} TT {tt:.4f}")
```

```
D fraction 0.5: DT 0.9938 DD 0.0026 TT 0.0035
D fraction 0.7: DT 0.9924 DD 0.0061 TT 0.0015
D fraction 0.9: DT 0.9763 DD 0.0233 TT 0.0004
D fraction 1.0: DT 0.0000 DD 1.0000 TT 0.0000
```

and the neutrons per second per MW and the mean neutron energy change with temperature:

```python
from fusion_neutron_utils import mean_neutron_energy, neutron_rate_from_fusion_power

for ion_temperature in [5, 10, 20, 40]:
    rate = neutron_rate_from_fusion_power(fusion_power=1e6, ion_temperature=ion_temperature, temperature_units='keV')
    energy = mean_neutron_energy(ion_temperature=ion_temperature, temperature_units='keV', neutron_energy_units='MeV')
    print(f"{ion_temperature} keV: {rate:.4e} neutrons/s per MW, mean energy {energy:.3f} MeV")
```

```
5 keV: 3.5641e+17 neutrons/s per MW, mean energy 13.978 MeV
10 keV: 3.5626e+17 neutrons/s per MW, mean energy 13.999 MeV
20 keV: 3.5654e+17 neutrons/s per MW, mean energy 14.004 MeV
40 keV: 3.5778e+17 neutrons/s per MW, mean energy 13.973 MeV
```

## Making an OpenMC source

The energy distribution of a D/T plasma neutron source combines the tabulated spectra of D+T, D+D and T+T, weighted by the share of neutrons from each reaction. Use `relative_neutron_rates` for the weights, not `relative_reaction_rates`, as the source samples neutrons. This example is a point source; the same energy distribution can be used with any spatial distribution.

```python
import openmc
from fusion_neutron_utils import (
    neutron_energy_grid,
    neutron_energy_spectrum,
    neutron_rate_from_fusion_power,
    relative_neutron_rates,
)

ion_temperature = 10  # keV
deuterium_fraction = 0.5
tritium_fraction = 0.5

def energy_distribution(reaction):
    energies = neutron_energy_grid(ion_temperature, temperature_units='keV', reaction=reaction)
    spectrum = neutron_energy_spectrum(energies, ion_temperature, temperature_units='keV', reaction=reaction)
    return openmc.stats.Tabular(energies, spectrum)

dt_share, dd_share, _, tt_share = relative_neutron_rates(
    ion_temperature,
    temperature_units='keV',
    deuterium_fraction=deuterium_fraction,
    tritium_fraction=tritium_fraction,
)

source = openmc.IndependentSource()
source.space = openmc.stats.Point((0, 0, 0))
source.angle = openmc.stats.Isotropic()
source.energy = openmc.stats.Mixture(
    [dt_share, dd_share, tt_share],
    [
        energy_distribution('D+T=n+a'),
        energy_distribution('D+D=n+He3'),
        energy_distribution('T+T=2n+a'),
    ],
)
# neutrons per second, useful when combining several sources
source.strength = neutron_rate_from_fusion_power(
    fusion_power=500e6,
    ion_temperature=ion_temperature,
    temperature_units='keV',
    deuterium_fraction=deuterium_fraction,
    tritium_fraction=tritium_fraction,
)
```

For a pure deuterium or pure tritium fuel some shares are zero, those entries can be left out of the mixture.

## Normalising OpenMC tallies

OpenMC multiplies its tally results by the strength of the source. That is 1 by default, which gives results per source neutron. With the neutron emission rate as the strength, they are rates per second:

```python
import openmc
from fusion_neutron_utils import neutron_rate_from_fusion_power

source = openmc.IndependentSource()
source.strength = neutron_rate_from_fusion_power(
    fusion_power=500e6,
    ion_temperature=10,
    temperature_units='keV',
    deuterium_fraction=0.5,
    tritium_fraction=0.5,
)
```

After a run with this source, a flux tally (in particle-cm per second) divided by the volume of its cell gives the flux:

```python
with openmc.StatePoint('statepoint.10.h5') as statepoint:
    flux_tally = statepoint.get_tally(name='flux')

cell_volume = 1e6  # cm^3, the volume of the tallied cell
flux = flux_tally.mean.flatten() / cell_volume  # neutrons/cm^2/s
```

The results of a run with a strength of 1 can be multiplied by the rate instead. Doing both would count it twice.

The neutron rate depends on the ion temperature and fuel composition through the mix of reactions. For a plasma with temperature and density profiles, use a representative temperature or a source model that integrates over the profiles, such as [openmc-plasma-source](https://github.com/fusion-energy/openmc-plasma-source).

## Reference

### Reactions

| `reaction` | Energy released (MeV) | Neutrons per reaction | Neutron energy | Reactivity `equation` |
|---|---|---|---|---|
| `'D+T=n+a'` | 17.589 | 1 | `neutron_energy_mean_and_std_dev`, `neutron_energy_spectrum` | `'Bosch-Hale'` (default) or `'Sadler-Van Belle'` |
| `'D+D=n+He3'` | 3.269 | 1 | `neutron_energy_mean_and_std_dev`, `neutron_energy_spectrum` | `'Bosch-Hale'` |
| `'D+D=p+T'` | 4.033 | 0 | none (no neutron) | `'Bosch-Hale'` |
| `'T+T=2n+a'` | 11.332 | 2 | `neutron_energy_spectrum` | `'Hale'` |

### Units

| Argument | Accepted values | Default |
|---|---|---|
| `temperature_units` | `'eV'`, `'keV'`, `'MeV'`, `'GeV'` | `'eV'` |
| `neutron_energy_units`, `energy_units` | `'eV'`, `'keV'`, `'MeV'`, `'GeV'` | `'eV'` |
| `reactivity_units` | `'m^3/s'`, `'cm^3/s'`, `'mm^3/s'` | `'m^3/s'` |
| `fusion_power` | W | |

### Defaults

- `reaction` defaults to `'D+T=n+a'` in `reactivity` and `neutron_energy_mean_and_std_dev`, and to `'T+T=2n+a'` in `neutron_energy_spectrum` and `neutron_energy_grid`.
- `deuterium_fraction` and `tritium_fraction` default to 0.5 each and must sum to 1.

### Validity

- The Bosch-Hale parametrization is fitted for ion temperatures of 0.2 keV to 100 keV. Outside this range it is an extrapolation. The D+D=n+He3 fit breaks down at about 965 keV, and from there `reactivity` for D+D=n+He3 and the functions that combine all four reactions raise a `ValueError`.
- The Ballabio fits for the D+T and D+D neutron energies cover ion temperatures up to 100 keV. Above that they are an extrapolation.
- The T+T reactivity is tabulated from 0.1 keV to 1000 keV. Below 0.1 keV it is extrapolated from the first table point with the Gamow form, T^(-2/3) exp(-21.519 / T^(1/3)) with T in keV. Above 1000 keV `reactivity` for T+T raises a `ValueError`, and so do the functions that combine all four reactions (`relative_reaction_rates`, `relative_neutron_rates`, `neutron_rate_from_fusion_power` and `mean_neutron_energy`).
- Invalid reactions, units, equations, fractions and non-positive or non-finite temperatures raise a `ValueError`.

## Use from Rust

The `fusion-neutron-utils` crate has the same functions with no Python and no other dependencies. Ion temperatures and energies are in eV, and reactivities in m^3/s.

```bash
cargo add fusion-neutron-utils
```

```rust
use fusion_neutron_utils::{neutron_energy_mean_and_std_dev, reactivity, Error, Reaction};

fn main() -> Result<(), Error> {
    let sigma_v = reactivity(20e3, Reaction::DT, None)?;
    let (mean, std_dev) = neutron_energy_mean_and_std_dev(20e3, Reaction::DT)?;
    println!("{sigma_v:.3e} m^3/s, {:.2} MeV, {:.2} MeV", mean / 1e6, std_dev / 1e6);
    Ok(())
}
```

`PlasmaSource` takes the density and temperature as functions, and random numbers from any generator. The `serde` feature makes the parts of a source serialisable.

The Python functions are in `crates/fusion-neutron-utils-python`, which converts names, units and arrays and calls this crate.

## Releasing

Publish a GitHub release with a new tag `X.Y.Z`. The tag sets the version of the wheels and source package that are published to PyPI, and of the `fusion-neutron-utils` crate that is published to crates.io, so there is no version to change in the repository.
