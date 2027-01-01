//! The Python functions: names, units and arrays are handled here, and
//! everything else in the fusion-neutron-utils crate.

mod plasma;

use ::fusion_neutron_utils::{self as core, Equation, Error, Profile, Reaction};
use numpy::ndarray::{ArrayD, Dimension};
use numpy::{AllowTypeChange, IntoPyArray, PyArrayDyn, PyArrayLikeDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt};
use pyo3_stub_gen::derive::gen_stub_pyfunction;

#[gen_stub_pyfunction(module = "fusion_neutron_utils.fusion_neutron_utils")]
#[pyfunction(signature = (ion_temperature, temperature_units=None, neutron_energy_units=None, reaction=None))]
/// Mean and standard deviation of the neutron energy for D+T=n+a or D+D=n+He3.
///
/// Uses the interpolation formulas of Ballabio et al., Nucl. Fusion 38, 1723
/// (1998): Table III for ion temperatures up to 40 keV and Table IV above, which
/// is fitted up to 100 keV. For the shape of the peak, and for T+T, use
/// neutron_energy_spectrum.
///
/// Parameters
/// ----------
/// ion_temperature : float
///     The ion temperature.
/// temperature_units : str, optional
///     The units of the ion temperature. Default is 'eV'.
/// neutron_energy_units : str, optional
///     The units of the returned energies. Default is 'eV'.
/// reaction : str, optional
///     Either 'D+T=n+a' or 'D+D=n+He3'. Default is 'D+T=n+a'.
///
/// Returns
/// -------
/// Tuple[float, float]
///     The mean and the standard deviation of the neutron energy.
#[pyo3(text_signature = "(ion_temperature, temperature_units='eV', neutron_energy_units='eV', reaction='D+T=n+a')")]
fn neutron_energy_mean_and_std_dev(
    ion_temperature: f64,
    temperature_units: Option<&str>,
    neutron_energy_units: Option<&str>,
    reaction: Option<&str>,
) -> PyResult<(f64, f64)> {
    let reaction = match reaction {
        None => Reaction::DT,
        // The core refuses the reactions without a peak
        Some(name) => parse_reaction(name).unwrap_or(Reaction::TT),
    };
    let ion_temperature = ion_temperature * temperature_unit_in_ev(temperature_units)?;
    let unit = energy_unit_in_ev(neutron_energy_units)?;
    let (mean, std_dev) = core::neutron_energy_mean_and_std_dev(ion_temperature, reaction).map_err(value_error)?;
    Ok((mean / unit, std_dev / unit))
}

#[gen_stub_pyfunction(
    module = "fusion_neutron_utils.fusion_neutron_utils",
    python_overload = r#"
    import collections.abc
    import numpy
    import numpy.typing
    import typing

    @typing.overload
    def reactivity(
        ion_temperature: collections.abc.Sequence[float] | numpy.typing.NDArray[numpy.floating | numpy.integer],
        temperature_units: typing.Optional[str] = None,
        reactivity_units: typing.Optional[str] = None,
        reaction: typing.Optional[str] = None,
        equation: typing.Optional[str] = None,
    ) -> numpy.typing.NDArray[numpy.float64]: ...
    "#
)]
#[pyfunction(signature = (ion_temperature, temperature_units=None, reactivity_units=None, reaction=None, equation=None))]
/// Thermal reactivity <sigma v> assuming a Maxwellian ion temperature distribution.
///
/// D+T=n+a, D+D=n+He3 and D+D=p+T use the Bosch-Hale parametrization (valid for
/// 0.2 keV to 100 keV), D+T=n+a can also use Sadler-Van Belle. T+T=2n+a uses
/// the tabulated reactivity from Hale (0.1 keV to 1000 keV, interpolated
/// log-log), taken from NeSST. Below 0.1 keV the T+T reactivity is extrapolated
/// with the Gamow form, above 1000 keV a ValueError is raised.
///
/// Parameters
/// ----------
/// ion_temperature : float or array_like
///     The ion temperature, or a list or numpy array of them.
/// temperature_units : str, optional
///     The units of the ion temperature. Default is 'eV'.
/// reactivity_units : str, optional
///     The units of the returned reactivity. Default is 'm^3/s'.
/// reaction : str, optional
///     One of 'D+T=n+a', 'D+D=n+He3', 'D+D=p+T' or 'T+T=2n+a'. Default is 'D+T=n+a'.
/// equation : str, optional
///     The equation used for the D+T reactivity, 'Bosch-Hale' or
///     'Sadler-Van Belle'. Default is 'Bosch-Hale'.
///
/// Returns
/// -------
/// float or numpy.ndarray
///     The thermal reactivity. A float for a single ion temperature, otherwise
///     an array with the shape of ion_temperature.
///
/// Source:
/// Sec. 5.2, Eqn. (12) - (14), Table VII in
/// H.-s. Bosch and G. M. Dale,
/// "Improved Formulas for Fusion Cross-Sections and Thermal Reactivities",
/// Nucl. Fusion 32, 611 (1992)
#[pyo3(text_signature = "(ion_temperature, temperature_units='eV', reactivity_units='m^3/s', reaction='D+T=n+a', equation='Bosch-Hale')")]
#[gen_stub(override_return_type(type_repr = "builtins.float", imports = ("builtins")))]
fn reactivity<'py>(
    #[gen_stub(override_type(type_repr = "builtins.float", imports = ("builtins")))]
    ion_temperature: &Bound<'py, PyAny>,
    temperature_units: Option<&str>,
    reactivity_units: Option<&str>,
    reaction: Option<&str>,
    equation: Option<&str>,
) -> PyResult<Bound<'py, PyAny>> {
    let reaction = match reaction {
        None => Reaction::DT,
        Some(name) => parse_reaction(name).ok_or_else(|| {
            PyValueError::new_err("Only 'D+T=n+a', 'D+D=p+T', 'D+D=n+He3' and 'T+T=2n+a' reactions are supported")
        })?,
    };
    let equation = parse_equation(equation, reaction)?;
    let temperature_unit = temperature_unit_in_ev(temperature_units)?;
    let per_m3 = reactivity_units_per_m3(reactivity_units)?;
    let at = |temperature: f64| {
        let m3_per_s = core::reactivity(temperature * temperature_unit, reaction, equation).map_err(value_error)?;
        PyResult::Ok(m3_per_s * per_m3)
    };
    float_or_array(ion_temperature, at)
}

/// Applies `at` to a number, giving a float, or to each value of an array, giving
/// an array of the same shape.
fn float_or_array<'py>(argument: &Bound<'py, PyAny>, at: impl Fn(f64) -> PyResult<f64>) -> PyResult<Bound<'py, PyAny>> {
    let py = argument.py();
    // Python numbers do not need numpy to be imported
    if argument.is_instance_of::<PyFloat>() || argument.is_instance_of::<PyInt>() {
        return Ok(PyFloat::new(py, at(argument.extract()?)?).into_any());
    }
    let array: PyArrayLikeDyn<'py, f64, AllowTypeChange> = argument.extract()?;
    let array = array.as_array();
    if array.ndim() == 0 {
        // A numpy scalar, or something that is not a number, which extract refuses
        return Ok(PyFloat::new(py, at(argument.extract()?)?).into_any());
    }
    let values = array.iter().map(|&value| at(value)).collect::<PyResult<Vec<f64>>>()?;
    let values = ArrayD::from_shape_vec(array.raw_dim(), values).expect("one result per value");
    Ok(values.into_pyarray(py).into_any())
}

#[gen_stub_pyfunction(
    module = "fusion_neutron_utils.fusion_neutron_utils",
    python_overload = r#"
    import builtins
    import collections.abc
    import numpy
    import numpy.typing
    import typing
    @typing.overload
    def plasma_profile(
        radius: collections.abc.Sequence[float] | numpy.typing.NDArray[numpy.floating | numpy.integer],
        centre: builtins.float,
        peaking_factor: builtins.float,
        beta: builtins.float = 2.0,
        pedestal_radius: typing.Optional[builtins.float] = None,
        pedestal: typing.Optional[builtins.float] = None,
        separatrix: typing.Optional[builtins.float] = None,
    ) -> numpy.typing.NDArray[numpy.float64]: ...
    "#
)]
#[pyfunction(signature = (radius, centre, peaking_factor, beta=2.0, pedestal_radius=None, pedestal=None, separatrix=None))]
/// Ion density or ion temperature at a normalised radius in a plasma.
///
/// With only the first arguments this is the parabolic profile of low
/// confinement mode (L), which is zero at the plasma edge:
/// centre * (1 - radius^2)^peaking_factor
///
/// With pedestal_radius, pedestal and separatrix this is the profile of high (H)
/// and advanced (A) confinement mode. Inside the pedestal radius it is
/// pedestal + (centre - pedestal) * (1 - (radius / pedestal_radius)^beta)^peaking_factor
/// and outside it is a straight line from pedestal to separatrix.
///
/// Parameters
/// ----------
/// radius : float or array_like
///     The normalised radius, 0 on the magnetic axis and 1 at the plasma edge,
///     or a list or numpy array of them.
/// centre : float
///     The value on the magnetic axis, in any units. The value that is returned
///     has the same units, which pedestal and separatrix must have too.
/// peaking_factor : float
///     How peaked the profile is.
/// beta : float, optional
///     The exponent of the radius inside the pedestal, 2 for an ion density.
///     Default is 2.
/// pedestal_radius : float, optional
///     The normalised radius of the pedestal, between 0 and 1.
/// pedestal : float, optional
///     The value at the pedestal radius.
/// separatrix : float, optional
///     The value at the plasma edge.
///
/// Returns
/// -------
/// float or numpy.ndarray
///     The density or temperature. A float for a single radius, otherwise an
///     array with the shape of radius.
///
/// Source:
/// C. Fausser et al., "Tokamak D-T neutron source models for different plasma
/// physics confinement modes", Fusion Eng. Des. 87, 787 (2012)
#[gen_stub(override_return_type(type_repr = "builtins.float", imports = ("builtins")))]
fn plasma_profile<'py>(
    #[gen_stub(override_type(type_repr = "builtins.float", imports = ("builtins")))]
    radius: &Bound<'py, PyAny>,
    centre: f64,
    peaking_factor: f64,
    beta: f64,
    pedestal_radius: Option<f64>,
    pedestal: Option<f64>,
    separatrix: Option<f64>,
) -> PyResult<Bound<'py, PyAny>> {
    let profile = match (pedestal_radius, pedestal, separatrix) {
        (None, None, None) if beta == 2.0 => Profile::parabolic(centre, peaking_factor),
        (Some(radius), Some(pedestal), Some(separatrix)) => {
            Profile::pedestal(centre, peaking_factor, beta, radius, pedestal, separatrix)
        }
        (None, None, None) => {
            return Err(PyValueError::new_err("beta is only for a profile with a pedestal"));
        }
        _ => {
            return Err(PyValueError::new_err(
                "pedestal_radius, pedestal and separatrix must be given together, or none of them",
            ));
        }
    }
    .map_err(value_error)?;
    float_or_array(radius, |radius| profile.at(radius).map_err(value_error))
}

/// The function of the core that gives the density of a rate for each reaction.
type RateDensity = fn(f64, f64, f64, f64, Option<Equation>) -> Result<[f64; 4], Error>;

/// Applies `rate_density` to a density and a temperature, or to arrays of them.
/// The first axis of the result is the reaction.
fn rate_density_array<'py>(
    rate_density: RateDensity,
    ion_density: PyArrayLikeDyn<'py, f64, AllowTypeChange>,
    ion_temperature: PyArrayLikeDyn<'py, f64, AllowTypeChange>,
    temperature_units: Option<&str>,
    fractions: (Option<f64>, Option<f64>),
    equation: Option<&str>,
    py: Python<'py>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let (densities, temperatures) = (ion_density.as_array(), ion_temperature.as_array());
    let shape = if densities.ndim() == 0 { temperatures.raw_dim() } else { densities.raw_dim() };
    let (Some(densities), Some(temperatures)) =
        (densities.broadcast(shape.clone()), temperatures.broadcast(shape.clone()))
    else {
        return Err(PyValueError::new_err("ion_density and ion_temperature must have the same shape, or one be a number"));
    };
    let temperature_unit = temperature_unit_in_ev(temperature_units)?;
    let equation = parse_equation(equation, Reaction::DT)?;
    let (deuterium, tritium) = (fractions.0.unwrap_or(0.5), fractions.1.unwrap_or(0.5));

    let points = densities.len();
    let mut values = vec![0.0; 4 * points];
    for (i, (&density, &temperature)) in densities.iter().zip(&temperatures).enumerate() {
        let rates =
            rate_density(density, temperature * temperature_unit, deuterium, tritium, equation).map_err(value_error)?;
        for (reaction, rate) in rates.into_iter().enumerate() {
            values[reaction * points + i] = rate;
        }
    }
    let mut full_shape = vec![4];
    full_shape.extend_from_slice(shape.slice());
    Ok(ArrayD::from_shape_vec(full_shape, values).expect("four rates per point").into_pyarray(py))
}

#[gen_stub_pyfunction(module = "fusion_neutron_utils.fusion_neutron_utils")]
#[pyfunction(signature = (ion_density, ion_temperature, temperature_units=None, deuterium_fraction=None, tritium_fraction=None, equation=None))]
#[pyo3(text_signature = "(ion_density, ion_temperature, temperature_units='eV', deuterium_fraction=0.5, tritium_fraction=0.5, equation='Bosch-Hale')")]
/// Fusion reactions per m^3 per second for each reaction.
///
/// Parameters
/// ----------
/// ion_density : float or array_like
///     The density of all fuel ions in m^-3.
/// ion_temperature : float or array_like
///     The ion temperature. The rates are zero where it is zero, which it is at
///     the edge of a parabolic profile.
/// temperature_units : str, optional
///     The units of the ion temperature. Default is 'eV'.
/// deuterium_fraction : float, optional
///     The fraction of fuel ions that are deuterium. Default is 0.5.
/// tritium_fraction : float, optional
///     The fraction of fuel ions that are tritium. Default is 0.5.
/// equation : str, optional
///     The equation used for the D+T reactivity, 'Bosch-Hale' or
///     'Sadler-Van Belle'. Default is 'Bosch-Hale'.
///
/// Returns
/// -------
/// numpy.ndarray
///     The rates of DT, DD (n+He3), DD (p+T) and TT in that order along the first
///     axis. The other axes are those of ion_density and ion_temperature.
#[gen_stub(override_return_type(type_repr = "numpy.typing.NDArray[numpy.float64]", imports = ("numpy", "numpy.typing")))]
fn reaction_rate_density<'py>(
    py: Python<'py>,
    #[gen_stub(override_type(type_repr = "float | collections.abc.Sequence[float] | numpy.typing.NDArray[numpy.floating | numpy.integer]", imports = ("collections.abc", "numpy", "numpy.typing")))]
    ion_density: PyArrayLikeDyn<'py, f64, AllowTypeChange>,
    #[gen_stub(override_type(type_repr = "float | collections.abc.Sequence[float] | numpy.typing.NDArray[numpy.floating | numpy.integer]", imports = ("collections.abc", "numpy", "numpy.typing")))]
    ion_temperature: PyArrayLikeDyn<'py, f64, AllowTypeChange>,
    temperature_units: Option<&str>,
    deuterium_fraction: Option<f64>,
    tritium_fraction: Option<f64>,
    equation: Option<&str>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let fractions = (deuterium_fraction, tritium_fraction);
    rate_density_array(core::reaction_rate_density, ion_density, ion_temperature, temperature_units, fractions, equation, py)
}

#[gen_stub_pyfunction(module = "fusion_neutron_utils.fusion_neutron_utils")]
#[pyfunction(signature = (ion_density, ion_temperature, temperature_units=None, deuterium_fraction=None, tritium_fraction=None, equation=None))]
#[pyo3(text_signature = "(ion_density, ion_temperature, temperature_units='eV', deuterium_fraction=0.5, tritium_fraction=0.5, equation='Bosch-Hale')")]
/// Neutrons emitted per m^3 per second by each reaction.
///
/// This counts neutrons, so D+D=p+T has none and each T+T=2n+a reaction has two.
///
/// Parameters
/// ----------
/// ion_density : float or array_like
///     The density of all fuel ions in m^-3.
/// ion_temperature : float or array_like
///     The ion temperature. The emission is zero where it is zero, which it is at
///     the edge of a parabolic profile.
/// temperature_units : str, optional
///     The units of the ion temperature. Default is 'eV'.
/// deuterium_fraction : float, optional
///     The fraction of fuel ions that are deuterium. Default is 0.5.
/// tritium_fraction : float, optional
///     The fraction of fuel ions that are tritium. Default is 0.5.
/// equation : str, optional
///     The equation used for the D+T reactivity, 'Bosch-Hale' or
///     'Sadler-Van Belle'. Default is 'Bosch-Hale'.
///
/// Returns
/// -------
/// numpy.ndarray
///     The neutrons from DT, DD (n+He3), DD (p+T) and TT in that order along the
///     first axis. The other axes are those of ion_density and ion_temperature.
#[gen_stub(override_return_type(type_repr = "numpy.typing.NDArray[numpy.float64]", imports = ("numpy", "numpy.typing")))]
fn neutron_emission_density<'py>(
    py: Python<'py>,
    #[gen_stub(override_type(type_repr = "float | collections.abc.Sequence[float] | numpy.typing.NDArray[numpy.floating | numpy.integer]", imports = ("collections.abc", "numpy", "numpy.typing")))]
    ion_density: PyArrayLikeDyn<'py, f64, AllowTypeChange>,
    #[gen_stub(override_type(type_repr = "float | collections.abc.Sequence[float] | numpy.typing.NDArray[numpy.floating | numpy.integer]", imports = ("collections.abc", "numpy", "numpy.typing")))]
    ion_temperature: PyArrayLikeDyn<'py, f64, AllowTypeChange>,
    temperature_units: Option<&str>,
    deuterium_fraction: Option<f64>,
    tritium_fraction: Option<f64>,
    equation: Option<&str>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let fractions = (deuterium_fraction, tritium_fraction);
    rate_density_array(core::neutron_emission_density, ion_density, ion_temperature, temperature_units, fractions, equation, py)
}

#[gen_stub_pyfunction(module = "fusion_neutron_utils.fusion_neutron_utils")]
#[pyfunction(signature = (ion_temperature, temperature_units=None, deuterium_fraction=None, tritium_fraction=None, equation=None))]
#[pyo3(text_signature = "(ion_temperature, temperature_units='eV', deuterium_fraction=0.5, tritium_fraction=0.5, equation='Bosch-Hale')")]
/// Calculate the relative reaction rates for given ion temperature and fuel composition.
///
/// The reaction rate per unit volume between ion species i and j is
/// n_i * n_j * <sigma v>_ij / (1 + delta_ij), so for fuel ion fractions f_D
/// and f_T the DT rate is proportional to f_D * f_T * <sigma v>_DT, each
/// DD branch to f_D^2 / 2 * <sigma v>_DD and TT to f_T^2 / 2 * <sigma v>_TT.
///
/// Parameters
/// ----------
/// ion_temperature : float
///     The ion temperature.
/// temperature_units : str, optional
///     The units of the ion temperature. Default is 'eV'.
/// deuterium_fraction : float, optional
///     The fraction of fuel ions that are deuterium. Default is 0.5.
/// tritium_fraction : float, optional
///     The fraction of fuel ions that are tritium. Default is 0.5.
/// equation : str, optional
///     The equation used for the D+T reactivity, 'Bosch-Hale' or
///     'Sadler-Van Belle'. The D+D reactivities always use Bosch-Hale.
///     Default is 'Bosch-Hale'.
///
/// Returns
/// -------
/// List[float]
///     The fractions of all reactions that are DT, DD (n+He3), DD (p+T) and TT, in that order.
///
/// Examples
/// --------
/// >>> relative_reaction_rates(10e3)
/// [dt_rate, dd_n_rate, dd_p_rate, tt_rate]
///
/// >>> relative_reaction_rates(10.0, temperature_units='keV', deuterium_fraction=0.9, tritium_fraction=0.1)
/// [dt_rate, dd_n_rate, dd_p_rate, tt_rate]
fn relative_reaction_rates(
    ion_temperature: f64,
    temperature_units: Option<&str>,
    deuterium_fraction: Option<f64>,
    tritium_fraction: Option<f64>,
    equation: Option<&str>,
) -> PyResult<Vec<f64>> {
    core::relative_reaction_rates(
        ion_temperature * temperature_unit_in_ev(temperature_units)?,
        deuterium_fraction.unwrap_or(0.5),
        tritium_fraction.unwrap_or(0.5),
        parse_equation(equation, Reaction::DT)?,
    )
    .map(Vec::from)
    .map_err(value_error)
}

#[gen_stub_pyfunction(module = "fusion_neutron_utils.fusion_neutron_utils")]
#[pyfunction(signature = (energies, ion_temperature, temperature_units=None, neutron_energy_units=None, reaction=None))]
#[pyo3(text_signature = "(energies, ion_temperature, temperature_units='eV', neutron_energy_units='eV', reaction='T+T=2n+a')")]
/// Neutron energy spectrum dN/dE for one reaction.
///
/// D+T and D+D have a peak with the mean and standard deviation of
/// neutron_energy_mean_and_std_dev. The speed of their neutrons is a Gaussian, as the
/// thermal speed of the ions adds to the speed that the reaction gives the neutron.
/// That makes the peak in energy slightly lopsided, with more neutrons far above the
/// mean than far below it.
///
/// T+T has three bodies in the final state, so its spectrum is a continuum rather
/// than a peak. The centre of mass spectrum (Brune fit, from NeSST) is broadened for
/// the ion temperature following Appelbe et al., High Energy Density Physics 2016, as
/// done in NeSST's dNdE_TT.
///
/// Parameters
/// ----------
/// energies : list of float
///     Neutron energies at which to evaluate the spectrum.
/// ion_temperature : float
///     The ion temperature.
/// temperature_units : str, optional
///     The units of the ion temperature. Default is 'eV'.
/// neutron_energy_units : str, optional
///     The units of the energies. Default is 'eV'.
/// reaction : str, optional
///     'D+T=n+a', 'D+D=n+He3' or 'T+T=2n+a'. Default is 'T+T=2n+a'.
///
/// Returns
/// -------
/// List[float]
///     dN/dE at each energy, normalised to integrate to 1 over energy in
///     neutron_energy_units.
fn neutron_energy_spectrum(
    #[gen_stub(override_type(type_repr = "collections.abc.Sequence[float] | numpy.typing.NDArray[numpy.floating | numpy.integer]", imports = ("collections.abc", "numpy", "numpy.typing")))]
    energies: Vec<f64>,
    ion_temperature: f64,
    temperature_units: Option<&str>,
    neutron_energy_units: Option<&str>,
    reaction: Option<&str>,
) -> PyResult<Vec<f64>> {
    let reaction = reaction.map_or(Ok(Reaction::TT), any_reaction)?;
    let ion_temperature = ion_temperature * temperature_unit_in_ev(temperature_units)?;
    let unit = energy_unit_in_ev(neutron_energy_units)?;
    let energies: Vec<f64> = energies.iter().map(|energy| energy * unit).collect();
    let spectrum = core::neutron_energy_spectrum(&energies, ion_temperature, reaction).map_err(value_error)?;
    Ok(spectrum.iter().map(|per_ev| per_ev * unit).collect())
}

#[gen_stub_pyfunction(module = "fusion_neutron_utils.fusion_neutron_utils")]
#[pyfunction(signature = (ion_temperature, temperature_units=None, neutron_energy_units=None, reaction=None, num_points=200))]
#[pyo3(text_signature = "(ion_temperature, temperature_units='eV', neutron_energy_units='eV', reaction='T+T=2n+a', num_points=200)")]
/// Neutron energies at which to tabulate the spectrum of a reaction.
///
/// The points are closest together where the spectrum curves the most, so that
/// linear interpolation between them follows the spectrum with few points. With
/// 200 points the interpolated spectrum is within 0.1% of the peak, for ion
/// temperatures from 0.1 keV to 100 keV. Pass the energies to
/// neutron_energy_spectrum.
///
/// Parameters
/// ----------
/// ion_temperature : float
///     The ion temperature.
/// temperature_units : str, optional
///     The units of the ion temperature. Default is 'eV'.
/// neutron_energy_units : str, optional
///     The units of the returned energies. Default is 'eV'.
/// reaction : str, optional
///     'D+T=n+a', 'D+D=n+He3' or 'T+T=2n+a'. Default is 'T+T=2n+a'.
/// num_points : int, optional
///     The number of energies, at least 2. Default is 200.
///
/// Returns
/// -------
/// List[float]
///     Increasing energies, from 1 eV to the end of the spectrum for T+T and over 6
///     standard deviations to each side of the mean for D+T and D+D.
fn neutron_energy_grid(
    ion_temperature: f64,
    temperature_units: Option<&str>,
    neutron_energy_units: Option<&str>,
    reaction: Option<&str>,
    num_points: usize,
) -> PyResult<Vec<f64>> {
    let reaction = reaction.map_or(Ok(Reaction::TT), any_reaction)?;
    let ion_temperature = ion_temperature * temperature_unit_in_ev(temperature_units)?;
    let unit = energy_unit_in_ev(neutron_energy_units)?;
    let grid = core::neutron_energy_grid(ion_temperature, reaction, num_points).map_err(value_error)?;
    Ok(grid.iter().map(|energy| energy / unit).collect())
}

#[gen_stub_pyfunction(module = "fusion_neutron_utils.fusion_neutron_utils")]
#[pyfunction(signature = (reaction, energy_units=None))]
#[pyo3(text_signature = "(reaction, energy_units='eV')")]
/// Energy released per fusion reaction (the Q-value), from the AME2020 atomic
/// mass excesses.
///
/// Parameters
/// ----------
/// reaction : str
///     One of 'D+T=n+a', 'D+D=n+He3', 'D+D=p+T' or 'T+T=2n+a'.
/// energy_units : str, optional
///     The units of the returned energy, 'eV', 'keV', 'MeV' or 'GeV'. Default is 'eV'.
///
/// Returns
/// -------
/// float
///     The energy released per reaction.
fn fusion_energy_per_reaction(reaction: &str, energy_units: Option<&str>) -> PyResult<f64> {
    Ok(any_reaction(reaction)?.energy_released() / energy_unit_in_ev(energy_units)?)
}

#[gen_stub_pyfunction(module = "fusion_neutron_utils.fusion_neutron_utils")]
#[pyfunction]
#[pyo3(text_signature = "(reaction)")]
/// Number of neutrons emitted per fusion reaction.
///
/// Parameters
/// ----------
/// reaction : str
///     One of 'D+T=n+a', 'D+D=n+He3', 'D+D=p+T' or 'T+T=2n+a'.
///
/// Returns
/// -------
/// int
///     1 for D+T=n+a and D+D=n+He3, 0 for D+D=p+T and 2 for T+T=2n+a.
fn neutrons_per_reaction(reaction: &str) -> PyResult<u32> {
    Ok(any_reaction(reaction)?.neutrons())
}

#[gen_stub_pyfunction(module = "fusion_neutron_utils.fusion_neutron_utils")]
#[pyfunction(signature = (ion_temperature, temperature_units=None, deuterium_fraction=None, tritium_fraction=None, equation=None))]
#[pyo3(text_signature = "(ion_temperature, temperature_units='eV', deuterium_fraction=0.5, tritium_fraction=0.5, equation='Bosch-Hale')")]
/// Fractions of all neutrons emitted by each reaction, for a given ion
/// temperature and fuel composition.
///
/// Unlike relative_reaction_rates this counts neutrons, so D+D=p+T contributes
/// none and each T+T=2n+a reaction contributes two. These are the relative
/// source strengths to use for each reaction in OpenMC.
///
/// Parameters
/// ----------
/// ion_temperature : float
///     The ion temperature.
/// temperature_units : str, optional
///     The units of the ion temperature. Default is 'eV'.
/// deuterium_fraction : float, optional
///     The fraction of fuel ions that are deuterium. Default is 0.5.
/// tritium_fraction : float, optional
///     The fraction of fuel ions that are tritium. Default is 0.5.
/// equation : str, optional
///     The equation used for the D+T reactivity. Default is 'Bosch-Hale'.
///
/// Returns
/// -------
/// List[float]
///     The fractions of all neutrons from DT, DD (n+He3), DD (p+T) and TT, in that order.
fn relative_neutron_rates(
    ion_temperature: f64,
    temperature_units: Option<&str>,
    deuterium_fraction: Option<f64>,
    tritium_fraction: Option<f64>,
    equation: Option<&str>,
) -> PyResult<Vec<f64>> {
    core::relative_neutron_rates(
        ion_temperature * temperature_unit_in_ev(temperature_units)?,
        deuterium_fraction.unwrap_or(0.5),
        tritium_fraction.unwrap_or(0.5),
        parse_equation(equation, Reaction::DT)?,
    )
    .map(Vec::from)
    .map_err(value_error)
}

#[gen_stub_pyfunction(module = "fusion_neutron_utils.fusion_neutron_utils")]
#[pyfunction(signature = (fusion_power, ion_temperature, temperature_units=None, deuterium_fraction=None, tritium_fraction=None, equation=None))]
#[pyo3(text_signature = "(fusion_power, ion_temperature, temperature_units='eV', deuterium_fraction=0.5, tritium_fraction=0.5, equation='Bosch-Hale')")]
/// Neutron emission rate for a given fusion power, ion temperature and fuel
/// composition.
///
/// The fusion power is divided by the mean energy released per reaction, for
/// the mix of reactions at this temperature and fuel composition, and
/// multiplied by the mean number of neutrons per reaction. All four reactions
/// are included. As the strength of an OpenMC source it makes the tally results
/// rates per second, as OpenMC multiplies them by the strength.
///
/// Parameters
/// ----------
/// fusion_power : float
///     The fusion power in W.
/// ion_temperature : float
///     The ion temperature.
/// temperature_units : str, optional
///     The units of the ion temperature. Default is 'eV'.
/// deuterium_fraction : float, optional
///     The fraction of fuel ions that are deuterium. Default is 0.5.
/// tritium_fraction : float, optional
///     The fraction of fuel ions that are tritium. Default is 0.5.
/// equation : str, optional
///     The equation used for the D+T reactivity. Default is 'Bosch-Hale'.
///
/// Returns
/// -------
/// float
///     Neutrons emitted per second.
fn neutron_rate_from_fusion_power(
    fusion_power: f64,
    ion_temperature: f64,
    temperature_units: Option<&str>,
    deuterium_fraction: Option<f64>,
    tritium_fraction: Option<f64>,
    equation: Option<&str>,
) -> PyResult<f64> {
    core::neutron_rate_from_fusion_power(
        fusion_power,
        ion_temperature * temperature_unit_in_ev(temperature_units)?,
        deuterium_fraction.unwrap_or(0.5),
        tritium_fraction.unwrap_or(0.5),
        parse_equation(equation, Reaction::DT)?,
    )
    .map_err(value_error)
}

#[gen_stub_pyfunction(module = "fusion_neutron_utils.fusion_neutron_utils")]
#[pyfunction(signature = (ion_temperature, temperature_units=None, neutron_energy_units=None, deuterium_fraction=None, tritium_fraction=None, equation=None))]
#[pyo3(text_signature = "(ion_temperature, temperature_units='eV', neutron_energy_units='eV', deuterium_fraction=0.5, tritium_fraction=0.5, equation='Bosch-Hale')")]
/// Mean energy of the emitted neutrons for a given ion temperature and fuel
/// composition, averaged over all neutrons from all reactions.
///
/// The D+T and D+D means use the Ballabio fits (as in
/// neutron_energy_mean_and_std_dev) and the T+T mean is the mean of the
/// spectrum from neutron_energy_spectrum.
///
/// Parameters
/// ----------
/// ion_temperature : float
///     The ion temperature.
/// temperature_units : str, optional
///     The units of the ion temperature. Default is 'eV'.
/// neutron_energy_units : str, optional
///     The units of the returned energy. Default is 'eV'.
/// deuterium_fraction : float, optional
///     The fraction of fuel ions that are deuterium. Default is 0.5.
/// tritium_fraction : float, optional
///     The fraction of fuel ions that are tritium. Default is 0.5.
/// equation : str, optional
///     The equation used for the D+T reactivity. Default is 'Bosch-Hale'.
///
/// Returns
/// -------
/// float
///     The mean neutron energy.
fn mean_neutron_energy(
    ion_temperature: f64,
    temperature_units: Option<&str>,
    neutron_energy_units: Option<&str>,
    deuterium_fraction: Option<f64>,
    tritium_fraction: Option<f64>,
    equation: Option<&str>,
) -> PyResult<f64> {
    let unit = energy_unit_in_ev(neutron_energy_units)?;
    core::mean_neutron_energy(
        ion_temperature * temperature_unit_in_ev(temperature_units)?,
        deuterium_fraction.unwrap_or(0.5),
        tritium_fraction.unwrap_or(0.5),
        parse_equation(equation, Reaction::DT)?,
    )
    .map(|mean| mean / unit)
    .map_err(value_error)
}

fn value_error(error: Error) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn reaction_name(reaction: Reaction) -> &'static str {
    match reaction {
        Reaction::DT => "D+T=n+a",
        Reaction::DDn => "D+D=n+He3",
        Reaction::DDp => "D+D=p+T",
        Reaction::TT => "T+T=2n+a",
    }
}

fn parse_reaction(name: &str) -> Option<Reaction> {
    Reaction::ALL.into_iter().find(|&reaction| reaction_name(reaction) == name)
}

/// The reaction for the functions that take any of them.
fn any_reaction(name: &str) -> PyResult<Reaction> {
    parse_reaction(name).ok_or_else(|| {
        PyValueError::new_err("reaction must be one of 'D+T=n+a', 'D+D=n+He3', 'D+D=p+T' or 'T+T=2n+a'")
    })
}

fn parse_equation(name: Option<&str>, reaction: Reaction) -> PyResult<Option<Equation>> {
    match name {
        None => Ok(None),
        Some("Bosch-Hale") => Ok(Some(Equation::BoschHale)),
        Some("Sadler-Van Belle") => Ok(Some(Equation::SadlerVanBelle)),
        Some("Hale") => Ok(Some(Equation::Hale)),
        Some(_) if reaction == Reaction::TT => {
            Err(PyValueError::new_err("Only the 'Hale' equation is supported for the 'T+T=2n+a' reaction"))
        }
        Some(_) => Err(PyValueError::new_err("Only 'Bosch-Hale' and 'Sadler-Van Belle' equations are supported")),
    }
}

fn unit_in_ev(units: Option<&str>) -> Option<f64> {
    match units.unwrap_or("eV") {
        "eV" => Some(1.0),
        "keV" => Some(1e3),
        "MeV" => Some(1e6),
        "GeV" => Some(1e9),
        _ => None,
    }
}

fn temperature_unit_in_ev(units: Option<&str>) -> PyResult<f64> {
    unit_in_ev(units).ok_or_else(|| {
        PyValueError::new_err("Invalid temperature units, accepted values are 'eV', 'keV', 'MeV' or 'GeV'")
    })
}

fn energy_unit_in_ev(units: Option<&str>) -> PyResult<f64> {
    unit_in_ev(units)
        .ok_or_else(|| PyValueError::new_err("Invalid energy units, accepted values are 'eV', 'keV', 'MeV' or 'GeV'"))
}

/// The number of the reactivity units in 1 m^3/s.
fn reactivity_units_per_m3(units: Option<&str>) -> PyResult<f64> {
    match units.unwrap_or("m^3/s") {
        "m^3/s" => Ok(1.0),
        "cm^3/s" => Ok(1e6),
        "mm^3/s" => Ok(1e9),
        _ => Err(PyValueError::new_err(
            "Invalid reaction rate units, accepted values are 'm^3/s', 'cm^3/s', 'mm^3/s'",
        )),
    }
}

/// A Python module implemented in Rust.
#[pymodule]
fn fusion_neutron_utils(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(reactivity, m)?)?;
    m.add_function(wrap_pyfunction!(relative_reaction_rates, m)?)?;
    m.add_function(wrap_pyfunction!(neutron_energy_mean_and_std_dev, m)?)?;
    m.add_function(wrap_pyfunction!(neutron_energy_spectrum, m)?)?;
    m.add_function(wrap_pyfunction!(neutron_energy_grid, m)?)?;
    m.add_function(wrap_pyfunction!(fusion_energy_per_reaction, m)?)?;
    m.add_function(wrap_pyfunction!(neutrons_per_reaction, m)?)?;
    m.add_function(wrap_pyfunction!(relative_neutron_rates, m)?)?;
    m.add_function(wrap_pyfunction!(neutron_rate_from_fusion_power, m)?)?;
    m.add_function(wrap_pyfunction!(mean_neutron_energy, m)?)?;
    m.add_function(wrap_pyfunction!(plasma_profile, m)?)?;
    m.add_function(wrap_pyfunction!(reaction_rate_density, m)?)?;
    m.add_function(wrap_pyfunction!(neutron_emission_density, m)?)?;
    m.add_class::<plasma::TokamakShape>()?;
    m.add_class::<plasma::StellaratorShape>()?;
    m.add_class::<plasma::PlasmaSource>()?;
    Ok(())
}

/// What the stub_gen program writes the .pyi file from. pyproject.toml is not in
/// this crate's folder, so define_stub_info_gatherer! would not find it.
pub fn stub_info() -> pyo3_stub_gen::Result<pyo3_stub_gen::StubInfo> {
    pyo3_stub_gen::StubInfo::from_pyproject_toml(concat!(env!("CARGO_MANIFEST_DIR"), "/../../pyproject.toml"))
}
