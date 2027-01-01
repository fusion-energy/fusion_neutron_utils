//! The Python classes for the shape of a plasma and the neutrons from it.

use std::collections::BTreeMap;
use std::f64::consts::TAU;
use std::path::PathBuf;

use ::fusion_neutron_utils::{self as core, PlasmaShape};
use numpy::ndarray::{Array1, Array2, ArrayD};
use numpy::{AllowTypeChange, IntoPyArray, PyArray1, PyArray2, PyArrayLikeDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use pyo3_stub_gen::{PyStubType, TypeInfo};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use crate::{reaction_name, value_error};

/// An argument that is a sequence of numbers, of sequences of them, or an array.
struct Floats(ArrayD<f64>);

impl<'py> FromPyObject<'_, 'py> for Floats {
    type Error = PyErr;

    fn extract(object: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        let array: PyArrayLikeDyn<'py, f64, AllowTypeChange> = object.extract()?;
        Ok(Self(array.as_array().to_owned()))
    }
}

impl PyStubType for Floats {
    fn type_output() -> TypeInfo {
        TypeInfo::with_module("numpy.typing.ArrayLike", "numpy.typing".into())
    }
}

/// The modes and coefficients of R, then those of Z.
type SurfaceModes<'py> =
    (Bound<'py, PyArray2<i32>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<i32>>, Bound<'py, PyArray1<f64>>);

/// OSError, or its subclass for the reason, if the file could not be read.
fn file_error(error: core::FileError) -> PyErr {
    match error {
        core::FileError::Io(error) => error.into(),
        core::FileError::Contents(error) => value_error(error),
    }
}

fn one_dimensional(name: &str, array: &Floats) -> PyResult<Vec<f64>> {
    let array = &array.0;
    if array.ndim() != 1 {
        return Err(PyValueError::new_err(format!("{name} must have 1 dimension, not {}", array.ndim())));
    }
    Ok(array.iter().copied().collect())
}

fn two_dimensional(name: &str, array: &Floats) -> PyResult<Vec<Vec<f64>>> {
    let array = &array.0;
    if array.ndim() != 2 {
        return Err(PyValueError::new_err(format!("{name} must have 2 dimensions, not {}", array.ndim())));
    }
    Ok(array.outer_iter().map(|row| row.iter().copied().collect()).collect())
}

fn mode_array<'py, const N: usize>(modes: &[[i32; N]], py: Python<'py>) -> Bound<'py, PyArray2<i32>> {
    Array2::from_shape_fn((modes.len(), N), |(row, column)| modes[row][column]).into_pyarray(py)
}

#[allow(clippy::type_complexity)]
fn surface_modes<'py>(
    (r_modes, r_mn, z_modes, z_mn): (Vec<[i32; 2]>, Vec<f64>, Vec<[i32; 2]>, Vec<f64>),
    py: Python<'py>,
) -> SurfaceModes<'py> {
    (mode_array(&r_modes, py), r_mn.into_pyarray(py), mode_array(&z_modes, py), z_mn.into_pyarray(py))
}

fn check_rho(rho: f64) -> PyResult<f64> {
    if (0.0..=1.0).contains(&rho) {
        Ok(rho)
    } else {
        Err(PyValueError::new_err(format!(
            "rho must be from 0 on the magnetic axis to 1 on the plasma boundary, not {rho}"
        )))
    }
}

#[gen_stub_pyclass]
#[pyclass(module = "fusion_neutron_utils.fusion_neutron_utils", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
/// The shape of a tokamak plasma: nested flux surfaces with elongation,
/// triangularity and a Shafranov shift, from Fausser et al., Fusion Eng. Des. 87,
/// 787 (2012).
///
/// At rho, from 0 on the magnetic axis to 1 on the plasma boundary, and poloidal
/// angle theta, a flux surface is at::
///
///     R = major_radius + rho * minor_radius * cos(theta + triangularity * sin(theta))
///         + shafranov_factor * (1 - rho**2)
///     Z = elongation * rho * minor_radius * sin(theta) + vertical_shift
///
/// Parameters
/// ----------
/// major_radius : float
///     Major radius of the plasma (cm).
/// minor_radius : float
///     Minor radius of the plasma (cm).
/// elongation : float
///     Elongation of the plasma.
/// triangularity : float
///     Triangularity of the plasma, from -1 to 1.
/// shafranov_factor : float, optional
///     How far the magnetic axis is shifted outwards (cm), less than half the
///     minor radius. Default is 0.
/// vertical_shift : float, optional
///     Height of the magnetic axis above Z = 0 (cm). Default is 0.
pub struct TokamakShape {
    inner: core::TokamakShape,
}

#[gen_stub_pymethods]
#[pymethods]
impl TokamakShape {
    #[new]
    #[pyo3(signature = (major_radius, minor_radius, elongation, triangularity, shafranov_factor=0.0, vertical_shift=0.0))]
    fn new(
        major_radius: f64,
        minor_radius: f64,
        elongation: f64,
        triangularity: f64,
        shafranov_factor: f64,
        vertical_shift: f64,
    ) -> PyResult<Self> {
        core::TokamakShape::new(major_radius, minor_radius, elongation, triangularity, shafranov_factor, vertical_shift)
            .map(|inner| Self { inner })
            .map_err(value_error)
    }

    /// Major radius of the plasma (cm).
    #[getter]
    fn major_radius(&self) -> f64 {
        self.inner.major_radius()
    }

    /// Minor radius of the plasma (cm).
    #[getter]
    fn minor_radius(&self) -> f64 {
        self.inner.minor_radius()
    }

    /// Elongation of the plasma.
    #[getter]
    fn elongation(&self) -> f64 {
        self.inner.elongation()
    }

    /// Triangularity of the plasma.
    #[getter]
    fn triangularity(&self) -> f64 {
        self.inner.triangularity()
    }

    /// How far the magnetic axis is shifted outwards (cm).
    #[getter]
    fn shafranov_factor(&self) -> f64 {
        self.inner.shafranov_factor()
    }

    /// Height of the magnetic axis above Z = 0 (cm).
    #[getter]
    fn vertical_shift(&self) -> f64 {
        self.inner.vertical_shift()
    }

    /// Volume of the plasma (cm^3).
    #[getter]
    fn volume(&self) -> f64 {
        self.inner.volume()
    }

    /// The flux surface at rho as a Fourier series in the poloidal angle, in the
    /// form that StellaratorShape.surface_modes gives it. Every n is 0.
    fn surface_modes<'py>(&self, rho: f64, py: Python<'py>) -> PyResult<SurfaceModes<'py>> {
        Ok(surface_modes(self.inner.surface_modes(check_rho(rho)?), py))
    }

    fn __repr__(&self) -> String {
        let shape = &self.inner;
        format!(
            "TokamakShape(major_radius={}, minor_radius={}, elongation={}, triangularity={}, shafranov_factor={}, vertical_shift={})",
            shape.major_radius(),
            shape.minor_radius(),
            shape.elongation(),
            shape.triangularity(),
            shape.shafranov_factor(),
            shape.vertical_shift()
        )
    }
}

#[gen_stub_pyclass]
#[pyclass(module = "fusion_neutron_utils.fusion_neutron_utils", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
/// The shape of a stellarator plasma as a Fourier-Zernike series, in the
/// conventions of the DESC equilibrium code.
///
/// R and Z are each a sum of a coefficient, times the Zernike radial polynomial
/// of degree l and order abs(m) in rho, which is 1 on the boundary, times
/// cos(m theta) for m >= 0 or sin(abs(m) theta) for m < 0, times
/// cos(n N phi) for n >= 0 or sin(abs(n) N phi) for n < 0. N is the number of
/// field periods, rho is the square root of the normalised toroidal flux and phi is
/// the toroidal angle. The R_lmn and Z_lmn of DESC, times 100 for cm, are
/// these coefficients.
///
/// Parameters
/// ----------
/// num_field_periods : int
///     Number of field periods.
/// r_modes : array_like
///     The l, m and n of each term of R, one row per term.
/// r_lmn : array_like
///     The coefficient of each term of R (cm).
/// z_modes : array_like
///     The l, m and n of each term of Z, one row per term.
/// z_lmn : array_like
///     The coefficient of each term of Z (cm).
pub struct StellaratorShape {
    inner: core::StellaratorShape,
}

#[gen_stub_pymethods]
#[pymethods]
impl StellaratorShape {
    #[new]
    fn new(
        num_field_periods: u32,
        r_modes: Vec<[i32; 3]>,
        r_lmn: Floats,
        z_modes: Vec<[i32; 3]>,
        z_lmn: Floats,
    ) -> PyResult<Self> {
        core::StellaratorShape::new(
            num_field_periods,
            r_modes,
            one_dimensional("r_lmn", &r_lmn)?,
            z_modes,
            one_dimensional("z_lmn", &z_lmn)?,
        )
        .map(|inner| Self { inner })
        .map_err(value_error)
    }

    /// Fit a shape to the flux surfaces of a VMEC equilibrium, given as the
    /// arrays of a wout file with the lengths in cm.
    ///
    /// Parameters
    /// ----------
    /// num_field_periods : int
    ///     Number of field periods, nfp in the file.
    /// xm : array_like
    ///     Poloidal mode numbers.
    /// xn : array_like
    ///     Toroidal mode numbers, which are multiples of num_field_periods.
    /// rmnc : array_like
    ///     Cosine coefficients of R (cm), one row per surface and one column per mode.
    /// zmns : array_like
    ///     Sine coefficients of Z (cm), like rmnc.
    /// rmns : array_like, optional
    ///     Sine coefficients of R (cm), for an equilibrium without stellarator symmetry.
    /// zmnc : array_like, optional
    ///     Cosine coefficients of Z (cm), for an equilibrium without stellarator symmetry.
    ///
    /// Returns
    /// -------
    /// StellaratorShape
    ///     The shape, with fit_error the furthest it is from the surfaces of the file.
    #[staticmethod]
    #[pyo3(signature = (num_field_periods, xm, xn, rmnc, zmns, rmns=None, zmnc=None))]
    fn from_vmec(
        num_field_periods: u32,
        xm: Floats,
        xn: Floats,
        rmnc: Floats,
        zmns: Floats,
        rmns: Option<Floats>,
        zmnc: Option<Floats>,
    ) -> PyResult<Self> {
        let optional = |name: &str, array: Option<Floats>| array.map(|array| two_dimensional(name, &array)).transpose();
        core::StellaratorShape::from_vmec(
            num_field_periods,
            &one_dimensional("xm", &xm)?,
            &one_dimensional("xn", &xn)?,
            &two_dimensional("rmnc", &rmnc)?,
            &two_dimensional("zmns", &zmns)?,
            optional("rmns", rmns)?.as_deref(),
            optional("zmnc", zmnc)?.as_deref(),
        )
        .map(|inner| Self { inner })
        .map_err(value_error)
    }

    /// Read the shape from an output file of DESC, which does not need to be installed.
    ///
    /// Parameters
    /// ----------
    /// path : str or os.PathLike
    ///     The HDF5 file, with one equilibrium or with the family that DESC solved on
    ///     the way to the last one, which is used.
    ///
    /// Returns
    /// -------
    /// StellaratorShape
    ///     The shape, with the coefficients of the file in cm.
    #[staticmethod]
    fn from_desc_file(path: PathBuf) -> PyResult<Self> {
        core::StellaratorShape::from_desc_file(path).map(|inner| Self { inner }).map_err(file_error)
    }

    /// Read the shape from a wout file of VMEC or VMEC++, neither of which needs to be
    /// installed.
    ///
    /// The shape is a smooth fit to the flux surfaces of the file, as from_vmec makes.
    ///
    /// Parameters
    /// ----------
    /// path : str or os.PathLike
    ///     The wout file, in any NetCDF format.
    ///
    /// Returns
    /// -------
    /// StellaratorShape
    ///     The shape, with fit_error the furthest it is from the surfaces of the file.
    #[staticmethod]
    fn from_vmec_file(path: PathBuf) -> PyResult<Self> {
        core::StellaratorShape::from_vmec_file(path).map(|inner| Self { inner }).map_err(file_error)
    }

    /// Number of field periods.
    #[getter]
    fn num_field_periods(&self) -> u32 {
        self.inner.num_field_periods()
    }

    /// The l, m and n of each term of R.
    #[getter]
    fn r_modes<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<i32>> {
        mode_array(self.inner.r_modes(), py)
    }

    /// The coefficient of each term of R (cm).
    #[getter]
    fn r_lmn<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.r_lmn())
    }

    /// The l, m and n of each term of Z.
    #[getter]
    fn z_modes<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<i32>> {
        mode_array(self.inner.z_modes(), py)
    }

    /// The coefficient of each term of Z (cm).
    #[getter]
    fn z_lmn<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.z_lmn())
    }

    /// For a shape from VMEC, the furthest it is from the surfaces it was fitted to
    /// (cm), otherwise None.
    #[getter]
    fn fit_error(&self) -> Option<f64> {
        self.inner.fit_error()
    }

    /// Volume of the plasma (cm^3).
    #[getter]
    fn volume(&self) -> f64 {
        self.inner.volume()
    }

    /// The flux surface at rho as a Fourier series in the poloidal and toroidal
    /// angles.
    ///
    /// Returns
    /// -------
    /// Tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]
    ///     The m and n of each term of R, one row per term, then their coefficients
    ///     (cm), then the same for Z. Negative m and n are for sines, as in the
    ///     shape.
    fn surface_modes<'py>(&self, rho: f64, py: Python<'py>) -> PyResult<SurfaceModes<'py>> {
        Ok(surface_modes(self.inner.surface_modes(check_rho(rho)?), py))
    }

    fn __repr__(&self) -> String {
        format!(
            "StellaratorShape(num_field_periods={}, {} terms of R, {} terms of Z)",
            self.inner.num_field_periods(),
            self.inner.r_lmn().len(),
            self.inner.z_lmn().len()
        )
    }
}

#[derive(FromPyObject)]
enum AnyShape {
    Tokamak(TokamakShape),
    Stellarator(StellaratorShape),
}

pyo3_stub_gen::impl_stub_type!(AnyShape = TokamakShape | StellaratorShape);

/// Values at increasing `rho` from 0 to 1, linear in between.
struct Table {
    rho: Vec<f64>,
    values: Vec<f64>,
}

impl Table {
    fn new(name: &str, rho: &[f64], values: &Floats) -> PyResult<Self> {
        let values = one_dimensional(name, values)?;
        if values.len() != rho.len() {
            return Err(PyValueError::new_err(format!(
                "{name} must have a value for each rho, but there are {} and {}",
                values.len(),
                rho.len()
            )));
        }
        if let Some(value) = values.iter().find(|value| !(**value >= 0.0 && value.is_finite())) {
            return Err(PyValueError::new_err(format!("{name} must be finite and not negative, not {value}")));
        }
        Ok(Self { rho: rho.to_vec(), values })
    }

    fn at(&self, rho: f64) -> f64 {
        let i = self.rho.partition_point(|&r| r <= rho).clamp(1, self.rho.len() - 1);
        let part = (rho - self.rho[i - 1]) / (self.rho[i] - self.rho[i - 1]);
        // Not below + part * (above - below), which can round to less than 0 at the edge
        self.values[i - 1] * (1.0 - part) + self.values[i] * part
    }
}

#[gen_stub_pyclass]
#[pyclass(module = "fusion_neutron_utils.fusion_neutron_utils", frozen)]
/// The neutrons from a tokamak or stellarator plasma.
///
/// The plasma is split into radial shells. In each one neutrons are born along the
/// flux surfaces, as the emission there and the volume element of the shape have
/// it, with the energy spectrum at the ion temperature of the shell, for each of
/// D+T, D+D and T+T.
///
/// Parameters
/// ----------
/// shape : TokamakShape or StellaratorShape
///     The shape of the plasma.
/// rho : array_like
///     Increasing positions from 0 on the magnetic axis to 1 on the plasma boundary
///     that the density and temperature are given at. Both are linear in between.
/// ion_density : array_like
///     Ion density at each rho (m^-3), for example from plasma_profile.
/// ion_temperature : array_like
///     Ion temperature at each rho (eV).
/// deuterium_fraction : float, optional
///     Fraction of the fuel ions that are deuterium. Default is 0.5.
/// tritium_fraction : float, optional
///     Fraction of the fuel ions that are tritium. Default is 0.5.
/// start_angle : float, optional
///     Toroidal angle at which the plasma starts (radians). Default is 0.
/// rotation_angle : float, optional
///     Toroidal angle that the plasma goes on for (radians), negative for the other
///     way. Default is a full turn.
/// shells : int, optional
///     Number of radial shells. Default is 200.
pub struct PlasmaSource {
    inner: core::PlasmaSource,
}

#[gen_stub_pymethods]
#[pymethods]
impl PlasmaSource {
    #[new]
    #[pyo3(signature = (shape, rho, ion_density, ion_temperature, deuterium_fraction=0.5, tritium_fraction=0.5, start_angle=0.0, rotation_angle=TAU, shells=200))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        shape: AnyShape,
        rho: Floats,
        ion_density: Floats,
        ion_temperature: Floats,
        deuterium_fraction: f64,
        tritium_fraction: f64,
        start_angle: f64,
        rotation_angle: f64,
        shells: usize,
    ) -> PyResult<Self> {
        let rho = one_dimensional("rho", &rho)?;
        if !(rho.len() >= 2
            && rho[0] == 0.0
            && rho[rho.len() - 1] == 1.0
            && rho.windows(2).all(|pair| pair[0] < pair[1]))
        {
            return Err(PyValueError::new_err("rho must increase from 0 to 1"));
        }
        let ion_density = Table::new("ion_density", &rho, &ion_density)?;
        let ion_temperature = Table::new("ion_temperature", &rho, &ion_temperature)?;
        let shape: PlasmaShape = match shape {
            AnyShape::Tokamak(shape) => shape.inner.into(),
            AnyShape::Stellarator(shape) => shape.inner.into(),
        };
        core::PlasmaSource::new(
            &shape,
            |rho| ion_density.at(rho),
            |rho| ion_temperature.at(rho),
            deuterium_fraction,
            tritium_fraction,
            [start_angle, rotation_angle],
            shells,
        )
        .map(|inner| Self { inner })
        .map_err(value_error)
    }

    /// Neutrons per second from all reactions.
    #[getter]
    fn neutron_rate(&self) -> f64 {
        self.inner.neutron_rate()
    }

    /// Neutrons per second from each reaction that emits any.
    #[getter]
    fn neutron_rates(&self) -> BTreeMap<&'static str, f64> {
        let mut rates = BTreeMap::new();
        for shell in self.inner.shells() {
            *rates.entry(reaction_name(shell.reaction)).or_insert(0.0) += shell.neutron_rate;
        }
        rates
    }

    /// Fusion power of all reactions (W).
    #[getter]
    fn fusion_power(&self) -> f64 {
        self.inner.fusion_power()
    }

    /// Sample neutrons. Their directions are isotropic, and not sampled here.
    ///
    /// Parameters
    /// ----------
    /// num_neutrons : int
    ///     Number of neutrons.
    /// seed : int, optional
    ///     Seed of the random numbers. Default is 1.
    ///
    /// Returns
    /// -------
    /// Tuple[numpy.ndarray, numpy.ndarray]
    ///     The x, y and z of each neutron (cm), one row per neutron, and its energy
    ///     (eV).
    #[pyo3(signature = (num_neutrons, seed=1))]
    #[allow(clippy::type_complexity)]
    fn sample<'py>(
        &self,
        num_neutrons: usize,
        seed: u64,
        py: Python<'py>,
    ) -> (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>) {
        let (positions, energies) = py.detach(|| {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut positions = Array2::zeros((num_neutrons, 3));
            let mut energies = Array1::zeros(num_neutrons);
            for (mut row, neutron_energy) in positions.rows_mut().into_iter().zip(&mut energies) {
                let (position, energy) = self.inner.sample(|| rng.random());
                row.assign(&Array1::from_iter(position));
                *neutron_energy = energy;
            }
            (positions, energies)
        });
        (positions.into_pyarray(py), energies.into_pyarray(py))
    }

    fn __repr__(&self) -> String {
        format!(
            "PlasmaSource(neutron_rate={:.4e}, fusion_power={:.4e})",
            self.inner.neutron_rate(),
            self.inner.fusion_power()
        )
    }
}
