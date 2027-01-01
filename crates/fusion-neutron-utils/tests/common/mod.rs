//! What the tests of the plasma sources share.
#![allow(dead_code)]

use std::f64::consts::TAU;

use fusion_neutron_utils::{Error, PlasmaShape, PlasmaSource, Profile, ShellSource};

/// Random numbers that are uniform in [0, 1), from SplitMix64.
pub fn uniform(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed;
    move || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
    }
}

pub struct Plasma {
    pub shape: PlasmaShape,
    pub ion_density: Profile,
    pub ion_temperature: Profile,
    pub deuterium_fraction: f64,
    pub sector: [f64; 2],
    pub shells: usize,
}

impl Plasma {
    /// A 50:50 plasma with the same density and temperature everywhere.
    pub fn flat(shape: impl Into<PlasmaShape>) -> Self {
        let flat = |value| Profile::pedestal(value, 1.0, 2.0, 0.8, value, value).unwrap();
        Self {
            shape: shape.into(),
            ion_density: flat(1.0e20),
            ion_temperature: flat(20.0e3),
            deuterium_fraction: 0.5,
            sector: [0.0, TAU],
            shells: 50,
        }
    }

    /// The same with the profiles of a power plant.
    pub fn peaked(shape: impl Into<PlasmaShape>) -> Self {
        Self {
            ion_density: Profile::pedestal(1.09e20, 1.0, 2.0, 0.8, 1.09e20, 3.0e19).unwrap(),
            ion_temperature: Profile::pedestal(45.9e3, 8.06, 6.0, 0.8, 6.09e3, 0.1e3).unwrap(),
            ..Self::flat(shape)
        }
    }

    pub fn source(&self) -> Result<PlasmaSource, Error> {
        PlasmaSource::new(
            &self.shape,
            |rho| self.ion_density.at(rho).unwrap(),
            |rho| self.ion_temperature.at(rho).unwrap(),
            self.deuterium_fraction,
            1.0 - self.deuterium_fraction,
            self.sector,
            self.shells,
        )
    }

    pub fn sources(&self) -> Result<Vec<ShellSource>, Error> {
        Ok(self.source()?.shells().to_vec())
    }

    /// `count` positions of neutrons.
    pub fn sample(&self, count: usize, seed: u64) -> Vec<[f64; 3]> {
        let source = self.source().unwrap();
        let mut uniform = uniform(seed);
        (0..count).map(|_| source.sample(&mut uniform).0).collect()
    }
}

/// Assert the sample mean of `values` is within 4 standard errors of `expected`.
pub fn assert_mean(values: &[f64], expected: f64, what: &str) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let error = (variance / n).sqrt();
    assert!(
        (mean - expected).abs() < 4.0 * error + 1.0e-9 * expected.abs(),
        "{what}: mean {mean} vs expected {expected} (standard error {error})"
    );
}
