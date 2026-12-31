use crate::Error;

/// An ion density or ion temperature that depends only on the radius in a plasma.
///
/// The radius is normalised: 0 on the magnetic axis and 1 at the plasma edge.
/// The value has whatever units the parameters are given in.
///
/// These are the profiles in C. Fausser et al., Fusion Eng. Des. 87, 787 (2012),
/// which has a parabola for low confinement mode (L) and a pedestal for high (H)
/// and advanced (A) confinement mode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Profile {
    centre: f64,
    peaking_factor: f64,
    beta: f64,
    pedestal: Option<Pedestal>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Pedestal {
    radius: f64,
    value: f64,
    separatrix: f64,
}

impl Profile {
    /// centre * (1 - r^2)^peaking_factor, which is zero at the edge.
    pub fn parabolic(centre: f64, peaking_factor: f64) -> Result<Self, Error> {
        check_not_negative(&[("centre", centre), ("peaking_factor", peaking_factor)])?;
        Ok(Self { centre, peaking_factor, beta: 2.0, pedestal: None })
    }

    /// Inside `pedestal_radius` this is
    /// pedestal + (centre - pedestal) * (1 - (r / pedestal_radius)^beta)^peaking_factor
    /// and outside it a straight line from `pedestal` to `separatrix` at the edge.
    ///
    /// `beta` is 2 for an ion density.
    pub fn pedestal(
        centre: f64,
        peaking_factor: f64,
        beta: f64,
        pedestal_radius: f64,
        pedestal: f64,
        separatrix: f64,
    ) -> Result<Self, Error> {
        check_not_negative(&[
            ("centre", centre),
            ("peaking_factor", peaking_factor),
            ("pedestal", pedestal),
            ("separatrix", separatrix),
        ])?;
        if !(beta > 0.0 && beta.is_finite()) {
            return Err(Error::new(format!("beta must be positive and finite, not {beta}")));
        }
        if !(pedestal_radius > 0.0 && pedestal_radius < 1.0) {
            return Err(Error::new(format!(
                "pedestal_radius is normalised so must be between 0 and 1, not {pedestal_radius}"
            )));
        }
        let pedestal = Pedestal { radius: pedestal_radius, value: pedestal, separatrix };
        Ok(Self { centre, peaking_factor, beta, pedestal: Some(pedestal) })
    }

    /// The value at a normalised radius from 0 to 1.
    pub fn at(&self, radius: f64) -> Result<f64, Error> {
        if !(0.0..=1.0).contains(&radius) {
            return Err(Error::new(format!(
                "radius is normalised so must be from 0 on the magnetic axis to 1 at the plasma edge, not {radius}"
            )));
        }
        let core = |r: f64, edge: f64| {
            // A square is exactly rounded, powf need not be
            let power = if self.beta == 2.0 { r * r } else { r.powf(self.beta) };
            (self.centre - edge) * (1.0 - power).powf(self.peaking_factor) + edge
        };
        Ok(match self.pedestal {
            None => core(radius, 0.0),
            Some(pedestal) if radius < pedestal.radius => core(radius / pedestal.radius, pedestal.value),
            Some(Pedestal { radius: start, value, separatrix }) => {
                (value - separatrix) * (1.0 - radius) / (1.0 - start) + separatrix
            }
        })
    }
}

fn check_not_negative(parameters: &[(&str, f64)]) -> Result<(), Error> {
    for (name, value) in parameters {
        if !(*value >= 0.0 && value.is_finite()) {
            return Err(Error::new(format!("{name} must be finite and not negative, not {value}")));
        }
    }
    Ok(())
}
