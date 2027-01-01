mod common;

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use common::{uniform, Plasma};
use fusion_neutron_utils::{neutron_emission_density, NeutronEnergy, Profile, Reaction, TokamakShape};

fn demo_shape() -> TokamakShape {
    TokamakShape::new(906.0, 292.258, 1.557, 0.270, 0.44789, 0.0).unwrap()
}

fn relative_error(value: f64, reference: f64) -> f64 {
    (value - reference).abs() / reference
}

#[test]
fn shape_places_the_flux_surface_extremes() {
    let shape = demo_shape();
    let (r0, a) = (shape.major_radius(), shape.minor_radius());
    // No Shafranov shift on the boundary, so the outboard and inboard
    // midplane points sit a minor radius either side of R0.
    let (r_outboard, z_outboard) = shape.point(1.0, 0.0);
    assert!(relative_error(r_outboard, r0 + a) < 1.0e-12);
    assert!(z_outboard.abs() < 1.0e-9);

    let (r_inboard, _) = shape.point(1.0, PI);
    assert!(relative_error(r_inboard, r0 - a) < 1.0e-12);

    // The top of the plasma is elongation * a above the midplane, pulled in
    // to R0 - a sin(triangularity).
    let (r_top, z_top) = shape.point(1.0, FRAC_PI_2);
    assert!(relative_error(z_top, shape.elongation() * a) < 1.0e-12);
    assert!(relative_error(r_top, r0 - a * shape.triangularity().sin()) < 1.0e-12);

    // The Shafranov shift is at its largest on the magnetic axis.
    let (r_axis, z_axis) = shape.point(0.0, 1.0);
    assert_eq!((r_axis, z_axis), (r0 + shape.shafranov_factor(), 0.0));
}

#[test]
fn shape_matches_the_fausser_parameterisation() {
    let shape = demo_shape();
    for rho in [0.0, 0.25, 0.5, 0.8, 1.0] {
        for theta in [0.0, 0.7, 2.0, PI, 4.1, 5.9] {
            let a = rho * shape.minor_radius();
            let r = shape.major_radius()
                + a * (theta + shape.triangularity() * theta.sin()).cos()
                + shape.shafranov_factor() * (1.0 - rho * rho);
            let z = shape.elongation() * a * theta.sin();
            let (r_shape, z_shape) = shape.point(rho, theta);
            assert!(relative_error(r_shape, r) < 1.0e-12, "R at ({rho}, {theta})");
            assert!((z_shape - z).abs() < 1.0e-12 * a.max(1.0), "Z at ({rho}, {theta})");
        }
    }
}

#[test]
fn surface_modes_are_the_flux_surface() {
    // Circular to strongly elongated, the triangularity near and at its
    // limits either way, the Shafranov factor either way up to near its
    // limit, and tight aspect ratios (the most modes: |d| = 1 with
    // a close to R0).
    let shapes = [
        (600.0, 150.0, 1.0, 0.0, 0.0),
        (906.0, 292.258, 1.557, 0.270, 0.44789),
        (620.0, 200.0, 1.7, 0.95, 60.0),
        (620.0, 200.0, 2.5, -0.95, -60.0),
        (620.0, 200.0, 1.0, 1.0, 99.0),
        (900.0, 100.0, 2.0, -1.0, -49.0),
        (310.0, 300.0, 2.5, 0.6, 140.0),
        (300.0, 299.0, 1.5, -1.0, 0.0),
    ];
    let mut worst: f64 = 0.0;
    for (r0, a, k, d, s) in shapes {
        let shape = TokamakShape::new(r0, a, k, d, s, 0.0).unwrap();
        for rho in [0.05, 0.3, 0.75, 1.0] {
            let (r_modes, r_mn, z_modes, z_mn) = shape.surface_modes(rho);
            // Axisymmetric: n = 0 throughout, R on the cosines from m = 0
            // up and Z on sin(theta) alone.
            let m_max = r_modes.len() as i32 - 1;
            assert_eq!(r_modes, (0..=m_max).map(|m| [m, 0]).collect::<Vec<_>>());
            assert_eq!(z_modes, [[-1, 0]]);
            assert!(m_max <= 15, "({r0}, {a}, {k}, {d}, {s}) at rho {rho}: m up to {m_max}");
            // The modes left out add up to less than 1e-16 of the major radius.
            let left_out: f64 = (m_max + 1..40)
                .map(|m| {
                    let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
                    rho * a * (bessel_j(m - 1, d) - sign * bessel_j(m + 1, d)).abs()
                })
                .sum();
            assert!(left_out < 1e-16 * r0, "{left_out} left out");
            for i in 0..1000 {
                let theta = TAU * (i as f64 + 0.37) / 1000.0;
                // Smallest terms first, for the least round-off.
                let r: f64 = (0..r_mn.len()).rev().map(|m| r_mn[m] * (m as f64 * theta).cos()).sum();
                let z = z_mn[0] * theta.sin();
                let (r_point, z_point) = shape.point(rho, theta);
                let error = (r - r_point).abs().max((z - z_point).abs());
                worst = worst.max(error);
                assert!(
                    error <= 1e-12,
                    "({r0}, {a}, {k}, {d}, {s}) at rho {rho}, theta {theta}: ({r}, {z}) vs \
                     ({r_point}, {z_point})"
                );
            }
        }
    }
    eprintln!("largest difference from TokamakShape::point: {worst:e} cm");
    // A circle is two modes of R and one of Z.
    let circle = TokamakShape::new(600.0, 150.0, 1.0, 0.0, 0.0, 0.0).unwrap();
    assert_eq!(circle.surface_modes(1.0), (vec![[0, 0], [1, 0]], vec![600.0, 150.0], vec![[-1, 0]], vec![150.0]));
}

/// Bessel function `J_n(x)` by its power series, converged for `|x| <= 2`.
fn bessel_j(n: i32, x: f64) -> f64 {
    let factorial = |k: i32| (1..=k).map(f64::from).product::<f64>();
    (0..30)
        .map(|k| {
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            sign * (0.5 * x).powi(2 * k + n) / (factorial(k) * factorial(k + n))
        })
        .sum()
}

#[test]
fn shape_volume_is_analytic() {
    // A circular cross-section is a torus, 2 pi^2 R0 a^2, whatever the
    // Shafranov factor: the shift is zero on the boundary.
    for shafranov_factor in [0.0, 40.0, -40.0] {
        let volume = TokamakShape::new(600.0, 150.0, 1.0, 0.0, shafranov_factor, 0.0).unwrap().volume();
        let expected = 2.0 * PI * PI * 600.0 * 150.0 * 150.0;
        assert!(relative_error(volume, expected) < 1.0e-12, "{volume} vs {expected}");
    }
    // Elongation stretches it in Z alone.
    let volume = TokamakShape::new(600.0, 150.0, 1.8, 0.0, 0.0, 0.0).unwrap().volume();
    let expected = 2.0 * PI * PI * 600.0 * 1.8 * 150.0 * 150.0;
    assert!(relative_error(volume, expected) < 1.0e-12, "{volume} vs {expected}");

    // With triangularity d, expanding R^2 on the boundary with the
    // Jacobi-Anger expansion gives
    // pi^2 k a^2 [2 R0 (J0(d) + J2(d)) - a/2 (J1(2d) + J3(2d))].
    let (r0, a, k) = (906.0, 292.258, 1.557);
    for d in [0.27, -0.6, 1.0, -1.0] {
        let terms =
            2.0 * r0 * (bessel_j(0, d) + bessel_j(2, d)) - 0.5 * a * (bessel_j(1, 2.0 * d) + bessel_j(3, 2.0 * d));
        let expected = PI * PI * k * a * a * terms;
        let volume = TokamakShape::new(r0, a, k, d, 0.44789, 0.0).unwrap().volume();
        assert!(relative_error(volume, expected) < 1.0e-12, "{volume} vs {expected}");
    }
}

#[test]
fn shape_volume_matches_a_polygon_through_the_boundary() {
    // Pappus: 2 pi times the first moment of the cross-section about the axis,
    // (1/6) sum (R_i + R_j)(R_i Z_j - R_j Z_i) for a polygon. An inscribed
    // polygon of n sides is short by O(1/n^2).
    let n = 200_000;
    for triangularity in [0.27, -0.6, 1.0] {
        let shape = TokamakShape::new(906.0, 292.258, 1.557, triangularity, 0.44789, 0.0).unwrap();
        let points: Vec<(f64, f64)> = (0..n).map(|i| shape.point(1.0, TAU * i as f64 / n as f64)).collect();
        let moment: f64 = (0..n)
            .map(|i| {
                let ((r_i, z_i), (r_j, z_j)) = (points[i], points[(i + 1) % n]);
                (r_i + r_j) * (r_i * z_j - r_j * z_i)
            })
            .sum::<f64>()
            / 6.0;
        let volume = shape.volume();
        assert!(relative_error(volume, TAU * moment) < 1.0e-8, "{volume} vs {}", TAU * moment);
    }
}

#[test]
fn bad_shapes_are_refused() {
    let cases = [
        ((906.0, 1000.0, 1.557, 0.27, 0.44789), "minor_radius must be less than major_radius (got 1000 >= 906)"),
        ((-1.0, 292.258, 1.557, 0.27, 0.44789), "major_radius must be positive (got -1)"),
        ((906.0, 0.0, 1.557, 0.27, 0.44789), "minor_radius must be positive (got 0)"),
        ((906.0, 292.258, 0.0, 0.27, 0.44789), "elongation must be positive (got 0)"),
        ((906.0, 292.258, 1.557, 1.5, 0.44789), "triangularity must be between -1 and 1 (got 1.5)"),
        (
            (906.0, 292.258, 1.557, 0.27, -200.0),
            "abs(shafranov_factor) must be less than half the minor radius (got 200 >= 146.129)",
        ),
    ];
    for ((r0, a, k, d, s), expected) in cases {
        assert_eq!(TokamakShape::new(r0, a, k, d, s, 0.0).unwrap_err().to_string(), expected);
    }
    // NaN and infinity are refused first, naming the parameter.
    for (index, name) in
        ["major_radius", "minor_radius", "elongation", "triangularity", "shafranov_factor", "vertical_shift"]
            .into_iter()
            .enumerate()
    {
        for value in [f64::NAN, f64::INFINITY] {
            let mut parameters = [906.0, 292.258, 1.557, 0.27, 0.44789, 0.0];
            parameters[index] = value;
            let [r0, a, k, d, s, v] = parameters;
            assert_eq!(
                TokamakShape::new(r0, a, k, d, s, v).unwrap_err().to_string(),
                format!("{name} must be a finite number (got {value})")
            );
        }
    }
}

#[test]
fn a_vertical_shift_moves_every_surface() {
    let level = TokamakShape::new(620.0, 200.0, 1.7, 0.45, 60.0, 0.0).unwrap();
    let raised = TokamakShape::new(620.0, 200.0, 1.7, 0.45, 60.0, 35.0).unwrap();
    assert_eq!(raised.vertical_shift(), 35.0);
    assert!(relative_error(raised.volume(), level.volume()) < 1e-12);
    for (rho, theta) in [(0.0, 0.0), (0.4, 1.0), (1.0, 4.0)] {
        let ((r, z), (r_raised, z_raised)) = (level.point(rho, theta), raised.point(rho, theta));
        assert_eq!(r, r_raised);
        assert!((z_raised - z - 35.0).abs() < 1e-12);
        let (_, _, z_modes, z_mn) = raised.surface_modes(rho);
        assert_eq!(z_modes, [[-1, 0], [0, 0]]);
        assert!((z_mn[0] * theta.sin() + z_mn[1] - z_raised).abs() < 1e-12);
    }
    let positions = |shape| Plasma::peaked(shape).sample(1000, 4);
    for (low, high) in positions(level).into_iter().zip(positions(raised)) {
        assert_eq!(low[..2], high[..2]);
        assert!((high[2] - low[2] - 35.0).abs() < 1e-9);
    }
}

/// The emission integrated on a fine grid: the neutrons per second from each of
/// `rings` rings of equal width in `rho`, for each reaction, and the mean of `R`,
/// of its square and of the square of `Z`, over all neutrons.
fn integrated(plasma: &Plasma, shape: &TokamakShape, rings: usize) -> ([Vec<f64>; 4], [f64; 3]) {
    let (n_rho, n_theta) = (4000, 256);
    let (h, step) = (1e-5, TAU / n_theta as f64);
    let mut rates = [0; 4].map(|_| vec![0.0; rings]);
    let mut moments = [0.0; 3];
    for i in 0..n_rho {
        let rho = (i as f64 + 0.5) / n_rho as f64;
        let (density, temperature) = (plasma.ion_density.at(rho).unwrap(), plasma.ion_temperature.at(rho).unwrap());
        let (d, t) = (plasma.deuterium_fraction, 1.0 - plasma.deuterium_fraction);
        let emission = neutron_emission_density(density, temperature, d, t, None).unwrap();
        for j in 0..n_theta {
            let theta = j as f64 * step;
            let (r, z) = shape.point(rho, theta);
            // The volume element from differences of `point` alone
            let d = |f: &dyn Fn(f64) -> (f64, f64)| {
                let ((r1, z1), (r0, z0)) = (f(h), f(-h));
                ((r1 - r0) / (2.0 * h), (z1 - z0) / (2.0 * h))
            };
            let (r_rho, z_rho) = d(&|e| shape.point(rho + e, theta));
            let (r_theta, z_theta) = d(&|e| shape.point(rho, theta + e));
            let volume = r * (r_rho * z_theta - r_theta * z_rho).abs() * step * TAU / n_rho as f64;
            for (rate, density) in rates.iter_mut().zip(emission) {
                rate[(rho * rings as f64) as usize] += density * volume * 1e-6;
            }
            let all = emission.iter().sum::<f64>() * volume * 1e-6;
            for (moment, value) in moments.iter_mut().zip([r, r * r, z * z]) {
                *moment += all * value;
            }
        }
    }
    let total: f64 = rates.iter().flatten().sum();
    (rates, moments.map(|m| m / total))
}

/// The normalised radius of the flux surface through `(r, z)`, by bisection:
/// a point is inside a surface if it is nearer the axis than the surface's
/// point at the same `Z` on the same side.
fn rho_of(shape: &TokamakShape, r: f64, z: f64) -> f64 {
    let inside = |rho: f64| {
        let sin = z / (shape.elongation() * rho * shape.minor_radius());
        if sin.abs() >= 1.0 {
            return false;
        }
        let theta = sin.asin();
        let (outer, inner) = (shape.point(rho, theta).0, shape.point(rho, PI - theta).0);
        inner < r && r < outer
    };
    let (mut lo, mut hi) = (0.0, 1.0 + 1e-9);
    for _ in 0..50 {
        let mid = 0.5 * (lo + hi);
        if inside(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

#[test]
fn neutrons_are_born_where_the_profiles_say() {
    // A large Shafranov shift, and a pedestal inside a shell
    let shape = TokamakShape::new(906.0, 292.258, 1.557, 0.5, 40.0, 0.0).unwrap();
    let plasma = Plasma {
        ion_density: Profile::pedestal(1.09e20, 1.0, 2.0, 0.8123, 1.0e20, 3.0e19).unwrap(),
        ion_temperature: Profile::pedestal(45.9e3, 8.06, 6.0, 0.8123, 6.09e3, 0.1e3).unwrap(),
        deuterium_fraction: 0.4,
        shells: 200,
        ..Plasma::flat(shape)
    };
    let rings = 20;
    let (expected, [mean_r, mean_r2, mean_z2]) = integrated(&plasma, &shape, rings);
    let sources = plasma.sources().unwrap();
    let total: f64 = sources.iter().map(|s| s.neutron_rate).sum();

    // The neutrons per second of each reaction, from each ring
    let mut rates = [0; 4].map(|_| vec![0.0; rings]);
    for source in &sources {
        let middle = 0.5 * (source.shell.rho()[0] + source.shell.rho()[1]);
        let reaction = Reaction::ALL.iter().position(|&r| r == source.reaction).unwrap();
        rates[reaction][(middle * rings as f64) as usize] += source.neutron_rate;
    }
    for (rate, expected) in rates.iter().flatten().zip(expected.iter().flatten()) {
        assert!((rate - expected).abs() < 2e-6 * total, "{rate} neutrons/s, expected {expected} of {total}");
    }

    // The positions are in the shell they are sampled from, and spread as the emission
    let n = 1_000_000.0;
    let mut uniform = uniform(19);
    let mut moments = [0.0; 3];
    for source in &sources {
        let count = (source.neutron_rate / total * n).ceil();
        let [inner, outer] = source.shell.rho();
        for _ in 0..count as usize {
            let [x, y, z] = source.shell.sample(&mut uniform);
            let r = x.hypot(y);
            let rho = rho_of(&shape, r, z);
            assert!((inner - 1e-6..outer + 1e-6).contains(&rho), "rho {rho} is not from {inner} to {outer}");
            for (moment, value) in moments.iter_mut().zip([r, r * r, z * z]) {
                *moment += source.neutron_rate / total / count * value;
            }
        }
    }
    let sd_r = (mean_r2 - mean_r * mean_r).sqrt();
    assert!((moments[0] - mean_r).abs() < 5.0 * sd_r / n.sqrt(), "{} {mean_r}", moments[0]);
    assert!((moments[1] / mean_r2 - 1.0).abs() < 2e-3, "{} {mean_r2}", moments[1]);
    assert!((moments[2] / mean_z2 - 1.0).abs() < 1e-2, "{} {mean_z2}", moments[2]);
}

#[test]
fn the_sampling_bound_holds_for_extreme_shapes() {
    // Sampling has a debug assertion that no density is over the bound
    for (elongation, triangularity, shift) in
        [(1.0, 0.0, 0.0), (2.5, 0.9, 0.0), (2.5, -0.9, 0.0), (1.557, 0.5, 130.0), (0.6, 0.9, 100.0)]
    {
        let shape = TokamakShape::new(906.0, 292.258, elongation, triangularity, shift, 0.0).unwrap();
        let mut uniform = uniform(23);
        for source in (Plasma { shells: 200, ..Plasma::peaked(shape) }).sources().unwrap() {
            for _ in 0..500 {
                source.shell.sample(&mut uniform);
            }
        }
    }
}

#[test]
fn each_source_has_the_spectrum_of_its_temperature() {
    let sources = Plasma::peaked(demo_shape()).sources().unwrap();
    assert_eq!(sources.len(), 150, "50 shells for each of D+T, D+D and T+T");
    let mut uniform = uniform(29);
    for source in sources.iter().step_by(7) {
        let energies: Vec<f64> = (0..20_000).map(|_| source.energy.sample(&mut uniform)).collect();
        let (expected, tolerance) = match &source.energy {
            NeutronEnergy::Peak(peak) => {
                let (mean, std_dev) =
                    fusion_neutron_utils::neutron_energy_mean_and_std_dev(source.ion_temperature, source.reaction)
                        .unwrap();
                assert!(relative_error(peak.mean(), mean) < 1e-14 && relative_error(peak.std_dev(), std_dev) < 1e-12);
                let sample_mean = energies.iter().sum::<f64>() / 20_000.0;
                let variance = energies.iter().map(|e| (e - sample_mean).powi(2)).sum::<f64>() / 20_000.0;
                assert!(relative_error(variance.sqrt(), std_dev) < 0.03);
                (mean, 0.0)
            }
            NeutronEnergy::Tabulated(table) => {
                assert_eq!(source.reaction, Reaction::TT);
                assert!(energies.iter().all(|e| (0.0..=*table.energies().last().unwrap()).contains(e)));
                // For T+T alone it is the mean energy of the spectrum
                (fusion_neutron_utils::mean_neutron_energy(source.ion_temperature, 0.0, 1.0, None).unwrap(), 0.003)
            }
        };
        let mean = energies.iter().sum::<f64>() / 20_000.0;
        let variance = energies.iter().map(|e| (e - mean).powi(2)).sum::<f64>() / 20_000.0;
        let allowed = 5.0 * (variance / 20_000.0).sqrt() + tolerance * expected;
        assert!((mean - expected).abs() < allowed, "{:?} {mean} {expected}", source.reaction);
    }
}

#[test]
fn the_fusion_power_is_that_of_the_reactions() {
    // The same density and temperature everywhere, so it is the power density times the volume
    let plasma = Plasma::flat(demo_shape());
    let source = plasma.source().unwrap();
    let rates = fusion_neutron_utils::reaction_rate_density(1.0e20, 20.0e3, 0.5, 0.5, None).unwrap();
    let volume = demo_shape().volume() * 1e-6;
    let joules = |reaction: Reaction| reaction.energy_released() * 1.602176634e-19;
    let power: f64 = Reaction::ALL.iter().zip(rates).map(|(&reaction, rate)| rate * joules(reaction)).sum();
    assert!(relative_error(source.fusion_power(), power * volume) < 1e-9);
    let neutrons: f64 = Reaction::ALL.iter().zip(rates).map(|(r, rate)| rate * f64::from(r.neutrons())).sum();
    assert!(relative_error(source.neutron_rate(), neutrons * volume) < 1e-9);
    assert!(
        relative_error(
            source.neutron_rate(),
            fusion_neutron_utils::neutron_rate_from_fusion_power(source.fusion_power(), 20.0e3, 0.5, 0.5, None)
                .unwrap()
        ) < 1e-9
    );
    // Half of the torus has half of both
    let half = Plasma { sector: [1.0, -PI], ..plasma }.source().unwrap();
    assert!(relative_error(half.fusion_power(), 0.5 * source.fusion_power()) < 1e-9);
}

#[test]
fn hot_places_have_wide_spectra() {
    // The spread of the D+T energies near the axis and near the edge, where it is colder
    let plasma = Plasma { shells: 200, ..Plasma::peaked(demo_shape()) };
    let source = plasma.source().unwrap();
    let mut uniform = uniform(31);
    let (mut near, mut far) = (vec![], vec![]);
    for _ in 0..200_000 {
        let ([x, y, z], energy) = source.sample(&mut uniform);
        let rho = rho_of(&demo_shape(), x.hypot(y), z);
        if energy > 11e6 && rho < 0.2 {
            near.push(energy);
        } else if energy > 11e6 && rho > 0.6 {
            far.push(energy);
        }
    }
    let spread = |energies: &[f64]| {
        let mean = energies.iter().sum::<f64>() / energies.len() as f64;
        (energies.iter().map(|e| (e - mean).powi(2)).sum::<f64>() / energies.len() as f64).sqrt()
    };
    assert!(spread(&near) > 1.5 * spread(&far), "{} {}", spread(&near), spread(&far));
}

#[test]
fn the_fuel_sets_the_reactions() {
    let reactions = |deuterium_fraction| {
        let sources = Plasma { deuterium_fraction, ..Plasma::peaked(demo_shape()) }.sources().unwrap();
        let mut reactions: Vec<_> = sources.iter().map(|s| s.reaction).collect();
        reactions.dedup();
        reactions
    };
    assert_eq!(reactions(1.0), [Reaction::DDn]);
    assert_eq!(reactions(0.0), [Reaction::TT]);
    assert_eq!(reactions(0.5), [Reaction::DT, Reaction::DDn, Reaction::TT]);
}

#[test]
fn bad_plasmas_are_refused() {
    let plasma = || Plasma::peaked(demo_shape());
    for (plasma, expected) in [
        (Plasma { shells: 0, ..plasma() }, "shells must be at least 1"),
        (Plasma { sector: [0.0, 0.0], ..plasma() }, "rotation_angle must be"),
        (Plasma { sector: [0.0, 7.0], ..plasma() }, "rotation_angle must be"),
        (Plasma { sector: [f64::NAN, 1.0], ..plasma() }, "start_angle must be a finite number"),
        (Plasma { deuterium_fraction: 1.5, ..plasma() }, "must each be between 0 and 1"),
        (Plasma { ion_density: Profile::parabolic(0.0, 1.0).unwrap(), ..plasma() }, "emits no neutrons"),
    ] {
        let message = plasma.sources().unwrap_err().to_string();
        assert!(message.contains(expected), "{message}");
    }
}

#[cfg(feature = "serde")]
#[test]
fn a_shell_from_a_file_samples_the_same() {
    for shape in [fusion_neutron_utils::PlasmaShape::from(demo_shape())] {
        let sources = Plasma::peaked(shape).sources().unwrap();
        let json = serde_json::to_string(&sources[10].shell).unwrap();
        let read: fusion_neutron_utils::FluxShell = serde_json::from_str(&json).unwrap();
        let (mut a, mut b) = (uniform(5), uniform(5));
        for _ in 0..100 {
            assert_eq!(sources[10].shell.sample(&mut a), read.sample(&mut b));
        }
        let bad = json.replace("\"majorant\":", "\"majorant\":-");
        let message = serde_json::from_str::<fusion_neutron_utils::FluxShell>(&bad).unwrap_err().to_string();
        assert!(message.contains("majorant must be positive"), "{message}");
    }
}
