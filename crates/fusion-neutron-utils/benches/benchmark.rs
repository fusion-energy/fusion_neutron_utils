use criterion::{black_box, criterion_group, criterion_main, Criterion};
use fusion_neutron_utils::tt_neutron_energy_spectrum;

fn benchmark_tt_spectrum(c: &mut Criterion) {
    let energies: Vec<f64> = (0..100_000).map(|i| i as f64 / 10.0).collect();
    c.bench_function("tt_spectrum_per_ev_100k", |b| {
        b.iter(|| tt_neutron_energy_spectrum(black_box(&energies), black_box(10_000.0)));
    });
}

criterion_group!(benches, benchmark_tt_spectrum);
criterion_main!(benches);
