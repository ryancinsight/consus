//! Standalone so allocation instrumentation cannot perturb other tests.
use consus_raster::{DecodeLimits, exif, jpeg};
use stats_alloc::{INSTRUMENTED_SYSTEM, Region, Stats, StatsAlloc};
use std::{alloc::System, hint::black_box, time::Instant};

#[path = "../../../crates/consus-raster/tests/optical/vectors.rs"]
mod vectors;

#[global_allocator]
static GLOBAL: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

fn cost(mut run: impl FnMut()) -> Stats {
    run();
    let region = Region::new(GLOBAL);
    run();
    region.change()
}

fn batch(n: u32, run: &mut impl FnMut()) -> f64 {
    let start = Instant::now();
    for _ in 0..n {
        run();
    }
    start.elapsed().as_secs_f64() * 1e9 / f64::from(n)
}

fn compare(label: &str, n: u32, mut plain: impl FnMut(), mut optics: impl FnMut()) {
    let mut ratios = [0.0; 15];
    for (i, ratio) in ratios.iter_mut().enumerate() {
        let (a, b) = if i % 2 == 0 {
            (batch(n, &mut plain), batch(n, &mut optics))
        } else {
            let b = batch(n, &mut optics);
            (batch(n, &mut plain), b)
        };
        *ratio = b / a;
        println!("{label},{i},{a:.2},{b:.2},{ratio:.5}");
    }
    ratios.sort_by(f64::total_cmp);
    eprintln!("{label} median ratio {:.4}", ratios[7]);
}

fn main() {
    use vectors::{BE, LE, ROOT_BE, ROOT_LE};
    eprintln!("optics bytes {}", size_of::<exif::OpticalView<'static>>());
    println!("case,round,plain_ns,optics_ns,ratio");
    for (label, t) in [
        ("le", LE),
        ("be", BE),
        ("root_le", ROOT_LE),
        ("root_be", ROOT_BE),
    ] {
        let plain = || {
            black_box(exif::parse(black_box(t)).unwrap());
        };
        let optics = || {
            black_box(exif::parse_optics(black_box(t)).unwrap());
        };
        assert_eq!(cost(optics), Stats::default());
        compare(label, 100_000, plain, optics);
        for end in 0..t.len() {
            assert_eq!(
                cost(|| {
                    assert!(exif::parse_optics(black_box(&t[..end])).is_err());
                }),
                Stats::default()
            );
        }
    }
    for w in [256_u32, 2048] {
        let base = jpeg::encode_gray(&vec![128; w as usize * 192], w, 192, 95).unwrap();
        let limits = DecodeLimits {
            max_encoded_bytes: 1 << 24,
            max_dimension: 4096,
            max_pixels: 1 << 22,
            max_working_bytes: 1 << 28,
        };
        for (name, t) in [("full", LE), ("root", ROOT_BE), ("none", &[][..])] {
            let mut j = vec![255, 216];
            if !t.is_empty() {
                j.extend_from_slice(&[255, 225]);
                j.extend_from_slice(&u16::try_from(t.len() + 8).unwrap().to_be_bytes());
                j.extend_from_slice(b"Exif\0\0");
                j.extend_from_slice(t);
            }
            j.extend_from_slice(&base[2..]);
            let plain = || {
                drop(black_box(jpeg::decode(black_box(&j), limits).unwrap()));
            };
            let optics = || {
                drop(black_box(
                    jpeg::decode_with_optics(black_box(&j), limits).unwrap(),
                ));
            };
            let a = cost(plain);
            let b = cost(optics);
            eprintln!("{name}_{w} allocations {a:?} vs {b:?}");
            assert_eq!(a, b);
            compare(&format!("{name}_{w}"), 32, plain, optics);
        }
    }
}
