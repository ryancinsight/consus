//! Release qualification against hash-pinned, unmodified public JPEGs.
use consus_raster::{DecodeLimits, exif::Orientation, jpeg};
use stats_alloc::{INSTRUMENTED_SYSTEM, Region, StatsAlloc};
use std::{alloc::System, hint::black_box, io::Write, path::Path, time::Instant};

#[global_allocator]
static GLOBAL: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

fn main() {
    let path = std::env::args().nth(1).unwrap();
    let name = Path::new(&path).file_name().unwrap().to_str().unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let limits = DecodeLimits {
        max_encoded_bytes: bytes.len(),
        max_dimension: 2832,
        max_pixels: 2832 * 2128,
        max_working_bytes: 96 << 20,
    };
    let region = Region::new(GLOBAL);
    let start = Instant::now();
    let (image, optics) = jpeg::decode_camera(black_box(&bytes), limits).unwrap();
    let elapsed = start.elapsed().as_nanos();
    let stats = region.change();
    assert_eq!(image.orientation(), Orientation::Normal);
    let kodak = name.starts_with("100_");
    assert_eq!(
        (image.width(), image.height()),
        if kodak { (2832, 2128) } else { (1282, 1110) }
    );
    assert_eq!(optics.make, kodak.then_some("EASTMAN KODAK COMPANY"));
    assert_eq!(
        optics.model,
        kodak.then_some("KODAK Z612 ZOOM DIGITAL CAMERA")
    );
    assert_eq!(optics.focal_length.is_some(), kodak);
    assert_eq!(optics.equivalent_35mm.is_some(), kodak);
    if let Some(model) = optics.model {
        assert!(bytes.as_ptr_range().contains(&model.as_ptr()));
    }
    assert!(stats.bytes_allocated <= limits.max_working_bytes);
    assert_eq!(stats.reallocations, 0);
    if std::env::var_os("VERIFY_STRICT").is_some() {
        let strict = jpeg::decode_with_optics(&bytes, limits);
        if name == "100_7108.JPG" {
            assert_eq!(
                strict.unwrap_err().kind(),
                consus_raster::DecodeErrorKind::Malformed
            );
        } else {
            let (other, tags) = strict.unwrap();
            assert_eq!(image, other);
            assert_eq!(optics, tags);
        }
    }
    eprintln!(
        "{name},{elapsed},{},{},{}",
        stats.allocations, stats.reallocations, stats.bytes_allocated
    );
    if std::env::var_os("DUMP_RGB").is_some() {
        std::io::stdout().write_all(image.pixels()).unwrap();
    }
}
