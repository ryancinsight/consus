//! Memory that a PNG takes to decode, against its working-bytes limit.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use consus_compression::codec::deflate::DeflateCodec;
use consus_compression::{Codec, CompressionLevel, Crc32};
use consus_raster::{DecodeErrorKind, DecodeLimits, png};

thread_local! {
    static CURRENT: Cell<usize> = const { Cell::new(0) };
    static PEAK: Cell<usize> = const { Cell::new(0) };
}

/// The system allocator, with the bytes of each thread counted.
struct Counting;

// SAFETY: both methods forward their arguments unchanged to `System`, which
// meets the contract of `GlobalAlloc`, and the provided `alloc_zeroed` and
// `realloc` go through them. The counters are plain thread-local cells that
// allocate nothing and have no destructor.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CURRENT.set(CURRENT.get().wrapping_add(layout.size()));
        PEAK.set(PEAK.get().max(CURRENT.get()));
        // SAFETY: the caller upholds `GlobalAlloc::alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        CURRENT.set(CURRENT.get().saturating_sub(layout.size()));
        // SAFETY: the caller upholds `GlobalAlloc::dealloc`'s contract.
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

const LIMITS: DecodeLimits = DecodeLimits {
    max_encoded_bytes: 1 << 20,
    max_dimension: 1024,
    max_pixels: 1 << 20,
    max_working_bytes: 64 << 10,
};

/// An RGBA image of 4 by 4 pixels with `scanlines` as the content of its stream.
fn png_file(scanlines: &[u8]) -> Vec<u8> {
    let stream = DeflateCodec
        .compress(scanlines, CompressionLevel(9))
        .expect("compress");
    let header = [0, 0, 0, 4, 0, 0, 0, 4, 8, 6, 0, 0, 0];
    let mut file = vec![137, 80, 78, 71, 13, 10, 26, 10];
    for (kind, data) in [
        (b"IHDR", &header[..]),
        (b"IDAT", &stream[..]),
        (b"IEND", &[][..]),
    ] {
        let content = [kind, data].concat();
        file.extend(u32::try_from(data.len()).expect("length").to_be_bytes());
        file.extend(&content);
        file.extend(Crc32::compute_slice(&content).to_be_bytes());
    }
    file
}

/// Scanlines of 4 pixels of 4 bytes, after the byte for the filter.
const SCANLINES: usize = 4 * (1 + 4 * 4);

#[test]
fn a_stream_longer_than_the_image_is_not_expanded() {
    let image = png::decode_rgba(&png_file(&[0; SCANLINES]), LIMITS).expect("image");
    assert_eq!((image.width(), image.height()), (4, 4));
    assert_eq!(image.pixels(), [0; 64]);

    for length in [SCANLINES + 1, 32 << 20] {
        let file = png_file(&vec![0; length]);
        let before = CURRENT.get();
        PEAK.set(before);
        let error = png::decode_rgba(&file, LIMITS).expect_err("too much data");
        let peak = PEAK.get() - before;
        assert_eq!(error.kind(), DecodeErrorKind::Malformed);
        // Beside the working bytes there is the state of the decoder.
        let bound = LIMITS.max_working_bytes + (128 << 10);
        assert!(peak <= bound, "{length} bytes took {peak} to refuse");
    }

    // The image needs more than the stream has.
    let short = png_file(&[0; SCANLINES - 1]);
    let error = png::decode_rgba(&short, LIMITS).expect_err("too little data");
    assert_eq!(error.kind(), DecodeErrorKind::Malformed);
}
