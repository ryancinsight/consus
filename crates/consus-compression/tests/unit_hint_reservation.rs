//! A capacity hint the allocator cannot supply never refuses an honest stream.
//!
//! This binary's allocator refuses any allocation above `ALLOCATION_LIMIT`, so
//! on every host a stored stream of `STORED_LEN` bytes, which can produce 1032
//! times that, has a hint that cannot be reserved while its data needs only
//! `STORED_LEN` bytes.

#![cfg(all(feature = "deflate", feature = "gzip"))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ptr::null_mut;

use consus_compression::codec::deflate::DeflateCodec;
use consus_compression::codec::flate::MAX_DEFLATE_EXPANSION;
use consus_compression::codec::gzip::GzipCodec;
use consus_compression::codec::raw_deflate::RawDeflateCodec;
use consus_compression::codec::zlib::ZlibCodec;
use consus_compression::{Codec, CompressionLevel};

const ALLOCATION_LIMIT: usize = 256 << 20;
const STORED_LEN: usize = 1 << 20;

thread_local! {
    /// The largest allocation this thread requested, refused or not.
    static LARGEST_REQUEST: Cell<usize> = const { Cell::new(0) };
}

struct RefusesLargeAllocations;

// SAFETY: both methods forward to `System` unchanged, or `alloc` returns null,
// which `GlobalAlloc` defines as allocation failure. The provided `alloc_zeroed`
// and `realloc` allocate through `alloc`, so they honor the limit too.
unsafe impl GlobalAlloc for RefusesLargeAllocations {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LARGEST_REQUEST.with(|largest| largest.set(largest.get().max(layout.size())));
        if layout.size() > ALLOCATION_LIMIT {
            return null_mut();
        }
        // SAFETY: the caller upholds `GlobalAlloc::alloc`'s contract for `layout`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` and `layout` come from an earlier allocation by `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: RefusesLargeAllocations = RefusesLargeAllocations;

/// The refusal the other test relies on.
#[test]
fn allocator_refuses_a_reservation_above_the_limit() {
    let mut buffer = Vec::<u8>::new();
    assert!(buffer.try_reserve_exact(ALLOCATION_LIMIT + 1).is_err());
    assert!(buffer.try_reserve_exact(STORED_LEN).is_ok());
}

/// Stored (level 0) streams of one payload under every framing, each with the
/// codecs that decode it: `ZlibCodec` takes both the zlib and the gzip stream.
fn stored_streams(data: &[u8]) -> Vec<(&'static str, Vec<u8>, Vec<&'static dyn Codec>)> {
    let stored = |codec: &dyn Codec| {
        codec
            .compress(data, CompressionLevel(0))
            .expect("level-0 compress must succeed")
    };
    vec![
        ("raw", stored(&RawDeflateCodec), vec![&RawDeflateCodec]),
        (
            "zlib",
            stored(&DeflateCodec),
            vec![&DeflateCodec, &ZlibCodec],
        ),
        ("gzip", stored(&GzipCodec), vec![&GzipCodec, &ZlibCodec]),
    ]
}

/// An honest stream that decodes under hint 0 or the exact size decodes under
/// every larger hint, including ones whose reservation cannot be satisfied, and
/// the result does not keep the part of a satisfied reservation it did not use.
#[test]
fn honest_stream_decodes_under_any_hint() {
    let data: Vec<u8> = (0..STORED_LEN)
        .map(|index| u8::try_from(index % 251).expect("invariant: a remainder below 251 fits u8"))
        .collect();
    let tera = usize::try_from(1u64 << 40).unwrap_or(usize::MAX);
    let half = ALLOCATION_LIMIT / 2;
    for (framing, stream, codecs) in stored_streams(&data) {
        assert!(
            stream.len() * MAX_DEFLATE_EXPANSION > ALLOCATION_LIMIT,
            "{framing}: the producible size must exceed the allocator limit"
        );
        for codec in codecs {
            let hints = [0, data.len(), data.len() + 1, half, tera, usize::MAX];
            for hint in hints {
                let decoded = codec.decompress(&stream, hint).unwrap_or_else(|error| {
                    panic!("{framing} via {}: hint {hint}: {error:?}", codec.name())
                });
                assert!(
                    decoded == data,
                    "{framing} via {}: hint {hint}: content",
                    codec.name()
                );
                assert!(
                    decoded.capacity() <= 2 * data.len(),
                    "{framing} via {}: hint {hint} kept capacity {}",
                    codec.name(),
                    decoded.capacity()
                );
            }
        }
    }
}

/// A declaration, whatever its size, reserves at most what the stored bytes can
/// produce: 1032 bytes per byte present, so a hostile header costs the file's
/// size times that and no more. The boundary hints `producible` and
/// `producible + 1` pin the clamp itself.
#[test]
fn hint_reservation_is_clamped_to_the_producible_size() {
    let data = vec![0u8; STORED_LEN];
    let tera = usize::try_from(1u64 << 40).unwrap_or(usize::MAX);
    let codecs: [&dyn Codec; 4] = [&DeflateCodec, &ZlibCodec, &GzipCodec, &RawDeflateCodec];
    for codec in codecs {
        let compressed = codec
            .compress(&data, CompressionLevel(9))
            .expect("level-9 compress must succeed");
        let producible = compressed.len() * MAX_DEFLATE_EXPANSION;
        for hint in [0, 1, producible, producible + 1, tera, usize::MAX] {
            LARGEST_REQUEST.with(|largest| largest.set(0));
            let decoded = codec
                .decompress(&compressed, hint)
                .unwrap_or_else(|error| panic!("{}: hint {hint}: {error:?}", codec.name()));
            assert!(decoded == data, "{}: hint {hint}: content", codec.name());
            let largest = LARGEST_REQUEST.with(Cell::get);
            assert!(
                largest <= producible,
                "{}: hint {hint} requested {largest} above {producible}",
                codec.name()
            );
        }
    }
}

/// Every codec of the default registry, with `decompress_into`.
#[cfg(all(feature = "zstd", feature = "lz4", feature = "szip", feature = "blosc"))]
mod decompress_into {
    use consus_compression::codec::blosc::BloscCodec;
    use consus_compression::codec::lz4::Lz4Codec;
    use consus_compression::codec::szip::SzipCodec;
    use consus_compression::codec::zstd::ZstdCodec;
    use consus_core::Error;

    use super::*;

    const CODECS: [&dyn Codec; 8] = [
        &DeflateCodec,
        &ZlibCodec,
        &GzipCodec,
        &RawDeflateCodec,
        &ZstdCodec,
        &Lz4Codec,
        &SzipCodec::DEFAULT,
        &BloscCodec::DEFAULT,
    ];

    fn is_over_the_limit(error: &Error, limit: usize) -> bool {
        matches!(
            error,
            Error::ResourceLimit { requested, limit: stated, .. }
                if *stated == limit as u64 && *requested > *stated
        )
    }

    /// The result is that of `decompress` for each limit that has room for it. It
    /// replaces what the buffer had. A smaller limit is an error, and a malformed
    /// stream is another one.
    #[test]
    fn agrees_with_decompress_up_to_the_limit() {
        let data: Vec<u8> = (0..5000_u32).map(|index| (index % 251) as u8).collect();
        for codec in CODECS {
            let name = codec.name();
            let stream = codec
                .compress(&data, CompressionLevel::default())
                .unwrap_or_else(|error| panic!("{name}: {error:?}"));
            assert_eq!(codec.decompress(&stream, data.len()).expect(name), data);
            let mut output = b"content of an earlier chunk".to_vec();
            for limit in [5000, 5001, 9000, usize::MAX] {
                codec
                    .decompress_into(&stream, limit, &mut output)
                    .unwrap_or_else(|error| panic!("{name}, limit {limit}: {error:?}"));
                assert_eq!(output, data, "{name}, limit {limit}");
            }
            for limit in [0, 1, 4999] {
                let error = codec
                    .decompress_into(&stream, limit, &mut output)
                    .expect_err(name);
                assert!(
                    is_over_the_limit(&error, limit),
                    "{name}, limit {limit}: {error:?}"
                );
            }
            for malformed in [&stream[..stream.len() / 2], &stream[..3]] {
                let error = codec
                    .decompress_into(malformed, 5000, &mut output)
                    .expect_err(name);
                assert!(
                    matches!(
                        error,
                        Error::CompressionError { .. } | Error::InvalidFormat { .. }
                    ),
                    "{name}: {error:?}"
                );
            }
        }
    }

    /// The codecs of the HDF5 filters keep the allocation of the buffer, so a caller
    /// allocates once for many chunks.
    #[test]
    fn a_buffer_with_room_is_not_reallocated() {
        let data: Vec<u8> = (0..50_000_u32).map(|index| (index % 251) as u8).collect();
        let codecs: [&dyn Codec; 4] = [&DeflateCodec, &ZlibCodec, &ZstdCodec, &Lz4Codec];
        for codec in codecs {
            let name = codec.name();
            let stream = codec
                .compress(&data, CompressionLevel::default())
                .expect(name);
            let mut output = Vec::new();
            codec
                .decompress_into(&stream, data.len(), &mut output)
                .expect(name);
            let allocation = (output.as_ptr(), output.capacity());
            for _ in 0..3 {
                output.fill(0xAA);
                codec
                    .decompress_into(&stream, data.len(), &mut output)
                    .expect(name);
                assert!(output == data, "{name}");
                assert_eq!((output.as_ptr(), output.capacity()), allocation, "{name}");
            }
        }
    }

    /// A stream of 8 MiB of zeros allocates no more than the state of the decoder
    /// for a limit of 1,000 bytes.
    #[test]
    fn a_stream_past_the_limit_is_not_expanded() {
        const STATE: usize = 256 << 10;
        let data = vec![0; 8 << 20];
        for codec in CODECS {
            let name = codec.name();
            if name == "blosc" {
                // It has no compressed blocks, so it is as long as its content.
                continue;
            }
            let stream = codec.compress(&data, CompressionLevel(4)).expect(name);
            let mut output = Vec::new();
            LARGEST_REQUEST.with(|largest| largest.set(0));
            let error = codec
                .decompress_into(&stream, 1000, &mut output)
                .expect_err(name);
            let largest = LARGEST_REQUEST.with(Cell::get);
            assert!(is_over_the_limit(&error, 1000), "{name}: {error:?}");
            assert!(largest <= STATE, "{name} requested {largest} bytes");
        }
    }
}
