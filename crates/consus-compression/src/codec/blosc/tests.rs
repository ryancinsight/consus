use super::*;

fn numbers(count: u32) -> Vec<u8> {
    (0..count)
        .flat_map(|i| (i * 3 % 1000).to_le_bytes())
        .collect()
}

fn noise(length: usize) -> Vec<u8> {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    (0..length)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 32) as u8
        })
        .collect()
}

fn codec(typesize: u8) -> BloscCodec {
    BloscCodec::new(BloscConfig {
        typesize,
        do_shuffle: true,
    })
}

const COMPRESSORS: [BloscCompressor; 3] = [
    BloscCompressor::Lz4,
    BloscCompressor::Zlib,
    BloscCompressor::Zstd,
];
const SHUFFLES: [BloscShuffle; 3] = [BloscShuffle::None, BloscShuffle::Byte, BloscShuffle::Bit];

#[test]
fn what_it_writes_it_reads() {
    let long = numbers(300_000);
    for length in [0, 1, 7, 127, 128, 4_000, 4_003, 65_536, 300_000] {
        for compressor in COMPRESSORS {
            #[cfg(not(all(feature = "std", any(feature = "deflate", feature = "gzip"))))]
            if compressor == BloscCompressor::Zlib {
                continue;
            }
            for shuffle in SHUFFLES {
                for typesize in [1, 3, 4, 17, 255] {
                    let codec = codec(typesize)
                        .with_compressor(compressor)
                        .with_shuffle(shuffle);
                    for level in [0, 1, 9] {
                        let data = &long[..length];
                        let stored = codec.compress(data, CompressionLevel(level)).unwrap();
                        assert!(stored.len() <= length + HEADER_SIZE);
                        let read = BloscCodec::DEFAULT.decompress(&stored, length).unwrap();
                        assert!(read == data, "{codec:?}, level {level}, {length} bytes");
                    }
                }
            }
        }
    }
}

#[test]
fn numbers_get_shorter_and_noise_is_stored() {
    let data = numbers(50_000);
    let stored = codec(4).compress(&data, CompressionLevel(5)).unwrap();
    assert!(stored.len() < data.len() / 20, "{}", stored.len());
    let data = noise(50_000);
    let stored = codec(4).compress(&data, CompressionLevel(5)).unwrap();
    assert_eq!(stored[2] & FLAG_STORED, FLAG_STORED);
    // Stored data is not shuffled, though the bit says so.
    assert_eq!(stored[2] & FLAG_BYTE_SHUFFLE, FLAG_BYTE_SHUFFLE);
    assert_eq!(stored[HEADER_SIZE..], data);
}

#[test]
fn the_header_is_that_of_the_format() {
    let data = numbers(1000);
    let stored = codec(4).compress(&data, CompressionLevel(5)).unwrap();
    // LZ4, split, bytes shuffled, and elements of 4 bytes.
    assert_eq!(stored[..4], [2, 1, 0x21, 4]);
    assert_eq!(stored[4..8], 4000_u32.to_le_bytes());
    assert_eq!(stored[8..12], 4000_u32.to_le_bytes());
    assert_eq!(stored[12..16], (stored.len() as u32).to_le_bytes());
    assert_eq!(stored[16..20], 20_u32.to_le_bytes());
}

#[test]
fn a_block_size_can_be_given() {
    let data = numbers(10_000);
    let codec = codec(4)
        .with_compressor(BloscCompressor::Zstd)
        .with_block_size(1001);
    let stored = codec.compress(&data, CompressionLevel(1)).unwrap();
    assert_eq!(stored[8..12], 1000_u32.to_le_bytes());
    assert_eq!(codec.decompress(&stored, 0).unwrap(), data);
}

/// C-Blosc refuses a block of no bytes, also in a container of stored data.
#[test]
fn a_block_can_be_smaller_than_an_element() {
    let data = numbers(1000);
    for typesize in [129, 200, 255] {
        for block_size in [1, 128, 200] {
            for level in [0, 5] {
                let codec = codec(typesize).with_block_size(block_size);
                let stored = codec.compress(&data, CompressionLevel(level)).unwrap();
                assert_ne!(stored[8..12], [0; 4], "{typesize}, {block_size}");
                assert_eq!(codec.decompress(&stored, 0).unwrap(), data);
            }
        }
    }
}

/// Each block of 128 bytes is the same long stream.
#[test]
fn blocks_that_overlap_are_an_error() {
    let mut stored = codec(1)
        .with_compressor(BloscCompressor::Zstd)
        .with_block_size(128)
        .compress(&vec![7; 1280], CompressionLevel(5))
        .unwrap();
    let first: [u8; 4] = stored[16..20].try_into().unwrap();
    for block in 1..10 {
        stored[16 + 4 * block..][..4].copy_from_slice(&first);
    }
    // The streams are as long as the container if there are no bytes between them.
    let end = u32::from_le_bytes(first) as usize;
    let length = u32::from_le_bytes(stored[end..end + 4].try_into().unwrap()) as usize;
    stored.truncate(end + 4 + length);
    let size = stored.len() as u32;
    stored[12..16].copy_from_slice(&size.to_le_bytes());
    let read = BloscCodec::DEFAULT.decompress(&stored, 0);
    assert!(matches!(read, Err(Error::InvalidFormat { .. })), "{read:?}");
}

#[test]
fn elements_of_no_bytes_are_an_error() {
    let written = codec(0).compress(&[1, 2, 3], CompressionLevel(5));
    assert!(matches!(written, Err(Error::InvalidFormat { .. })));
}

/// No container makes the decoder panic, and none has more than the limit.
#[test]
fn damaged_containers_are_errors_or_data() {
    let data = numbers(700);
    for compressor in COMPRESSORS {
        #[cfg(not(all(feature = "std", any(feature = "deflate", feature = "gzip"))))]
        if compressor == BloscCompressor::Zlib {
            continue;
        }
        let codec = codec(4).with_compressor(compressor).with_block_size(1024);
        let stored = codec.compress(&data, CompressionLevel(5)).unwrap();
        let mut output = Vec::new();
        for at in 0..stored.len().min(200) {
            for bit in 0..8 {
                let mut damaged = stored.clone();
                damaged[at] ^= 1 << bit;
                if codec.decompress_into(&damaged, 4096, &mut output).is_ok() {
                    assert!(output.len() <= 4096);
                }
            }
        }
        for length in 0..stored.len() {
            let mut cut = stored[..length].to_vec();
            assert!(codec.decompress(&cut, 0).is_err());
            // Also with the length that it has.
            if let Some(size) = cut.get_mut(12..16) {
                size.copy_from_slice(&(length as u32).to_le_bytes());
                assert!(codec.decompress(&cut, 0).is_err(), "{length}");
            }
        }
    }
}

#[test]
fn a_size_that_the_container_cannot_have_is_not_allocated() {
    let mut stored = codec(4)
        .compress(&numbers(100), CompressionLevel(5))
        .unwrap();
    stored[4..8].copy_from_slice(&(1_u32 << 30).to_le_bytes());
    stored[8..12].copy_from_slice(&(1_u32 << 30).to_le_bytes());
    let mut output = Vec::new();
    let read = BloscCodec::DEFAULT.decompress_into(&stored, usize::MAX, &mut output);
    assert!(matches!(read, Err(Error::InvalidFormat { .. })), "{read:?}");
    assert_eq!(output.capacity(), 0);
}

#[test]
fn other_formats_are_unsupported() {
    let stored = codec(4)
        .compress(&numbers(100), CompressionLevel(5))
        .unwrap();
    for (at, value) in [(0, 5), (1, 2), (2, 0x29), (2, 0x41), (2, 0xA1)] {
        let mut other = stored.clone();
        other[at] = value;
        let read = BloscCodec::DEFAULT.decompress(&other, 0);
        assert!(
            matches!(read, Err(Error::UnsupportedFeature { .. })),
            "{read:?}"
        );
    }
}

#[test]
fn codec_metadata() {
    assert_eq!(BloscCodec::default().name(), "blosc");
    assert_eq!(BloscCodec::default().hdf5_filter_id(), Some(32001));
}
