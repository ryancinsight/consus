//! The filter pipeline of a dataset, resolved once and applied to each chunk.
//!
//! A read looks each filter up in the codec registry once per dataset. The two
//! buffers of [`ChunkBuffers`] then carry every chunk through the pipeline, so a
//! chunk needs no allocation of its own once they have grown to its size.

use alloc::{format, string::String, vec::Vec};

use consus_compression::{
    Checksum, Codec, CodecId, CompressionLevel, CompressionRegistry, FilterDirection, Fletcher32,
    ShuffleFilter,
};
use consus_core::{Compression, Error, Result};

use crate::filter::{Hdf5FilterPipeline, filter_ids};

/// Most filters in a pipeline: `H5Z_MAX_NFILTERS`, one for each mask bit.
const MAX_FILTERS: usize = 32;

/// Bytes that the Fletcher-32 filter appends.
const FLETCHER32_BYTES: usize = 4;

/// One filter, ready to apply.
enum Stage<'r> {
    /// Byte transposition of elements of this width.
    Shuffle(usize),
    Fletcher32,
    Codec(&'r dyn Codec),
    /// The registry has no codec for this filter. That is an error only for a
    /// chunk that the filter was applied to.
    Unavailable(u16),
}

/// The filters of a dataset, in the order in which a write applies them.
pub(crate) struct FilterChain<'r> {
    stages: Vec<Stage<'r>>,
}

/// The two buffers that a chunk passes through.
#[derive(Default)]
pub(crate) struct ChunkBuffers {
    /// Input of the next filter. A caller reads the stored chunk into it.
    pub(crate) data: Vec<u8>,
    /// Output of the next filter.
    spare: Vec<u8>,
}

impl ChunkBuffers {
    pub(crate) fn holding(data: Vec<u8>) -> Self {
        Self {
            data,
            spare: Vec::new(),
        }
    }
}

impl<'r> FilterChain<'r> {
    /// Resolve the filters of a pipeline message.
    ///
    /// Shuffle has the element width as its parameter. `element_size` replaces
    /// it in files without one, which Consus wrote up to 0.6.2.
    pub(crate) fn new(
        pipeline: &Hdf5FilterPipeline,
        element_size: usize,
        registry: &'r dyn CompressionRegistry,
    ) -> Result<Self> {
        Self::resolve(
            pipeline.filters.iter().map(|filter| {
                let width = filter.client_data.first().copied().unwrap_or(0);
                let width = usize::try_from(width).unwrap_or(0);
                let width = if width == 0 { element_size } else { width };
                (filter.filter_id, width)
            }),
            registry,
        )
    }

    /// Resolve filters that have no parameters.
    pub(crate) fn from_ids(
        ids: &[u16],
        element_size: usize,
        registry: &'r dyn CompressionRegistry,
    ) -> Result<Self> {
        Self::resolve(ids.iter().map(|&id| (id, element_size)), registry)
    }

    fn resolve(
        filters: impl ExactSizeIterator<Item = (u16, usize)>,
        registry: &'r dyn CompressionRegistry,
    ) -> Result<Self> {
        if filters.len() > MAX_FILTERS {
            return Err(Error::InvalidFormat {
                message: format!(
                    "filter pipeline of {} filters, above the limit of {MAX_FILTERS}",
                    filters.len()
                ),
            });
        }
        let stages = filters
            .map(|(id, width)| match id {
                filter_ids::SHUFFLE => Stage::Shuffle(width),
                filter_ids::FLETCHER32 => Stage::Fletcher32,
                _ => registry
                    .get(&CodecId::FilterId(id))
                    .map_or(Stage::Unavailable(id), Stage::Codec),
            })
            .collect();
        Ok(Self { stages })
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.stages.is_empty()
    }

    /// Whether a write applied no filter to a chunk with this mask.
    pub(crate) fn skipped(&self, mask: u32) -> bool {
        (0..self.stages.len()).all(|index| mask >> index & 1 != 0)
    }

    /// Reverse the filters of the chunk in `buffers.data`, last filter first,
    /// and leave the result there. A set mask bit skips a filter.
    ///
    /// `decoded_size` is the size of a chunk before the first filter. A codec
    /// may not produce more than that and what the filters before it add, so a
    /// small chunk cannot expand to a large buffer. A caller checks the length of
    /// the result.
    pub(crate) fn decode(
        &self,
        mask: u32,
        decoded_size: usize,
        buffers: &mut ChunkBuffers,
    ) -> Result<()> {
        let applied = |index: usize| mask >> index & 1 == 0;
        let ChunkBuffers { data, spare } = buffers;
        for (index, stage) in self.stages.iter().enumerate().rev() {
            if !applied(index) {
                continue;
            }
            match stage {
                Stage::Fletcher32 => {
                    verify_fletcher32(data)?;
                    continue;
                }
                // One byte has no planes.
                Stage::Shuffle(0 | 1) => continue,
                Stage::Shuffle(width) => {
                    apply_shuffle(FilterDirection::Reverse, data, *width, spare)?;
                }
                Stage::Codec(codec) => {
                    let limit = self.limit(index, mask, decoded_size);
                    codec.decompress_into(data, limit, spare)?;
                }
                Stage::Unavailable(id) => {
                    return Err(Error::UnsupportedFeature {
                        feature: format!("no codec for HDF5 filter {id}"),
                    });
                }
            }
            core::mem::swap(data, spare);
        }
        Ok(())
    }

    /// The most bytes that filter `index` can have had as input, for a chunk of
    /// `decoded_size` bytes.
    fn limit(&self, index: usize, mask: u32, decoded_size: usize) -> usize {
        self.stages[..index]
            .iter()
            .enumerate()
            .filter(|&(before, _)| mask >> before & 1 == 0)
            .fold(decoded_size, |size, (_, stage)| match stage {
                Stage::Shuffle(_) => size,
                Stage::Fletcher32 => size.saturating_add(FLETCHER32_BYTES),
                // A codec makes data that it cannot compress longer: szip by a
                // byte for each block, which is at most the size of the data,
                // and the others by less than a hundredth. A header is smaller
                // than a page.
                Stage::Codec(_) | Stage::Unavailable(_) => {
                    size.saturating_mul(2).saturating_add(4096)
                }
            })
    }

    /// Apply the filters to the chunk in `buffers.data`, first filter first,
    /// and leave the result there. Returns the mask of the filters that failed
    /// and were skipped.
    pub(crate) fn encode(&self, compression: &Compression, buffers: &mut ChunkBuffers) -> u32 {
        let ChunkBuffers { data, spare } = buffers;
        let mut mask = 0;
        for (index, stage) in self.stages.iter().enumerate() {
            let applied = match stage {
                Stage::Fletcher32 => {
                    let sum = Fletcher32::compute(data);
                    data.extend_from_slice(&sum.to_le_bytes());
                    continue;
                }
                Stage::Shuffle(0 | 1) => continue,
                Stage::Shuffle(width) => {
                    apply_shuffle(FilterDirection::Forward, data, *width, spare)
                }
                Stage::Codec(codec) => {
                    // Extra filters supplied by ID retain their own defaults.
                    let level = match (codec.hdf5_filter_id(), compression) {
                        (
                            Some(filter_ids::DEFLATE),
                            Compression::Deflate { level } | Compression::Gzip { level },
                        ) => CompressionLevel(*level as i32),
                        (Some(32015), Compression::Zstd { level }) => CompressionLevel(*level),
                        _ => CompressionLevel::default(),
                    };
                    codec.compress(data, level).map(|output| *spare = output)
                }
                Stage::Unavailable(id) => Err(Error::UnsupportedFeature {
                    feature: format!("no codec for HDF5 filter {id}"),
                }),
            };
            if applied.is_ok() {
                core::mem::swap(data, spare);
            } else {
                mask |= 1 << index;
            }
        }
        mask
    }
}

/// Verify the checksum at the end of `data`, and remove it.
///
/// Three values are accepted, the first two by libhdf5 as well:
///
/// - the checksum of `H5_checksum_fletcher32`;
/// - the checksum with the bytes of each half exchanged, which HDF5 up to 1.6.2
///   wrote on a little-endian machine;
/// - that value with a half of `0xFFFF` stored as `0`, which Consus wrote up to
///   0.6.2. It summed little-endian words, which exchanges the bytes of a sum
///   modulo 65535, and took a multiple of 65535 as 0.
fn verify_fletcher32(data: &mut Vec<u8>) -> Result<()> {
    let Some((payload, trailer)) = data.split_last_chunk::<FLETCHER32_BYTES>() else {
        return Err(Error::InvalidFormat {
            message: String::from("Fletcher32 filter: chunk data too short to contain checksum"),
        });
    };
    let stored = u32::from_le_bytes(*trailer);
    let computed = Fletcher32::compute(payload);
    let halves = |f: fn(u16) -> u16| {
        u32::from(f((computed >> 16) as u16)) << 16 | u32::from(f(computed as u16))
    };
    let accepted = stored == computed
        || stored == halves(u16::swap_bytes)
        || stored == halves(|half| if half == 0xFFFF { 0 } else { half.swap_bytes() });
    if !accepted {
        return Err(Error::Corrupted {
            message: format!(
                "Fletcher32 checksum mismatch: stored 0x{stored:08x}, computed 0x{computed:08x}"
            ),
        });
    }
    let length = payload.len();
    data.truncate(length);
    Ok(())
}

/// Apply the HDF5 byte-shuffle transform (filter ID 2) in one direction.
///
/// The permutation itself is owned by [`ShuffleFilter`]. HDF5 transposes only
/// whole elements: when the buffer is not a whole multiple of `width`, the
/// trailing partial element is copied verbatim, in both directions. A checksum
/// appended before the shuffle has that effect.
///
/// `width` is not zero.
fn apply_shuffle(
    direction: FilterDirection,
    data: &[u8],
    width: usize,
    output: &mut Vec<u8>,
) -> Result<()> {
    let (elements, rest) = data.split_at(data.len() - data.len() % width);
    ShuffleFilter::new(width).apply_into(direction, elements, output)?;
    output.extend_from_slice(rest);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use consus_compression::DefaultCodecRegistry;

    fn chain(ids: &[u16], decode: &[u8], size: usize) -> Result<Vec<u8>> {
        let registry = DefaultCodecRegistry::new();
        let chain = FilterChain::from_ids(ids, 4, &registry)?;
        let mut buffers = ChunkBuffers::holding(decode.to_vec());
        chain.decode(0, size, &mut buffers)?;
        Ok(buffers.data)
    }

    /// Chunks that libhdf5 2.0.0 stored for `np.array([0x0201, 0x0403], '<u2')`
    /// and for four bytes of 255, with `fletcher32=True`.
    #[test]
    fn libhdf5_checksums_are_accepted() {
        for stored in [
            [1, 2, 3, 4, 0x06, 0x04, 0x08, 0x05],
            [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF],
            // The first in the byte order of HDF5 1.6.2.
            [1, 2, 3, 4, 0x04, 0x06, 0x05, 0x08],
            // The second as Consus 0.6.2 wrote it.
            [0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0],
        ] {
            assert_eq!(
                chain(&[3], &stored, 4).expect("valid checksum"),
                stored[..4]
            );
        }
    }

    #[test]
    fn other_checksums_are_corruption() {
        let valid = [1u8, 2, 3, 4, 0x06, 0x04, 0x08, 0x05];
        for bit in 0..64 {
            let mut stored = valid;
            stored[bit / 8] ^= 1 << (bit % 8);
            assert!(
                matches!(chain(&[3], &stored, 4), Err(Error::Corrupted { .. })),
                "bit {bit}"
            );
        }
        // Halves exchanged, and only one half with its bytes exchanged.
        for trailer in [[0x08, 0x05, 0x06, 0x04], [0x04, 0x06, 0x08, 0x05]] {
            let mut stored = valid;
            stored[4..].copy_from_slice(&trailer);
            assert!(matches!(
                chain(&[3], &stored, 4),
                Err(Error::Corrupted { .. })
            ));
        }
        assert!(matches!(
            chain(&[3], &[1, 2, 3], 4),
            Err(Error::InvalidFormat { .. })
        ));
    }

    #[test]
    fn a_missing_codec_is_an_error_only_when_it_was_applied() {
        let registry = DefaultCodecRegistry::new();
        let chain = FilterChain::from_ids(&[3, 9999], 1, &registry).expect("resolve");
        let mut buffers = ChunkBuffers::default();
        buffers.data.extend_from_slice(&[1, 2, 2, 1, 2, 1]);
        assert!(matches!(
            chain.decode(0, 2, &mut buffers),
            Err(Error::UnsupportedFeature { .. })
        ));
        chain.decode(0b10, 2, &mut buffers).expect("skipped");
        assert_eq!(buffers.data, [1, 2]);
        assert!(chain.skipped(0b11) && !chain.skipped(0b10));
    }

    /// A stream that expands to 8 MiB, for a chunk of 100 bytes, alone and with
    /// a checksum below it. The buffers stay near the size of the stream.
    #[cfg(feature = "deflate")]
    #[test]
    fn a_chunk_cannot_expand_past_its_size() {
        let registry = DefaultCodecRegistry::new();
        let codec = registry.get(&CodecId::FilterId(1)).expect("deflate");
        let stream = codec
            .compress(&vec![0; 8 << 20], CompressionLevel(9))
            .expect("compress");
        for (ids, limit) in [(&[1][..], 100), (&[3, 1], 104), (&[3, 2, 1], 104)] {
            let chain = FilterChain::from_ids(ids, 4, &registry).expect("resolve");
            let mut buffers = ChunkBuffers::holding(stream.clone());
            let error = chain.decode(0, 100, &mut buffers).expect_err("too long");
            assert!(
                matches!(error, Error::ResourceLimit { limit: found, .. } if found == limit),
                "{ids:?}: {error:?}"
            );
            assert!(buffers.data.capacity() + buffers.spare.capacity() <= stream.len() + 104);
        }
        // Two codecs: what the first makes longer is not an error in the second.
        let noise: Vec<u8> = (0..100u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8)
            .collect();
        let chain = FilterChain::from_ids(&[1, 1, 1], 4, &registry).expect("resolve");
        let mut buffers = ChunkBuffers::holding(noise.clone());
        assert_eq!(
            chain.encode(&Compression::Deflate { level: 9 }, &mut buffers),
            0
        );
        assert!(buffers.data.len() > 100, "the filters make it longer");
        chain.decode(0, 100, &mut buffers).expect("decode");
        assert_eq!(buffers.data, noise);
    }

    /// szip has the most to add: a byte for each block, and another bit for each
    /// sample of 255. This crate does not have it as a feature, but another crate
    /// in a build can enable it, as the checks of the workspace do.
    #[cfg(feature = "deflate")]
    #[test]
    fn a_chunk_that_szip_makes_longer_is_read() {
        let registry = DefaultCodecRegistry::new();
        if registry.get(&CodecId::FilterId(4)).is_err() {
            return;
        }
        let worst = vec![255; 1 << 17];
        let chain = FilterChain::from_ids(&[4, 1], 1, &registry).expect("resolve");
        let mut buffers = ChunkBuffers::holding(worst.clone());
        assert_eq!(
            chain.encode(&Compression::Deflate { level: 1 }, &mut buffers),
            0
        );
        chain
            .decode(0, worst.len(), &mut buffers)
            .expect("what the chain wrote");
        assert_eq!(buffers.data, worst);
    }

    #[cfg(feature = "zstd")]
    #[test]
    fn zstd_uses_the_requested_level() {
        let registry = DefaultCodecRegistry::new();
        let codec = registry.get(&CodecId::FilterId(32015)).unwrap();
        let chain = FilterChain::from_ids(&[32015], 1, &registry).unwrap();
        let input: Vec<u8> = (0..4096_u32).flat_map(u32::to_le_bytes).collect();
        let expected = codec.compress(&input, CompressionLevel(-4)).unwrap();
        assert_ne!(
            expected,
            codec.compress(&input, CompressionLevel::default()).unwrap()
        );
        let mut buffers = ChunkBuffers::holding(input);
        assert_eq!(
            chain.encode(&Compression::Zstd { level: -4 }, &mut buffers),
            0
        );
        assert_eq!(buffers.data, expected);
    }

    #[test]
    fn a_pipeline_has_at_most_one_filter_for_each_mask_bit() {
        let registry = DefaultCodecRegistry::new();
        FilterChain::from_ids(&[3; 32], 1, &registry).expect("32 filters");
        assert!(matches!(
            FilterChain::from_ids(&[3; 33], 1, &registry),
            Err(Error::InvalidFormat { .. })
        ));
    }
}
