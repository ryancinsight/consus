//! HDF5 v2 dataspace message encoding from `Shape`.

use crate::address::{ParseContext, all_ones};
use alloc::vec::Vec;
use consus_core::{Error, Extent, Result, Shape};

// ---------------------------------------------------------------------------
// Dataspace encoding
// ---------------------------------------------------------------------------

/// Encode a `Shape` into an HDF5 version 2 dataspace message for a file with
/// lengths of 8 bytes, the default.
///
/// [`encode_dataspace_in`] is for any file.
pub fn encode_dataspace(shape: &Shape) -> Result<Vec<u8>> {
    encode_dataspace_in(shape, &ParseContext::new(8, 8))
}

/// Encode a `Shape` into an HDF5 version 2 dataspace message.
///
/// ## Layout (version 2)
///
/// | Offset | Size | Field |
/// |--------|------|-------|
/// | 0 | 1 | Version (2) |
/// | 1 | 1 | Dimensionality (rank) |
/// | 2 | 1 | Flags (bit 0: max dims present) |
/// | 3 | 1 | Type (0=scalar, 1=simple, 2=null) |
/// | 4 | L×rank | Current dimension sizes |
/// | var | L×rank | Maximum dimension sizes (if flags bit 0) |
///
/// `L` is the length size of `ctx`.
///
/// ## Errors
///
/// [`Error::Overflow`] if a dimension does not fit a length, or the rank a byte.
/// The largest length stands for an unlimited dimension, so a dimension is below
/// it.
pub fn encode_dataspace_in(shape: &Shape, ctx: &ParseContext) -> Result<Vec<u8>> {
    let width = ctx.length_bytes();
    let unlimited = all_ones(ctx.length_size);
    let has_unlimited = shape.has_unlimited();
    let kind = if shape.is_null() {
        2
    } else {
        u8::from(!shape.is_scalar())
    };

    let mut buf = Vec::with_capacity(4 + 2 * width * shape.rank());
    buf.push(2); // version
    buf.push(u8::try_from(shape.rank()).map_err(|_| Error::Overflow)?);
    buf.push(u8::from(has_unlimited));
    buf.push(kind);
    let mut push = |size: u64| buf.extend_from_slice(&size.to_le_bytes()[..width]);

    for extent in shape.extents() {
        let size = extent.current_size() as u64;
        if size >= unlimited {
            return Err(Error::Overflow);
        }
        push(size);
    }
    if has_unlimited {
        for extent in shape.extents() {
            push(match extent {
                Extent::Fixed(size) => *size as u64,
                Extent::Unlimited { .. } => unlimited,
            });
        }
    }
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataspace::parse_dataspace;

    #[test]
    fn dimensions_follow_the_length_size() {
        let shapes = [
            Shape::null(),
            Shape::scalar(),
            Shape::fixed(&[0, 65_534]),
            Shape::new(&[Extent::Unlimited { current: 3 }, Extent::Fixed(4)]),
        ];
        for shape in &shapes {
            for size in [2, 4, 8] {
                let ctx = ParseContext::new(8, size);
                let message = encode_dataspace_in(shape, &ctx).unwrap();
                let fields = shape.rank() * (1 + usize::from(shape.has_unlimited()));
                assert_eq!(message.len(), 4 + fields * usize::from(size));
                assert_eq!(&parse_dataspace(&message, size).unwrap(), shape);
            }
            assert_eq!(
                encode_dataspace(shape).unwrap(),
                encode_dataspace_in(shape, &ParseContext::new(2, 8)).unwrap()
            );
        }
        let error = encode_dataspace_in(&Shape::fixed(&[65_535]), &ParseContext::new(2, 2));
        assert!(matches!(error, Err(Error::Overflow)), "{error:?}");
    }
}
