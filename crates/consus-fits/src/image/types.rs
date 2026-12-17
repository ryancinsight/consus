#[cfg(feature = "alloc")]
use alloc::{boxed::Box, string::String, vec::Vec};

use aequitas::systems::si::{quantities::Time, units::Second};
use aequitas_runtime::RuntimeQuantity;
use consus_core::{Error, Result, Selection, Shape};
use consus_io::ReadAt;

use crate::datastructure::FitsDataSpan;
use crate::header::{FitsHeader, HeaderValue};
use crate::types::Bitpix;
use crate::unit::{Bscale, Bzero, FitsUnit};

pub use crate::unit::FitsImageScaling;

/// Random-groups metadata for legacy FITS image payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FitsRandomGroups {
    /// Number of group parameters per group.
    pub parameter_count: usize,
    /// Number of groups.
    pub group_count: usize,
}

impl FitsRandomGroups {
    /// Return whether the random-groups descriptor is semantically empty.
    pub const fn is_empty(self) -> bool {
        self.parameter_count == 0 && self.group_count == 0
    }
}

/// Canonical FITS image descriptor.
///
/// This type is the single source of truth for image-domain metadata derived
/// from a FITS header.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq)]
pub struct FitsImageDescriptor {
    bitpix: Bitpix,
    shape: Shape,
    axis_lengths: Vec<usize>,
    scaling: FitsImageScaling,
    random_groups: Option<FitsRandomGroups>,
    /// `BUNIT`, `EXPTIME`, and `DATE-OBS`, on the heap so the HDU payload enum
    /// does not carry a runtime dimension inline.
    provenance: Option<Box<ImageProvenance>>,
}

#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq)]
struct ImageProvenance {
    /// `BUNIT`, parsed when it is an aequitas unit expression.
    bunit: FitsUnit,
    /// `EXPTIME` in seconds. A duration, not an instant.
    exposure: Option<Time<f64>>,
    /// `DATE-OBS` text.
    ///
    /// TODO(aequitas#248): this is an epoch instant. horae `Instant` has no
    /// calendar epoch, so the card is not converted.
    date_obs: Option<String>,
}

#[cfg(feature = "alloc")]
impl FitsImageDescriptor {
    /// Construct an image descriptor from canonical fields.
    pub fn new(
        bitpix: Bitpix,
        axis_lengths: Vec<usize>,
        scaling: FitsImageScaling,
        random_groups: Option<FitsRandomGroups>,
    ) -> Self {
        let shape = Shape::fixed(&axis_lengths);
        Self {
            bitpix,
            shape,
            axis_lengths,
            scaling,
            random_groups,
            provenance: None,
        }
    }

    /// Parse an image descriptor from a FITS header.
    ///
    /// ## Errors
    ///
    /// Returns `Error::InvalidFormat` when required image keywords are missing
    /// or semantically invalid.
    pub fn from_header(header: &FitsHeader) -> Result<Self> {
        let bitpix = parse_required_integer(header, "BITPIX").and_then(Bitpix::from_i64)?;

        let naxis = parse_required_integer(header, "NAXIS")?;
        if naxis < 0 {
            return invalid_format("NAXIS must be a non-negative integer");
        }
        let rank = usize::try_from(naxis).map_err(|_| Error::Overflow)?;

        let mut axis_lengths = Vec::with_capacity(rank);
        for axis_index in 1..=rank {
            let keyword = axis_keyword(axis_index)?;
            let axis_len = parse_required_integer(header, keyword)?;
            if axis_len < 0 {
                return invalid_format("NAXISn must be a non-negative integer");
            }
            axis_lengths.push(usize::try_from(axis_len).map_err(|_| Error::Overflow)?);
        }

        let scaling = FitsImageScaling {
            bscale: Bscale::new(parse_optional_real(header, "BSCALE")?.unwrap_or(1.0)),
            bzero: Bzero::new(parse_optional_real(header, "BZERO")?.unwrap_or(0.0)),
            blank: parse_optional_integer(header, "BLANK")?,
        };
        // BUNIT and EXPTIME are informational. A missing card, an undefined
        // value, or a value of the wrong type does not reject the HDU.
        let bunit = match informational_string(header, "BUNIT") {
            Some(text) => FitsUnit::parse(text),
            None => FitsUnit::absent(),
        };
        let exposure = informational_real(header, "EXPTIME").map(Time::from_unit::<Second>);
        // TODO(aequitas#248): DATE-OBS is an epoch instant, not a duration.
        let date_obs = informational_string(header, "DATE-OBS").map(String::from);

        let random_groups = parse_random_groups(header, rank, &axis_lengths)?;

        let mut descriptor = Self::new(bitpix, axis_lengths, scaling, random_groups);
        if !matches!(bunit, FitsUnit::Absent) || exposure.is_some() || date_obs.is_some() {
            descriptor.provenance = Some(Box::new(ImageProvenance {
                bunit,
                exposure,
                date_obs,
            }));
        }
        Ok(descriptor)
    }

    /// Return the stored FITS element representation.
    pub const fn bitpix(&self) -> Bitpix {
        self.bitpix
    }

    /// Return the canonical dataset shape.
    pub const fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Return the axis lengths in FITS header order.
    pub fn axis_lengths(&self) -> &[usize] {
        &self.axis_lengths
    }

    /// Return the image rank.
    pub fn rank(&self) -> usize {
        self.axis_lengths.len()
    }

    /// Return the scaling metadata.
    pub const fn scaling(&self) -> FitsImageScaling {
        self.scaling
    }

    /// `BUNIT`, or absent when the keyword was not present.
    #[must_use]
    pub fn bunit(&self) -> Option<&FitsUnit> {
        self.provenance.as_ref().map(|provenance| &provenance.bunit)
    }

    /// `EXPTIME` as an aequitas duration in seconds.
    #[must_use]
    pub fn exposure_time(&self) -> Option<Time<f64>> {
        self.provenance
            .as_ref()
            .and_then(|provenance| provenance.exposure)
    }

    /// `DATE-OBS` text.
    ///
    /// TODO(aequitas#248): not a horae `Instant` until epoch instants exist.
    #[must_use]
    pub fn observation_date(&self) -> Option<&str> {
        self.provenance
            .as_ref()
            .and_then(|provenance| provenance.date_obs.as_deref())
    }

    /// `BSCALE * stored + BZERO` in the declared unit.
    #[must_use]
    pub const fn to_physical(&self, stored: f64) -> f64 {
        self.scaling.to_physical(stored)
    }

    /// The physical value as a coherent-SI quantity when `BUNIT` parsed.
    #[must_use]
    pub fn to_si(&self, stored: f64) -> Option<RuntimeQuantity<f64>> {
        self.bunit()
            .and_then(|unit| unit.si_quantity(self.to_physical(stored)))
    }

    /// Return the random-groups metadata, if present.
    pub const fn random_groups(&self) -> Option<FitsRandomGroups> {
        self.random_groups
    }

    /// Return whether this descriptor represents a random-groups payload.
    pub fn is_random_groups(&self) -> bool {
        self.random_groups.is_some()
    }

    /// Return the number of stored array elements for a standard image.
    ///
    /// For random groups, this returns the product of the image axes only,
    /// excluding group parameters and group multiplicity.
    pub fn num_image_elements(&self) -> usize {
        self.shape.num_elements()
    }

    /// Return the logical payload size in bytes.
    ///
    /// ## Errors
    ///
    /// Returns `Error::Overflow` if the computed byte count exceeds `usize`.
    pub fn logical_data_len(&self) -> Result<usize> {
        let element_size = self.bitpix.element_size();

        let element_count = match self.random_groups {
            None => self.num_image_elements(),
            Some(groups) => {
                let group_image_elements = if self.axis_lengths.len() <= 1 {
                    0
                } else {
                    self.axis_lengths[1..]
                        .iter()
                        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
                        .ok_or(Error::Overflow)?
                };

                let per_group = groups
                    .parameter_count
                    .checked_add(group_image_elements)
                    .ok_or(Error::Overflow)?;

                per_group
                    .checked_mul(groups.group_count)
                    .ok_or(Error::Overflow)?
            }
        };

        element_count
            .checked_mul(element_size)
            .ok_or(Error::Overflow)
    }

    /// Return whether the descriptor represents an empty logical payload.
    pub fn is_empty(&self) -> Result<bool> {
        self.logical_data_len().map(|len| len == 0)
    }
}

/// Raw FITS image view over a data-unit span.
///
/// This type provides zero-copy metadata plus bounded raw-byte access through
/// `consus-io::ReadAt`.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq)]
pub struct FitsImageData {
    descriptor: FitsImageDescriptor,
    span: FitsDataSpan,
}

#[cfg(feature = "alloc")]
impl FitsImageData {
    /// Construct a raw image view from a descriptor and data span.
    pub const fn new(descriptor: FitsImageDescriptor, span: FitsDataSpan) -> Self {
        Self { descriptor, span }
    }

    /// Return the image descriptor.
    pub const fn descriptor(&self) -> &FitsImageDescriptor {
        &self.descriptor
    }

    /// Return the data-unit span.
    pub const fn span(&self) -> FitsDataSpan {
        self.span
    }

    /// Read the entire logical image payload into `buf`.
    ///
    /// ## Errors
    ///
    /// Returns:
    /// - `Error::BufferTooSmall` if `buf` is smaller than the logical payload
    /// - any underlying I/O error from `ReadAt`
    pub fn read_all<R: ReadAt>(&self, reader: &R, buf: &mut [u8]) -> Result<usize> {
        let logical_len = self.descriptor.logical_data_len()?;
        if buf.len() < logical_len {
            return Err(Error::BufferTooSmall {
                required: logical_len,
                provided: buf.len(),
            });
        }

        reader.read_at(self.span.offset(), &mut buf[..logical_len])?;
        Ok(logical_len)
    }

    /// Read a raw selection from the image payload.
    ///
    /// Current support is intentionally strict:
    /// - `Selection::All` reads the full logical payload
    /// - `Selection::None` reads zero bytes
    ///
    /// Other selection variants are rejected because FITS image subarray
    /// extraction requires element-stride aware byte mapping that is outside
    /// this module's current raw-byte boundary.
    pub fn read_selection<R: ReadAt>(
        &self,
        reader: &R,
        selection: &Selection,
        buf: &mut [u8],
    ) -> Result<usize> {
        match selection {
            Selection::All => self.read_all(reader, buf),
            Selection::None => Ok(0),
            Selection::Hyperslab(_) | Selection::Points(_) => Err(Error::UnsupportedFeature {
                #[cfg(feature = "alloc")]
                feature: "FITS raw image partial selection is not implemented".into(),
            }),
        }
    }
}

#[cfg(feature = "alloc")]
pub(super) fn parse_required_integer(header: &FitsHeader, keyword: &str) -> Result<i64> {
    parse_optional_integer(header, keyword)?.ok_or_else(|| Error::InvalidFormat {
        #[cfg(feature = "alloc")]
        message: alloc::format!("missing required FITS image keyword: {keyword}"),
    })
}

#[cfg(feature = "alloc")]
pub(super) fn parse_optional_integer(header: &FitsHeader, keyword: &str) -> Result<Option<i64>> {
    let Some(card) = header.get_standard(keyword) else {
        return Ok(None);
    };

    match card.value() {
        Some(HeaderValue::Integer(value)) => value.to_i64().map(Some),
        Some(_) => invalid_format("FITS image keyword must contain an integer value"),
        None => invalid_format("FITS image keyword is missing a value"),
    }
}

/// String keyword that may be absent, undefined, or the wrong type.
#[cfg(feature = "alloc")]
fn informational_string<'a>(header: &'a FitsHeader, keyword: &str) -> Option<&'a str> {
    let card = header.get_standard(keyword)?;
    match card.value() {
        Some(HeaderValue::String(value)) => {
            let text = value.as_str().trim();
            if text.is_empty() {
                None
            } else {
                Some(value.as_str())
            }
        }
        _ => None,
    }
}

/// Numeric keyword that may be absent, undefined, or the wrong type.
#[cfg(feature = "alloc")]
fn informational_real(header: &FitsHeader, keyword: &str) -> Option<f64> {
    let card = header.get_standard(keyword)?;
    match card.value() {
        Some(HeaderValue::Integer(value)) => value.to_i64().ok().map(|number| number as f64),
        Some(HeaderValue::Real(value)) => value.to_f64().ok(),
        _ => None,
    }
}

#[cfg(feature = "alloc")]
pub(super) fn parse_optional_real(header: &FitsHeader, keyword: &str) -> Result<Option<f64>> {
    let Some(card) = header.get_standard(keyword) else {
        return Ok(None);
    };

    match card.value() {
        Some(HeaderValue::Integer(value)) => Ok(Some(value.to_i64()? as f64)),
        Some(HeaderValue::Real(value)) => value.to_f64().map(Some),
        Some(_) => invalid_format("FITS image keyword must contain a numeric value"),
        None => invalid_format("FITS image keyword is missing a value"),
    }
}

#[cfg(feature = "alloc")]
pub(super) fn parse_optional_logical(header: &FitsHeader, keyword: &str) -> Result<Option<bool>> {
    let Some(card) = header.get_standard(keyword) else {
        return Ok(None);
    };

    match card.value() {
        Some(HeaderValue::Logical(value)) => Ok(Some(*value)),
        Some(_) => invalid_format("FITS image keyword must contain a logical value"),
        None => invalid_format("FITS image keyword is missing a value"),
    }
}

#[cfg(feature = "alloc")]
pub(super) fn parse_random_groups(
    header: &FitsHeader,
    rank: usize,
    axis_lengths: &[usize],
) -> Result<Option<FitsRandomGroups>> {
    let groups = parse_optional_logical(header, "GROUPS")?.unwrap_or(false);
    if !groups {
        return Ok(None);
    }

    if rank == 0 {
        return invalid_format("GROUPS requires NAXIS >= 1");
    }

    if axis_lengths.first().copied().unwrap_or(1) != 0 {
        return invalid_format("random groups require NAXIS1 = 0");
    }

    let pcount = parse_required_integer(header, "PCOUNT")?;
    let gcount = parse_required_integer(header, "GCOUNT")?;

    if pcount < 0 {
        return invalid_format("PCOUNT must be a non-negative integer");
    }
    if gcount < 1 {
        return invalid_format("GCOUNT must be a positive integer");
    }

    Ok(Some(FitsRandomGroups {
        parameter_count: usize::try_from(pcount).map_err(|_| Error::Overflow)?,
        group_count: usize::try_from(gcount).map_err(|_| Error::Overflow)?,
    }))
}

#[cfg(feature = "alloc")]
pub(super) fn axis_keyword(axis_index: usize) -> Result<&'static str> {
    match axis_index {
        1 => Ok("NAXIS1"),
        2 => Ok("NAXIS2"),
        3 => Ok("NAXIS3"),
        4 => Ok("NAXIS4"),
        5 => Ok("NAXIS5"),
        6 => Ok("NAXIS6"),
        7 => Ok("NAXIS7"),
        8 => Ok("NAXIS8"),
        9 => Ok("NAXIS9"),
        _ => Err(Error::UnsupportedFeature {
            #[cfg(feature = "alloc")]
            feature: "FITS image ranks above 9 are not implemented".into(),
        }),
    }
}

#[cfg(feature = "alloc")]
pub(super) fn invalid_format<T>(message: &str) -> Result<T> {
    Err(Error::InvalidFormat {
        #[cfg(feature = "alloc")]
        message: message.into(),
    })
}
