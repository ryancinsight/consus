use super::super::bitstream::{Tables, parse_tables};
use super::{
    Coding, ColorModel, EntropyCoding, Frame, entropy, frame, malformed, output, read_word,
    too_large, unsupported,
};
use crate::exif::{OpticalView, Orientation, PixelDensity};
use crate::{DecodeError, DecodeLimits, DecodedImage};

const SOI: [u8; 2] = [0xff, 0xd8];

/// Decodes one JPEG image without applying EXIF orientation.
///
/// The returned orientation describes how a presentation layer may transform
/// the encoded grid. A zero value in any [`DecodeLimits`] field rejects every
/// input.
///
/// # Errors
///
/// Returns a classified [`DecodeError`] for malformed or unsupported input,
/// exceeded limits, or a refused bounded allocation.
pub fn decode(bytes: &[u8], limits: DecodeLimits) -> Result<DecodedImage, DecodeError> {
    Ok(decode_inner::<false, false, false>(bytes, limits)?.0)
}

/// Decodes the image and extracts camera metadata during the same APP1 walk.
/// Text borrows the encoded input. An absent EXIF segment gives empty fields.
///
/// # Errors
///
/// Applies exactly the container, presentation and limit checks of [`decode`].
pub fn decode_with_optics(
    bytes: &[u8],
    limits: DecodeLimits,
) -> Result<(DecodedImage, OpticalView<'_>), DecodeError> {
    decode_inner::<true, false, false>(bytes, limits)
}

/// Decodes a camera photograph and borrows optical tags from the original input.
///
/// In addition to [`decode_with_optics`], skips length-checked opaque APP2–13
/// and APP15 data. Recognized ICC and multi-picture APP2 remain unsupported.
/// For a single complete baseline scan ending on a byte boundary only, accepts
/// one surplus stuffed FF immediately before the final EOI (Kodak Z612).
/// Use this only for camera imports where ancillary application data may be lost.
///
/// # Errors
///
/// Applies the same bounds, orientation, density and Adobe checks as [`decode`].
pub fn decode_camera(
    bytes: &[u8],
    limits: DecodeLimits,
) -> Result<(DecodedImage, OpticalView<'_>), DecodeError> {
    decode_inner::<true, true, false>(bytes, limits)
}

/// Extract the SDR primary raster for camera feature measurement.
///
/// Returns encoded RGB samples without color management or gain application.
/// In addition to [`decode_camera`], permits XMP, a single bounded RGB ICC
/// profile and the indexed, adjacent two-image Ultra HDR layout. Secondary
/// image bytes are range-checked but never decoded.
///
/// # Errors
///
/// Rejects inconsistent extents, unrecognized MPF layouts, and any violation
/// of the image resource limits.
pub fn decode_camera_base(
    bytes: &[u8],
    limits: DecodeLimits,
) -> Result<(DecodedImage, OpticalView<'_>), DecodeError> {
    decode_inner::<true, true, true>(bytes, limits)
}

fn decode_inner<const OPTICS: bool, const CAMERA: bool, const BASE: bool>(
    bytes: &[u8],
    limits: DecodeLimits,
) -> Result<(DecodedImage, OpticalView<'_>), DecodeError> {
    let mut optics = OpticalView::default();
    if limits.max_encoded_bytes == 0
        || limits.max_dimension == 0
        || limits.max_pixels == 0
        || limits.max_working_bytes < super::super::WORKING_METADATA_BOUND
        || bytes.len() > limits.max_encoded_bytes
    {
        return Err(too_large());
    }
    if !bytes.starts_with(&SOI) {
        return Err(malformed());
    }

    let mut cursor = 2_usize;
    let mut frame = None;
    let mut tables = Tables::new();
    let mut conditioning = super::conditioning::Conditioning::new();
    let mut quantization = [None; 4];
    let mut restart_interval = 0_usize;
    let mut scans = 0_usize;
    let mut orientation = Orientation::Normal;
    let mut exif_density: Option<PixelDensity> = None;
    let mut saw_exif = false;
    let mut xmp = None;
    let mut has_profile = false;
    let mut requires_profile = false;
    let mut gain_map = None;
    let mut jfif_density: Option<PixelDensity> = None;
    let mut saw_jfif = false;
    let mut saw_ljif = false;
    let mut adobe_transform = None;

    loop {
        let (marker, after_marker) = read_marker(bytes, cursor)?;
        cursor = after_marker;
        match marker {
            0xd9 => {
                if let Some((start, len)) = gain_map {
                    if cursor != start
                        || !xmp.is_some_and(|x| super::camera::declares_gain_map(x, len))
                    {
                        return Err(malformed());
                    }
                } else if cursor != bytes.len() {
                    return Err(malformed());
                }
                if requires_profile && !has_profile {
                    return Err(unsupported());
                }
                if scans == 0 {
                    return Err(malformed());
                }
                let frame = frame.ok_or_else(malformed)?;
                // Aspect-only densities carry no spacing, so they cannot
                // disagree. A physical pair may differ by half of one JFIF
                // integer count (72 dpi is routinely stored as 28 dots/cm).
                if let (Some(jfif), Some(exif)) = (jfif_density, exif_density)
                    && jfif.unit.is_physical()
                    && exif.unit.is_physical()
                    && !jfif.within_half_count(exif)
                {
                    return Err(unsupported());
                }
                let color_model = select_color_model(&frame, saw_jfif, adobe_transform)?;
                return Ok((output::finish(frame, color_model, orientation)?, optics));
            }
            0xc0..=0xc3 | 0xc9..=0xcb => {
                if frame.is_some() || scans != 0 {
                    return Err(malformed());
                }
                let payload = segment(bytes, &mut cursor)?;
                // The SOF3 parser independently enforces one lossless component.
                if saw_ljif && marker != 0xc3 {
                    return Err(unsupported());
                }
                frame = Some(frame::parse_frame(payload, marker, limits)?);
            }
            0xc4 => parse_tables(segment(bytes, &mut cursor)?, &mut tables)?,
            0xcc => conditioning.parse(segment(bytes, &mut cursor)?)?,
            0xdb => frame::parse_quantization(segment(bytes, &mut cursor)?, &mut quantization)?,
            0xdd => {
                let payload = segment(bytes, &mut cursor)?;
                if payload.len() != 2 {
                    return Err(malformed());
                }
                restart_interval = usize::from(read_word(payload)?);
            }
            0xda => {
                let payload = segment(bytes, &mut cursor)?;
                let current = frame.as_mut().ok_or_else(malformed)?;
                if current.coding == Coding::Lossless && scans != 0 {
                    return Err(malformed());
                }
                let scan = frame::parse_scan(payload, current, &tables)?;
                frame::capture_quantization(current, &scan, &quantization)?;
                cursor = match (current.entropy_coding, current.coding) {
                    (EntropyCoding::Huffman, _) => entropy::decode_scan::<CAMERA>(
                        bytes,
                        cursor,
                        current,
                        &tables,
                        &scan,
                        restart_interval,
                    )?,
                    (EntropyCoding::Arithmetic, Coding::Lossless) => {
                        super::lossless_arithmetic::decode_scan(
                            bytes,
                            cursor,
                            current,
                            &conditioning,
                            &scan,
                            restart_interval,
                        )?
                    }
                    (EntropyCoding::Arithmetic, _) => super::arithmetic::decode_scan(
                        bytes,
                        cursor,
                        current,
                        &conditioning,
                        &scan,
                        restart_interval,
                    )?,
                };
                output::record_progression(current, &scan)?;
                scans = scans.checked_add(1).ok_or_else(too_large)?;
            }
            0xe0 => {
                if saw_jfif || saw_ljif {
                    return Err(malformed());
                }
                let payload = segment(bytes, &mut cursor)?;
                if let Some(ljif) = payload.strip_prefix(b"LJIF") {
                    if frame.is_some() {
                        return Err(malformed());
                    }
                    validate_ljif(ljif)?;
                    saw_ljif = true;
                } else {
                    jfif_density = Some(validate_jfif(payload)?);
                    saw_jfif = true;
                }
            }
            0xe1 => {
                let payload = segment(bytes, &mut cursor)?;
                if BASE && let Some(packet) = payload.strip_prefix(super::camera::XMP) {
                    if packet.is_empty() || xmp.replace(packet).is_some() {
                        return Err(malformed());
                    }
                    continue;
                }
                if saw_exif {
                    return Err(malformed());
                }
                let tiff = payload.strip_prefix(b"Exif\0\0").ok_or_else(unsupported)?;
                let parsed = if BASE {
                    crate::exif::parse_camera(tiff)?
                } else {
                    crate::exif::parse_presentation::<OPTICS>(tiff)?
                };
                requires_profile = parsed.uncalibrated;
                optics = parsed.optics;
                orientation = parsed.orientation;
                exif_density = parsed.primary_density;
                saw_exif = true;
            }
            0xee => {
                if adobe_transform.is_some() {
                    return Err(malformed());
                }
                adobe_transform = Some(validate_adobe(segment(bytes, &mut cursor)?)?);
            }
            0xfe => {
                let _ = segment(bytes, &mut cursor)?;
            }
            0xc5..=0xcf if !matches!(marker, 0xc8 | 0xcc) => {
                let _ = segment(bytes, &mut cursor)?;
                return Err(unsupported());
            }
            0xe2 => {
                let payload = segment(bytes, &mut cursor)?;
                if BASE && payload.starts_with(b"ICC_PROFILE") {
                    if has_profile {
                        return Err(malformed());
                    }
                    super::camera::rgb_profile(payload)?;
                    has_profile = true;
                    continue;
                }
                if BASE && payload.starts_with(b"MPF") {
                    if gain_map.is_some() || scans != 0 {
                        return Err(malformed());
                    }
                    gain_map = Some(super::camera::gain_map(bytes, cursor, payload)?);
                    continue;
                }
                // EXIF 2.2/2.3 FlashPix extension segments (`FPXR\0`) carry
                // ancillary camera metadata. Keep profile and MPF semantics explicit.
                if !payload.starts_with(b"FPXR\0")
                    && (!CAMERA
                        || payload.starts_with(b"ICC_PROFILE")
                        || payload.starts_with(b"MPF"))
                {
                    return Err(unsupported());
                }
            }
            0xe3..=0xed | 0xef if CAMERA => {
                let _ = segment(bytes, &mut cursor)?;
            }
            0xc8 | 0xdc | 0xde | 0xdf | 0xe3..=0xed | 0xef => {
                let _ = segment(bytes, &mut cursor)?;
                return Err(unsupported());
            }
            0xd8 | 0x01 | 0xd0..=0xd7 => return Err(malformed()),
            _ => return Err(malformed()),
        }
    }
}

fn select_color_model(
    frame: &Frame,
    saw_jfif: bool,
    adobe_transform: Option<u8>,
) -> Result<ColorModel, DecodeError> {
    match frame.components.len() {
        1 if matches!(adobe_transform, None | Some(0)) => Ok(ColorModel::Gray),
        3 => match adobe_transform {
            Some(0) => Ok(ColorModel::Rgb),
            Some(1) => Ok(ColorModel::Ycbcr),
            Some(_) => Err(unsupported()),
            None if saw_jfif => Ok(ColorModel::Ycbcr),
            None if frame
                .components
                .as_slice()
                .iter()
                .map(|component| component.id)
                .eq(b"RGB".iter().copied()) =>
            {
                Ok(ColorModel::Rgb)
            }
            None => Ok(ColorModel::Ycbcr),
        },
        4 => match adobe_transform {
            Some(0) => Ok(ColorModel::Cmyk),
            Some(2) => Ok(ColorModel::Ycck),
            _ => Err(unsupported()),
        },
        _ => Err(unsupported()),
    }
}

// This LJIF form precedes single-component Huffman lossless frames. Accept
// the observed version and zero flags/mode without applying a color transform.
fn validate_ljif(body: &[u8]) -> Result<(), DecodeError> {
    let [version_hi, version_lo, flags @ .., mode] = body else {
        return Err(malformed());
    };
    if flags.len() != 6 {
        return Err(malformed());
    }
    if u16::from_be_bytes([*version_hi, *version_lo]) != 1 || flags != [0; 6] || *mode != 0 {
        return Err(unsupported());
    }
    Ok(())
}

fn validate_jfif(payload: &[u8]) -> Result<PixelDensity, DecodeError> {
    if !payload.starts_with(b"JFIF\0") || payload.len() < 14 {
        return Err(unsupported());
    }
    let unit = crate::exif::DensityUnit::from_jfif(payload[7]).ok_or_else(unsupported)?;
    let horizontal = read_word(payload.get(8..).ok_or_else(malformed)?)?;
    let vertical = read_word(payload.get(10..).ok_or_else(malformed)?)?;
    if horizontal == 0 || vertical == 0 || horizontal != vertical {
        return Err(unsupported());
    }
    let thumbnail = usize::from(payload[12])
        .checked_mul(usize::from(payload[13]))
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(too_large)?;
    if payload.len() != 14_usize.checked_add(thumbnail).ok_or_else(too_large)? {
        return Err(malformed());
    }
    Ok(PixelDensity {
        value: crate::exif::Rational::new(u32::from(horizontal), 1)?,
        unit,
    })
}

fn validate_adobe(payload: &[u8]) -> Result<u8, DecodeError> {
    if payload.len() != 12 || !payload.starts_with(b"Adobe") {
        return Err(malformed());
    }
    let transform = payload[11];
    if transform > 2 {
        return Err(unsupported());
    }
    Ok(transform)
}

pub(super) fn read_marker(bytes: &[u8], mut cursor: usize) -> Result<(u8, usize), DecodeError> {
    if bytes.get(cursor) != Some(&0xff) {
        return Err(malformed());
    }
    while bytes.get(cursor) == Some(&0xff) {
        cursor = cursor.checked_add(1).ok_or_else(too_large)?;
    }
    let marker = *bytes.get(cursor).ok_or_else(malformed)?;
    if marker == 0 {
        return Err(malformed());
    }
    Ok((marker, cursor.checked_add(1).ok_or_else(too_large)?))
}

pub(super) fn segment<'input>(
    bytes: &'input [u8],
    cursor: &mut usize,
) -> Result<&'input [u8], DecodeError> {
    let length = usize::from(read_word(bytes.get(*cursor..).ok_or_else(malformed)?)?);
    if length < 2 {
        return Err(malformed());
    }
    let end = cursor.checked_add(length).ok_or_else(too_large)?;
    let start = cursor.checked_add(2).ok_or_else(too_large)?;
    let payload = bytes.get(start..end).ok_or_else(malformed)?;
    *cursor = end;
    Ok(payload)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rgb_frame() -> Frame {
        frame::parse_frame(
            &[
                8, 0, 8, 0, 8, 3, b'R', 0x11, 0, b'G', 0x11, 0, b'B', 0x11, 0,
            ],
            0xc0,
            DecodeLimits {
                max_encoded_bytes: 1024,
                max_dimension: 8,
                max_pixels: 64,
                max_working_bytes: 8192,
            },
        )
        .expect("valid RGB frame")
    }

    #[test]
    fn container_metadata_precedes_component_identifiers() {
        let frame = rgb_frame();
        assert_eq!(
            select_color_model(&frame, true, None),
            Ok(ColorModel::Ycbcr)
        );
        assert_eq!(
            select_color_model(&frame, true, Some(0)),
            Ok(ColorModel::Rgb)
        );
        assert_eq!(select_color_model(&frame, false, None), Ok(ColorModel::Rgb));
    }
}
