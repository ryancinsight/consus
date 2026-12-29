//! Bounded pure-Rust PNG encoding and decoding (RFC 2083).
//!
//! Backed by `consus-compression` (`DeflateCodec` RFC 1950 zlib framing and
//! IEEE 802.3 `Crc32`). Supports non-interlaced 8-bit and 16-bit grayscale,
//! RGB, grayscale+alpha, and RGBA streams with all five scanline filter types
//! (`None`, `Sub`, `Up`, `Average`, `Paeth`).

use crate::{DecodeError, DecodeErrorKind, DecodeLimits};
use consus_compression::codec::deflate::DeflateCodec;
use consus_compression::{Codec, CompressionLevel, Crc32};

const PNG_SIGNATURE: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];

/// Decoded 8-bit RGBA raster produced by [`decode_rgba`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PngRgba {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

impl PngRgba {
    /// Returns the image width in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Returns the image height in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Returns `(width, height)` in pixels.
    #[must_use]
    pub const fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Returns the packed row-major RGBA8 pixel bytes (`width * height * 4`).
    #[must_use]
    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    /// Consumes the image and returns the packed row-major RGBA8 pixel bytes.
    #[must_use]
    pub fn into_pixels(self) -> Vec<u8> {
        self.pixels
    }

    /// Returns the RGBA pixel at `(x, y)`.
    #[must_use]
    pub fn get_pixel(&self, x: u32, y: u32) -> [u8; 4] {
        let w = usize::try_from(self.width).expect("width fits usize");
        let xi = usize::try_from(x).expect("x fits usize");
        let yi = usize::try_from(y).expect("y fits usize");
        let off = (yi * w + xi) * 4;
        [
            self.pixels[off],
            self.pixels[off + 1],
            self.pixels[off + 2],
            self.pixels[off + 3],
        ]
    }
}

/// Native decoded pixel storage preserving a PNG stream's bit depth and color type.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PngPixels {
    /// 8-bit grayscale (`1` sample per pixel, color type `0`).
    Gray8(Vec<u8>),
    /// 8-bit grayscale + alpha (`2` samples per pixel, color type `4`).
    GrayAlpha8(Vec<u8>),
    /// 8-bit RGB (`3` samples per pixel, color type `2`).
    Rgb8(Vec<u8>),
    /// 8-bit RGBA (`4` samples per pixel, color type `6`).
    Rgba8(Vec<u8>),
    /// 16-bit grayscale (`1` native-endian `u16` sample per pixel, color type `0`).
    Gray16(Vec<u16>),
    /// 16-bit grayscale + alpha (`2` native-endian `u16` samples per pixel, color type `4`).
    GrayAlpha16(Vec<u16>),
    /// 16-bit RGB (`3` native-endian `u16` samples per pixel, color type `2`).
    Rgb16(Vec<u16>),
    /// 16-bit RGBA (`4` native-endian `u16` samples per pixel, color type `6`).
    Rgba16(Vec<u16>),
}

impl PngPixels {
    /// Returns the bit depth per sample (`8` or `16`).
    #[must_use]
    pub const fn bit_depth(&self) -> u8 {
        match self {
            Self::Gray8(_) | Self::GrayAlpha8(_) | Self::Rgb8(_) | Self::Rgba8(_) => 8,
            Self::Gray16(_) | Self::GrayAlpha16(_) | Self::Rgb16(_) | Self::Rgba16(_) => 16,
        }
    }

    /// Returns the channel count per pixel (`1`, `2`, `3`, or `4`).
    #[must_use]
    pub const fn channels(&self) -> u8 {
        match self {
            Self::Gray8(_) | Self::Gray16(_) => 1,
            Self::GrayAlpha8(_) | Self::GrayAlpha16(_) => 2,
            Self::Rgb8(_) | Self::Rgb16(_) => 3,
            Self::Rgba8(_) | Self::Rgba16(_) => 4,
        }
    }
}

/// Format-preserving decoded PNG raster produced by [`decode`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedPng {
    width: u32,
    height: u32,
    pixels: PngPixels,
}

impl DecodedPng {
    /// Returns the image width in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Returns the image height in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Returns `(width, height)` in pixels.
    #[must_use]
    pub const fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Returns the bit depth per sample (`8` or `16`).
    #[must_use]
    pub const fn bit_depth(&self) -> u8 {
        self.pixels.bit_depth()
    }

    /// Returns the channel count per pixel (`1`, `2`, `3`, or `4`).
    #[must_use]
    pub const fn channels(&self) -> u8 {
        self.pixels.channels()
    }

    /// Borrows the native-format pixel buffer.
    #[must_use]
    pub const fn pixels(&self) -> &PngPixels {
        &self.pixels
    }

    /// Consumes the decoded image and returns the native-format pixel buffer.
    #[must_use]
    pub fn into_pixels(self) -> PngPixels {
        self.pixels
    }
}

/// Encode a tightly packed 8-bit grayscale image (`width * height`) as PNG.
///
/// # Errors
///
/// Returns [`DecodeErrorKind::Malformed`] when dimensions are zero, overflow,
/// or do not match `pixels.len()`.
pub fn encode_gray(pixels: &[u8], width: u32, height: u32) -> Result<Vec<u8>, DecodeError> {
    encode_color(pixels, width, height, 1, 0)
}

/// Encode a tightly packed 16-bit grayscale image (`width * height`) as PNG.
///
/// # Errors
///
/// Returns [`DecodeErrorKind::Malformed`] when dimensions are zero, overflow,
/// or do not match `pixels.len()`.
pub fn encode_gray16(pixels: &[u16], width: u32, height: u32) -> Result<Vec<u8>, DecodeError> {
    encode_color16(pixels, width, height, 1, 0)
}

/// Encode a tightly packed 16-bit RGB image (`width * height * 3`) as PNG.
///
/// # Errors
///
/// Returns [`DecodeErrorKind::Malformed`] when dimensions are zero, overflow,
/// or do not match `pixels.len()`.
pub fn encode_rgb16(pixels: &[u16], width: u32, height: u32) -> Result<Vec<u8>, DecodeError> {
    encode_color16(pixels, width, height, 3, 2)
}

/// Encode a tightly packed 16-bit RGBA image (`width * height * 4`) as PNG.
///
/// # Errors
///
/// Returns [`DecodeErrorKind::Malformed`] when dimensions are zero, overflow,
/// or do not match `pixels.len()`.
pub fn encode_rgba16(pixels: &[u16], width: u32, height: u32) -> Result<Vec<u8>, DecodeError> {
    encode_color16(pixels, width, height, 4, 6)
}

/// Encode a tightly packed 8-bit RGB image (`width * height * 3`) as PNG.
///
/// # Errors
///
/// Returns [`DecodeErrorKind::Malformed`] when dimensions are zero, overflow,
/// or do not match `pixels.len()`.
pub fn encode_rgb(pixels: &[u8], width: u32, height: u32) -> Result<Vec<u8>, DecodeError> {
    encode_color(pixels, width, height, 3, 2)
}

/// Encode a tightly packed 8-bit RGBA image (`width * height * 4`) as PNG.
///
/// # Errors
///
/// Returns [`DecodeErrorKind::Malformed`] when dimensions are zero, overflow,
/// or do not match `pixels.len()`.
pub fn encode_rgba(pixels: &[u8], width: u32, height: u32) -> Result<Vec<u8>, DecodeError> {
    encode_color(pixels, width, height, 4, 6)
}

fn encode_color(
    pixels: &[u8],
    width: u32,
    height: u32,
    bpp: usize,
    color_type: u8,
) -> Result<Vec<u8>, DecodeError> {
    if width == 0 || height == 0 {
        return Err(DecodeError::new(DecodeErrorKind::Malformed));
    }
    let w = usize::try_from(width).map_err(|_| DecodeError::new(DecodeErrorKind::TooLarge))?;
    let h = usize::try_from(height).map_err(|_| DecodeError::new(DecodeErrorKind::TooLarge))?;
    let row_bytes = w
        .checked_mul(bpp)
        .ok_or_else(|| DecodeError::new(DecodeErrorKind::TooLarge))?;
    let expected = row_bytes
        .checked_mul(h)
        .ok_or_else(|| DecodeError::new(DecodeErrorKind::TooLarge))?;
    if pixels.len() != expected {
        return Err(DecodeError::new(DecodeErrorKind::Malformed));
    }
    let raw_len = row_bytes
        .checked_add(1)
        .and_then(|stride| stride.checked_mul(h))
        .ok_or_else(|| DecodeError::new(DecodeErrorKind::TooLarge))?;
    let mut raw = Vec::new();
    raw.try_reserve_exact(raw_len)
        .map_err(|_| DecodeError::new(DecodeErrorKind::Allocation))?;
    for row in pixels.chunks_exact(row_bytes) {
        raw.push(0); // Filter type 0 (None)
        raw.extend_from_slice(row);
    }
    let compressed = DeflateCodec
        .compress(&raw, CompressionLevel(1))
        .map_err(|_| DecodeError::new(DecodeErrorKind::Malformed))?;

    let mut out = Vec::new();
    let reserve = compressed
        .len()
        .checked_add(64)
        .ok_or_else(|| DecodeError::new(DecodeErrorKind::TooLarge))?;
    out.try_reserve_exact(reserve)
        .map_err(|_| DecodeError::new(DecodeErrorKind::Allocation))?;
    out.extend_from_slice(&PNG_SIGNATURE);

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = color_type;
    write_chunk(&mut out, *b"IHDR", &ihdr)?;
    write_chunk(&mut out, *b"IDAT", &compressed)?;
    write_chunk(&mut out, *b"IEND", &[])?;
    Ok(out)
}

fn encode_color16(
    pixels: &[u16],
    width: u32,
    height: u32,
    channels: usize,
    color_type: u8,
) -> Result<Vec<u8>, DecodeError> {
    if width == 0 || height == 0 {
        return Err(DecodeError::new(DecodeErrorKind::Malformed));
    }
    let w = usize::try_from(width).map_err(|_| DecodeError::new(DecodeErrorKind::TooLarge))?;
    let h = usize::try_from(height).map_err(|_| DecodeError::new(DecodeErrorKind::TooLarge))?;
    let row_samples = w
        .checked_mul(channels)
        .ok_or_else(|| DecodeError::new(DecodeErrorKind::TooLarge))?;
    let expected = row_samples
        .checked_mul(h)
        .ok_or_else(|| DecodeError::new(DecodeErrorKind::TooLarge))?;
    if pixels.len() != expected {
        return Err(DecodeError::new(DecodeErrorKind::Malformed));
    }
    let row_bytes = row_samples
        .checked_mul(2)
        .ok_or_else(|| DecodeError::new(DecodeErrorKind::TooLarge))?;
    let raw_len = row_bytes
        .checked_add(1)
        .and_then(|stride| stride.checked_mul(h))
        .ok_or_else(|| DecodeError::new(DecodeErrorKind::TooLarge))?;
    let mut raw = Vec::new();
    raw.try_reserve_exact(raw_len)
        .map_err(|_| DecodeError::new(DecodeErrorKind::Allocation))?;
    for row in pixels.chunks_exact(row_samples) {
        raw.push(0); // Filter type 0 (None)
        for &sample in row {
            raw.extend_from_slice(&sample.to_be_bytes());
        }
    }
    let compressed = DeflateCodec
        .compress(&raw, CompressionLevel(1))
        .map_err(|_| DecodeError::new(DecodeErrorKind::Malformed))?;

    let mut out = Vec::new();
    let reserve = compressed
        .len()
        .checked_add(64)
        .ok_or_else(|| DecodeError::new(DecodeErrorKind::TooLarge))?;
    out.try_reserve_exact(reserve)
        .map_err(|_| DecodeError::new(DecodeErrorKind::Allocation))?;
    out.extend_from_slice(&PNG_SIGNATURE);

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 16; // bit depth
    ihdr[9] = color_type;
    write_chunk(&mut out, *b"IHDR", &ihdr)?;
    write_chunk(&mut out, *b"IDAT", &compressed)?;
    write_chunk(&mut out, *b"IEND", &[])?;
    Ok(out)
}

fn write_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) -> Result<(), DecodeError> {
    let len = u32::try_from(data.len()).map_err(|_| DecodeError::new(DecodeErrorKind::TooLarge))?;
    out.extend_from_slice(&len.to_be_bytes());
    let start = out.len();
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(data);
    let crc = Crc32::compute_slice(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
    Ok(())
}

#[derive(Clone, Copy)]
struct PngHeader {
    width: u32,
    height: u32,
    bit_depth: u8,
    color_type: u8,
    channels: usize,
    bpp: usize,
}

fn parse_chunks(
    bytes: &[u8],
    limits: DecodeLimits,
    allow_16bit: bool,
) -> Result<(PngHeader, Vec<u8>), DecodeError> {
    if bytes.len() > limits.max_encoded_bytes {
        return Err(DecodeError::new(DecodeErrorKind::TooLarge));
    }
    if bytes.len() < PNG_SIGNATURE.len() || bytes[..8] != PNG_SIGNATURE {
        return Err(DecodeError::new(DecodeErrorKind::Malformed));
    }

    let mut pos = 8usize;
    let mut header: Option<PngHeader> = None;
    let mut idat = Vec::new();
    let mut idat_started = false;
    let mut idat_ended = false;
    let mut saw_iend = false;

    while pos < bytes.len() {
        let len_end = pos
            .checked_add(4)
            .ok_or_else(|| DecodeError::new(DecodeErrorKind::Malformed))?;
        let type_end = len_end
            .checked_add(4)
            .ok_or_else(|| DecodeError::new(DecodeErrorKind::Malformed))?;
        if type_end > bytes.len() {
            return Err(DecodeError::new(DecodeErrorKind::Malformed));
        }
        let len_bytes: [u8; 4] = bytes[pos..len_end]
            .try_into()
            .map_err(|_| DecodeError::new(DecodeErrorKind::Malformed))?;
        let chunk_len = usize::try_from(u32::from_be_bytes(len_bytes))
            .map_err(|_| DecodeError::new(DecodeErrorKind::TooLarge))?;
        let data_end = type_end
            .checked_add(chunk_len)
            .ok_or_else(|| DecodeError::new(DecodeErrorKind::Malformed))?;
        let crc_end = data_end
            .checked_add(4)
            .ok_or_else(|| DecodeError::new(DecodeErrorKind::Malformed))?;
        if crc_end > bytes.len() {
            return Err(DecodeError::new(DecodeErrorKind::Malformed));
        }

        let chunk_type = &bytes[len_end..type_end];
        let chunk_data = &bytes[type_end..data_end];
        let crc_bytes: [u8; 4] = bytes[data_end..crc_end]
            .try_into()
            .map_err(|_| DecodeError::new(DecodeErrorKind::Malformed))?;
        let expected_crc = u32::from_be_bytes(crc_bytes);
        if Crc32::compute_slice(&bytes[len_end..data_end]) != expected_crc {
            return Err(DecodeError::new(DecodeErrorKind::Malformed));
        }

        match chunk_type {
            b"IHDR" => {
                if header.is_some() || chunk_data.len() != 13 {
                    return Err(DecodeError::new(DecodeErrorKind::Malformed));
                }
                let width = u32::from_be_bytes(
                    chunk_data[0..4]
                        .try_into()
                        .map_err(|_| DecodeError::new(DecodeErrorKind::Malformed))?,
                );
                let height = u32::from_be_bytes(
                    chunk_data[4..8]
                        .try_into()
                        .map_err(|_| DecodeError::new(DecodeErrorKind::Malformed))?,
                );
                let bit_depth = chunk_data[8];
                let color_type = chunk_data[9];
                let compression = chunk_data[10];
                let filter = chunk_data[11];
                let interlace = chunk_data[12];
                if width == 0 || height == 0 || compression != 0 || filter != 0 {
                    return Err(DecodeError::new(DecodeErrorKind::Malformed));
                }
                if width > limits.max_dimension || height > limits.max_dimension {
                    return Err(DecodeError::new(DecodeErrorKind::TooLarge));
                }
                let pixel_count = u64::from(width)
                    .checked_mul(u64::from(height))
                    .ok_or_else(|| DecodeError::new(DecodeErrorKind::TooLarge))?;
                if pixel_count > u64::try_from(limits.max_pixels).unwrap_or(u64::MAX) {
                    return Err(DecodeError::new(DecodeErrorKind::TooLarge));
                }
                let valid_depth = bit_depth == 8 || (allow_16bit && bit_depth == 16);
                if !valid_depth || interlace != 0 {
                    return Err(DecodeError::new(DecodeErrorKind::Unsupported));
                }
                let channels: usize = match color_type {
                    0 => 1, // Gray
                    2 => 3, // RGB
                    4 => 2, // GrayAlpha
                    6 => 4, // RGBA
                    _ => return Err(DecodeError::new(DecodeErrorKind::Unsupported)),
                };
                let bytes_per_sample = usize::from(bit_depth / 8);
                let bpp = channels
                    .checked_mul(bytes_per_sample)
                    .ok_or_else(|| DecodeError::new(DecodeErrorKind::TooLarge))?;
                header = Some(PngHeader {
                    width,
                    height,
                    bit_depth,
                    color_type,
                    channels,
                    bpp,
                });
            }
            b"IDAT" => {
                if header.is_none() || idat_ended {
                    return Err(DecodeError::new(DecodeErrorKind::Malformed));
                }
                idat_started = true;
                let next_len = idat
                    .len()
                    .checked_add(chunk_data.len())
                    .ok_or_else(|| DecodeError::new(DecodeErrorKind::TooLarge))?;
                if next_len > limits.max_working_bytes {
                    return Err(DecodeError::new(DecodeErrorKind::TooLarge));
                }
                idat.try_reserve(chunk_data.len())
                    .map_err(|_| DecodeError::new(DecodeErrorKind::Allocation))?;
                idat.extend_from_slice(chunk_data);
            }
            b"IEND" => {
                if chunk_data.is_empty() {
                    saw_iend = true;
                    break;
                }
                return Err(DecodeError::new(DecodeErrorKind::Malformed));
            }
            _ => {
                if header.is_none() {
                    return Err(DecodeError::new(DecodeErrorKind::Malformed));
                }
                if idat_started {
                    idat_ended = true;
                }
                // RFC 2083 §3.3: bit 5 of the first byte is 0 for critical chunks.
                if (chunk_type[0] & 0x20) == 0 {
                    return Err(DecodeError::new(DecodeErrorKind::Unsupported));
                }
                // Ignore non-critical ancillary chunks after CRC verification.
            }
        }
        pos = crc_end;
    }

    let hdr = header.ok_or_else(|| DecodeError::new(DecodeErrorKind::Malformed))?;
    if !saw_iend || idat.is_empty() {
        return Err(DecodeError::new(DecodeErrorKind::Malformed));
    }
    Ok((hdr, idat))
}

fn unfilter_scanline(
    filter: u8,
    src: &[u8],
    prev: &[u8],
    curr: &mut [u8],
    bpp: usize,
) -> Result<(), DecodeError> {
    let row_bytes = curr.len();
    match filter {
        0 => curr.copy_from_slice(src),
        1 => {
            for i in 0..row_bytes {
                let left = if i >= bpp { curr[i - bpp] } else { 0 };
                curr[i] = src[i].wrapping_add(left);
            }
        }
        2 => {
            for i in 0..row_bytes {
                curr[i] = src[i].wrapping_add(prev[i]);
            }
        }
        3 => {
            for i in 0..row_bytes {
                let left = if i >= bpp { curr[i - bpp] } else { 0 };
                let up = prev[i];
                let avg = u8::try_from(u16::midpoint(u16::from(left), u16::from(up)))
                    .expect("average of two u8 values fits u8");
                curr[i] = src[i].wrapping_add(avg);
            }
        }
        4 => {
            for i in 0..row_bytes {
                let left = if i >= bpp { curr[i - bpp] } else { 0 };
                let up = prev[i];
                let up_left = if i >= bpp { prev[i - bpp] } else { 0 };
                curr[i] = src[i].wrapping_add(paeth_predictor(left, up, up_left));
            }
        }
        _ => return Err(DecodeError::new(DecodeErrorKind::Malformed)),
    }
    Ok(())
}

/// Decode a non-interlaced 8-bit or 16-bit PNG stream while preserving its
/// native bit depth and channel layout in [`DecodedPng`].
///
/// Supports grayscale, grayscale+alpha, RGB, and RGBA at both 8-bit and 16-bit
/// sample depths. Enforces every limit in `limits`, validates every chunk
/// CRC-32, and reconstructs all five RFC 2083 scanline filters.
///
/// # Errors
///
/// Returns a [`DecodeError`] when the input exceeds `limits`, fails signature
/// or CRC checks, uses an unsupported bit depth/color type/interlace mode, or
/// contains malformed zlib or scanline filter data.
pub fn decode(bytes: &[u8], limits: DecodeLimits) -> Result<DecodedPng, DecodeError> {
    let (hdr, idat) = parse_chunks(bytes, limits, true)?;
    let w = usize::try_from(hdr.width).map_err(|_| DecodeError::new(DecodeErrorKind::TooLarge))?;
    let h = usize::try_from(hdr.height).map_err(|_| DecodeError::new(DecodeErrorKind::TooLarge))?;
    let row_bytes = w
        .checked_mul(hdr.bpp)
        .ok_or_else(|| DecodeError::new(DecodeErrorKind::TooLarge))?;
    let stride = row_bytes
        .checked_add(1)
        .ok_or_else(|| DecodeError::new(DecodeErrorKind::TooLarge))?;
    let raw_len = stride
        .checked_mul(h)
        .ok_or_else(|| DecodeError::new(DecodeErrorKind::TooLarge))?;
    let out_bytes = row_bytes
        .checked_mul(h)
        .ok_or_else(|| DecodeError::new(DecodeErrorKind::TooLarge))?;
    let inflate_peak = idat
        .len()
        .checked_add(raw_len)
        .ok_or_else(|| DecodeError::new(DecodeErrorKind::TooLarge))?;
    let unfilter_peak = row_bytes
        .checked_mul(2)
        .and_then(|rows| rows.checked_add(raw_len))
        .and_then(|n| n.checked_add(out_bytes))
        .ok_or_else(|| DecodeError::new(DecodeErrorKind::TooLarge))?;
    if inflate_peak > limits.max_working_bytes || unfilter_peak > limits.max_working_bytes {
        return Err(DecodeError::new(DecodeErrorKind::TooLarge));
    }

    let mut raw = Vec::new();
    DeflateCodec
        .decompress_into(&idat, raw_len, &mut raw)
        .map_err(|_| DecodeError::new(DecodeErrorKind::Malformed))?;
    drop(idat);
    if raw.len() != raw_len {
        return Err(DecodeError::new(DecodeErrorKind::Malformed));
    }

    let mut prev = vec![0u8; row_bytes];
    let mut curr = vec![0u8; row_bytes];

    let pixels = if hdr.bit_depth == 8 {
        let mut out = Vec::new();
        out.try_reserve_exact(out_bytes)
            .map_err(|_| DecodeError::new(DecodeErrorKind::Allocation))?;
        for line in raw.chunks_exact(stride) {
            unfilter_scanline(line[0], &line[1..], &prev, &mut curr, hdr.bpp)?;
            out.extend_from_slice(&curr);
            std::mem::swap(&mut prev, &mut curr);
        }
        match hdr.color_type {
            0 => PngPixels::Gray8(out),
            2 => PngPixels::Rgb8(out),
            4 => PngPixels::GrayAlpha8(out),
            6 => PngPixels::Rgba8(out),
            _ => return Err(DecodeError::new(DecodeErrorKind::Unsupported)),
        }
    } else {
        let out_samples = w
            .checked_mul(h)
            .and_then(|n| n.checked_mul(hdr.channels))
            .ok_or_else(|| DecodeError::new(DecodeErrorKind::TooLarge))?;
        let mut out = Vec::new();
        out.try_reserve_exact(out_samples)
            .map_err(|_| DecodeError::new(DecodeErrorKind::Allocation))?;
        for line in raw.chunks_exact(stride) {
            unfilter_scanline(line[0], &line[1..], &prev, &mut curr, hdr.bpp)?;
            for sample in curr.chunks_exact(2) {
                out.push(u16::from_be_bytes([sample[0], sample[1]]));
            }
            std::mem::swap(&mut prev, &mut curr);
        }
        match hdr.color_type {
            0 => PngPixels::Gray16(out),
            2 => PngPixels::Rgb16(out),
            4 => PngPixels::GrayAlpha16(out),
            6 => PngPixels::Rgba16(out),
            _ => return Err(DecodeError::new(DecodeErrorKind::Unsupported)),
        }
    };
    drop(raw);

    Ok(DecodedPng {
        width: hdr.width,
        height: hdr.height,
        pixels,
    })
}

/// Decode a non-interlaced 8-bit PNG stream into packed RGBA8 pixels.
///
/// Enforces every limit in `limits`, validates every chunk CRC-32, and
/// reconstructs all five RFC 2083 scanline filters.
///
/// # Errors
///
/// Returns a [`DecodeError`] when the input exceeds `limits`, fails signature
/// or CRC checks, uses an unsupported bit depth/color type/interlace mode, or
/// contains malformed zlib or scanline filter data.
pub fn decode_rgba(bytes: &[u8], limits: DecodeLimits) -> Result<PngRgba, DecodeError> {
    let (hdr, idat) = parse_chunks(bytes, limits, false)?;
    let w = usize::try_from(hdr.width).map_err(|_| DecodeError::new(DecodeErrorKind::TooLarge))?;
    let h = usize::try_from(hdr.height).map_err(|_| DecodeError::new(DecodeErrorKind::TooLarge))?;
    let row_bytes = w
        .checked_mul(hdr.bpp)
        .ok_or_else(|| DecodeError::new(DecodeErrorKind::TooLarge))?;
    let stride = row_bytes
        .checked_add(1)
        .ok_or_else(|| DecodeError::new(DecodeErrorKind::TooLarge))?;
    let raw_len = stride
        .checked_mul(h)
        .ok_or_else(|| DecodeError::new(DecodeErrorKind::TooLarge))?;
    let rgba_len = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| DecodeError::new(DecodeErrorKind::TooLarge))?;
    // Peak RAM during inflation: `idat` + `raw`.
    let inflate_peak = idat
        .len()
        .checked_add(raw_len)
        .ok_or_else(|| DecodeError::new(DecodeErrorKind::TooLarge))?;
    // Peak RAM during unfiltering: `raw` + `prev` + `curr` + `rgba`.
    let unfilter_peak = row_bytes
        .checked_mul(2)
        .and_then(|rows| rows.checked_add(raw_len))
        .and_then(|n| n.checked_add(rgba_len))
        .ok_or_else(|| DecodeError::new(DecodeErrorKind::TooLarge))?;
    if inflate_peak > limits.max_working_bytes || unfilter_peak > limits.max_working_bytes {
        return Err(DecodeError::new(DecodeErrorKind::TooLarge));
    }

    // No more than `raw_len`: a small stream can expand to 1032 times its size.
    let mut raw = Vec::new();
    DeflateCodec
        .decompress_into(&idat, raw_len, &mut raw)
        .map_err(|_| DecodeError::new(DecodeErrorKind::Malformed))?;
    drop(idat);
    if raw.len() != raw_len {
        return Err(DecodeError::new(DecodeErrorKind::Malformed));
    }

    let mut prev = vec![0u8; row_bytes];
    let mut curr = vec![0u8; row_bytes];
    let mut rgba = Vec::new();
    rgba.try_reserve_exact(rgba_len)
        .map_err(|_| DecodeError::new(DecodeErrorKind::Allocation))?;

    for line in raw.chunks_exact(stride) {
        unfilter_scanline(line[0], &line[1..], &prev, &mut curr, hdr.bpp)?;

        match hdr.bpp {
            1 => {
                for &g in &curr {
                    rgba.extend_from_slice(&[g, g, g, 255]);
                }
            }
            2 => {
                for ga in curr.chunks_exact(2) {
                    rgba.extend_from_slice(&[ga[0], ga[0], ga[0], ga[1]]);
                }
            }
            3 => {
                for rgb in curr.chunks_exact(3) {
                    rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                }
            }
            4 => rgba.extend_from_slice(&curr),
            _ => return Err(DecodeError::new(DecodeErrorKind::Unsupported)),
        }

        std::mem::swap(&mut prev, &mut curr);
    }
    drop(raw);

    Ok(PngRgba {
        width: hdr.width,
        height: hdr.height,
        pixels: rgba,
    })
}

fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let ai = i32::from(a);
    let bi = i32::from(b);
    let ci = i32::from(c);
    let p = ai + bi - ci;
    let pa = (p - ai).abs();
    let pb = (p - bi).abs();
    let pc = (p - ci).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_limits() -> DecodeLimits {
        DecodeLimits {
            max_encoded_bytes: 1 << 20,
            max_dimension: 4096,
            max_pixels: 4 << 20,
            max_working_bytes: 16 << 20,
        }
    }

    #[test]
    fn rgb_and_rgba_roundtrip() {
        let rgb: Vec<u8> = (0u8..48).collect();
        let encoded_rgb = encode_rgb(&rgb, 4, 4).expect("encode rgb");
        let decoded_rgb = decode_rgba(&encoded_rgb, test_limits()).expect("decode rgb");
        assert_eq!(decoded_rgb.dimensions(), (4, 4));
        assert_eq!(decoded_rgb.get_pixel(0, 0), [0, 1, 2, 255]);
        assert_eq!(decoded_rgb.get_pixel(3, 3), [45, 46, 47, 255]);

        let rgba: Vec<u8> = (0u8..64).collect();
        let encoded_rgba = encode_rgba(&rgba, 4, 4).expect("encode rgba");
        let decoded_rgba = decode_rgba(&encoded_rgba, test_limits()).expect("decode rgba");
        assert_eq!(decoded_rgba.dimensions(), (4, 4));
        assert_eq!(decoded_rgba.pixels(), rgba.as_slice());
    }

    #[test]
    fn decodes_all_five_png_scanline_filters() {
        let width = 4usize;
        let height = 5usize;
        let bpp = 4usize;
        let row_bytes = width * bpp;
        let expected: Vec<Vec<u8>> = (0..height)
            .map(|y| {
                (0..row_bytes)
                    .map(|x| {
                        u8::try_from((x * 13 + y * 37 + x * y) % 256).expect("mod 256 fits u8")
                    })
                    .collect()
            })
            .collect();

        let mut raw = Vec::new();
        for y in 0..height {
            let filter = u8::try_from(y).expect("y < 5");
            raw.push(filter);
            for x in 0..row_bytes {
                let cur = expected[y][x];
                let left = if x >= bpp { expected[y][x - bpp] } else { 0 };
                let up = if y > 0 { expected[y - 1][x] } else { 0 };
                let up_left = if y > 0 && x >= bpp {
                    expected[y - 1][x - bpp]
                } else {
                    0
                };
                let encoded = match filter {
                    0 => cur,
                    1 => cur.wrapping_sub(left),
                    2 => cur.wrapping_sub(up),
                    3 => {
                        let avg = u8::try_from(u16::midpoint(u16::from(left), u16::from(up)))
                            .expect("avg fits u8");
                        cur.wrapping_sub(avg)
                    }
                    4 => cur.wrapping_sub(paeth_predictor(left, up, up_left)),
                    _ => unreachable!(),
                };
                raw.push(encoded);
            }
        }
        let compressed = DeflateCodec
            .compress(&raw, CompressionLevel(6))
            .expect("compress filtered scanlines");
        let mut png = Vec::new();
        png.extend_from_slice(&PNG_SIGNATURE);
        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&4u32.to_be_bytes());
        ihdr[4..8].copy_from_slice(&5u32.to_be_bytes());
        ihdr[8] = 8;
        ihdr[9] = 6;
        write_chunk(&mut png, *b"IHDR", &ihdr).expect("ihdr");
        write_chunk(&mut png, *b"IDAT", &compressed).expect("idat");
        write_chunk(&mut png, *b"IEND", &[]).expect("iend");

        let decoded = decode_rgba(&png, test_limits()).expect("decode all filters");
        let flat: Vec<u8> = expected.into_iter().flatten().collect();
        assert_eq!(decoded.pixels(), flat.as_slice());
    }

    #[test]
    fn rejects_bad_crc_and_dimension_limits() {
        let rgb = [10u8; 4 * 4 * 3];
        let mut png = encode_rgb(&rgb, 4, 4).expect("encode");
        let last = png.len() - 1;
        png[last] ^= 0xFF;
        assert_eq!(
            decode_rgba(&png, test_limits())
                .expect_err("bad crc")
                .kind(),
            DecodeErrorKind::Malformed
        );

        let valid = encode_rgb(&rgb, 4, 4).expect("encode");
        let tiny = DecodeLimits {
            max_dimension: 2,
            ..test_limits()
        };
        assert_eq!(
            decode_rgba(&valid, tiny).expect_err("too large").kind(),
            DecodeErrorKind::TooLarge
        );
    }

    #[test]
    fn rejects_unknown_critical_chunk_noncontiguous_idat_and_combined_working_bytes() {
        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&4u32.to_be_bytes());
        ihdr[4..8].copy_from_slice(&4u32.to_be_bytes());
        ihdr[8] = 8;
        ihdr[9] = 6; // RGBA8
        let raw = vec![0u8; (4 * 4 + 1) * 4]; // 68 bytes
        let compressed = DeflateCodec
            .compress(&raw, CompressionLevel(1))
            .expect("compress");

        // Unknown critical chunk (uppercase first letter) must be rejected.
        let mut with_critical = Vec::new();
        with_critical.extend_from_slice(&PNG_SIGNATURE);
        write_chunk(&mut with_critical, *b"IHDR", &ihdr).expect("ihdr");
        write_chunk(&mut with_critical, *b"CRIT", b"x").expect("crit");
        write_chunk(&mut with_critical, *b"IDAT", &compressed).expect("idat");
        write_chunk(&mut with_critical, *b"IEND", &[]).expect("iend");
        assert_eq!(
            decode_rgba(&with_critical, test_limits())
                .expect_err("unknown critical chunk")
                .kind(),
            DecodeErrorKind::Unsupported
        );

        // Non-contiguous IDAT chunks separated by an ancillary chunk must be rejected.
        let split = compressed.len() / 2;
        let mut split_idat = Vec::new();
        split_idat.extend_from_slice(&PNG_SIGNATURE);
        write_chunk(&mut split_idat, *b"IHDR", &ihdr).expect("ihdr");
        write_chunk(&mut split_idat, *b"IDAT", &compressed[..split]).expect("idat1");
        write_chunk(&mut split_idat, *b"tEXt", b"k\0v").expect("text");
        write_chunk(&mut split_idat, *b"IDAT", &compressed[split..]).expect("idat2");
        write_chunk(&mut split_idat, *b"IEND", &[]).expect("iend");
        assert_eq!(
            decode_rgba(&split_idat, test_limits())
                .expect_err("non-contiguous IDAT")
                .kind(),
            DecodeErrorKind::Malformed
        );

        // Working-bytes budget must account for combined peak (`raw + 2*row + rgba`).
        // Here `raw=68`, `rgba=64`, `2*row=32` => peak 164 bytes; budget 100 lets each
        // individual buffer fit (`68 <= 100`, `64 <= 100`) while combined exceeds budget.
        let rgba = [42u8; 4 * 4 * 4];
        let valid = encode_rgba(&rgba, 4, 4).expect("encode");
        let tight = DecodeLimits {
            max_working_bytes: 100,
            ..test_limits()
        };
        assert_eq!(
            decode_rgba(&valid, tight)
                .expect_err("combined working bytes")
                .kind(),
            DecodeErrorKind::TooLarge
        );
    }

    #[test]
    fn gray8_and_native_format_preserving_roundtrips() {
        let gray: Vec<u8> = (0u8..16).map(|v| v * 17).collect();
        let encoded = encode_gray(&gray, 4, 4).expect("encode gray");
        let native = decode(&encoded, test_limits()).expect("decode gray native");
        assert_eq!(native.dimensions(), (4, 4));
        assert_eq!(native.bit_depth(), 8);
        assert_eq!(native.channels(), 1);
        assert_eq!(native.pixels(), &PngPixels::Gray8(gray.clone()));

        let widened = decode_rgba(&encoded, test_limits()).expect("decode gray as rgba");
        assert_eq!(widened.get_pixel(1, 0), [17, 17, 17, 255]);
        assert_eq!(widened.get_pixel(3, 3), [255, 255, 255, 255]);

        let rgb: Vec<u8> = (0u8..12).collect();
        let rgb_png = encode_rgb(&rgb, 2, 2).expect("encode rgb");
        let dec_rgb = decode(&rgb_png, test_limits()).expect("decode rgb native");
        assert_eq!(dec_rgb.bit_depth(), 8);
        assert_eq!(dec_rgb.channels(), 3);
        assert_eq!(dec_rgb.into_pixels(), PngPixels::Rgb8(rgb));

        let rgba: Vec<u8> = (0u8..16).collect();
        let rgba_png = encode_rgba(&rgba, 2, 2).expect("encode rgba");
        let dec_rgba = decode(&rgba_png, test_limits()).expect("decode rgba native");
        assert_eq!(dec_rgba.bit_depth(), 8);
        assert_eq!(dec_rgba.channels(), 4);
        assert_eq!(dec_rgba.into_pixels(), PngPixels::Rgba8(rgba));
    }

    #[test]
    fn sixteen_bit_roundtrips_preserve_full_u16_precision_and_all_filters() {
        let gray16: Vec<u16> = vec![
            0x0000, 0x0001, 0x0102, 0x1234, 0x7FFF, 0x8000, 0x80FF, 0xFE01, 0xFFFF,
        ];
        let png_g16 = encode_gray16(&gray16, 3, 3).expect("encode gray16");
        let dec_g16 = decode(&png_g16, test_limits()).expect("decode gray16");
        assert_eq!(dec_g16.dimensions(), (3, 3));
        assert_eq!(dec_g16.bit_depth(), 16);
        assert_eq!(dec_g16.channels(), 1);
        assert_eq!(dec_g16.pixels(), &PngPixels::Gray16(gray16));

        // `decode_rgba` remains 8-bit only and rejects 16-bit as Unsupported.
        assert_eq!(
            decode_rgba(&png_g16, test_limits())
                .expect_err("decode_rgba rejects 16-bit")
                .kind(),
            DecodeErrorKind::Unsupported
        );

        let rgb16: Vec<u16> = vec![0x0001, 0x0203, 0x0405, 0xF00D, 0xBEEF, 0xCAFE];
        let png_rgb16 = encode_rgb16(&rgb16, 2, 1).expect("encode rgb16");
        let dec_rgb16 = decode(&png_rgb16, test_limits()).expect("decode rgb16");
        assert_eq!(dec_rgb16.bit_depth(), 16);
        assert_eq!(dec_rgb16.channels(), 3);
        assert_eq!(dec_rgb16.into_pixels(), PngPixels::Rgb16(rgb16));

        let rgba16: Vec<u16> = vec![
            0x0000, 0x1111, 0x2222, 0xFFFF, 0xAAAA, 0xBBBB, 0xCCCC, 0x5555,
        ];
        let png_rgba16 = encode_rgba16(&rgba16, 2, 1).expect("encode rgba16");
        let dec_rgba16 = decode(&png_rgba16, test_limits()).expect("decode rgba16");
        assert_eq!(dec_rgba16.bit_depth(), 16);
        assert_eq!(dec_rgba16.channels(), 4);
        assert_eq!(dec_rgba16.into_pixels(), PngPixels::Rgba16(rgba16));

        // Exercise all 5 scanline filters on 16-bit GrayAlpha (color type 4, bpp = 4).
        let width = 3usize;
        let height = 5usize;
        let channels = 2usize;
        let bpp = channels * 2;
        let row_bytes = width * bpp;
        let expected_samples: Vec<u16> = (0..(width * height * channels))
            .map(|i| u16::try_from((i * 1021 + 257) % 65536).expect("mod 65536 fits u16"))
            .collect();
        let expected_rows: Vec<Vec<u8>> = expected_samples
            .chunks_exact(width * channels)
            .map(|row| row.iter().flat_map(|s| s.to_be_bytes()).collect())
            .collect();

        let mut raw = Vec::new();
        for y in 0..height {
            let filter = u8::try_from(y).expect("y < 5");
            raw.push(filter);
            for x in 0..row_bytes {
                let cur = expected_rows[y][x];
                let left = if x >= bpp {
                    expected_rows[y][x - bpp]
                } else {
                    0
                };
                let up = if y > 0 { expected_rows[y - 1][x] } else { 0 };
                let up_left = if y > 0 && x >= bpp {
                    expected_rows[y - 1][x - bpp]
                } else {
                    0
                };
                let encoded = match filter {
                    0 => cur,
                    1 => cur.wrapping_sub(left),
                    2 => cur.wrapping_sub(up),
                    3 => {
                        let avg = u8::try_from(u16::midpoint(u16::from(left), u16::from(up)))
                            .expect("avg fits u8");
                        cur.wrapping_sub(avg)
                    }
                    4 => cur.wrapping_sub(paeth_predictor(left, up, up_left)),
                    _ => unreachable!(),
                };
                raw.push(encoded);
            }
        }
        let compressed = DeflateCodec
            .compress(&raw, CompressionLevel(6))
            .expect("compress 16-bit gray+alpha");
        let mut png = Vec::new();
        png.extend_from_slice(&PNG_SIGNATURE);
        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&3u32.to_be_bytes());
        ihdr[4..8].copy_from_slice(&5u32.to_be_bytes());
        ihdr[8] = 16;
        ihdr[9] = 4; // GrayAlpha16
        write_chunk(&mut png, *b"IHDR", &ihdr).expect("ihdr");
        write_chunk(&mut png, *b"IDAT", &compressed).expect("idat");
        write_chunk(&mut png, *b"IEND", &[]).expect("iend");

        let dec_ga16 = decode(&png, test_limits()).expect("decode filtered gray_alpha16");
        assert_eq!(dec_ga16.dimensions(), (3, 5));
        assert_eq!(dec_ga16.bit_depth(), 16);
        assert_eq!(dec_ga16.channels(), 2);
        assert_eq!(
            dec_ga16.into_pixels(),
            PngPixels::GrayAlpha16(expected_samples)
        );

        // Working-bytes budget enforcement for 16-bit decode.
        let tight = DecodeLimits {
            max_working_bytes: 120,
            ..test_limits()
        };
        assert_eq!(
            decode(&png, tight)
                .expect_err("16-bit working bytes exceeded")
                .kind(),
            DecodeErrorKind::TooLarge
        );
    }
}
