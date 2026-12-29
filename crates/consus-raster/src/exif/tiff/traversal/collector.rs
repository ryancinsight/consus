use aequitas::systems::si::{quantities::Length, units::Millimeter};

use super::{
    ByteOrder, DecodeError, DensityUnit, DirectoryKind, MAX_ASCII_BYTES, OpticalExif, OpticalView,
    Rational, malformed, rational_value, too_large,
};

#[derive(Default)]
pub(super) struct OpticalCollector<'a> {
    seen: u8,
    target: Option<usize>,
    make: Option<&'a str>,
    model: Option<&'a str>,
    focal: Option<Rational>,
    equivalent: Option<u16>,
    x: Option<Rational>,
    y: Option<Rational>,
    unit: Option<DensityUnit>,
}

fn assign<const STRICT: bool, T>(
    seen: &mut u8,
    bit: u8,
    slot: &mut Option<T>,
    field: Result<Option<T>, DecodeError>,
) -> Result<(), DecodeError> {
    if *seen & bit != 0 {
        if STRICT {
            return Err(malformed());
        }
        *slot = None;
    } else {
        *seen |= bit;
        *slot = if STRICT {
            field?
        } else {
            field.unwrap_or(None)
        };
    }
    Ok(())
}

fn name<const STRICT: bool>(kind: u16, raw: &[u8]) -> Result<Option<&str>, DecodeError> {
    if kind != 2 {
        return Err(malformed());
    }
    if raw.len() > MAX_ASCII_BYTES {
        return Err(too_large());
    }
    let text = if STRICT {
        // Preserve the original owned API's C-string and whitespace policy.
        let first = raw.split(|&b| b == 0).next().ok_or_else(malformed)?;
        if !first.is_ascii() {
            return Err(malformed());
        }
        first.trim_ascii()
    } else {
        if raw.len() > 128 || raw.last() != Some(&0) {
            return Ok(None);
        }
        let end = raw.iter().position(|&b| b == 0).ok_or_else(malformed)?;
        let (text, padding) = raw.split_at_checked(end).ok_or_else(malformed)?;
        if padding.iter().any(|&b| b != 0) || !text.iter().all(|&b| matches!(b, 32..=126)) {
            return Ok(None);
        }
        text.trim_ascii()
    };
    let text = str::from_utf8(text).map_err(|_| malformed())?;
    Ok((!text.is_empty()).then_some(text))
}

impl<'a> OpticalCollector<'a> {
    pub(super) fn owned(self) -> OpticalExif {
        OpticalExif {
            make: self.make.map(str::to_owned),
            model: self.model.map(str::to_owned),
            focal_length: self.focal,
            focal_length_35mm: self.equivalent,
            focal_plane_x_resolution: self.x,
            focal_plane_y_resolution: self.y,
            focal_plane_resolution_unit: self.unit,
        }
    }

    pub(super) fn view(self) -> OpticalView<'a> {
        let positive = |r: &Rational| r.numerator != 0;
        OpticalView {
            make: self.make,
            model: self.model,
            focal_length: self
                .focal
                .filter(positive)
                .map(|r| Length::from_unit::<Millimeter>(r.as_f64())),
            equivalent_35mm: self
                .equivalent
                .map(|v| Length::from_unit::<Millimeter>(f64::from(v))),
            focal_plane_x: self.x.filter(positive),
            focal_plane_y: self.y.filter(positive),
            focal_plane_unit: self.unit.filter(|u| u.is_physical()),
        }
    }

    pub(super) fn record<const STRICT: bool>(
        &mut self,
        kind: DirectoryKind,
        offset: usize,
        order: ByteOrder,
        tag: u16,
        ty: u16,
        value: &'a [u8],
    ) -> Result<(), DecodeError> {
        let seen = &mut self.seen;
        if kind == DirectoryKind::Root {
            return match tag {
                0x010f => assign::<STRICT, _>(seen, 1, &mut self.make, name::<STRICT>(ty, value)),
                0x0110 => assign::<STRICT, _>(seen, 2, &mut self.model, name::<STRICT>(ty, value)),
                0x8769 => {
                    // parse_pointer validates type and count, and enqueues the target.
                    let ptr = usize::try_from(order.read_long(value)?).map_err(|_| too_large())?;
                    assign::<STRICT, _>(seen, 4, &mut self.target, Ok(Some(ptr)))
                }
                _ => Ok(()),
            };
        }
        if kind != DirectoryKind::Exif || self.target != Some(offset) {
            return Ok(());
        }
        // The checked value slice has count * encoded_width bytes. Type and
        // exact length together require count one, even for inline SHORTs.
        let rational = || {
            if ty != 5 || value.len() != 8 {
                return Err(malformed());
            }
            rational_value(order, value).map(Some)
        };
        let short = || {
            if ty != 3 || value.len() != 2 {
                return Err(malformed());
            }
            order.read_short(value)
        };
        match tag {
            0x920a => assign::<STRICT, _>(seen, 8, &mut self.focal, rational()),
            0xa405 => {
                let mm = short().map(|v| (v != 0).then_some(v));
                assign::<STRICT, _>(seen, 16, &mut self.equivalent, mm)
            }
            0xa20e => assign::<STRICT, _>(seen, 32, &mut self.x, rational()),
            0xa20f => assign::<STRICT, _>(seen, 64, &mut self.y, rational()),
            0xa210 => {
                let unit = short().and_then(|v| DensityUnit::from_exif(v).ok_or_else(malformed));
                assign::<STRICT, _>(seen, 128, &mut self.unit, unit.map(Some))
            }
            _ => Ok(()),
        }
    }
}
