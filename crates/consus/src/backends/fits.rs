//! FITS files.

use super::{create_file, has_extension};
use crate::builders::dataset::reverse_elements;
use crate::highlevel::{
    BackendFactory, DatasetCreateSpec, FileOptions, UnifiedBackend, ZeroCopyBytes, zeroed,
};
use alloc::{borrow::Cow, string::String, sync::Arc, vec::Vec};
use consus_core::{
    Attribute, AttributeValue, ByteOrder, ChunkShape, Compression, Datatype, Error, FileRead,
    FileWrite, HasAttributes, NodeType, NumericElement, Result, Selection, Shape,
};
use consus_fits::{
    Bitpix, FITS_CARD_LEN, FitsCard, FitsFile, FitsHeader, encode_image_header, hdu::FitsHduPayload,
};
use consus_io::{Length, ReadAt, StoredArray, WriteAt};
use std::{
    fs::File,
    sync::{Mutex, MutexGuard, PoisonError},
};

/// Opens, changes and creates FITS files.
///
/// The datasets are the HDUs: `/PRIMARY`, `/HDU/1` and so on. The content decides
/// whether a file is FITS, and the extension `fits`, `fit` or `fts` whether to create
/// one.
///
/// The dimensions of an image are in row-major order, as in astropy, so `NAXIS1` is the
/// last. Its elements are the stored numbers, to which `BSCALE` and `BZERO` are not
/// applied. An element of a table is a row, and the heap of a table is not in the
/// dataset. [`consus::fits`](crate::fits) decodes both.
///
/// The attributes of a dataset are the keywords of its header, as
/// [`FitsHeader::attributes`] gives them, and cannot be changed. The root has none.
///
/// A new dataset is an image of 8-bit unsigned integers, of signed integers of 16 to 64
/// bits, or of floats. FITS stores numbers in big-endian order, so the dataset has a
/// big-endian datatype, whatever order the data came in. The HDUs of a new file are
/// created in order. A new file starts with a primary HDU without data, which the
/// dataset `/PRIMARY` replaces if it is the first.
#[derive(Debug, Clone, Copy, Default)]
pub struct FitsBackend;

const FORMAT: &str = "fits";
/// Bytes of a record. An HDU starts and ends with one.
const RECORD: usize = 2880;

impl BackendFactory for FitsBackend {
    fn name(&self) -> &str {
        FORMAT
    }

    fn can_open(&self, path: &str) -> bool {
        let mut start = [0; 9];
        File::open(path).is_ok_and(|file| file.read_at(0, &mut start).is_ok())
            && start == *b"SIMPLE  ="
    }

    fn can_create(&self, path: &str) -> bool {
        has_extension(path, &["fits", "fit", "fts"])
    }

    fn open(&self, path: &str, options: &FileOptions) -> Result<Arc<dyn UnifiedBackend>> {
        let writable = options.is_write();
        let io = File::options().read(true).write(writable).open(path)?;
        let file = FitsFile::open(io.try_clone()?)?;
        let hdus = (0..file.hdu_count())
            .filter_map(|index| file.hdu(index))
            .map(|hdu| Hdu {
                position: hdu.data_span().offset(),
                header: Arc::new(hdu.header().clone()),
                array: match hdu.payload() {
                    FitsHduPayload::Image(image) if image.is_random_groups() => None,
                    FitsHduPayload::Image(image) => {
                        let mut axes = image.shape().current_dims();
                        axes.reverse();
                        Some((image.bitpix().to_datatype(), Shape::fixed(&axes)))
                    }
                    FitsHduPayload::AsciiTable(table) => row(table.row_len(), table.rows()),
                    FitsHduPayload::BinaryTable(table) => row(table.row_len(), table.rows()),
                },
            })
            .collect();
        let last = file
            .hdu_count()
            .checked_sub(1)
            .and_then(|last| file.hdu(last))
            .ok_or_else(|| Error::InvalidFormat {
                message: "FITS file without an HDU".into(),
            })?
            .data_span();
        let end = End {
            data: last.offset() + last.logical_len() as u64,
            record: last.end_offset()?,
        };
        FitsBackend::backend(path, io, hdus, end, writable, false)
    }

    fn create(&self, path: &str, options: &FileOptions) -> Result<Arc<dyn UnifiedBackend>> {
        let mut io = create_file(path, options)?;
        let primary = write_empty_primary(&mut io)?;
        let end = End::of(primary.position, 0)?;
        FitsBackend::backend(path, io, vec![primary], end, true, true)
    }
}

impl FitsBackend {
    fn backend(
        path: &str,
        io: File,
        hdus: Vec<Hdu>,
        end: End,
        writable: bool,
        replaceable_primary: bool,
    ) -> Result<Arc<dyn UnifiedBackend>> {
        let state = State {
            sink: writable.then(|| io.try_clone()).transpose()?,
            hdus,
            end,
            replaceable_primary,
        };
        Ok(Arc::new(Backend(Arc::new(OpenFile {
            path: path.into(),
            io,
            state: Mutex::new(state),
        }))))
    }
}

fn row(length: usize, rows: usize) -> Option<(Datatype, Shape)> {
    let row = Datatype::Opaque {
        size: length,
        tag: Some("fits-row".into()),
    };
    Some((row, Shape::fixed(&[rows])))
}

fn write_empty_primary(io: &mut File) -> Result<Hdu> {
    let header = encode_image_header(Bitpix::U8, &[], true)?;
    io.write_at(0, &header)?;
    io.set_len(header.len() as u64)?;
    Ok(Hdu {
        position: header.len() as u64,
        header: parse(&header)?,
        array: Some((Bitpix::U8.to_datatype(), Shape::fixed(&[0]))),
    })
}

/// The cards of a header that [`encode_image_header`] made.
fn parse(header: &[u8]) -> Result<Arc<FitsHeader>> {
    header
        .chunks_exact(FITS_CARD_LEN)
        .map(FitsCard::parse)
        .take_while(|card| !matches!(card, Ok(card) if card.is_end()))
        .collect::<Result<_>>()
        .map(|cards| Arc::new(FitsHeader::new(cards)))
}

#[derive(Clone)]
struct Backend(Arc<OpenFile>);

struct OpenFile {
    path: String,
    io: File,
    state: Mutex<State>,
}

struct State {
    /// `None` if the file is open for reading.
    sink: Option<File>,
    hdus: Vec<Hdu>,
    end: End,
    /// Whether the only HDU is the one that a new file starts with.
    replaceable_primary: bool,
}

/// Where the last HDU ends. A file can be longer, with zeros, or lack the padding.
#[derive(Clone, Copy)]
struct End {
    /// The end of the data, with the heap of a table.
    data: u64,
    /// The end of the last record, where the next HDU starts.
    record: u64,
}

impl End {
    fn of(position: u64, bytes: usize) -> Result<Self> {
        let data = position.checked_add(bytes as u64);
        let record = data.and_then(|data| data.checked_next_multiple_of(RECORD as u64));
        match (data, record) {
            (Some(data), Some(record)) => Ok(Self { data, record }),
            _ => Err(Error::Overflow),
        }
    }
}

#[derive(Clone)]
struct Hdu {
    /// Position of the data.
    position: u64,
    header: Arc<FitsHeader>,
    /// The elements and the dimensions, or `None` for random groups.
    array: Option<(Datatype, Shape)>,
}

impl OpenFile {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn dataset(&self, path: &str) -> Result<(u64, Datatype, Shape)> {
        let hdu = index_of(path).and_then(|index| self.state().hdus.get(index).cloned());
        let Some(hdu) = hdu else {
            return Err(if is_root(path) {
                Error::InvalidFormat {
                    message: "/ is not a dataset".into(),
                }
            } else {
                Error::NotFound { path: path.into() }
            });
        };
        let (datatype, shape) = hdu.array.ok_or_else(|| Error::UnsupportedFeature {
            feature: "FITS random groups as a dataset".into(),
        })?;
        Ok((hdu.position, datatype, shape))
    }

    /// Append an image with its data, or zeros.
    fn create(&self, spec: &DatasetCreateSpec, data: Option<&[u8]>) -> Result<()> {
        if spec.chunk_shape.is_some() || spec.compression != Compression::None {
            return Err(Error::UnsupportedFeature {
                feature: "chunks or compression of a FITS image".into(),
            });
        }
        if spec.shape.rank() == 0 || spec.shape.has_unlimited() {
            return Err(Error::UnsupportedFeature {
                feature: "FITS image without dimensions or with an unlimited one".into(),
            });
        }
        let (bitpix, swapped) = bitpix_of(&spec.datatype)?;
        let mut axes = spec.shape.current_dims();
        let array = StoredArray {
            position: 0,
            element_size: bitpix.element_size(),
            shape: &spec.shape,
        };
        let bytes = array.byte_len(&Selection::All)?;
        let data = data.map(|data| big_endian(data, swapped, array.element_size));
        if data.as_ref().is_some_and(|data| data.len() != bytes) {
            return Err(Error::ShapeError {
                message: "the data does not have the elements of the shape".into(),
            });
        }
        axes.reverse();

        let mut state = self.state();
        let state = &mut *state;
        let sink = state.sink.as_mut().ok_or(Error::ReadOnly)?;
        let index = if state.replaceable_primary && index_of(&spec.path) == Some(0) {
            0
        } else {
            state.hdus.len()
        };
        if index_of(&spec.path) != Some(index) {
            return Err(Error::UnsupportedFeature {
                feature: format!(
                    "{} in a FITS file whose next dataset is /HDU/{index}",
                    spec.path
                ),
            });
        }
        let length = sink.len()?;
        if length < state.end.data {
            return Err(Error::InvalidFormat {
                message: "the last HDU of the FITS file is cut short".into(),
            });
        }
        let start = if index == 0 { 0 } else { state.end.record };
        let header = encode_image_header(bitpix, &axes, index == 0)?;
        let cards = parse(&header)?;
        let position = start + header.len() as u64;
        let end = End::of(position, bytes)?;
        let written = (|| {
            // The end of the last record, and an image without data, are zeros, as are
            // the bytes that a file can have after its last HDU.
            sink.set_len(end.record)?;
            if let Some(data) = &data {
                sink.write_at(position, data)?;
            }
            sink.write_at(start, &header)
        })();
        if let Err(error) = written {
            // The error of the write says more than one of these.
            let _ = if index == 0 {
                write_empty_primary(sink).map(drop)
            } else {
                // As it was, with zeros after the last HDU.
                sink.set_len(start.min(length))
                    .and_then(|()| sink.set_len(length))
                    .map_err(Error::from)
            };
            return Err(error);
        }
        state.hdus.truncate(index);
        state.hdus.push(Hdu {
            position,
            header: cards,
            array: Some((bitpix.to_datatype(), spec.shape.clone())),
        });
        state.end = end;
        state.replaceable_primary = false;
        Ok(())
    }
}

fn is_root(path: &str) -> bool {
    path.is_empty() || path == "/"
}

fn index_of(path: &str) -> Option<usize> {
    match path.strip_prefix('/')?.split_once('/') {
        None if path == "/PRIMARY" => Some(0),
        Some(("HDU", index)) => index.parse().ok(),
        _ => None,
    }
}

/// The FITS datatype of the same numbers, and whether they have the other byte order.
fn bitpix_of(datatype: &Datatype) -> Result<(Bitpix, bool)> {
    let order = [
        (u8::stored_order(datatype), Bitpix::U8),
        (i16::stored_order(datatype), Bitpix::I16),
        (i32::stored_order(datatype), Bitpix::I32),
        (i64::stored_order(datatype), Bitpix::I64),
        (f32::stored_order(datatype), Bitpix::F32),
        (f64::stored_order(datatype), Bitpix::F64),
    ];
    order
        .into_iter()
        .find_map(|(order, bitpix)| Some((bitpix, order? == ByteOrder::LittleEndian)))
        .ok_or_else(|| Error::UnsupportedFeature {
            feature: format!("FITS image of {datatype:?}"),
        })
}

fn big_endian(data: &[u8], swapped: bool, element_size: usize) -> Cow<'_, [u8]> {
    let mut data = Cow::Borrowed(data);
    if swapped && element_size > 1 {
        reverse_elements(data.to_mut(), element_size);
    }
    data
}

fn no_groups() -> Error {
    Error::UnsupportedFeature {
        feature: "groups in a FITS file".into(),
    }
}

impl UnifiedBackend for Backend {
    fn format(&self) -> &str {
        FORMAT
    }

    fn path(&self) -> &str {
        &self.0.path
    }

    fn file_read(&self) -> &dyn FileRead {
        &*self.0
    }

    fn file_write(&self) -> Option<&dyn FileWrite> {
        None
    }

    fn create_group(&self, path: &str) -> Result<()> {
        if is_root(path) {
            Ok(())
        } else {
            Err(no_groups())
        }
    }

    fn create_dataset(&self, spec: &DatasetCreateSpec) -> Result<()> {
        self.0.create(spec, None)
    }

    fn create_dataset_with_data(&self, spec: &DatasetCreateSpec, data: &[u8]) -> Result<()> {
        self.0.create(spec, Some(data))
    }

    fn read_dataset_zero_copy(&self, _path: &str, _selection: &Selection) -> Result<ZeroCopyBytes> {
        Err(Error::UnsupportedFeature {
            feature: "FITS data without a copy".into(),
        })
    }

    fn for_each_attribute_at(
        &self,
        path: &str,
        visitor: &mut dyn FnMut(&str, Result<Attribute>) -> bool,
    ) -> Result<()> {
        if is_root(path) {
            return Ok(());
        }
        let hdu = index_of(path).and_then(|index| self.0.state().hdus.get(index).cloned());
        let hdu = hdu.ok_or_else(|| Error::NotFound { path: path.into() })?;
        for attribute in hdu.header.attributes()? {
            if !visitor(&attribute.name.clone(), Ok(attribute)) {
                break;
            }
        }
        Ok(())
    }

    fn set_attribute(&self, _path: &str, _name: &str, _value: &AttributeValue) -> Result<()> {
        if self.0.state().sink.is_none() {
            return Err(Error::ReadOnly);
        }
        Err(Error::UnsupportedFeature {
            feature: "change of a FITS header".into(),
        })
    }

    fn read_dataset(&self, path: &str, selection: &Selection) -> Result<ZeroCopyBytes> {
        let (position, datatype, shape) = self.0.dataset(path)?;
        let array = stored(position, &datatype, &shape);
        let bytes = array.byte_len(selection)?;
        // Nothing is allocated for data that the file does not have.
        if let Some(last) = array.byte_len(&Selection::All)?.checked_sub(1) {
            self.0.io.read_at(position + last as u64, &mut [0])?;
        }
        let mut data = zeroed(bytes)?;
        array.read(&self.0.io, selection, &mut data)?;
        Ok(ZeroCopyBytes::Owned(data))
    }

    fn clone_boxed(&self) -> Arc<dyn UnifiedBackend> {
        Arc::new(self.clone())
    }

    fn flush(&self) -> Result<()> {
        match &mut self.0.state().sink {
            Some(sink) => sink.flush(),
            None => Err(Error::ReadOnly),
        }
    }

    fn write_dataset_raw(&self, path: &str, selection: &Selection, data: &[u8]) -> Result<()> {
        let (position, datatype, shape) = self.0.dataset(path)?;
        let mut state = self.0.state();
        let sink = state.sink.as_mut().ok_or(Error::ReadOnly)?;
        stored(position, &datatype, &shape).write(sink, selection, data)
    }
}

fn stored<'a>(position: u64, datatype: &Datatype, shape: &'a Shape) -> StoredArray<'a> {
    StoredArray {
        position,
        // The datatypes of `Hdu` all have a size.
        element_size: datatype.element_size().unwrap_or(1),
        shape,
    }
}

/// The keywords of the HDUs are not attributes of the root.
impl HasAttributes for OpenFile {
    fn num_attributes(&self) -> Result<usize> {
        Ok(0)
    }

    fn has_attribute(&self, _name: &str) -> Result<bool> {
        Ok(false)
    }

    fn attribute_datatype(&self, name: &str) -> Result<Datatype> {
        Err(Error::NotFound { path: name.into() })
    }

    fn read_attribute_raw(&self, name: &str, _buf: &mut [u8]) -> Result<usize> {
        Err(Error::NotFound { path: name.into() })
    }

    fn for_each_attribute(&self, _visitor: &mut dyn FnMut(&str) -> bool) -> Result<()> {
        Ok(())
    }
}

impl FileRead for OpenFile {
    fn format(&self) -> &str {
        FORMAT
    }

    fn exists(&self, path: &str) -> Result<bool> {
        match self.node_type_at(path) {
            Ok(_) => Ok(true),
            Err(Error::NotFound { .. }) => Ok(false),
            Err(error) => Err(error),
        }
    }

    fn node_type_at(&self, path: &str) -> Result<NodeType> {
        if is_root(path) {
            return Ok(NodeType::Group);
        }
        index_of(path)
            .filter(|&index| index < self.state().hdus.len())
            .map(|_| NodeType::Dataset)
            .ok_or_else(|| Error::NotFound { path: path.into() })
    }

    fn num_children_at(&self, path: &str) -> Result<usize> {
        match self.node_type_at(path)? {
            NodeType::Group => Ok(self.state().hdus.len()),
            _ => Err(Error::InvalidFormat {
                message: format!("{path} is not a group"),
            }),
        }
    }

    fn for_each_child_at(
        &self,
        path: &str,
        visitor: &mut dyn FnMut(&str, NodeType) -> bool,
    ) -> Result<()> {
        for index in 0..self.num_children_at(path)? {
            let name = match index {
                0 => "PRIMARY".into(),
                _ => format!("HDU/{index}"),
            };
            if !visitor(&name, NodeType::Dataset) {
                break;
            }
        }
        Ok(())
    }

    fn dataset_datatype(&self, path: &str) -> Result<Datatype> {
        self.dataset(path).map(|(_, datatype, _)| datatype)
    }

    fn dataset_shape(&self, path: &str) -> Result<Shape> {
        self.dataset(path).map(|(_, _, shape)| shape)
    }

    fn dataset_chunk_shape(&self, path: &str) -> Result<Option<ChunkShape>> {
        self.dataset(path).map(|_| None)
    }

    fn dataset_compression(&self, path: &str) -> Result<Compression> {
        self.dataset(path).map(|_| Compression::None)
    }

    fn read_dataset_raw(&self, path: &str, selection: &Selection, buf: &mut [u8]) -> Result<usize> {
        let (position, datatype, shape) = self.dataset(path)?;
        stored(position, &datatype, &shape).read(&self.io, selection, buf)
    }
}
