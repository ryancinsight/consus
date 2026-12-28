use alloc::string::String;
use alloc::vec::Vec;

use crate::highlevel::file::UnifiedBackend;
use consus_core::{Attribute, AttributeValue, Error, Result};

/// The attributes of a group or dataset.
///
/// [`File::attributes`](crate::File::attributes),
/// [`Group::attributes`](crate::Group::attributes) and
/// [`Dataset::attributes`](crate::Dataset::attributes) give this.
///
/// ```no_run
/// use consus::{AttributeValue, File};
///
/// let file = File::create("experiment.h5")?;
/// file.attributes().set("title", "Cooling")?;
/// let run = file.create_group("run")?;
/// run.attributes().set("temperatures", [293.0, 77.0])?;
/// let title = file.attributes().get("title")?;
/// assert_eq!(title, AttributeValue::from("Cooling"));
/// # Ok::<(), consus::Error>(())
/// ```
#[derive(Clone, Copy)]
pub struct Attributes<'a> {
    backend: &'a dyn UnifiedBackend,
    path: &'a str,
}

impl<'a> Attributes<'a> {
    pub(crate) fn new(backend: &'a dyn UnifiedBackend, path: &'a str) -> Self {
        Self { backend, path }
    }

    /// The names of the attributes, also of those whose value cannot be read.
    ///
    /// # Errors
    ///
    /// [`Error::UnsupportedFeature`] if the backend has no attributes, and the errors of
    /// a malformed file.
    pub fn names(&self) -> Result<Vec<String>> {
        let mut names = Vec::new();
        self.backend
            .for_each_attribute_at(self.path, &mut |name, _| {
                names.push(name.into());
                true
            })?;
        Ok(names)
    }

    /// The value of the attribute `name`.
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`] if there is no attribute of that name.
    /// [`Error::UnsupportedFeature`] if [`AttributeValue`] cannot have its value. The
    /// errors of [`Self::names`].
    pub fn get(&self, name: &str) -> Result<AttributeValue> {
        let mut found = None;
        self.backend
            .for_each_attribute_at(self.path, &mut |other, attribute| {
                if other == name {
                    found = Some(attribute);
                }
                found.is_none()
            })?;
        match found {
            Some(attribute) => Ok(attribute?.value),
            None => Err(Error::NotFound {
                path: format!("{}@{name}", self.path),
            }),
        }
    }

    /// All attributes, with the datatypes that they have in the file.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::get`] for the first attribute whose value cannot be read.
    pub fn read(&self) -> Result<Vec<Attribute>> {
        let mut attributes = Vec::new();
        let mut failed = Ok(());
        self.backend
            .for_each_attribute_at(self.path, &mut |_, attribute| {
                match attribute {
                    Ok(attribute) => attributes.push(attribute),
                    Err(error) => failed = Err(error),
                }
                failed.is_ok()
            })?;
        failed.map(|()| attributes)
    }

    /// Set the attribute `name`, in place of one that has that name.
    ///
    /// Integers have 64 bits in the file and floats are `f64`, whatever type `value` was
    /// made from. `u8` numbers are integers too. [`AttributeValue::Bytes`] is for bytes.
    ///
    /// # Errors
    ///
    /// [`Error::ReadOnly`] if the file is open for reading, and
    /// [`Error::UnsupportedFeature`] if the format does not take the name or value, or
    /// the backend does not write attributes.
    pub fn set(&self, name: &str, value: impl Into<AttributeValue>) -> Result<()> {
        self.backend.set_attribute(self.path, name, &value.into())
    }
}
