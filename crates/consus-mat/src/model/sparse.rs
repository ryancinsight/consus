//! MATLAB sparse matrix model (CSC format).

#[cfg(feature = "alloc")]
use alloc::{format, string::String, vec::Vec};

#[cfg(feature = "alloc")]
use crate::error::MatError;

/// Class of the values of a sparse matrix.
///
/// MATLAB has no other sparse class in a Level 5 file: `mxSPARSE_CLASS` holds
/// doubles, or logicals when the logical array flag is set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MatSparseClass {
    /// `sparse double`, real or complex.
    Double,
    /// `sparse logical`.
    Logical,
}

/// MATLAB sparse matrix in CSC (compressed sparse column) format.
///
/// ## Invariants
///
/// - `col_ptrs.len() == ncols + 1`.
/// - `row_indices.len() == col_ptrs[ncols] as usize` (number of stored non-zeros).
/// - `real_data.len() == row_indices.len() * 8` (f64, 8 bytes per non-zero).
/// - `imag_data`, when present, has the same length as `real_data`.
/// - When `class` is [`MatSparseClass::Logical`], `imag_data` is `None`. The
///   reader stores each logical value as the f64 1.0 or 0.0.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq)]
pub struct MatSparseArray {
    /// Number of rows.
    pub nrows: usize,
    /// Number of columns.
    pub ncols: usize,
    /// Class of the values.
    pub class: MatSparseClass,
    /// Row index of each stored element (0-based, CSC `ir` array).
    pub row_indices: Vec<i32>,
    /// Column start pointers (CSC `jc` array); length = `ncols + 1`.
    pub col_ptrs: Vec<i32>,
    /// Raw f64 bytes for real non-zero values (little-endian, 8 bytes each).
    pub real_data: Vec<u8>,
    /// Raw f64 bytes for imaginary non-zero values, present for complex sparse.
    pub imag_data: Option<Vec<u8>>,
}

#[cfg(feature = "alloc")]
impl MatSparseArray {
    /// Construct a `sparse double` array after validating CSC and payload
    /// invariants.
    pub fn new(
        nrows: usize,
        ncols: usize,
        row_indices: Vec<i32>,
        col_ptrs: Vec<i32>,
        real_data: Vec<u8>,
        imag_data: Option<Vec<u8>>,
    ) -> Result<Self, MatError> {
        let array = Self {
            nrows,
            ncols,
            class: MatSparseClass::Double,
            row_indices,
            col_ptrs,
            real_data,
            imag_data,
        };
        array.validate()?;
        Ok(array)
    }

    /// Construct a `sparse logical` array after validating CSC and payload
    /// invariants.
    ///
    /// `real_data` holds the f64 bytes of 1.0 or 0.0 for each stored element.
    pub fn new_logical(
        nrows: usize,
        ncols: usize,
        row_indices: Vec<i32>,
        col_ptrs: Vec<i32>,
        real_data: Vec<u8>,
    ) -> Result<Self, MatError> {
        let double = Self::new(nrows, ncols, row_indices, col_ptrs, real_data, None)?;
        Ok(Self {
            class: MatSparseClass::Logical,
            ..double
        })
    }

    /// Validate structural and byte-length invariants.
    pub fn validate(&self) -> Result<(), MatError> {
        if self.col_ptrs.len() != self.ncols + 1 {
            return Err(MatError::ShapeError(format!(
                "sparse: jc.len() {} != ncols+1 {}",
                self.col_ptrs.len(),
                self.ncols + 1
            )));
        }

        let nnz_i32 = *self.col_ptrs.last().ok_or_else(|| {
            MatError::ShapeError(format!(
                "sparse: jc.len() {} != ncols+1 {}",
                self.col_ptrs.len(),
                self.ncols + 1
            ))
        })?;

        if nnz_i32 < 0 {
            return Err(MatError::ShapeError(format!(
                "sparse: jc[ncols] {} is negative",
                nnz_i32
            )));
        }

        let nnz = nnz_i32 as usize;

        if self.row_indices.len() != nnz {
            return Err(MatError::ShapeError(format!(
                "sparse: ir.len() {} != nnz {}",
                self.row_indices.len(),
                nnz
            )));
        }

        if self.real_data.len() != nnz * 8 {
            return Err(MatError::ShapeError(format!(
                "sparse: real_data.len() {} != nnz*8 {}",
                self.real_data.len(),
                nnz * 8
            )));
        }

        if let Some(imag_data) = &self.imag_data
            && imag_data.len() != self.real_data.len()
        {
            return Err(MatError::ShapeError(format!(
                "sparse: imag_data.len() {} != real_data.len() {}",
                imag_data.len(),
                self.real_data.len()
            )));
        }

        if self.class == MatSparseClass::Logical && self.imag_data.is_some() {
            return Err(MatError::ShapeError(String::from(
                "sparse: a logical matrix has no imaginary part",
            )));
        }

        for (idx, &row) in self.row_indices.iter().enumerate() {
            if row < 0 {
                return Err(MatError::ShapeError(format!(
                    "sparse: ir[{idx}] {} is negative",
                    row
                )));
            }
            if row as usize >= self.nrows {
                return Err(MatError::ShapeError(format!(
                    "sparse: ir[{idx}] {} >= nrows {}",
                    row, self.nrows
                )));
            }
        }

        let mut prev = 0i32;
        for (idx, &ptr) in self.col_ptrs.iter().enumerate() {
            if ptr < 0 {
                return Err(MatError::ShapeError(format!(
                    "sparse: jc[{idx}] {} is negative",
                    ptr
                )));
            }
            if idx > 0 && ptr < prev {
                return Err(MatError::ShapeError(format!(
                    "sparse: jc[{idx}] {} < jc[{}] {}",
                    ptr,
                    idx - 1,
                    prev
                )));
            }
            prev = ptr;
        }

        Ok(())
    }

    /// Number of stored non-zero elements.
    pub fn nnz(&self) -> usize {
        self.row_indices.len()
    }

    /// Whether the values are logical.
    pub fn is_logical(&self) -> bool {
        self.class == MatSparseClass::Logical
    }

    /// Whether the sparse array has an imaginary component.
    pub fn is_complex(&self) -> bool {
        self.imag_data.is_some()
    }
}

#[cfg(feature = "alloc")]
#[cfg(test)]
mod tests {
    use super::*;
    use consus_core::test_support::assert_rejects;

    fn valid_sparse() -> MatSparseArray {
        MatSparseArray::new(
            3,
            3,
            vec![0i32, 2i32],
            vec![0i32, 1i32, 1i32, 2i32],
            [5.0f64.to_le_bytes(), 7.0f64.to_le_bytes()].concat(),
            None,
        )
        .unwrap()
    }

    #[test]
    fn nnz_returns_stored_count() {
        let sa = valid_sparse();
        assert_eq!(sa.nnz(), 2);
    }

    #[test]
    fn is_complex_false_when_real_only() {
        assert!(!valid_sparse().is_complex());
    }

    #[test]
    fn is_complex_true_when_imag_present() {
        let imag = [0.0f64.to_le_bytes(), 1.0f64.to_le_bytes()].concat();
        let sa = MatSparseArray::new(
            3,
            3,
            vec![0, 2],
            vec![0, 1, 1, 2],
            [5.0f64.to_le_bytes(), 7.0f64.to_le_bytes()].concat(),
            Some(imag),
        )
        .unwrap();
        assert!(sa.is_complex());
    }

    #[test]
    fn new_logical_sets_the_class_and_rejects_an_imaginary_part() {
        let ones = [1.0f64.to_le_bytes(); 2].concat();
        let sa =
            MatSparseArray::new_logical(3, 3, vec![0, 2], vec![0, 1, 1, 2], ones.clone()).unwrap();
        assert!(sa.is_logical());
        assert!(!valid_sparse().is_logical());

        let complex = MatSparseArray {
            imag_data: Some(ones),
            ..sa
        };
        assert_rejects(
            &complex.validate(),
            "shape error: sparse: a logical matrix has no imaginary part",
        );
    }

    #[test]
    fn validate_jc_wrong_length_returns_error() {
        let err = MatSparseArray::new(
            3,
            3,
            vec![0, 2],
            vec![0, 1, 2],
            [5.0f64.to_le_bytes(), 7.0f64.to_le_bytes()].concat(),
            None,
        );
        assert_rejects(&err, "shape error: sparse: jc.len() 3 != ncols+1 4");
    }

    #[test]
    fn validate_ir_wrong_length_returns_error() {
        let err = MatSparseArray::new(
            3,
            3,
            vec![0, 1, 2],
            vec![0, 1, 1, 2],
            [5.0f64.to_le_bytes(), 7.0f64.to_le_bytes()].concat(),
            None,
        );
        assert_rejects(&err, "shape error: sparse: ir.len() 3 != nnz 2");
    }

    #[test]
    fn validate_real_data_wrong_length_returns_error() {
        let err = MatSparseArray::new(
            3,
            3,
            vec![0, 2],
            vec![0, 1, 1, 2],
            5.0f64.to_le_bytes().to_vec(),
            None,
        );
        assert_rejects(&err, "shape error: sparse: real_data.len() 8 != nnz*8 16");
    }

    #[test]
    fn validate_row_index_out_of_bounds_returns_error() {
        let err = MatSparseArray::new(
            3,
            3,
            vec![0, 5],
            vec![0, 1, 1, 2],
            [5.0f64.to_le_bytes(), 7.0f64.to_le_bytes()].concat(),
            None,
        );
        assert_rejects(&err, "shape error: sparse: ir[1] 5 >= nrows 3");
    }

    #[test]
    fn validate_non_monotone_jc_returns_error() {
        let err = MatSparseArray::new(
            3,
            3,
            vec![0, 2],
            vec![0, 2, 1, 2],
            [5.0f64.to_le_bytes(), 7.0f64.to_le_bytes()].concat(),
            None,
        );
        assert_rejects(&err, "shape error: sparse: jc[2] 1 < jc[1] 2");
    }
}
