//! Facade: owns the concrete array types, so it may add inherent methods and operators.
use core::ops::{Add, Deref};
use nd_core::{AsArrayMut, AsArrayRef, Dense1, RawParts};

pub struct ArrayRef<A, L>(RawParts<A, L>);
pub struct Array<A> {
    data: Vec<A>,
    aref: ArrayRef<A, Dense1>,
}

impl<A: Clone> Array<A> {
    pub fn from_vec(mut data: Vec<A>) -> Self {
        let ptr = core::ptr::NonNull::new(data.as_mut_ptr()).unwrap();
        let aref = ArrayRef(RawParts { ptr, layout: Dense1(data.len()) });
        Array { data, aref }
    }
    pub fn to_vec(&self) -> Vec<A> {
        self.data.clone()
    }
}

impl<A> Deref for Array<A> {
    type Target = ArrayRef<A, Dense1>;
    fn deref(&self) -> &Self::Target {
        &self.aref
    }
}

// Inherent method on a facade-owned type: allowed.
impl<A, L: nd_core::Layout> ArrayRef<A, L> {
    pub fn len(&self) -> usize {
        self.0.layout.len()
    }
}

// Operator on facade-owned types: allowed.
impl<A: Copy + Add<Output = A>> Add for &ArrayRef<A, Dense1> {
    type Output = Array<A>;
    fn add(self, rhs: Self) -> Array<A> {
        let v = (0..self.len()).map(|i| *self.get(i).unwrap() + *rhs.get(i).unwrap()).collect();
        Array::from_vec(v)
    }
}

impl<A, L: nd_core::Layout> AsArrayRef for ArrayRef<A, L> {
    type Elem = A;
    type Layout = L;
    fn raw_parts(&self) -> RawParts<A, L> {
        RawParts { ptr: self.0.ptr, layout: self.0.layout.clone() }
    }
}
impl<A> AsArrayRef for Array<A> {
    type Elem = A;
    type Layout = Dense1;
    fn raw_parts(&self) -> RawParts<A, Dense1> {
        self.aref.raw_parts()
    }
}
impl<A> AsArrayMut for Array<A> {
    fn raw_parts_mut(&mut self) -> RawParts<A, Dense1> {
        self.aref.raw_parts()
    }
}

// The failing alternative: a facade trying to add an operator to a core-owned type.
#[cfg(feature = "orphan")]
impl<A: Copy + Add<Output = A>, L> Add for nd_core::RawParts<A, L> {
    type Output = Self;
    fn add(self, _rhs: Self) -> Self {
        self
    }
}
