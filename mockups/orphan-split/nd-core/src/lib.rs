//! Core: the concrete ref/owned types, their operators, and the behaviour traits.
//! Everything that needs an inherent impl or an operator must live here (orphan rule).
#![no_std]
extern crate alloc;
use alloc::vec::Vec;
use core::ops::{Add, Deref};
use core::ptr::NonNull;

pub trait Layout: Clone {
    fn shape(&self) -> &[usize];
    fn len(&self) -> usize {
        self.shape().iter().product()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Dense1(pub usize);
impl Layout for Dense1 {
    fn shape(&self) -> &[usize] {
        core::slice::from_ref(&self.0)
    }
}

/// The quick form, like `&[T]`: library authors can write `&ArrayRef<A, L>`.
pub struct ArrayRef<A, L> {
    ptr: NonNull<A>,
    layout: L,
}

impl<A, L: Layout> ArrayRef<A, L> {
    pub fn len(&self) -> usize {
        self.layout.len()
    }
    pub fn get(&self, i: usize) -> Option<&A> {
        // SAFETY (mockup): Dense1-like contiguous data; `i` is bounds-checked.
        (i < self.len()).then(|| unsafe { &*self.ptr.as_ptr().add(i) })
    }
}

/// Owned arrays must be in core too: `&a + &b` returns one, and core can't name facade types.
pub struct Array<A> {
    data: Vec<A>,
    aref: ArrayRef<A, Dense1>,
}

impl<A> Array<A> {
    pub fn from_vec(mut data: Vec<A>) -> Self {
        let ptr = NonNull::new(data.as_mut_ptr()).unwrap();
        let aref = ArrayRef { ptr, layout: Dense1(data.len()) };
        Array { data, aref }
    }
    pub fn as_slice(&self) -> &[A] {
        &self.data
    }
}

impl<A> Deref for Array<A> {
    type Target = ArrayRef<A, Dense1>;
    fn deref(&self) -> &Self::Target {
        &self.aref
    }
}

impl<A: Copy + Add<Output = A>> Add for &ArrayRef<A, Dense1> {
    type Output = Array<A>;
    fn add(self, rhs: Self) -> Array<A> {
        let v = (0..self.len()).map(|i| *self.get(i).unwrap() + *rhs.get(i).unwrap()).collect();
        Array::from_vec(v)
    }
}

/// The behaviour form, like `impl AsRef<[T]>`: for generic code and foreign array crates.
pub trait AsArrayRef {
    type Elem;
    type Layout: Layout;
    fn as_array_ref(&self) -> &ArrayRef<Self::Elem, Self::Layout>;
}
impl<A, L: Layout> AsArrayRef for ArrayRef<A, L> {
    type Elem = A;
    type Layout = L;
    fn as_array_ref(&self) -> &Self {
        self
    }
}
impl<A> AsArrayRef for Array<A> {
    type Elem = A;
    type Layout = Dense1;
    fn as_array_ref(&self) -> &ArrayRef<A, Dense1> {
        self
    }
}
