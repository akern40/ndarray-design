//! Core: traits plus one minimal concrete exchange struct. No operators, no inherent API.
#![no_std]
use core::ptr::NonNull;

/// The exchange representation: what any array crate can hand to any library.
#[derive(Clone, Copy, Debug)]
pub struct RawParts<A, L> {
    pub ptr: NonNull<A>,
    pub layout: L,
}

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

/// Library authors write against these traits, not against a concrete array type.
pub trait AsArrayRef {
    type Elem;
    type Layout: Layout;
    fn raw_parts(&self) -> RawParts<Self::Elem, Self::Layout>;
    fn get(&self, i: usize) -> Option<&Self::Elem> {
        let p = self.raw_parts();
        // SAFETY (mockup): Dense1 is contiguous and `i` is bounds-checked.
        (i < p.layout.len()).then(|| unsafe { &*p.ptr.as_ptr().add(i) })
    }
}
pub trait AsArrayMut: AsArrayRef {
    fn raw_parts_mut(&mut self) -> RawParts<Self::Elem, Self::Layout>;
}

