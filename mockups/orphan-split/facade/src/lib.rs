//! Facade: re-exports core and adds what doesn't need inherent impls on core types.
pub use nd_core::*;

/// Constructors become free functions (or a facade-local extension trait).
pub fn zeros<A: Copy + Default>(n: usize) -> Array<A> {
    Array::from_vec(vec![A::default(); n])
}

/// The failing alternative: an operator on a core-owned type, from outside core.
#[cfg(feature = "orphan")]
impl<A: Copy + core::ops::Sub<Output = A>> core::ops::Sub for &ArrayRef<A, Dense1> {
    type Output = Array<A>;
    fn sub(self, _rhs: Self) -> Array<A> {
        unimplemented!()
    }
}
