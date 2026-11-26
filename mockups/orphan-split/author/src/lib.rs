//! A library author that depends only on nd-core.
use nd_core::{ArrayRef, AsArrayRef, Dense1};

/// Quick form.
pub fn sum(x: &ArrayRef<f64, Dense1>) -> f64 {
    (0..x.len()).map(|i| *x.get(i).unwrap()).sum()
}

/// Behaviour form.
pub fn sum_any<X: AsArrayRef<Elem = f64, Layout = Dense1> + ?Sized>(x: &X) -> f64 {
    sum(x.as_array_ref())
}

#[cfg(test)]
mod tests {
    #[test]
    fn both_forms_accept_facade_arrays() {
        let a = facade::Array::from_vec(vec![1.0, 2.0]);
        let b = facade::zeros::<f64>(2);
        let c = &*a + &*b;
        assert_eq!(c.as_slice(), &[1.0, 2.0]);
        assert_eq!(super::sum(&c), 3.0); // deref coercion, like &Vec -> &[T]
        assert_eq!(super::sum_any(&c), 3.0);
        assert_eq!(super::sum_any(&*c), 3.0);
    }
}
