//! A library author (think faer, ndarray-stats) that depends only on nd-core.
use nd_core::AsArrayRef;

pub fn sum<X: AsArrayRef<Elem = f64>>(x: &X) -> f64 {
    let n = nd_core::Layout::len(&x.raw_parts().layout);
    (0..n).map(|i| *x.get(i).unwrap()).sum()
}

#[cfg(test)]
mod tests {
    #[test]
    fn facade_array_reaches_core_only_library() {
        let a = facade::Array::from_vec(vec![1.0, 2.0]);
        let b = facade::Array::from_vec(vec![10.0, 20.0]);
        let c = &*a + &*b; // operator from the facade
        assert_eq!(c.to_vec(), vec![11.0, 22.0]);
        assert_eq!(super::sum(&c), 33.0); // library sees it through the core trait
        assert_eq!(super::sum(&*c), 33.0); // ...or through the ref type
    }
}
