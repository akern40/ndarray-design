# Crate map (draft)

Maps the `layout-spike` branch (akern40/ndarray, 42ae588a) onto the layered crates from
`niche-exploration.md`. Crate names are placeholders. Nothing here is decided beyond the
three-layer split.

## Crates

```mermaid
graph BT
    layout["nd-layout<br/>no_std, no alloc"]
    core["nd-core<br/>no_std, optional alloc"]
    facade["ndarray<br/>facade"]
    sparse["nd-sparse"]
    interop["nd-dlpack / nd-arrow / numpy"]
    linalg["ndarray-linalg, ndarray-stats"]
    gpu["GPU storage crates"]
    named["named / labelled axes"]

    core --> layout
    facade --> core
    sparse --> core
    interop --> core
    gpu --> core
    linalg --> facade
    named --> facade
```

Arrows point at the dependency. Add-on crates depend on the lowest layer they need:
storage and interop crates on `nd-core`, end-user crates on `ndarray`.

## nd-layout: index → offset

Knows shapes, strides and axes. Never mentions memory, elements or storage.

| Item | Kind | Spike location | Notes |
|---|---|---|---|
| `Rank`, `RAdd`, `RMax` | traits | `layout/rank.rs` | Axis count only |
| `ConstRank<N>`, `DynRank`, `R0`..`R6` | structs / aliases | `layout/rank.rs` | |
| `Ranked` | trait | `layout/ranked.rs` | `type NDim: Rank`, `ndim()` |
| `Layout: Ranked + Clone` | trait | `layout/traits.rs` | shape, len, `offset(index)`, index iteration |
| `AxisOps: Layout` | trait | `layout/traits.rs` | By-value ops with per-op output types |
| `Strided: Layout` | trait | `layout/traits.rs` | strides, contiguity, overlap |
| `StridedLayout<D>` | struct | `layout/strided.rs` | Today's dim + strides |
| `ExtStrided<Sh, St, O>` | struct | `layout/const_strided.rs` | Const/dyn extents; `O` = order guarantee |
| `Extent`, `StrideExtent`, `Const`, `Dyn`, `CStride`, `DynStride` | traits / structs | `layout/const_strided.rs` | |
| `Order`, `RowMajor`, `ColMajor`, `AnyOrder` | trait / structs | `layout/const_strided.rs` | |
| `BlockLayout<D>` | struct | `layout/block.rs` | Tiled, non-strided |
| `Axis`, `Slice`, `ShapeError` | structs | (today's crate root) | Axis handle redesign may replace `Axis` |

## nd-core: offset → element, ownership, array types

| Item | Kind | Spike location | Notes |
|---|---|---|---|
| `Handle` | unsafe trait | `handle.rs` | `offset`, `get`, `get_mut`; impl for `NonNull<A>` |
| `Buffer` | unsafe trait | `buffer.rs` | `type Handle`, `origin`, bounds, `clone_buf` |
| `DenseBuf<A>` | struct | `buffer.rs` | Needs `alloc` |
| `Owned<B>`, `Shared<B>`, `Cow<'a, B>` | structs / enum | `storage.rs` | Need `alloc` (`Shared` uses `Arc`) |
| `View<'a, B>`, `ViewMut<'a, B>`, `RawView<B>`, `RawViewMut<B>` | structs | `storage.rs` | No alloc |
| `RawData`, `RawDataMut`, `RawDataClone`, `Data`, `DataMut`, `DataShared` | unsafe traits | `data_traits.rs` | Not sealed |
| `IntoOwned`, `IntoShared` | unsafe traits | `data_traits.rs` | Format-preserving |
| `DataOwned` | unsafe trait | `data_traits.rs` | Planned to dissolve into `FromBuffer` |
| `RawDataSubst` | trait | `data_traits.rs` | Marked for review |
| `ArrayBase<S, L>` | struct | `lib.rs` | Owns layout by value |
| `LayoutRefBase<B, L>` → `RawRefBase` / `ArrayRefBase` | structs | `lib.rs` | Deref targets |
| `Array`, `ArcArray`, `CowArray`, `ArrayView(Mut)`, `RawArrayView(Mut)`, `ArrayRef`, `LayoutRef`, `RawRef` | aliases | `lib.rs` | Dense + `StridedLayout` |
| `NdProducer`, `IntoNdProducer`, `Offset`, `Zip` | traits / struct | `zip/` | Still `Strided`-bound |
| element iterators (`Baseiter`, `ElementsBase(Mut)`) | structs | `iterators/` | Generic over handle |

## ndarray (facade)

Re-exports `nd-core`. Adds: constructors (`zeros`, `from_shape_vec`), `s![]` / `SliceInfo`,
stacking, `dot` via matrixmultiply, and the `rayon`, `serde` and `approx` features.

## Add-ons

- `nd-sparse`: `SparseBuf<A>`, `SparseHandle<A>`, `SparseArray` (spike: `sparse.rs`). Lives
  outside core so it proves third parties can add storage.
- Interop (DLPack, Arrow, NumPy): need foreign-owned storage (an ownership wrapper with a
  deleter), not yet in the spike.
- GPU storage: blocked on `Handle::get -> &A` and `Buffer::clone_buf`, which assume
  host-readable memory.

## Open questions

1. **Orphan rule.** The facade can't add inherent methods or `impl Add for ArrayBase` to
   `nd-core` types (E0117). Options: (a) all methods and operators live in `nd-core`, so core
   is big; (b) `nd-core` is traits (`AsArrayRef`/`AsArrayMut`) plus one minimal exchange struct
   (`RawParts { ptr, layout }`), and the concrete `ArrayBase`/ref types, operators and inherent
   methods live in the facade. Library authors bound on the traits. Compiling mockup of (b):
   `mockups/orphan-split/` (`cargo build -p facade --features orphan` shows the E0117).
   Open for (b): whether `&ArrayRef` function signatures (the README's main argument for a
   ref type) survive when the ref type isn't in the crate library authors depend on.
2. **Views without alloc.** `nd-core` with an optional `alloc` feature, or move `Handle`,
   view storages and ref types down into `nd-layout`.
3. **`Layout::Index: Dimension`** still ties `nd-layout` to the old `Dimension` trait, and
   `StridedLayout<D>` with `IxDyn` allocates. Needs a layout-level index type (roadmap §3.5).
4. **`Zip` / `NdProducer`**: core or facade? They're `Strided`-only today.
5. **Where `Axis`/`Slice` live** if the axis-handle redesign happens.
