# Niche exploration (scratch)

Working notes from niche/positioning discussions. Not decisions unless marked **Decided**.

## Decided

- Stable Rust first. Nightly features matter only as "prototype the semantics on stable now, swap in the language feature later".
- Primary users: library authors first (faer, Burn, CUDA Rust crates, ndarray-linalg/stats); end users through add-on crates.
- Layered crates: `nd-layout` (layout traits, no_std, no alloc) -> `nd-core` (ref/view/raw types, owned arrays, iteration, `Zip`) -> `ndarray` facade (ops, `s![]`, ergonomics). Each layer has its own stability promise. Names are placeholders.

## Open

- Working niche: a small, verified, layout-general core that every Rust array crate can share (exchange core + general layouts + verified parallel splitting). NumPy-style ergonomics and labelled arrays live in other crates.
- Exact item-by-item boundary between the three crates (e.g. do views live in `nd-layout` or `nd-core`?).
- Runtime-typed vs compile-time-typed API split (compile-time cost).

## Language status (checked 2026-11)

| Feature | Status | Relevance |
|---|---|---|
| `Allocator` trait | Stable in 1.100 (Vec/Box only); rest is `allocator_ext` | Usable now for owned storage |
| `f16` / `f128` | `f16` 2026 stabilization goal (LLVM 22); `f128` later | Plan dtype support |
| Polonius alpha | Nightly since 2026-08, stabilization planned | Lending iterators (`windows_mut`) on stable |
| Reborrow / `CoerceShared` | 2026 goal (rust-lang/goals#399) | `view_mut.reborrow()` papercut; shim now |
| Field projections | 2026–28 goal, "virtual places" | Field-of-record views; shim with macros |
| View types | 2026 experiment | Split borrows of an array's parts |
| Generic integers `u<N>` | 2026 MVP goal, N limited to existing widths | Sub-byte dtypes later, maybe |
| Sized hierarchy | 2026 goal; unblocks extern types | Long-term path to custom DSTs |
| `CoercePointee`, arbitrary self types | Stabilization blocked on each other | Not soon |
| `generic_const_exprs` | Superseded by GCA (`gca_adts`, `gca_const_items`, `gca_min_const_items`); `gca!` has no arithmetic | `N + 1` shapes years out; keep erase-and-assert |
| `adt_const_params` | `min_adt_const_params` gate added 2026-04 | Not stable |
| `portable_simd`, specialization, `ptr_metadata` | Stuck / design-only | Ignore; ecosystem uses `pulp`, `fearless_simd` |
| autodiff / offload | Nightly rustup components; ML goal explores MLIR backend and won't bless a std Matrix type | Room for a library-level standard |

## Landscape (2025–2026)

- RSTSR 0.10 (2026-10): native Rust, near-complete Array API 2025 compliance. "NumPy for Rust" is largely taken.
- Burn 0.22 (2026-10): dropped backend generics from the user API (runtime device selection), rebuilds up to 15x faster.
- mdarray 0.8.1 (uses nightly argument splatting), mdarray-linalg with faer backend; faer 0.24 dominates linalg.
- Labelled arrays on top of ndarray: xarray-rs, nd-arrow-array (both 2026-11), labeledarray.
- C++26: `submdspan`, `std::linalg` with `scaled_accessor` / `conjugated_accessor` / `layout_transpose`.
- Array API standard v2025.12.

## Papers

- Linear Layouts over F2 (arXiv 2505.23819, ASPLOS'26): layouts as bit-matrices; power-of-two shapes only.
- Categorical Foundations for CuTe Layouts (arXiv 2601.05972): provable spec for tiled layout algebra.
- Finch (OOPSLA'25); WingSpan (arXiv 2606.20855): dependence theory for parallel sparse/structured outputs.
- Staged shape-dependent types (arXiv 2604.23807): compile-time assertions instead of proofs.
- Formalizing einsum with named tensor notation (arXiv 2611.19505), Lean.
- cuBLAS Ozaki-II FP64 emulation (CUDA 13.4.2): precision as an operation policy, not a dtype.

## Ideas (stable Rust)

1. Branded indices (GhostCell / `indexing` crate): check a shape once, get indices that can only index arrays of that shape, no bounds checks in the loop.
2. Accessor-level lazy transforms: `conj()`, `scaled(k)`, `read_as::<f32>()` as views; cheap mixed precision.
3. A shared no_std layout crate (strided, CuTe-tiled, swizzled), Kani-verified against the categorical spec.
4. Arrays as the testbed for "Beyond the &": stable shims for reborrow, field projection, view types.
5. Two-tier API: runtime-typed array for applications, typed arrays in kernels.

## Candidate niches

| Niche | For | Against |
|---|---|---|
| A. Exchange core | Fits 1.0a, rust-ndarray discussion #1577 | Low visibility; adoption-dependent |
| B. Layout-general arrays | Novel; matches current design | Hardest; compile-time risk |
| C. Verified parallel arrays | Unique to Rust | Smaller audience; ergonomic cost |
| D. NumPy experience | Big audience | RSTSR ahead |
