# Changelog

All notable changes to theblas are documented here.

This project follows [Semantic Versioning 2.0.0](https://semver.org/):

- **MAJOR** — incompatible API changes
- **MINOR** — new functionality, backward-compatible
- **PATCH** — backward-compatible bug fixes

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [Unreleased]

### Added

- Optional C ABI in `bindings/c/`: a separate CMake project that builds a `theblas_c` shared
  library covering every routine with `theblas_`-prefixed functions, for C callers and
  foreign-function interfaces such as Python `ctypes`. The root build is unchanged.
- README lists the project's dependencies, including the test-only Reference-LAPACK.
- A Binary Artifacts CI workflow and a `no-binary-files` pre-commit hook reject tracked
  binary files.
- OpenSSF Baseline badge in the README.
- A `gitleaks` pre-commit hook scans staged changes for secrets.
- A Gitleaks CI workflow scans every commit a push or pull request adds for secrets,
  including each merge commit's diff against every parent, plus a weekly full-history
  scan. It runs the checksum-verified gitleaks CLI at the pre-commit hook's version, and
  pull request and full-history findings are uploaded, redacted, to the Security tab.

### Changed

- README states that the project has no subprojects.
- `SECURITY.md` lists 0.3.x as the supported version.
- The Reference-LAPACK download used by the Netlib comparison tests is pinned by SHA256.

### Fixed

- Releases now get their SPDX and CycloneDX SBOMs attached: the Release workflow uploads
  them itself, because a release created with `GITHUB_TOKEN` never triggered the SBOM
  workflow's `release` event. Running the Release workflow manually re-uploads them for
  the current version's existing release.

## [0.3.0] - 2026-10-16

### Added

- Complete Level-3 BLAS support: `gemm`, `symm`, `hemm`, `syrk`, `herk`, `syr2k`,
  `her2k`, `trmm`, and `trsm`, with all applicable `s`/`d`/`c`/`z` variants.
- Level-3 mathematical reference and a raw-array, column-major `sgemm` example
  (`examples/matrix_matrix_ops.cpp`).
- Replaceable Level-2 and Level-3 argument handler via `theblas::set_error_handler`, with Netlib-style
  routine names and 1-based parameter numbers while keeping the default behavior silent.
- Optional `THEBLAS_TEST_AGAINST_NETLIB` CMake target and Linux CI job for comparing theblas
  Level-1/Level-2/Level-3 routines against Reference-LAPACK CBLAS.

### Changed

- Level-1 and Level-2 internal indexing now uses `std::ptrdiff_t` helpers for matrix, banded,
  packed, and negative-stride offsets to avoid signed `int` overflow in large layouts.
- Level-2 routines validate flags, dimensions, leading dimensions, and strides before
  quick returns, reporting the first invalid argument through the error handler.
  Negative dimensions and insufficient leading dimensions are now reported rather
  than silently accepted; zero-sized valid calls remain no-ops.
- Releases are now prepared in a pull request with `scripts/prepare-release.py`
  (which also bumps `Doxyfile` and `conanfile.py`); the Release workflow only tags
  the merge commit and creates the GitHub Release, and no longer pushes to `master`.
  The vcpkg port is updated afterwards with `scripts/update-vcpkg-port.py`.
  SBOM release assets are uploaded from a separate job, so SBOM generation runs read-only.

## [0.2.0] - 2026-08-16

### Added

- Complete Level-2 BLAS implementation in C++17 (`theblas` namespace):
  - General matrix-vector: `sgemv`, `dgemv`, `cgemv`, `zgemv`
  - General band matrix-vector: `sgbmv`, `dgbmv`, `cgbmv`, `zgbmv`
  - Hermitian matrix-vector: `chemv`, `zhemv`
  - Hermitian band matrix-vector: `chbmv`, `zhbmv`
  - Hermitian packed matrix-vector: `chpmv`, `zhpmv`
  - Symmetric matrix-vector: `ssymv`, `dsymv`
  - Symmetric band matrix-vector: `ssbmv`, `dsbmv`
  - Symmetric packed matrix-vector: `sspmv`, `dspmv`
  - Triangular matrix-vector: `strmv`, `dtrmv`, `ctrmv`, `ztrmv`
  - Triangular band matrix-vector: `stbmv`, `dtbmv`, `ctbmv`, `ztbmv`
  - Triangular packed matrix-vector: `stpmv`, `dtpmv`, `ctpmv`, `ztpmv`
  - Triangular solve: `strsv`, `dtrsv`, `ctrsv`, `ztrsv`
  - Triangular band solve: `stbsv`, `dtbsv`, `ctbsv`, `ztbsv`
  - Triangular packed solve: `stpsv`, `dtpsv`, `ctpsv`, `ztpsv`
  - General rank-1 update: `sger`, `dger`, `cgeru`, `zgeru`, `cgerc`, `zgerc`
  - Hermitian rank-1 update: `cher`, `zher`
  - Hermitian packed rank-1 update: `chpr`, `zhpr`
  - Hermitian rank-2 update: `cher2`, `zher2`
  - Hermitian packed rank-2 update: `chpr2`, `zhpr2`
  - Symmetric rank-1 update: `ssyr`, `dsyr`
  - Symmetric packed rank-1 update: `sspr`, `dspr`
  - Symmetric rank-2 update: `ssyr2`, `dsyr2`
  - Symmetric packed rank-2 update: `sspr2`, `dspr2`
- Mathematical reference documentation for all Level-2 operations
- Example: `matrix_vector_ops.cpp` demonstrating Level-2 routines

## [0.1.0] - 2026-04-13

### Added

- Initial Level-1 BLAS implementation in C++17 (`theblas` namespace):
  - Real single/double: `sswap`, `dswap`, `scopy`, `dcopy`, `saxpy`, `daxpy`,
    `sscal`, `dscal`, `sdot`, `ddot`, `snrm2`, `dnrm2`, `sasum`, `dasum`,
    `isamax`, `idamax`
  - Complex single/double: `cswap`, `zswap`, `ccopy`, `zcopy`, `caxpy`, `zaxpy`,
    `cscal`, `zscal`, `csscal`, `zdscal`, `cdotu`, `cdotc`, `zdotu`, `zdotc`,
    `scnrm2`, `dznrm2`, `scasum`, `dzasum`, `icamax`, `izamax`
  - Plane rotations: `srot`, `drot`, `csrot`, `zdrot`
  - Givens generation: `srotg`, `drotg`, `crotg`, `zrotg`
  - Modified Givens: `srotm`, `drotm`, `srotmg`, `drotmg`
- Compile-time version macros via generated `theblas/version.h`:
  - `THEBLAS_VERSION_MAJOR`, `THEBLAS_VERSION_MINOR`, `THEBLAS_VERSION_PATCH`
  - `THEBLAS_VERSION_STRING`, `THEBLAS_VERSION` (integer encoding)
- CMake build system with presets (GCC, Clang, MSVC, ARM cross-compile)
- CMake package config (`find_package(theblas CONFIG REQUIRED)`)
- CTest unit test suite
- Examples: `vector_ops`, `complex_ops`, `benchmark`
- Static analysis: cppcheck, clang-tidy, scan-build
- Pre-commit hooks (clang-format, cmake-format, codespell, conventional commit)
- CI via GitHub Actions

[Unreleased]: https://github.com/thekyria/theblas/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/thekyria/theblas/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/thekyria/theblas/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/thekyria/theblas/releases/tag/v0.1.0
