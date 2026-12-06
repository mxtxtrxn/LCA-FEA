# LCA-FEA

A from-scratch, nonlinear finite-element engine in C++17 for **synthetic** biomechanical simulation of the anterior cruciate ligament (ACL/LCA). It is not a clinical tool and uses no patient data: geometry, collagen-fiber orientation, insertion angles, and pretension are generated procedurally with fixed seeds.

Current status: **Phase 1 complete** (material-point kinematics and constitutive laws; see "Constitutive formulation" below). **Phase 2 in progress**: the isoparametric Hex8 element (shape functions, Jacobian, Gauss quadrature) is implemented and verified; Tet4, assembly, and the Newton-Raphson solver are still pending. Phases 3 and 4 and the web viewer have no code yet.

## Goal

Implement, from first principles, the kinematics, constitutive laws, quadrature, assembly, and nonlinear solver needed to simulate the ACL under a Lachman/anterior-drawer-like scenario. Every result is meant to be verifiable: a finite-difference tangent check, a patch test, and comparison against analytical or synthetic solutions, with no claim of real clinical use.

## Planned scope by phase

- **Baseline and data contract:** verify the offline toolchain, decide the CSV/JSON output format, and confirm that no real health data enters the repository.
- **Phase 1 - material point:** total-Lagrangian kinematics (`F`, `C`, `J`, `I1`, `I4`) and hyperelastic neo-Hookean and HGO laws with exponential fiber reinforcement, using a fully decoupled volumetric/isochoric split (see "Constitutive formulation" below) and a finite-difference tangent check.
- **Phase 2 - element and solver:** isoparametric shape functions for Hex8 (done) and Tet4 (pending), Gauss quadrature (done for Hex8), sparse assembly, Newton-Raphson, Dirichlet and Neumann boundary conditions, a patch test, and uniaxial-tension/simple-shear benchmarks - everything else still pending.
- **Phase 3 - synthetic ligament:** procedural ACL mesh, synthetic fiber field, and a Lachman-like displacement scenario.
- **Phase 4 - reporting and reproducibility:** CSV/JSON output and a static web viewer with convergence history, curves, mesh, and provenance for every data point.
- **Closeout:** hardening, documentation, and captures.

## Planned modular architecture

Implementation is intended to proceed module by module, not as a single generated project:

- `src/linalg.hpp` - fixed-size vectors, matrices, and tensor operations.
- `src/kinematics.hpp` - `F`, `C`, invariants, and tensor operations.
- `src/constitutive.hpp` - energy `Psi`, stress `S`, tangent `C`, and Cauchy stress.
- `src/elements.hpp` - shape functions, Jacobians, and Gauss points.
- `src/assembler.hpp` - assembly of `K_T` and `f_int`.
- `src/solver.hpp` - incremental Newton-Raphson and boundary conditions.
- `tests/test_unit_cube.cpp` - physical validation and convergence.
- `dashboard/` - static web viewer or one served with the Python standard library.

`src/linalg.hpp`, `src/kinematics.hpp`, `src/constitutive.hpp` (Phase 1), and `src/elements.hpp` (Phase 2, Hex8 only for now) already exist; the remaining paths above are a design guide for the next steps and **do not exist yet**.

## Constitutive formulation (Phase 1)

`src/kinematics.hpp` and `src/constitutive.hpp` implement a Flory multiplicative split, `F = J^(1/3) F_bar`, with isochoric part `C_bar = J^(-2/3) C` and decoupled invariants:

- `I1_bar = J^(-2/3) I1`
- `I4_bar = J^(-2/3) I4`

The energy is separated into a purely volumetric part and a purely isochoric part, `Psi(C) = Psi_vol(J) + Psi_bar(I1_bar, I4_bar)`, with:

- `Psi_vol(J) = (K/2)(J-1)^2` - near-incompressibility penalty, a function of `J` only.
- `Psi_bar = (mu/2)(I1_bar - 3) + (k1/2k2)[exp(k2 * <I4_bar - 1>^2) - 1]` - neo-Hookean matrix plus an HGO-style exponential fiber term, with the Macaulay bracket `<I4_bar - 1>` evaluated on the **isochoric** fiber stretch (not the raw stretch `I4`), as is standard HGO/GOH practice: fibers carry tension according to their volume-preserving stretch.

This decoupling prevents the volumetric penalty from contaminating the isochoric response (and vice versa) - exactly the effect that had to be resolved before building elements and assembly in Phase 2, to reduce volumetric-locking risk. The stress `S` and the fourth-order material tangent `C` are derived analytically through the chain rule on `C_bar(C)` and the Lagrangian deviatoric operator `DEV[X] = X - (1/3)(X:C) C^-1`; the full derivation (and its cross-check) is documented as a comment in `src/constitutive.hpp`. The tangent was validated by central finite differences on several synthetic `F` states (including an oblique fiber direction), with **25 test cases and 963 assertions passing** (`ctest --test-dir build --output-on-failure`).

Known note: the Macaulay bracket makes `Psi_bar` C1 but not C2 exactly at `I4_bar = 1` (the reference state, where every fiber is at its natural length): the stress is continuous there, but the tangent has a bounded jump of size `4*k1`. This is an expected property of the model - documented and explicitly tested in `tests/test_material_point.cpp` - not an implementation defect.

## Stack

- C++17, CMake 3.16+, and CTest.
- Fixed-size linear algebra implemented in `src/linalg.hpp`; no external math dependencies.
- doctest 2.4.11 (MIT) vendored in `external/doctest/` for offline tests.
- Python 3 standard library for the local viewer server (Phase 4, no code yet).
- Plain HTML, CSS, and JavaScript, with no CDN, frameworks, or database (Phase 4, no code yet).
- Out of scope: FEBio, Abaqus, Ansys, FEniCS, GPU, CUDA, JAX, PyTorch, MeshGraphNet, PINN, Docker, and ParaView.
- No machine learning or trained models: the project is computational mechanics and numerical verification end to end.

## Data, units, and limits

- Consistent units: mm, N, and MPa.
- Analytical or synthetic data only, with fixed seeds.
- No clinical images, patient geometries, medical records, or personal data.
- No credentials, tokens, or passwords in the repository.
- The project requires no network, GPU, or containers.

## Build and test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

CMake does not download anything: the only external dependency is the doctest header, already vendored.

## License

MIT. See `LICENSE`. The vendored dependency keeps its own license and is documented in `THIRD_PARTY_NOTICES.md`.
