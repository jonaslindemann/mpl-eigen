# mpi-cpp

A lightweight, header-only C++ wrapper for MPI built on top of
[MPL](https://github.com/rabauke/mpl) and [Eigen](https://eigen.tuxfamily.org).
Intended as course material for introducing distributed-memory parallelism in a
modern C++ style.

## What is in the box

| Header | Purpose |
|---|---|
| `include/mpl_eigen.hpp` | `mpl_eigen::communicator` — wraps `mpl::communicator` and adds `send`/`recv`/`bcast`/`isend`/`irecv` overloads for Eigen plain objects |
| `include/eigen_format.hpp` | `std::formatter` specialisation for all `Eigen::DenseBase<T>` types, enabling `std::println("{}", matrix)` |

MPL and Eigen are fetched automatically by CMake — no manual installation
required.

## Requirements

| Tool | Minimum version |
|---|---|
| CMake | 3.20 |
| C++ compiler | C++23 (GCC 14 recommended) |
| MPI | MPI-3.1 (Open MPI 4+ or MPICH 4+) |

## Build

```bash
cmake -B build
cmake --build build -j
```

The first configure step downloads MPL and Eigen via `FetchContent` (requires an
internet connection on first build; subsequent builds use the cached sources in
`build/_deps/`).

## Examples

| Binary | Source | Description |
|---|---|---|
| `mpi_hello` | `examples/hello.cpp` | Hello world — bcast a string with `mpl_eigen::communicator` |
| `send_recv` | `examples/send_recv.cpp` | Point-to-point with `VectorXd`, `MatrixXd`, `ArrayXd`, `Vector3d` |
| `broadcast` | `examples/broadcast.cpp` | Collective bcast with Eigen types and plain scalar fallback |
| `non_blocking` | `examples/non_blocking.cpp` | Non-blocking ring exchange with `isend`/`irecv` and `irequest_pool` |
| `communicators` | `examples/communicators.cpp` | Sub-communicators via `split` and a 2D `cartesian_communicator` |

Run any example with `mpirun`:

```bash
mpirun -n 4 ./build/mpi_hello
mpirun -n 2 ./build/send_recv
mpirun -n 4 ./build/broadcast
mpirun -n 4 ./build/non_blocking
mpirun -n 4 ./build/communicators   # requires a square number of ranks
mpirun -n 9 ./build/communicators
```

## Using the wrapper in your own code

Include `mpl_eigen.hpp` (and optionally `eigen_format.hpp`) and wrap the MPL
world communicator:

```cpp
#include <print>
#include <mpl/mpl.hpp>
#include <mpl_eigen.hpp>
#include <eigen_format.hpp>

int main()
{
    mpl_eigen::communicator world{mpl::environment::comm_world()};

    Eigen::VectorXd v(4);
    if (world.rank() == 0)
        v << 1, 2, 3, 4;
    else
        v.setZero();

    world.bcast(0, v);                              // Eigen overload
    world.bcast(0, some_int);                       // plain MPL fallback

    if (world.rank() == 0)
        world.send(v, 1);                           // send Eigen object
    else if (world.rank() == 1)
        world.recv(v, 0);                           // recv into pre-allocated object

    auto req = world.isend(v, world.rank() + 1);   // non-blocking
    req.wait();

    std::println("rank {} v = {}", world.rank(), v);
}
```

### Notes on usage

- **Pre-allocate before receive**: the receiver must allocate the Eigen object to
  the correct size before calling `recv` or `bcast`. MPI has no mechanism to
  resize the destination buffer.
- **Non-owning wrapper**: `mpl_eigen::communicator` holds a reference to an
  `mpl::communicator`. The referenced communicator must outlive the wrapper.
- **Unevaluated expressions**: only `Eigen::PlainObjectBase<Derived>` types are
  accepted (Matrix, Array, Vector). Lazy expressions such as `.block()` or
  `.transpose()` must be evaluated with `.eval()` before passing.
- **Raw MPL escape hatch**: call `.base()` to access the underlying
  `mpl::communicator` for operations not covered by the wrapper.
