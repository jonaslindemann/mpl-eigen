#include <print>
#include <mpl/mpl.hpp>
#include <mpl_eigen.hpp>
#include <eigen_format.hpp>

// Demonstrates dedicated sub-communicators in two patterns common in
// scientific computing:
//
//  Part 1 — comm.split()
//    Divide ranks into row-groups and column-groups of a virtual 2D grid.
//    Each sub-communicator performs an independent bcast within its group.
//
//  Part 2 — mpl::cartesian_communicator
//    Create a 2D periodic process grid.  Use shift() to identify neighbours,
//    then exchange halo vectors with nearest neighbours in both dimensions.
//    This is the canonical pattern before a full halo exchange.
//
// Run with a square number of ranks, e.g.:
//   mpirun -n 4 ./communicators    (2x2 grid)
//   mpirun -n 9 ./communicators    (3x3 grid)

// ── helpers ───────────────────────────────────────────────────────────────────

// Integer square root — used to find grid dimensions.
static int isqrt(int n)
{
    int s = static_cast<int>(std::sqrt(static_cast<double>(n)));
    while (s * s > n) --s;
    while ((s + 1) * (s + 1) <= n) ++s;
    return s;
}

// ── main ──────────────────────────────────────────────────────────────────────

int main()
{
    mpl_eigen::communicator world{mpl::environment::comm_world()};
    const int rank{world.rank()};
    const int size{world.size()};

    const int dims{isqrt(size)};
    if (dims * dims != size) {
        if (rank == 0)
            std::println(stderr, "Please run with a square number of ranks (4, 9, 16, ...).");
        return 1;
    }

    // ── Part 1: comm.split() ─────────────────────────────────────────────────
    //
    // Arrange ranks in a (dims x dims) logical grid:
    //
    //   rank 0  rank 1  rank 2   ← row 0
    //   rank 3  rank 4  rank 5   ← row 1
    //   rank 6  rank 7  rank 8   ← row 2
    //
    // Split into row sub-communicators so that ranks in the same row
    // can communicate without involving other rows.

    std::println("\n=== Part 1: comm.split() ===");

    const int my_row{rank / dims};
    const int my_col{rank % dims};

    // Each row becomes its own communicator; key=my_col preserves column order.
    mpl::communicator row_comm{mpl::communicator::split, world.base(), my_row, my_col};
    mpl_eigen::communicator row{row_comm};

    // Rank 0 of each row (i.e. the leftmost column) broadcasts a vector
    // to every other rank in the same row.
    Eigen::VectorXd row_data(dims);
    if (row.rank() == 0)
        row_data = Eigen::VectorXd::Constant(dims, static_cast<double>(my_row * 10));
    else
        row_data.setZero();

    row.bcast(0, row_data);

    std::println("Global rank {:2d}  (row {:d}, col {:d})  row_data = {}",
                 rank, my_row, my_col, row_data.transpose());

    world.barrier();

    // ── Part 2: cartesian_communicator ───────────────────────────────────────
    //
    // Create a periodic 2D process grid and use shift() to find neighbours.
    // Then do a halo exchange: send our local vector to the right neighbour
    // and receive from the left neighbour along dimension 0 (rows).

    std::println("\n=== Part 2: cartesian_communicator ===");

    mpl::cartesian_communicator::dimensions grid_dims{};
    grid_dims.add(dims, mpl::cartesian_communicator::periodic);   // dim 0: rows
    grid_dims.add(dims, mpl::cartesian_communicator::periodic);   // dim 1: cols

    mpl::cartesian_communicator cart{world.base(), grid_dims};
    mpl_eigen::communicator grid{cart};

    // Cartesian coordinates of this rank
    const auto coords{cart.coordinates(cart.rank())};
    std::println("Global rank {:2d}  cart coords ({}, {})",
                 rank, coords[0], coords[1]);

    world.barrier();

    // Halo exchange along dimension 0 (shift rows by +1)
    const auto [up, down]{cart.shift(0, 1)};   // source=up, dest=down

    constexpr int N{4};
    Eigen::VectorXd send_buf = Eigen::VectorXd::Constant(N, static_cast<double>(cart.rank()));
    Eigen::VectorXd recv_buf(N);

    // Non-blocking send/recv so both directions can proceed simultaneously
    auto sreq = grid.isend(send_buf, down);
    auto rreq = grid.irecv(recv_buf, up);
    sreq.wait();
    rreq.wait();

    std::println("Cart rank {:2d}  sent to {:2d}  received from {:2d}  recv_buf = {}",
                 cart.rank(), down, up, recv_buf.transpose());

    return 0;
}
