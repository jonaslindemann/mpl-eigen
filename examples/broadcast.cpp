#include <print>
#include <mpl/mpl.hpp>
#include <mpl_eigen.hpp>
#include <eigen_format.hpp>

// Demonstrates collective bcast with Eigen types and plain scalars.
// Works with any number of ranks.
//
// Run with: mpirun -n 4 ./broadcast

int main()
{
    mpl_eigen::communicator world{mpl::environment::comm_world()};

    // ── Scalar bcast (plain MPL fallback, no Eigen involved) ──────────────────
    int n_rows{0}, n_cols{0};
    if (world.rank() == 0) {
        n_rows = 3;
        n_cols = 4;
    }
    world.bcast(0, n_rows);   // MPL fallback — int is not EigenPlainObject
    world.bcast(0, n_cols);

    if (world.rank() == 0)
        std::println("Broadcasted dimensions: {}x{}", n_rows, n_cols);

    // ── Dynamic vector ────────────────────────────────────────────────────────
    // Non-root ranks must pre-allocate before bcast.
    Eigen::VectorXd v(n_rows);
    if (world.rank() == 0)
        v = Eigen::VectorXd::LinSpaced(n_rows, 1.0, static_cast<double>(n_rows));
    else
        v.setZero();

    world.bcast(0, v);
    std::println("Rank {} VectorXd: {}", world.rank(), v.transpose());

    world.barrier();

    // ── Dynamic matrix ────────────────────────────────────────────────────────
    // Same pattern: all ranks allocate, root fills, everyone broadcasts.
    Eigen::MatrixXd A(n_rows, n_cols);
    if (world.rank() == 0)
        A = Eigen::MatrixXd::Random(n_rows, n_cols);
    else
        A.setZero();

    world.bcast(0, A);

    // All ranks now hold the same matrix — verify with row sums
    std::println("Rank {} A row sums: {}", world.rank(), A.rowwise().sum().transpose());

    world.barrier();

    // ── Fixed-size matrix ─────────────────────────────────────────────────────
    Eigen::Matrix3d R;
    if (world.rank() == 0) {
        // A simple rotation matrix around Z by 90 degrees
        R <<  0, -1,  0,
              1,  0,  0,
              0,  0,  1;
        std::println("Rank 0 broadcasting rotation matrix:\n{}", R);
    }

    world.bcast(0, R);

    if (world.rank() != 0)
        std::println("Rank {} received rotation matrix:\n{}", world.rank(), R);

    return 0;
}
