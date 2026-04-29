#include <print>
#include <mpl/mpl.hpp>
#include <mpl_eigen.hpp>
#include <eigen_format.hpp>

// Demonstrates point-to-point send/recv with several Eigen types.
// Requires at least 2 ranks.
//
// Run with: mpirun -n 2 ./send_recv

int main()
{
    mpl_eigen::communicator world{mpl::environment::comm_world()};

    if (world.size() < 2) {
        if (world.rank() == 0)
            std::println(stderr, "This example requires at least 2 ranks.");
        return 1;
    }

    // ── Dynamic vector ────────────────────────────────────────────────────────
    if (world.rank() == 0) {
        Eigen::VectorXd v = Eigen::VectorXd::LinSpaced(6, 1.0, 6.0);
        std::println("Rank 0 sending VectorXd: {}", v.transpose());
        world.send(v, 1);
    } else if (world.rank() == 1) {
        Eigen::VectorXd v(6);  // pre-allocate to match sender
        world.recv(v, 0);
        std::println("Rank 1 received VectorXd: {}", v.transpose());
    }

    world.barrier();

    // ── Dynamic matrix (column-major by default) ──────────────────────────────
    if (world.rank() == 0) {
        Eigen::MatrixXd A(2, 3);
        A << 1, 2, 3,
             4, 5, 6;
        std::println("Rank 0 sending MatrixXd (2x3):\n{}", A);
        world.send(A, 1);
    } else if (world.rank() == 1) {
        Eigen::MatrixXd A(2, 3);  // pre-allocate: size must match
        world.recv(A, 0);
        std::println("Rank 1 received MatrixXd (2x3):\n{}", A);
    }

    world.barrier();

    // ── Dynamic array (coefficient-wise container, same memory layout) ────────
    if (world.rank() == 0) {
        Eigen::ArrayXd a = Eigen::ArrayXd::LinSpaced(4, 0.0, 1.0);
        std::println("Rank 0 sending ArrayXd: {}", a.transpose());
        world.send(a, 1);
    } else if (world.rank() == 1) {
        Eigen::ArrayXd a(4);
        world.recv(a, 0);
        std::println("Rank 1 received ArrayXd: {}", a.transpose());
    }

    world.barrier();

    // ── Fixed-size vector (stack-allocated, same contiguous layout) ───────────
    if (world.rank() == 0) {
        Eigen::Vector3d p{1.0, 2.0, 3.0};
        std::println("Rank 0 sending Vector3d: {}", p.transpose());
        world.send(p, 1);
    } else if (world.rank() == 1) {
        Eigen::Vector3d p;  // fixed-size: no resize needed
        world.recv(p, 0);
        std::println("Rank 1 received Vector3d: {}", p.transpose());
    }

    return 0;
}
