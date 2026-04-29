#include <print>
#include <mpl/mpl.hpp>
#include <mpl_eigen.hpp>
#include <eigen_format.hpp>

// Demonstrates non-blocking send/recv with a ring communication pattern.
// Each rank sends its local vector to the next rank while simultaneously
// receiving from the previous rank.  Computation overlaps with communication.
//
// Ring topology:  0 → 1 → 2 → ... → (size-1) → 0
//
// Run with: mpirun -n 4 ./non_blocking

int main()
{
    mpl_eigen::communicator world{mpl::environment::comm_world()};
    const int rank{world.rank()};
    const int size{world.size()};

    const int next{(rank + 1) % size};
    const int prev{(rank - 1 + size) % size};

    constexpr int N{5};

    // Each rank fills its send buffer with its rank value
    Eigen::VectorXd send_buf = Eigen::VectorXd::Constant(N, static_cast<double>(rank));
    Eigen::VectorXd recv_buf(N);

    std::println("Rank {} sending to rank {}, receiving from rank {}", rank, next, prev);

    // Launch both operations without blocking — they may proceed in parallel
    // with the computation below.
    // IMPORTANT: send_buf and recv_buf must remain valid until .wait() is called.
    auto send_req = world.isend(send_buf, next);
    auto recv_req = world.irecv(recv_buf, prev);

    // ── Overlap: do useful work while messages are in flight ──────────────────
    // Here: compute the squared norm of the send buffer (independent of recv).
    const double local_norm_sq{send_buf.squaredNorm()};

    // ── Wait for both transfers to complete ───────────────────────────────────
    send_req.wait();
    recv_req.wait();

    std::println("Rank {} local_norm_sq={:.1f}, received from rank {}: {}",
                 rank, local_norm_sq, prev, recv_buf.transpose());

    world.barrier();

    // ── Using irequest_pool to wait on multiple requests at once ──────────────
    // Useful when managing many outstanding requests (e.g. halo exchanges).
    std::println("\n--- ring with irequest_pool ---");

    Eigen::VectorXd send_buf2 = Eigen::VectorXd::LinSpaced(N, rank * 10.0, rank * 10.0 + N - 1);
    Eigen::VectorXd recv_buf2(N);

    {
        mpl::irequest_pool reqs;
        reqs.push(world.isend(send_buf2, next));
        reqs.push(world.irecv(recv_buf2, prev));
        reqs.waitall();  // blocks until every request in the pool is done
    }

    std::println("Rank {} received from rank {}: {}", rank, prev, recv_buf2.transpose());

    return 0;
}
