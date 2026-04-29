#include <print>
#include <mpl/mpl.hpp>
#include <mpl_eigen.hpp>

int main()
{
    mpl_eigen::communicator world{mpl::environment::comm_world()};

    std::println("Hello from rank {} of {}", world.rank(), world.size());

    // Rank 0 fills a vector, broadcasts it to all ranks
    Eigen::VectorXd v(4);
    if (world.rank() == 0)
        v << 1.0, 2.0, 3.0, 4.0;
    else
        v.setZero();  // pre-allocate before bcast

    world.bcast(0, v);  // Eigen overload — root first, matches MPL convention

    std::println("Rank {} received v = [{:.1f}, {:.1f}, {:.1f}, {:.1f}]",
                 world.rank(), v[0], v[1], v[2], v[3]);

    return 0;
}
