#pragma once

#include <concepts>
#include <type_traits>
#include <Eigen/Dense>
#include <mpl/mpl.hpp>

// Thin MPL wrapper adding Eigen-aware overloads to mpl::communicator.
//
// Usage:
//   mpl_eigen::communicator world{mpl::environment::comm_world()};
//   world.bcast(0, v);          // Eigen overload — root first, matches MPL convention
//   world.bcast(0, scalar);     // forwarded to mpl::communicator unchanged
//   world.rank();               // forwarded to mpl::communicator unchanged
//
// Design: non-owning reference wrapper.
//
// Each operation comes in two overloads:
//   1. EigenPlainObject-constrained — for plain Eigen matrices/vectors.
//   2. Non-Eigen variadic fallback   — forwards everything else to MPL.
//
// The mutual exclusion is enforced via C++20 concepts: the fallback is
// disabled when ANY argument in the pack is an EigenPlainObject.
// Unevaluated Eigen expressions (blocks, transposes, ...) must be .eval()'d
// before passing; only types with contiguous .data() are accepted.

namespace mpl_eigen {

namespace detail {

// True for any Eigen type that owns contiguous storage (Matrix, Array, Vector).
template<typename T>
concept EigenPlainObject =
    std::is_base_of_v<Eigen::PlainObjectBase<std::remove_cvref_t<T>>,
                      std::remove_cvref_t<T>>;

}  // namespace detail

// ── Layout helper ─────────────────────────────────────────────────────────────
// Exposed so callers can build an mpl::contiguous_layout for raw MPL calls.

template<detail::EigenPlainObject T>
auto layout(const T& m) {
    using Scalar = typename std::remove_cvref_t<T>::Scalar;
    return mpl::contiguous_layout<Scalar>(static_cast<int>(m.size()));
}

// ── communicator wrapper ──────────────────────────────────────────────────────

class communicator {
    const mpl::communicator& comm_;

public:
    explicit communicator(const mpl::communicator& comm) : comm_{comm} {}

    // Access the underlying MPL communicator (e.g. for raw layout sends)
    const mpl::communicator& base() const { return comm_; }

    // Implicit conversion so this wrapper can be passed to any function
    // that accepts a const mpl::communicator&
    operator const mpl::communicator&() const { return comm_; }

    int rank() const { return comm_.rank(); }
    int size() const { return comm_.size(); }
    void barrier() const { comm_.barrier(); }

    // ── send ─────────────────────────────────────────────────────────────────

    template<detail::EigenPlainObject T>
    void send(const T& m, int dest, mpl::tag_t tag = mpl::tag_t{0}) const {
        comm_.send(m.data(), layout(m), dest, tag);
    }

    template<typename... Args>
        requires (!(detail::EigenPlainObject<Args> || ...))
    auto send(Args&&... args) const {
        return comm_.send(std::forward<Args>(args)...);
    }

    // ── recv ─────────────────────────────────────────────────────────────────

    template<detail::EigenPlainObject T>
    mpl::status_t recv(T& m, int source, mpl::tag_t tag = mpl::tag_t{0}) const {
        return comm_.recv(m.data(), layout(m), source, tag);
    }

    template<typename... Args>
        requires (!(detail::EigenPlainObject<Args> || ...))
    auto recv(Args&&... args) const {
        return comm_.recv(std::forward<Args>(args)...);
    }

    // ── isend / irecv ─────────────────────────────────────────────────────────

    template<detail::EigenPlainObject T>
    mpl::irequest isend(const T& m, int dest, mpl::tag_t tag = mpl::tag_t{0}) const {
        return comm_.isend(m.data(), layout(m), dest, tag);
    }

    template<typename... Args>
        requires (!(detail::EigenPlainObject<Args> || ...))
    auto isend(Args&&... args) const {
        return comm_.isend(std::forward<Args>(args)...);
    }

    template<detail::EigenPlainObject T>
    mpl::irequest irecv(T& m, int source, mpl::tag_t tag = mpl::tag_t{0}) const {
        return comm_.irecv(m.data(), layout(m), source, tag);
    }

    template<typename... Args>
        requires (!(detail::EigenPlainObject<Args> || ...))
    auto irecv(Args&&... args) const {
        return comm_.irecv(std::forward<Args>(args)...);
    }

    // ── bcast ─────────────────────────────────────────────────────────────────
    // Matches MPL convention: root first, then data.
    // All ranks must pre-allocate m to the correct size before calling.

    template<detail::EigenPlainObject T>
    void bcast(int root, T& m) const {
        comm_.bcast(root, m.data(), layout(m));
    }

    template<typename... Args>
        requires (!(detail::EigenPlainObject<Args> || ...))
    auto bcast(Args&&... args) const {
        return comm_.bcast(std::forward<Args>(args)...);
    }
};

}  // namespace mpl_eigen
