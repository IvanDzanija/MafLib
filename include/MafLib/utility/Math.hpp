#ifndef UTIL_MATH_H
#define UTIL_MATH_H
#pragma once
#include "MafLib/main/GlobalHeader.hpp"

namespace maf::util {
#pragma mark concepts
//=============================================================================
// CONCEPTS
//=============================================================================
/** @brief Trait detecting std::complex specializations. */
template <typename T>
struct is_complex : std::false_type {};
template <typename U>
struct is_complex<std::complex<U>> : std::true_type {};
template <typename T>
inline constexpr bool is_complex_v = is_complex<std::remove_cvref_t<T>>::value;

/** @brief Real scalar underlying a numeric type (U for complex<U>, else T). */
template <typename T>
struct scalar_type {
  using type = std::remove_cvref_t<T>;
};
template <typename U>
struct scalar_type<std::complex<U>> {
  using type = U;
};
template <typename T>
using scalar_type_t = typename scalar_type<std::remove_cvref_t<T>>::type;

/** @brief Concept for numeric types: arithmetic types and std::complex of them. */
template <typename T>
concept Numeric = std::is_arithmetic_v<T> || is_complex_v<T>;

/** @brief Floating-point types and std::complex of floating-point types. */
template <typename T>
concept FloatingOrComplex = std::floating_point<std::remove_cvref_t<T>> ||
                            (is_complex_v<T> && std::floating_point<scalar_type_t<T>>);

/** @brief Conjugates complex values, identity for real values. */
template <Numeric T>
[[nodiscard]] constexpr T conj_if_complex(const T &v) noexcept {
  if constexpr (is_complex_v<T>) {
    return std::conj(v);
  } else {
    return v;
  }
}

/** @brief Squared magnitude |v|^2 as a real scalar (std::norm for complex). */
template <Numeric T>
[[nodiscard]] constexpr scalar_type_t<T> norm_sq(const T &v) noexcept {
  if constexpr (is_complex_v<T>) {
    return std::norm(v);
  } else {
    return static_cast<scalar_type_t<T>>(v) * static_cast<scalar_type_t<T>>(v);
  }
}

/** @brief Finiteness check that also works for std::complex (no std::isfinite
 * overload). */
template <Numeric T>
[[nodiscard]] constexpr bool is_finite(const T &v) noexcept {
  if constexpr (is_complex_v<T>) {
    return std::isfinite(v.real()) && std::isfinite(v.imag());
  } else {
    return std::isfinite(v);
  }
}

#pragma mark enums
//=============================================================================
// ENUMS
//=============================================================================
/** @brief Specifies if the vector behaves as a row or column vector. */
enum class Orientation : uint8 { ROW, COLUMN };

#pragma mark constants
//=============================================================================
// CONSTANTS
//=============================================================================
/*** @brief Constant used as OMP lower bound for linear algorithms. */
inline static constexpr size_t OMP_LINEAR_LIMIT = 500000UL;
/*** @brief Constant used as OMP lower bound for quadratic algorithms. */
inline static constexpr size_t OMP_QUADRATIC_LIMIT = 500UL * 500UL;
/*** @brief Constant used as OMP lower bound for cubic algorithms. */
inline static constexpr size_t OMP_CUBIC_LIMIT = 50UL * 50UL;
/** @brief Block size used in block algorithms. */
inline static constexpr uint8 BLOCK_SIZE = 16;
/** @brief Precision for floating point number string conversion. */
inline static constexpr uint8 FLOAT_PRECISION = 10;

#pragma mark methods
//=============================================================================
// METHODS
//=============================================================================
/** @brief Check if two numeric values of potentially different types are close to each
 * other within a given epsilon.
 *  @tparam T Numeric type of the first value.
 *  @tparam U Numeric type of the second value.
 *  @param v1 First value.
 *  @param v2 Second value.
 *  @param epsilon Tolerance for closeness check (default is EPSILON).
 *  @return True if the values are close, false otherwise.
 */
template <Numeric T, Numeric U>
[[nodiscard]] constexpr bool is_close(
    T v1, U v2,
    scalar_type_t<std::common_type_t<T, U>> rel_tol =
        std::numeric_limits<scalar_type_t<std::common_type_t<T, U>>>::epsilon() * 64,
    scalar_type_t<std::common_type_t<T, U>> abs_tol = 1e-12) {
  using R = std::common_type_t<T, U>;
  using S = scalar_type_t<R>;

  const R a = static_cast<R>(v1);
  const R b = static_cast<R>(v2);

  if (a == b) {
    return true;
  }

  if (!is_finite(a) || !is_finite(b)) {
    return false;
  }

  const S diff = std::abs(a - b);

  return diff <= std::max(abs_tol, rel_tol * std::max(std::abs(a), std::abs(b)));
}

/** @brief Parallel loop helper that uses OpenMP for large iterations and falls back to
 * a regular loop for smaller sizes.
 *  @tparam F A callable type that takes a size_t index as an argument.
 *  @param n The number of iterations to perform.
 *  @param fn The function to call for each iteration, which should accept a size_t
 * index.
 */
template <std::invocable<size_t> F>
inline void omp_loop(size_t n, const F &fn) {
  if (n > OMP_LINEAR_LIMIT) {
#pragma omp parallel for default(none) shared(fn, n)
    for (size_t i = 0; i < n; ++i) {
      fn(i);
    }
  } else {
    for (size_t i = 0; i < n; ++i) {
      fn(i);
    }
  }
}

/** @brief Parallel loop helper that uses OpenMP for large iterations and falls back to
 * a regular loop for smaller sizes.
 *  @tparam F A callable type that takes a size_t index as an argument.
 *  @param n The number of iterations to perform.
 *  @param m The number of iterations to perform in the inner loop (used to determine if
 *  parallelization is needed).
 *  @param fn The function to call for each iteration, which should accept a size_t
 * index.
 */
template <std::invocable<size_t> F>
inline void omp_loop(size_t n, size_t m, const F &fn) {
  if (n * m >= OMP_QUADRATIC_LIMIT) {
#pragma omp parallel for default(none) shared(fn, n, m)
    for (size_t i = 0; i < n; ++i) {
      fn(i);
    }
  } else {
    for (size_t i = 0; i < n; ++i) {
      fn(i);
    }
  }
}

/** @brief Parallel reduction loop helper that uses OpenMP for large iterations and
 * falls back to a regular loop for smaller sizes.
 *  @details The callable accumulates into `acc` with `operator+`; OpenMP reduces
 * the per-thread partial results at the end of the parallel region.
 *  @tparam R Type of the reduction accumulator (must support `operator+`).
 *  @tparam F A callable type that takes a size_t index as an argument.
 *  @param acc Reference to the reduction accumulator; it holds the final sum after
 * the call.
 *  @param n The number of iterations to perform.
 *  @param fn The function to call for each iteration, which should accept a size_t
 * index and accumulate into `acc`.
 */
template <typename R, std::invocable<size_t> F>
inline void omp_loop_reduce(size_t n, R &acc, const F &fn) {
  if (n > OMP_LINEAR_LIMIT) {
#pragma omp parallel for default(none) shared(fn, n) reduction(+ : acc)
    for (size_t i = 0; i < n; ++i) {
      fn(i);
    }
  } else {
    for (size_t i = 0; i < n; ++i) {
      fn(i);
    }
  }
}

}  // namespace maf::util

#endif
