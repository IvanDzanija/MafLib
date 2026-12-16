#ifndef CHOLESKY_H
#define CHOLESKY_H
#pragma once
#include "MafLib/math/linalg/detail/BlasWrappers/LapackRoutines.hpp"
#include "MafLib/math/linalg/detail/Matrix.hpp"

/**
 * @file Cholesky.hpp
 * @brief High-performance Cholesky decomposition for symmetric positive definite
 * matrices.
 *
 * This header defines the `cholesky` function, which computes the Cholesky
 * decomposition of a given square, symmetric, positive definite matrix. The
 * implementation uses a blocked algorithm for improved cache performance and is
 * parallelized with OpenMP for multi-threading and SIMD vectorization.
 *
 * The function checks for symmetry and detects non-positive-definiteness during
 * the computation. It supports both single and double precision floating point
 * types, and allows for an optional template parameter to specify the result
 * type.
 *
 * More information:
 * https://en.wikipedia.org/wiki/Cholesky_decomposition
 */
namespace maf::math {
namespace detail {
/**
 * @brief Internal implementation of Cholesky decomposition.
 *
 * Computes L where A = LL^T for Hermitian symmetric positive definite matrix A.
 * Uses blocked algorithm with OpenMP parallelization.
 */
template <FloatingOrComplex T>
[[nodiscard]] Matrix<T> _cholesky(const Matrix<T> &matrix) {
  size_t n = matrix.row_count();
  Matrix<T> l(n, n);

  for (size_t jj = 0; jj < n; jj += BLOCK_SIZE) {
    const size_t j_end = std::min(jj + BLOCK_SIZE, n);
    for (size_t j = jj; j < j_end; ++j) {
      using S = scalar_type_t<T>;
      S sum = 0;
      auto l_row_j = l.row_span(j);

      for (size_t k = 0; k < j; ++k) {
        sum += norm_sq(l_row_j[k]);
      }

      T diag_t = matrix.at(j, j) - sum;
      S diag_val;
      if constexpr (is_complex_v<T>) {
        diag_val = diag_t.real();
      } else {
        diag_val = diag_t;
      }
      if (diag_val <= S(0)) {
        throw std::invalid_argument("Matrix is not positive definite!");
      }
      l_row_j[j] = std::sqrt(diag_val);

      for (size_t i = j + 1; i < j_end; ++i) {
        T sum_i = 0;
        auto l_row_i = l.row_span(i);

        for (size_t k = 0; k < j; ++k) {
          sum_i += l_row_i[k] * conj_if_complex(l_row_j[k]);
        }
        l_row_i[j] = (matrix.at(i, j) - sum_i) / l_row_j[j];
      }
    }

#pragma omp parallel for if (n > 1000)
    for (size_t ii = j_end; ii < n; ii += BLOCK_SIZE) {
      const size_t i_end = std::min(ii + BLOCK_SIZE, n);

      for (size_t i = ii; i < i_end; ++i) {
        auto l_row_i = l.row_span(i);

        for (size_t j = jj; j < j_end; ++j) {
          T sum = 0;
          auto l_row_j = l.row_span(j);

          for (size_t k = 0; k < j; ++k) {
            sum += l_row_i[k] * conj_if_complex(l_row_j[k]);
          }
          l_row_i[j] = (matrix.at(i, j) - sum) / l_row_j[j];
        }
      }
    }
  }

  return l;
}

}  // namespace detail

/**
 * @brief Computes the Cholesky decomposition of a symmetric positive
 * definite matrix.
 *
 * This function computes the Cholesky factorization (A = LL^T) for a
 * given square, symmetric, positive definite matrix A, where:
 * - A is the input matrix.
 * - L is a lower triangular matrix with positive diagonal entries.
 * - L^T is the conjugate transpose of L (which is just the transpose for
 * real matrices).
 *
 * A matrix has a Cholesky decomposition if and only if it is symmetric
 * and positive definite. This function checks for symmetry first. It
 * then detects non-positive-definiteness during the computation.
 *
 * The decomposition is computed using a blocked Cholesky-Crout algorithm
 * for improved cache performance. The implementation is parallelized
 * using OpenMP (for both multi-threading and SIMD vectorization)
 * for further performance gains.
 *
 * More information:
 * https://en.wikipedia.org/wiki/Cholesky_decomposition
 *
 * @tparam ResultType The floating-point type of L. Defaults to
 * util::float_promote_t<T> (int and smaller promote to float, long and
 * larger to double, floating types pass through). Pass float or double
 * explicitly to pin the promotion target.
 * @tparam T The numeric type of the matrix elements (e.g., int, float,
 * double).
 * @param matrix The const reference to the square, symmetric, positive
 * definite input matrix (A) to decompose.
 * @return (Matrix<T>) The lower triangular matrix (L).
 *
 * @throws std::invalid_argument if the input matrix is not symmetric,
 * or if it is not positive definite (detected during factorization).
 *
 * @version 1.0 (Blocked & Parallelized)
 * @since 2025
 */
template <typename ResultType = void, Numeric T>
[[nodiscard]] auto cholesky(const Matrix<T> &matrix) {
  using TargetType = std::conditional_t<std::is_same_v<ResultType, void>,
                                        util::float_promote_t<T>, ResultType>;

  static_assert(FloatingOrComplex<TargetType>,
                "Cholesky result type must be floating point or complex!");

  // Complex matrices must be Hermitian (A == A^H); real ones symmetric.
  const bool shape_ok =
      is_complex_v<TargetType> ? matrix.is_hermitian() : matrix.is_symmetric();
  if (!shape_ok) {
    throw std::invalid_argument(
        "Matrix must be symmetric (Hermitian for complex) to try Cholesky "
        "decomposition!");
  }

  if (matrix.row_count() == 0 || matrix.column_count() == 0) {
    throw std::invalid_argument("Matrix dimensions must be greater than zero.");
  }

#ifdef BLAS_AVAILABLE
  if constexpr (std::is_same_v<TargetType, float> ||
                std::is_same_v<TargetType, double> ||
                std::is_same_v<TargetType, std::complex<float>> ||
                std::is_same_v<TargetType, std::complex<double>>) {
    return blas::cholesky_factorize<TargetType>(matrix);
  } else
#endif
  {
    if constexpr (std::is_same_v<TargetType, T>) {
      return detail::_cholesky(matrix);
    } else {
      auto converted = matrix.template cast<TargetType>();
      return detail::_cholesky(converted);
    }
  }
}

}  // namespace maf::math
#endif
