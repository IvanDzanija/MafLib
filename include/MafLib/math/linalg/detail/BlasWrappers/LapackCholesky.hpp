#ifndef MAF_BLAS_LAPACK_CHOLESKY_ROUTINES_H
#define MAF_BLAS_LAPACK_CHOLESKY_ROUTINES_H

#pragma once
#include "MafLib/main/GlobalHeader.hpp"
#include "MafLib/math/linalg/detail/BlasWrappers/BlasWrapper.hpp"
#include "MafLib/math/linalg/detail/BlasWrappers/LapackCommon.hpp"
#include "MafLib/math/linalg/detail/Matrix.hpp"

/**
 * @file LapackCholeskyRoutines.hpp
 * @brief LAPACK Cholesky factorization routines (potrf) built on top of the Matrix
 * class.
 *
 * Identical counterparts are provided by maf::math::acc (Accelerate, Apple)
 * and maf::math::oblas (OpenBLAS, Linux).
 */

#if defined(__APPLE__) && defined(ACCELERATE_AVAILABLE)
namespace maf::math::acc {

/**
 * @brief Computes the Cholesky factorization A = L * L^T (potrf).
 * @details Matches the conventions of cholesky(): returns the lower
 *          triangular factor L as a row-major Matrix, upper half zeroed.
 * @param matrix The symmetric positive definite input matrix.
 * @return The lower triangular Matrix L.
 * @throws std::invalid_argument if the matrix is not symmetric or not
 *         positive definite.
 * @throws std::runtime_error if the backend reports a failure.
 */
template <typename DataType, Numeric T>
[[nodiscard]] Matrix<DataType> cholesky_factorize(const Matrix<T> &a_matrix) {
  const size_t n = a_matrix.row_count();

  auto a_lap = detail::get_working_lapack_matrix<DataType>(a_matrix);
  auto *a = a_lap.data();

  auto nn = static_cast<__LAPACK_int>(n);
  const char uplo = 'L';
  __LAPACK_int info = 0;
  if constexpr (std::is_same_v<DataType, float>) {
    spotrf_(&uplo, &nn, a, &nn, &info);
  } else if constexpr (std::is_same_v<DataType, std::complex<float>>) {
    cpotrf_(&uplo, &nn, a, &nn, &info);
  } else if constexpr (std::is_same_v<DataType, std::complex<double>>) {
    zpotrf_(&uplo, &nn, a, &nn, &info);
  } else {
    dpotrf_(&uplo, &nn, a, &nn, &info);
  }
  if (info > 0) {
    throw std::invalid_argument("Matrix is not positive definite!");
  }
  if (info < 0) {
    throw std::runtime_error("Accelerate/LAPACK potrf failed");
  }

  Matrix<DataType> l = a_lap.transposed();
#pragma omp parallel for schedule(static) if (n > 256)
  for (size_t i = 0; i < n; ++i) {
    if (i + 1 >= n) {
      continue;
    }
    std::fill_n(&l.at(i, i + 1), n - i - 1, DataType(0));
  }
  return l;
}

}  // namespace maf::math::acc
#elifdef OPENBLAS_AVAILABLE
// OpenBLAS does not declare the (Fortran ABI) LAPACK routines through cblas.h.
extern "C" {
void spotrf_(const char *uplo, int *n, float *a, int *lda, int *info);
void dpotrf_(const char *uplo, int *n, double *a, int *lda, int *info);
void cpotrf_(const char *uplo, int *n, std::complex<float> *a, int *lda, int *info);
void zpotrf_(const char *uplo, int *n, std::complex<double> *a, int *lda, int *info);
}

namespace maf::math::oblas {

/**
 * @brief Computes the Cholesky factorization A = L * L^T (potrf).
 * @details Same conventions as maf::math::cholesky(): lower triangular L,
 *          upper half zeroed.
 * @throws std::invalid_argument if the matrix is not symmetric or not
 *         positive definite.
 * @throws std::runtime_error if the backend reports a failure.
 */
template <typename DataType, Numeric T>
[[nodiscard]] Matrix<DataType> cholesky_factorize(const Matrix<T> &A) {
  if (!A.is_symmetric()) {
    throw std::invalid_argument(
        "Matrix must be symmetric to try Cholesky decomposition!");
  }
  const size_t n = A.row_count();
  if (n == 0) {
    throw std::invalid_argument("Matrix dimensions must be greater than zero.");
  }

  auto A_lap = detail::get_working_lapack_matrix<DataType>(A);
  auto *a = A_lap.data();

  auto nn = static_cast<int>(n);
  const char uplo = 'L';
  int info = 0;
  if constexpr (std::is_same_v<DataType, float>) {
    spotrf_(&uplo, &nn, a, &nn, &info);
  } else if constexpr (std::is_same_v<DataType, std::complex<float>>) {
    cpotrf_(&uplo, &nn, a, &nn, &info);
  } else if constexpr (std::is_same_v<DataType, std::complex<double>>) {
    zpotrf_(&uplo, &nn, a, &nn, &info);
  } else {
    dpotrf_(&uplo, &nn, a, &nn, &info);
  }
  if (info > 0) {
    throw std::invalid_argument("Matrix is not positive definite!");
  }
  if (info < 0) {
    throw std::runtime_error("OpenBLAS/LAPACK potrf failed");
  }

  Matrix<DataType> L = A_lap.transposed();
#pragma omp parallel for schedule(static) if (n > 256)
  for (size_t i = 0; i < n; ++i) {
    if (i + 1 >= n) {
      continue;  // Last row has no upper half to zero
    }
    std::fill_n(&L.at(i, i + 1), n - i - 1, DataType(0));
  }
  return L;
}

}  // namespace maf::math::oblas
#endif

#endif  // MAF_BLAS_LAPACK_CHOLESKY_ROUTINES_H
