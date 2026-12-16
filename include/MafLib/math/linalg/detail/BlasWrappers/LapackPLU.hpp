#ifndef MAF_BLAS_LAPACK_PLU_ROUTINES_H
#define MAF_BLAS_LAPACK_PLU_ROUTINES_H

#pragma once
#include "MafLib/main/GlobalHeader.hpp"
#include "MafLib/math/linalg/detail/BlasWrappers/BlasWrapper.hpp"
#include "MafLib/math/linalg/detail/BlasWrappers/LapackCommon.hpp"
#include "MafLib/math/linalg/detail/Matrix.hpp"

/**
 * @file LapackPluRoutines.hpp
 * @brief LAPACK PLU factorization routines (getrf) built on top of the Matrix class.
 *
 * Identical counterparts are provided by maf::math::acc (Accelerate, Apple)
 * and maf::math::oblas (OpenBLAS, Linux).
 */

#if defined(__APPLE__) && defined(ACCELERATE_AVAILABLE)
namespace maf::math::acc {

/**
 * @brief Computes the PLU factorization of A using the LAPACK backend (getrf).
 * @details Matches the conventions of plu():
 *  - P[i] is the index of the original row of A that ends up in row i, so
 *    (P * A) = L * U, i.e. row i of P*A is row P[i] of A.
 *  - L is unit lower triangular, U is upper triangular.
 * @param matrix The square input matrix.
 * @return PLUResult containing P, L, U and the sign of the permutation.
 * @throws std::runtime_error if the matrix is singular or the backend fails.
 */
template <typename DataType, Numeric T>
[[nodiscard]] PLUResult<DataType> lu_factorize(const Matrix<T> &a_matrix) {
  const size_t n = a_matrix.row_count();

  auto a_lap = detail::get_working_lapack_matrix<DataType>(a_matrix);
  auto *a = a_lap.data();

  auto nn = static_cast<__LAPACK_int>(n);
  std::vector<__LAPACK_int> ipiv(n);
  __LAPACK_int info = 0;
  if constexpr (std::is_same_v<DataType, float>) {
    sgetrf_(&nn, &nn, a, &nn, ipiv.data(), &info);
  } else if constexpr (std::is_same_v<DataType, std::complex<float>>) {
    cgetrf_(&nn, &nn, a, &nn, ipiv.data(), &info);
  } else if constexpr (std::is_same_v<DataType, std::complex<double>>) {
    zgetrf_(&nn, &nn, a, &nn, ipiv.data(), &info);
  } else {
    dgetrf_(&nn, &nn, a, &nn, ipiv.data(), &info);
  }
  if (info > 0) {
    throw std::runtime_error("Matrix is singular; pivot is near zero.");
  }
  if (info < 0) {
    throw std::runtime_error("Accelerate/LAPACK getrf failed");
  }

  std::vector<uint32> P(n);
  std::ranges::iota(P, 0);
  int8 sign = 1;
  for (size_t k = 0; k < n; ++k) {
    const auto piv = static_cast<size_t>(ipiv[k]);
    if (piv - 1 != k) {  // ipiv entries are 1-based
      std::swap(P[k], P[piv - 1]);
      sign *= -1;
    }
  }

  a_lap.transpose();
  Matrix<DataType> l = identity_matrix<DataType>(n);
  Matrix<DataType> u(n, n);
#pragma omp parallel for schedule(static) if (n > 256)
  for (size_t i = 0; i < n; ++i) {
    std::copy_n(&a_lap[i, 0], i, &l[i, 0]);
    std::copy_n(&a_lap[i, i], n - i, &u[i, i]);
  }

  return {std::move(P), std::move(l), std::move(u), sign};
}

}  // namespace maf::math::acc
#elifdef OPENBLAS_AVAILABLE
// OpenBLAS does not declare the (Fortran ABI) LAPACK routines through cblas.h.
extern "C" {
void sgetrf_(int *m, int *n, float *a, int *lda, int *ipiv, int *info);
void dgetrf_(int *m, int *n, double *a, int *lda, int *ipiv, int *info);
void cgetrf_(int *m, int *n, std::complex<float> *a, int *lda, int *ipiv, int *info);
void zgetrf_(int *m, int *n, std::complex<double> *a, int *lda, int *ipiv, int *info);
}

namespace maf::math::oblas {

/**
 * @brief Computes the PLU factorization of A using the LAPACK backend (getrf).
 * @details Same P/L/U conventions as acc::lu_factorize() and plu().
 * @throws std::invalid_argument if the matrix is not square.
 * @throws std::runtime_error if the matrix is singular or the backend fails.
 */
template <typename DataType, Numeric T>
[[nodiscard]] PLUResult<DataType> lu_factorize(const Matrix<T> &A) {
  if (A.row_count() != A.column_count()) {
    throw std::invalid_argument("Matrix must be square for PLU decomposition!");
  }
  const size_t n = A.row_count();
  if (n == 0) {
    throw std::invalid_argument("Matrix dimensions must be greater than zero.");
  }

  auto A_lap = detail::get_working_lapack_matrix<DataType>(A);
  auto *a = A_lap.data();

  auto nn = static_cast<int>(n);
  std::vector<int> ipiv(n);
  int info = 0;
  if constexpr (std::is_same_v<DataType, float>) {
    sgetrf_(&nn, &nn, a, &nn, ipiv.data(), &info);
  } else if constexpr (std::is_same_v<DataType, std::complex<float>>) {
    cgetrf_(&nn, &nn, a, &nn, ipiv.data(), &info);
  } else if constexpr (std::is_same_v<DataType, std::complex<double>>) {
    zgetrf_(&nn, &nn, a, &nn, ipiv.data(), &info);
  } else {
    dgetrf_(&nn, &nn, a, &nn, ipiv.data(), &info);
  }
  if (info > 0) {
    throw std::runtime_error("Matrix is singular; pivot is near zero.");
  }
  if (info < 0) {
    throw std::runtime_error("OpenBLAS/LAPACK getrf failed");
  }

  std::vector<uint32> P(n);
  std::iota(P.begin(), P.end(), 0);
  int8 sign = 1;
  for (size_t k = 0; k < n; ++k) {
    const auto piv = static_cast<size_t>(ipiv[k]);
    if (piv - 1 != k) {  // ipiv entries are 1-based
      std::swap(P[k], P[piv - 1]);
      sign *= -1;
    }
  }

  Matrix<DataType> combined = A_lap.transposed();
  Matrix<DataType> L = identity_matrix<DataType>(n);
  Matrix<DataType> U(n, n);
#pragma omp parallel for schedule(static) if (n > 256)
  for (size_t i = 0; i < n; ++i) {
    std::copy_n(&combined.at(i, 0), i, &L.at(i, 0));
    std::copy_n(&combined.at(i, i), n - i, &U.at(i, i));
  }

  return {std::move(P), std::move(L), std::move(U), sign};
}

}  // namespace maf::math::oblas
#endif

#endif  // MAF_BLAS_LAPACK_PLU_ROUTINES_H
