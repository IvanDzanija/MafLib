#ifndef MAF_BLAS_LAPACK_QR_ROUTINES_H
#define MAF_BLAS_LAPACK_QR_ROUTINES_H

#pragma once
#include "MafLib/main/GlobalHeader.hpp"
#include "MafLib/math/linalg/detail/BlasWrappers/BlasWrapper.hpp"
#include "MafLib/math/linalg/detail/BlasWrappers/LapackCommon.hpp"
#include "MafLib/math/linalg/detail/Matrix.hpp"

/**
 * @file LapackQRRoutines.hpp
 * @brief LAPACK QR factorization routines (geqrf/orgqr/ungqr, larfg) built on top of
 * the Matrix class.
 * Identical counterparts are provided by maf::math::acc (Accelerate, Apple)
 * and maf::math::oblas (OpenBLAS, Linux).
 */
namespace maf::math::detail {
/**
 * @brief Copies the upper triangle of a compact LAPACK QR factorization
 * (column-major buffer held in the row-major a_lap) into a row-major R.
 * Entries below the diagonal (and rows beyond k for thin R) stay zero.
 */
template <typename DataType>
[[nodiscard]] Matrix<DataType> extract_qr_r(const Matrix<DataType> &a_lap, size_t m,
                                            size_t n, size_t k, bool full_r) {
  Matrix<DataType> r(full_r ? m : k, n);
  for (size_t i = 0; i < r.row_count(); ++i) {
    for (size_t j = i; j < n; ++j) {
      r[i, j] = a_lap[j, i];
    }
  }
  return r;
}

/**
 * @brief Copies a generated Q (column-major buffer in a_lap) into a
 * row-major Matrix via the flipped-index read.
 */
template <typename DataType>
[[nodiscard]] Matrix<DataType> extract_qr_q(const Matrix<DataType> &a_lap, size_t m,
                                            size_t qcols) {
  Matrix<DataType> q(m, qcols);
  for (size_t i = 0; i < m; ++i) {
    for (size_t j = 0; j < qcols; ++j) {
      q[i, j] = a_lap[j, i];
    }
  }
  return q;
}

/**
 * @brief Zero-padded square buffer holding the first n columns of the
 * compact QR factorization, for generating a full m x m Q when m > n.
 * Both matrices share row stride m, so this copies the first n*m buffer
 * elements contiguously (the first n column-major columns).
 */
template <typename DataType>
[[nodiscard]] Matrix<DataType> make_full_q_buffer(const Matrix<DataType> &a_lap,
                                                  size_t m, size_t n) {
  Matrix<DataType> a_big(m, m);
  for (size_t r = 0; r < n; ++r) {
    for (size_t c = 0; c < m; ++c) {
      a_big[r, c] = a_lap[r, c];
    }
  }
  return a_big;
}
}  // namespace maf::math::detail

#if defined(__APPLE__) && defined(ACCELERATE_AVAILABLE)
namespace maf::math::acc {

/**
 * @brief Computes the Householder reflector for given column.
 * @param A The input matrix.
 * @return Numeric tau
 */
template <Numeric T>
[[nodiscard]] auto householder_reflector(MatrixView<T> a_matrix, size_t j) {
  const auto n = static_cast<__LAPACK_int>(a_matrix.row_count() - j);
  const __LAPACK_int incx{1};

  T *alpha = &a_matrix[j, j];
  T *x = n > 1 ? &a_matrix[j + 1, j] : alpha;
  T tau{};

  if constexpr (std::same_as<T, float>) {
    slarfg_(&n, alpha, x, &incx, &tau);
  } else {
    dlarfg_(&n, alpha, x, &incx, &tau);
  }

  return tau;
}

/** @brief Runs geqrf in place on @p a (query, allocate workspace, factor). */
template <typename DataType>
inline void qr_geqrf_inplace(DataType *a, __LAPACK_int &mm, __LAPACK_int &nn,
                             __LAPACK_int &lda, DataType *tau) {
  __LAPACK_int info{0};
  __LAPACK_int lwork{-1};
  DataType wq{0};  // query writes WORK(1); size is its real part for complex
  if constexpr (std::same_as<DataType, float>) {
    sgeqrf_(&mm, &nn, a, &lda, tau, &wq, &lwork, &info);
  } else if constexpr (std::same_as<DataType, std::complex<float>>) {
    cgeqrf_(&mm, &nn, a, &lda, tau, &wq, &lwork, &info);
  } else if constexpr (std::same_as<DataType, std::complex<double>>) {
    zgeqrf_(&mm, &nn, a, &lda, tau, &wq, &lwork, &info);
  } else {
    dgeqrf_(&mm, &nn, a, &lda, tau, &wq, &lwork, &info);
  }
  if (info != 0) {
    throw std::runtime_error("Accelerate/LAPACK geqrf workspace query failed");
  }
  scalar_type_t<DataType> wq_real;
  if constexpr (Complex<DataType>) {
    wq_real = wq.real();
  } else {
    wq_real = wq;
  }
  lwork = static_cast<__LAPACK_int>(std::max<scalar_type_t<DataType>>(
      scalar_type_t<DataType>(1), std::ceil(wq_real)));
  std::vector<DataType> work(static_cast<size_t>(lwork));
  if constexpr (std::same_as<DataType, float>) {
    sgeqrf_(&mm, &nn, a, &lda, tau, work.data(), &lwork, &info);
  } else if constexpr (std::same_as<DataType, std::complex<float>>) {
    cgeqrf_(&mm, &nn, a, &lda, tau, work.data(), &lwork, &info);
  } else if constexpr (std::same_as<DataType, std::complex<double>>) {
    zgeqrf_(&mm, &nn, a, &lda, tau, work.data(), &lwork, &info);
  } else {
    dgeqrf_(&mm, &nn, a, &lda, tau, work.data(), &lwork, &info);
  }
  if (info != 0) {
    throw std::runtime_error("Accelerate/LAPACK geqrf failed");
  }
}

/** @brief Generates Q from the reflectors in @p a (orgqr, or ungqr for complex). */
template <typename DataType>
inline void qr_orgqr_generate(DataType *a, __LAPACK_int &mm, __LAPACK_int &qcols,
                              __LAPACK_int &kk, __LAPACK_int &lda, DataType *tau) {
  __LAPACK_int info{0};
  __LAPACK_int lwork{-1};
  DataType wq{0};
  if constexpr (std::same_as<DataType, float>) {
    sorgqr_(&mm, &qcols, &kk, a, &lda, tau, &wq, &lwork, &info);
  } else if constexpr (std::same_as<DataType, std::complex<float>>) {
    cungqr_(&mm, &qcols, &kk, a, &lda, tau, &wq, &lwork, &info);
  } else if constexpr (std::same_as<DataType, std::complex<double>>) {
    zungqr_(&mm, &qcols, &kk, a, &lda, tau, &wq, &lwork, &info);
  } else {
    dorgqr_(&mm, &qcols, &kk, a, &lda, tau, &wq, &lwork, &info);
  }
  if (info != 0) {
    throw std::runtime_error("Accelerate/LAPACK orgqr/ungqr workspace query failed");
  }
  scalar_type_t<DataType> wq_real;
  if constexpr (Complex<DataType>) {
    wq_real = wq.real();
  } else {
    wq_real = wq;
  }
  lwork = static_cast<__LAPACK_int>(std::max<scalar_type_t<DataType>>(
      scalar_type_t<DataType>(1), std::ceil(wq_real)));
  std::vector<DataType> work(static_cast<size_t>(lwork));
  if constexpr (std::same_as<DataType, float>) {
    sorgqr_(&mm, &qcols, &kk, a, &lda, tau, work.data(), &lwork, &info);
  } else if constexpr (std::same_as<DataType, std::complex<float>>) {
    cungqr_(&mm, &qcols, &kk, a, &lda, tau, work.data(), &lwork, &info);
  } else if constexpr (std::same_as<DataType, std::complex<double>>) {
    zungqr_(&mm, &qcols, &kk, a, &lda, tau, work.data(), &lwork, &info);
  } else {
    dorgqr_(&mm, &qcols, &kk, a, &lda, tau, work.data(), &lwork, &info);
  }
  if (info != 0) {
    throw std::runtime_error("Accelerate/LAPACK orgqr failed");
  }
}

/**
 * @brief Computes the QR factorization of A using the LAPACK backend.
 * @details Follows the thin/full conventions of QR_decompostion():
 *  - R is (m x n) if full_R else (k x n), with k = min(m, n).
 *  - Q is (m x m) if full_Q else (m x k).
 * @param A The input matrix.
 * @param full_Q Whether to produce the full m x m orthogonal matrix Q.
 * @param full_R Whether to produce the full m x n upper triangular matrix R.
 * @return QRResult containing Q and R.
 * @throws std::runtime_error if the LAPACK backend reports a failure.
 */
template <typename DataType, Numeric T>
[[nodiscard]] QRResult<DataType> qr_factorize(const Matrix<T> &a_matrix,
                                              bool full_q = false,
                                              bool full_r = false) {
  const size_t m = a_matrix.row_count();
  const size_t n = a_matrix.column_count();
  const size_t k = std::min(m, n);

  auto a_lap = detail::get_working_lapack_matrix<DataType>(a_matrix);
  auto *a = a_lap.data();

  auto mm = static_cast<__LAPACK_int>(m);
  auto nn = static_cast<__LAPACK_int>(n);
  auto kk = static_cast<__LAPACK_int>(k);
  auto lda = static_cast<__LAPACK_int>(m);
  std::vector<DataType> tau_lap(k);

  qr_geqrf_inplace<DataType>(a, mm, nn, lda, tau_lap.data());
  auto r = detail::extract_qr_r(a_lap, m, n, k, full_r);

  if (full_q && m > n) {
    a_lap = detail::make_full_q_buffer(a_lap, m, n);
    a = a_lap.data();
    nn = static_cast<__LAPACK_int>(m);
  }
  const size_t qcols_sz = full_q ? m : k;
  auto qcols = static_cast<__LAPACK_int>(qcols_sz);
  qr_orgqr_generate<DataType>(a, mm, qcols, kk, lda, tau_lap.data());

  auto q = detail::extract_qr_q(a_lap, m, qcols_sz);
  return {std::move(q), std::move(r)};
}

}  // namespace maf::math::acc
#elifdef OPENBLAS_AVAILABLE
// OpenBLAS does not declare the (Fortran ABI) LAPACK routines through cblas.h.
extern "C" {
extern "C" {
void sgeqrf_(int *m, int *n, float *a, int *lda, float *tau, float *work, int *lwork,
             int *info);
void dgeqrf_(int *m, int *n, double *a, int *lda, double *tau, double *work, int *lwork,
             int *info);
void sorgqr_(int *m, int *n, int *k, float *a, int *lda, float *tau, float *work,
             int *lwork, int *info);
void dorgqr_(int *m, int *n, int *k, double *a, int *lda, double *tau, double *work,
             int *lwork, int *info);
void cgeqrf_(int *m, int *n, std::complex<float> *a, int *lda, std::complex<float> *tau,
             std::complex<float> *work, int *lwork, int *info);
void zgeqrf_(int *m, int *n, std::complex<double> *a, int *lda,
             std::complex<double> *tau, std::complex<double> *work, int *lwork,
             int *info);
void cungqr_(int *m, int *n, int *k, std::complex<float> *a, int *lda,
             std::complex<float> *tau, std::complex<float> *work, int *lwork,
             int *info);
void zungqr_(int *m, int *n, int *k, std::complex<double> *a, int *lda,
             std::complex<double> *tau, std::complex<double> *work, int *lwork,
             int *info);
void slarfg_(const int *, float *, float *, const int *, float *);
void dlarfg_(const int *, double *, double *, const int *, double *);
}

namespace maf::math::oblas {

/**
 * @brief Computes the Householder reflector for given column.
 * @param A The input matrix.
 * @return Numeric tau
 */
template <Numeric T>
[[nodiscard]] auto householder_reflector(MatrixView<T> a_matrix, size_t j) {
  const auto n = static_cast<int>(a_matrix.row_count() - j);
  const int incx{1};

  T *alpha = &a_matrix[j, j];
  T *x = n > 1 ? &a_matrix[j + 1, j] : alpha;
  T tau{};

  if constexpr (std::same_as<T, float>) {
    slarfg_(&n, alpha, x, &incx, &tau);
  } else {
    dlarfg_(&n, alpha, x, &incx, &tau);
  }

  return tau;
}

/** @brief Runs geqrf in place on @p a (query, allocate workspace, factor). */
template <typename DataType>
inline void qr_geqrf_inplace(DataType *a, int &mm, int &nn, int &lda, DataType *tau) {
  int info{0};
  int lwork{-1};
  DataType wq{0};  // query writes WORK(1); size is its real part for complex
  if constexpr (std::same_as<DataType, float>) {
    sgeqrf_(&mm, &nn, a, &lda, tau, &wq, &lwork, &info);
  } else if constexpr (std::same_as<DataType, std::complex<float>>) {
    cgeqrf_(&mm, &nn, a, &lda, tau, &wq, &lwork, &info);
  } else if constexpr (std::same_as<DataType, std::complex<double>>) {
    zgeqrf_(&mm, &nn, a, &lda, tau, &wq, &lwork, &info);
  } else {
    dgeqrf_(&mm, &nn, a, &lda, tau, &wq, &lwork, &info);
  }
  if (info != 0) {
    throw std::runtime_error("OpenBLAS/LAPACK geqrf workspace query failed");
  }
  scalar_type_t<DataType> wq_real;
  if constexpr (Complex<DataType>) {
    wq_real = wq.real();
  } else {
    wq_real = wq;
  }
  lwork = static_cast<int>(std::max<scalar_type_t<DataType>>(scalar_type_t<DataType>(1),
                                                             std::ceil(wq_real)));
  std::vector<DataType> work(static_cast<size_t>(lwork));
  if constexpr (std::same_as<DataType, float>) {
    sgeqrf_(&mm, &nn, a, &lda, tau, work.data(), &lwork, &info);
  } else if constexpr (std::same_as<DataType, std::complex<float>>) {
    cgeqrf_(&mm, &nn, a, &lda, tau, work.data(), &lwork, &info);
  } else if constexpr (std::same_as<DataType, std::complex<double>>) {
    zgeqrf_(&mm, &nn, a, &lda, tau, work.data(), &lwork, &info);
  } else {
    dgeqrf_(&mm, &nn, a, &lda, tau, work.data(), &lwork, &info);
  }
  if (info != 0) {
    throw std::runtime_error("OpenBLAS/LAPACK geqrf failed");
  }
}

/** @brief Generates Q from the reflectors in @p a (orgqr, or ungqr for complex). */
template <typename DataType>
inline void qr_orgqr_generate(DataType *a, int &mm, int &qcols, int &kk, int &lda,
                              DataType *tau) {
  int info{0};
  int lwork{-1};
  DataType wq{0};
  if constexpr (std::same_as<DataType, float>) {
    sorgqr_(&mm, &qcols, &kk, a, &lda, tau, &wq, &lwork, &info);
  } else if constexpr (std::same_as<DataType, std::complex<float>>) {
    cungqr_(&mm, &qcols, &kk, a, &lda, tau, &wq, &lwork, &info);
  } else if constexpr (std::same_as<DataType, std::complex<double>>) {
    zungqr_(&mm, &qcols, &kk, a, &lda, tau, &wq, &lwork, &info);
  } else {
    dorgqr_(&mm, &qcols, &kk, a, &lda, tau, &wq, &lwork, &info);
  }
  if (info != 0) {
    throw std::runtime_error("OpenBLAS/LAPACK orgqr/ungqr workspace query failed");
  }
  scalar_type_t<DataType> wq_real;
  if constexpr (Complex<DataType>) {
    wq_real = wq.real();
  } else {
    wq_real = wq;
  }
  lwork = static_cast<int>(std::max<scalar_type_t<DataType>>(scalar_type_t<DataType>(1),
                                                             std::ceil(wq_real)));
  std::vector<DataType> work(static_cast<size_t>(lwork));
  if constexpr (std::same_as<DataType, float>) {
    sorgqr_(&mm, &qcols, &kk, a, &lda, tau, work.data(), &lwork, &info);
  } else if constexpr (std::same_as<DataType, std::complex<float>>) {
    cungqr_(&mm, &qcols, &kk, a, &lda, tau, work.data(), &lwork, &info);
  } else if constexpr (std::same_as<DataType, std::complex<double>>) {
    zungqr_(&mm, &qcols, &kk, a, &lda, tau, work.data(), &lwork, &info);
  } else {
    dorgqr_(&mm, &qcols, &kk, a, &lda, tau, work.data(), &lwork, &info);
  }
  if (info != 0) {
    throw std::runtime_error("OpenBLAS/LAPACK orgqr failed");
  }
}

/**
 * @brief Computes the QR factorization of A using the LAPACK backend.
 * @details Follows the thin/full conventions of QR_decompostion():
 *  - R is (m x n) if full_R else (k x n), with k = min(m, n).
 *  - Q is (m x m) if full_Q else (m x k).
 * @param A The input matrix.
 * @param full_Q Whether to produce the full m x m orthogonal matrix Q.
 * @param full_R Whether to produce the full m x n upper triangular matrix R.
 * @return QRResult containing Q and R.
 * @throws std::invalid_argument if A is empty.
 * @throws std::runtime_error if the LAPACK backend reports a failure.
 */
template <typename DataType, Numeric T>
[[nodiscard]] QRResult<DataType> qr_factorize(const Matrix<T> &A, bool full_Q = false,
                                              bool full_R = false) {
  const size_t m = A.row_count();
  const size_t n = A.column_count();
  if (m == 0 || n == 0) {
    throw std::invalid_argument("Cannot perform QR decomposition on empty matrix!");
  }
  const size_t k = std::min(m, n);

  auto A_lap = detail::get_working_lapack_matrix<DataType>(A);
  auto *a = A_lap.data();

  auto mm = static_cast<int>(m);
  auto nn = static_cast<int>(n);
  auto kk = static_cast<int>(k);
  auto lda = static_cast<int>(m);
  std::vector<DataType> tau_lap(k);

  qr_geqrf_inplace<DataType>(a, mm, nn, lda, tau_lap.data());
  auto R = detail::extract_qr_r(A_lap, m, n, k, full_R);

  if (full_Q && m > n) {
    A_lap = detail::make_full_q_buffer(A_lap, m, n);
    a = A_lap.data();
    nn = static_cast<int>(m);
  }
  const size_t qcols_sz = full_Q ? m : k;
  auto qcols = static_cast<int>(qcols_sz);
  qr_orgqr_generate<DataType>(a, mm, qcols, kk, lda, tau_lap.data());

  auto Q = detail::extract_qr_q(A_lap, m, qcols_sz);
  return {std::move(Q), std::move(R)};
}

}  // namespace maf::math::oblas
#endif

#endif  // MAF_BLAS_LAPACK_QR_ROUTINES_H
