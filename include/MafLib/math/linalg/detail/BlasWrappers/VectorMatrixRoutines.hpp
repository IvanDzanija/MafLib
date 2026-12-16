#ifndef VECTOR_MATRIX_ROUTINES_H
#define VECTOR_MATRIX_ROUTINES_H

#pragma once
#include "MafLib/math/linalg/detail/BlasWrappers/BlasWrapper.hpp"

/**
 * @file VectorMatrixRoutines.hpp
 * @brief Pointer-level BLAS level 2 matrix-vector routines.
 *
 * All routines take raw pointers, dimensions and strides; they own no
 * containers and perform no type conversions. Identical counterparts are
 * provided by maf::math::acc (Accelerate, Apple) and maf::math::oblas
 * (OpenBLAS, Linux).
 */

#if defined(__APPLE__) && defined(ACCELERATE_AVAILABLE)
namespace maf::math::acc {
//=============================================================================
// BLAS LEVEL 2 ROUTINES
//=============================================================================

/** @brief y = A * x (float).
 *
 *  @param rows Number of rows of A.
 *  @param cols Number of columns of A.
 *  @param a Pointer to a (rows x cols) row-major matrix (dense part of
 *  possibly larger buffer).
 *  @param x Pointer to a vector of cols elements.
 *  @param incx Stride between elements of x.
 *  @param y Pointer to a vector of rows elements (overwritten).
 *  @param lda Leading dimension (row stride) of A; equals cols for a dense
 *  matrix.
 */
inline void sgemvm(size_t rows, size_t cols, const float *a, const float *x,
                   size_t incx, float *y, size_t lda) {
  // https://developer.apple.com/documentation/accelerate/cblas_sgemv(_:_:_:_:_:_:_:_:_:_:_:_:)?language=objc
  cblas_sgemv(CblasRowMajor, CblasNoTrans, static_cast<int>(rows),
              static_cast<int>(cols), 1.0F, a, static_cast<int>(lda), x,
              static_cast<int>(incx), 0.0F, y, 1);
}

/** @brief y = A * x (double). */
inline void dgemvm(size_t rows, size_t cols, const double *a, const double *x,
                   size_t incx, double *y, size_t lda) {
  // https://developer.apple.com/documentation/accelerate/cblas_dgemv(_:_:_:_:_:_:_:_:_:_:_:_:)?language=objc
  cblas_dgemv(CblasRowMajor, CblasNoTrans, static_cast<int>(rows),
              static_cast<int>(cols), 1.0, a, static_cast<int>(lda), x,
              static_cast<int>(incx), 0.0, y, 1);
}

/** @brief y = x^T * A (float).
 *
 *  @param rows Number of rows of A.
 *  @param cols Number of columns of A.
 *  @param a Pointer to a (rows x cols) row-major matrix (dense part of
 *  possibly larger buffer).
 *  @param x Pointer to a vector of rows elements.
 *  @param incx Stride between elements of x.
 *  @param y Pointer to a vector of cols elements (overwritten).
 *  @param lda Leading dimension (row stride) of A; equals cols for a dense
 *  matrix.
 */
inline void sgevmm(size_t rows, size_t cols, const float *a, const float *x,
                   size_t incx, float *y, size_t lda) {
  cblas_sgemv(CblasRowMajor, CblasTrans, static_cast<int>(rows), static_cast<int>(cols),
              1.0F, a, static_cast<int>(lda), x, static_cast<int>(incx), 0.0F, y, 1);
}

/** @brief y = x^T * A (double). */
inline void dgevmm(size_t rows, size_t cols, const double *a, const double *x,
                   size_t incx, double *y, size_t lda) {
  cblas_dgemv(CblasRowMajor, CblasTrans, static_cast<int>(rows), static_cast<int>(cols),
              1.0, a, static_cast<int>(lda), x, static_cast<int>(incx), 0.0, y, 1);
}

/** @brief A += alpha * x y^T (float).
 *
 *  @param rows Number of rows of A.
 *  @param cols Number of columns of A.
 *  @param alpha Scalar multiplier.
 *  @param x Pointer to a vector of rows elements.
 *  @param incx Stride between elements of x.
 *  @param y Pointer to a vector of cols elements.
 *  @param incy Stride between elements of y.
 *  @param a Pointer to a (rows x cols) row-major matrix (dense part of
 *  possibly larger buffer, updated in-place).
 *  @param ldc Leading dimension (row stride) of A; equals cols for a dense
 *  matrix.
 */
inline void sger(size_t rows, size_t cols, float alpha, const float *x, size_t incx,
                 const float *y, size_t incy, float *a, size_t ldc) {
  cblas_sger(CblasRowMajor, static_cast<int>(rows), static_cast<int>(cols), alpha, x,
             static_cast<int>(incx), y, static_cast<int>(incy), a,
             static_cast<int>(ldc));
}

/** @brief A += alpha * x y^T (double). */
inline void dger(size_t rows, size_t cols, double alpha, const double *x, size_t incx,
                 const double *y, size_t incy, double *a, size_t ldc) {
  cblas_dger(CblasRowMajor, static_cast<int>(rows), static_cast<int>(cols), alpha, x,
             static_cast<int>(incx), y, static_cast<int>(incy), a,
             static_cast<int>(ldc));
}

/** @brief y = A * x (complex<float>). */
inline void cgemvm(size_t rows, size_t cols, const std::complex<float> *a,
                   const std::complex<float> *x, size_t incx, std::complex<float> *y,
                   size_t lda) {
  const std::complex<float> alpha{1.0F, 0.0F};
  const std::complex<float> beta{0.0F, 0.0F};
  cblas_cgemv(CblasRowMajor, CblasNoTrans, static_cast<__LAPACK_int>(rows),
              static_cast<__LAPACK_int>(cols), &alpha, a,
              static_cast<__LAPACK_int>(lda), x, static_cast<__LAPACK_int>(incx), &beta,
              y, 1);
}

/** @brief y = A * x (complex<double>). */
inline void zgemvm(size_t rows, size_t cols, const std::complex<double> *a,
                   const std::complex<double> *x, size_t incx, std::complex<double> *y,
                   size_t lda) {
  const std::complex<double> alpha{1.0, 0.0};
  const std::complex<double> beta{0.0, 0.0};
  cblas_zgemv(CblasRowMajor, CblasNoTrans, static_cast<__LAPACK_int>(rows),
              static_cast<__LAPACK_int>(cols), &alpha, a,
              static_cast<__LAPACK_int>(lda), x, static_cast<__LAPACK_int>(incx), &beta,
              y, 1);
}

/** @brief y = x^T * A (complex<float>, plain transpose, no conjugation). */
inline void cgevmm(size_t rows, size_t cols, const std::complex<float> *a,
                   const std::complex<float> *x, size_t incx, std::complex<float> *y,
                   size_t lda) {
  const std::complex<float> alpha{1.0F, 0.0F};
  const std::complex<float> beta{0.0F, 0.0F};
  cblas_cgemv(CblasRowMajor, CblasTrans, static_cast<__LAPACK_int>(rows),
              static_cast<__LAPACK_int>(cols), &alpha, a,
              static_cast<__LAPACK_int>(lda), x, static_cast<__LAPACK_int>(incx), &beta,
              y, 1);
}

/** @brief y = x^T * A (complex<double>, plain transpose, no conjugation). */
inline void zgevmm(size_t rows, size_t cols, const std::complex<double> *a,
                   const std::complex<double> *x, size_t incx, std::complex<double> *y,
                   size_t lda) {
  const std::complex<double> alpha{1.0, 0.0};
  const std::complex<double> beta{0.0, 0.0};
  cblas_zgemv(CblasRowMajor, CblasTrans, static_cast<__LAPACK_int>(rows),
              static_cast<__LAPACK_int>(cols), &alpha, a,
              static_cast<__LAPACK_int>(lda), x, static_cast<__LAPACK_int>(incx), &beta,
              y, 1);
}

/** @brief y = x^H * A (complex<float>, conjugate transpose). */
inline void cgemv_conjtrans(size_t rows, size_t cols, const std::complex<float> *a,
                            const std::complex<float> *x, size_t incx,
                            std::complex<float> *y, size_t lda) {
  const std::complex<float> alpha{1.0F, 0.0F};
  const std::complex<float> beta{0.0F, 0.0F};
  cblas_cgemv(CblasRowMajor, CblasConjTrans, static_cast<__LAPACK_int>(rows),
              static_cast<__LAPACK_int>(cols), &alpha, a,
              static_cast<__LAPACK_int>(lda), x, static_cast<__LAPACK_int>(incx), &beta,
              y, 1);
}

/** @brief y = x^H * A (complex<double>, conjugate transpose). */
inline void zgemv_conjtrans(size_t rows, size_t cols, const std::complex<double> *a,
                            const std::complex<double> *x, size_t incx,
                            std::complex<double> *y, size_t lda) {
  const std::complex<double> alpha{1.0, 0.0};
  const std::complex<double> beta{0.0, 0.0};
  cblas_zgemv(CblasRowMajor, CblasConjTrans, static_cast<__LAPACK_int>(rows),
              static_cast<__LAPACK_int>(cols), &alpha, a,
              static_cast<__LAPACK_int>(lda), x, static_cast<__LAPACK_int>(incx), &beta,
              y, 1);
}

/** @brief A += alpha * x y^T (complex<float>, no conjugation). */
inline void cgeru(size_t rows, size_t cols, std::complex<float> alpha,
                  const std::complex<float> *x, size_t incx,
                  const std::complex<float> *y, size_t incy, std::complex<float> *a,
                  size_t ldc) {
  cblas_cgeru(CblasRowMajor, static_cast<__LAPACK_int>(rows),
              static_cast<__LAPACK_int>(cols), &alpha, x,
              static_cast<__LAPACK_int>(incx), y, static_cast<__LAPACK_int>(incy), a,
              static_cast<__LAPACK_int>(ldc));
}

/** @brief A += alpha * x y^T (complex<double>, no conjugation). */
inline void zgeru(size_t rows, size_t cols, std::complex<double> alpha,
                  const std::complex<double> *x, size_t incx,
                  const std::complex<double> *y, size_t incy, std::complex<double> *a,
                  size_t ldc) {
  cblas_zgeru(CblasRowMajor, static_cast<__LAPACK_int>(rows),
              static_cast<__LAPACK_int>(cols), &alpha, x,
              static_cast<__LAPACK_int>(incx), y, static_cast<__LAPACK_int>(incy), a,
              static_cast<__LAPACK_int>(ldc));
}

}  // namespace maf::math::acc
#elifdef OPENBLAS_AVAILABLE
namespace maf::math::oblas {
//=============================================================================
// BLAS LEVEL 2 ROUTINES
//=============================================================================

/** @brief y = A * x (float).
 *
 *  @param rows Number of rows of A.
 *  @param cols Number of columns of A.
 *  @param a Pointer to a (rows x cols) row-major matrix.
 *  @param x Pointer to a vector of cols elements.
 *  @param incx Stride between elements of x.
 *  @param y Pointer to a vector of rows elements (overwritten).
 */
inline void sgemvm(size_t rows, size_t cols, const float *a, const float *x,
                   size_t incx, float *y, size_t lda) {
  cblas_sgemv(CblasRowMajor, CblasNoTrans, static_cast<int>(rows),
              static_cast<int>(cols), 1.0F, a, static_cast<int>(lda), x,
              static_cast<int>(incx), 0.0F, y, 1);
}

/** @brief y = A * x (double). */
inline void dgemvm(size_t rows, size_t cols, const double *a, const double *x,
                   size_t incx, double *y, size_t lda) {
  cblas_dgemv(CblasRowMajor, CblasNoTrans, static_cast<int>(rows),
              static_cast<int>(cols), 1.0, a, static_cast<int>(lda), x,
              static_cast<int>(incx), 0.0, y, 1);
}

/** @brief y = x^T * A (float).
 *
 *  @param rows Number of rows of A.
 *  @param cols Number of columns of A.
 *  @param a Pointer to a (rows x cols) row-major matrix.
 *  @param x Pointer to a vector of rows elements.
 *  @param incx Stride between elements of x.
 *  @param y Pointer to a vector of cols elements (overwritten).
 */
inline void sgevmm(size_t rows, size_t cols, const float *a, const float *x,
                   size_t incx, float *y, size_t lda) {
  cblas_sgemv(CblasRowMajor, CblasTrans, static_cast<int>(rows), static_cast<int>(cols),
              1.0F, a, static_cast<int>(lda), x, static_cast<int>(incx), 0.0F, y, 1);
}

/** @brief y = x^T * A (double). */
inline void dgevmm(size_t rows, size_t cols, const double *a, const double *x,
                   size_t incx, double *y, size_t lda) {
  cblas_dgemv(CblasRowMajor, CblasTrans, static_cast<int>(rows), static_cast<int>(cols),
              1.0, a, static_cast<int>(lda), x, static_cast<int>(incx), 0.0, y, 1);
}

/** @brief A += alpha * x y^T (float).
 *
 *  @param rows Number of rows of A.
 *  @param cols Number of columns of A.
 *  @param alpha Scalar multiplier.
 *  @param x Pointer to a vector of rows elements.
 *  @param incx Stride between elements of x.
 *  @param y Pointer to a vector of cols elements.
 *  @param incy Stride between elements of y.
 *  @param a Pointer to a (rows x cols) row-major matrix (updated in-place).
 */
inline void sger(size_t rows, size_t cols, float alpha, const float *x, size_t incx,
                 const float *y, size_t incy, float *a, size_t ldc) {
  cblas_sger(CblasRowMajor, static_cast<int>(rows), static_cast<int>(cols), alpha, x,
             static_cast<int>(incx), y, static_cast<int>(incy), a,
             static_cast<int>(ldc));
}

/** @brief A += alpha * x y^T (double). */
inline void dger(size_t rows, size_t cols, double alpha, const double *x, size_t incx,
                 const double *y, size_t incy, double *a, size_t ldc) {
  cblas_dger(CblasRowMajor, static_cast<int>(rows), static_cast<int>(cols), alpha, x,
             static_cast<int>(incx), y, static_cast<int>(incy), a,
             static_cast<int>(ldc));
}

/** @brief y = A * x (complex<float>). */
inline void cgemvm(size_t rows, size_t cols, const std::complex<float> *a,
                   const std::complex<float> *x, size_t incx, std::complex<float> *y,
                   size_t lda) {
  const std::complex<float> alpha{1.0F, 0.0F};
  const std::complex<float> beta{0.0F, 0.0F};
  cblas_cgemv(CblasRowMajor, CblasNoTrans, static_cast<int>(rows),
              static_cast<int>(cols), &alpha, a, static_cast<int>(lda), x,
              static_cast<int>(incx), &beta, y, 1);
}

/** @brief y = A * x (complex<double>). */
inline void zgemvm(size_t rows, size_t cols, const std::complex<double> *a,
                   const std::complex<double> *x, size_t incx, std::complex<double> *y,
                   size_t lda) {
  const std::complex<double> alpha{1.0, 0.0};
  const std::complex<double> beta{0.0, 0.0};
  cblas_zgemv(CblasRowMajor, CblasNoTrans, static_cast<int>(rows),
              static_cast<int>(cols), &alpha, a, static_cast<int>(lda), x,
              static_cast<int>(incx), &beta, y, 1);
}

/** @brief y = x^T * A (complex<float>, plain transpose). */
inline void cgevmm(size_t rows, size_t cols, const std::complex<float> *a,
                   const std::complex<float> *x, size_t incx, std::complex<float> *y,
                   size_t lda) {
  const std::complex<float> alpha{1.0F, 0.0F};
  const std::complex<float> beta{0.0F, 0.0F};
  cblas_cgemv(CblasRowMajor, CblasTrans, static_cast<int>(rows), static_cast<int>(cols),
              &alpha, a, static_cast<int>(lda), x, static_cast<int>(incx), &beta, y, 1);
}

/** @brief y = x^T * A (complex<double>, plain transpose). */
inline void zgevmm(size_t rows, size_t cols, const std::complex<double> *a,
                   const std::complex<double> *x, size_t incx, std::complex<double> *y,
                   size_t lda) {
  const std::complex<double> alpha{1.0, 0.0};
  const std::complex<double> beta{0.0, 0.0};
  cblas_zgemv(CblasRowMajor, CblasTrans, static_cast<int>(rows), static_cast<int>(cols),
              &alpha, a, static_cast<int>(lda), x, static_cast<int>(incx), &beta, y, 1);
}

/** @brief y = x^H * A (complex<float>, conjugate transpose). */
inline void cgemv_conjtrans(size_t rows, size_t cols, const std::complex<float> *a,
                            const std::complex<float> *x, size_t incx,
                            std::complex<float> *y, size_t lda) {
  const std::complex<float> alpha{1.0F, 0.0F};
  const std::complex<float> beta{0.0F, 0.0F};
  cblas_cgemv(CblasRowMajor, CblasConjTrans, static_cast<int>(rows),
              static_cast<int>(cols), &alpha, a, static_cast<int>(lda), x,
              static_cast<int>(incx), &beta, y, 1);
}

/** @brief y = x^H * A (complex<double>, conjugate transpose). */
inline void zgemv_conjtrans(size_t rows, size_t cols, const std::complex<double> *a,
                            const std::complex<double> *x, size_t incx,
                            std::complex<double> *y, size_t lda) {
  const std::complex<double> alpha{1.0, 0.0};
  const std::complex<double> beta{0.0, 0.0};
  cblas_zgemv(CblasRowMajor, CblasConjTrans, static_cast<int>(rows),
              static_cast<int>(cols), &alpha, a, static_cast<int>(lda), x,
              static_cast<int>(incx), &beta, y, 1);
}

/** @brief A += alpha * x y^T (complex<float>, no conjugation). */
inline void cgeru(size_t rows, size_t cols, std::complex<float> alpha,
                  const std::complex<float> *x, size_t incx,
                  const std::complex<float> *y, size_t incy, std::complex<float> *a,
                  size_t ldc) {
  cblas_cgeru(CblasRowMajor, static_cast<int>(rows), static_cast<int>(cols), &alpha, x,
              static_cast<int>(incx), y, static_cast<int>(incy), a,
              static_cast<int>(ldc));
}

/** @brief A += alpha * x y^T (complex<double>, no conjugation). */
inline void zgeru(size_t rows, size_t cols, std::complex<double> alpha,
                  const std::complex<double> *x, size_t incx,
                  const std::complex<double> *y, size_t incy, std::complex<double> *a,
                  size_t ldc) {
  cblas_zgeru(CblasRowMajor, static_cast<int>(rows), static_cast<int>(cols), &alpha, x,
              static_cast<int>(incx), y, static_cast<int>(incy), a,
              static_cast<int>(ldc));
}

}  // namespace maf::math::oblas
#endif

#endif  // ACCELERATE_VECTOR_MATRIX_ROUTINES_H
