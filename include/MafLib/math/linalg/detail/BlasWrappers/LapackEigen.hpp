#ifndef MAF_BLAS_LAPACK_EIGEN_ROUTINES_H
#define MAF_BLAS_LAPACK_EIGEN_ROUTINES_H

#pragma once
#include "MafLib/main/GlobalHeader.hpp"
#include "MafLib/math/linalg/detail/BlasWrappers/BlasWrapper.hpp"
#include "MafLib/math/linalg/detail/BlasWrappers/LapackCommon.hpp"
#include "MafLib/math/linalg/detail/Matrix.hpp"

/**
 * @file LapackEigenRoutines.hpp
 * @brief LAPACK eigendecomposition routines (geev) built on top of the Matrix class.
 *
 * Identical counterparts are provided by maf::math::acc (Accelerate, Apple)
 * and maf::math::oblas (OpenBLAS, Linux).
 */

#if defined(__APPLE__) && defined(ACCELERATE_AVAILABLE)
namespace maf::math::acc {

template <typename DataType, Numeric T>
[[nodiscard]] auto eigen_decompose(const Matrix<T> &a_matrix) {
  const size_t n = a_matrix.row_count();
  auto a_lap = detail::get_working_lapack_matrix<DataType>(a_matrix);
  auto *a = a_lap.data();

  auto nn = static_cast<__LAPACK_int>(n);
  if constexpr (is_complex_v<DataType>) {
    // Complex geev: complex eigenvalues W, real workspace RWORK(2*N).
    static constexpr char JOBVL = 'N';
    static constexpr char JOBVR = 'V';
    using S = scalar_type_t<DataType>;
    std::vector<DataType> w(n);
    std::vector<S> rwork(2 * n);
    Matrix<DataType> e_vcs(n, n);
    Matrix<DataType> vl_dummy(n,
                              n);  // Accelerate dereferences VL even with jobvl='N'
    __LAPACK_int info{0};
    __LAPACK_int lwork{-1};
    DataType wq{0};
    if constexpr (std::is_same_v<DataType, std::complex<float>>) {
      cgeev_(&JOBVL, &JOBVR, &nn, a, &nn, w.data(), vl_dummy.data(), &nn, e_vcs.data(),
             &nn, &wq, &lwork, rwork.data(), &info);
    } else {
      zgeev_(&JOBVL, &JOBVR, &nn, a, &nn, w.data(), vl_dummy.data(), &nn, e_vcs.data(),
             &nn, &wq, &lwork, rwork.data(), &info);
    }
    if (info != 0) {
      throw std::runtime_error("Accelerate/LAPACK geev workspace query failed");
    }
    const S wq_real = wq.real();
    lwork = static_cast<__LAPACK_int>(std::max<S>(S(1), std::ceil(wq_real)));
    std::vector<DataType> work(static_cast<size_t>(lwork));
    if constexpr (std::is_same_v<DataType, std::complex<float>>) {
      cgeev_(&JOBVL, &JOBVR, &nn, a, &nn, w.data(), vl_dummy.data(), &nn, e_vcs.data(),
             &nn, work.data(), &lwork, rwork.data(), &info);
    } else {
      zgeev_(&JOBVL, &JOBVR, &nn, a, &nn, w.data(), vl_dummy.data(), &nn, e_vcs.data(),
             &nn, work.data(), &lwork, rwork.data(), &info);
    }
    if (info != 0) {
      throw std::runtime_error("Accelerate/LAPACK geev failed");
    }
    EigenResult<DataType> result(n);
    for (size_t i = 0; i < n; ++i) {
      std::span row_span = e_vcs.row_span(i);
      Vector<DataType> eigenvector(row_span.size(), row_span.data());
      result[i] = {std::move(eigenvector), w[i]};
    }
    return result;
  } else {
    static constexpr char JOBVL = 'N';
    static constexpr char JOBVR = 'V';
    std::vector<DataType> wr(n);
    std::vector<DataType> wi(n);
    Matrix<DataType> e_vcs(n, n);
    Matrix<DataType> vl_dummy(n,
                              n);  // Accelerate dereferences VL even with jobvl='N'
    __LAPACK_int info{0};
    __LAPACK_int lwork{-1};
    DataType wq{0};
    if constexpr (std::is_same_v<DataType, float>) {
      sgeev_(&JOBVL, &JOBVR, &nn, a, &nn, wr.data(), wi.data(), vl_dummy.data(), &nn,
             e_vcs.data(), &nn, &wq, &lwork, &info);
    } else {
      dgeev_(&JOBVL, &JOBVR, &nn, a, &nn, wr.data(), wi.data(), vl_dummy.data(), &nn,
             e_vcs.data(), &nn, &wq, &lwork, &info);
    }
    if (info != 0) {
      throw std::runtime_error("Accelerate/LAPACK geev workspace query failed");
    }

    static constexpr DataType ONE{1.0};
    lwork = static_cast<__LAPACK_int>(std::max(ONE, std::ceil(wq)));
    std::vector<DataType> work(static_cast<size_t>(lwork));

    if constexpr (std::is_same_v<DataType, float>) {
      sgeev_(&JOBVL, &JOBVR, &nn, a, &nn, wr.data(), wi.data(), vl_dummy.data(), &nn,
             e_vcs.data(), &nn, work.data(), &lwork, &info);
    } else {
      dgeev_(&JOBVL, &JOBVR, &nn, a, &nn, wr.data(), wi.data(), vl_dummy.data(), &nn,
             e_vcs.data(), &nn, work.data(), &lwork, &info);
    }

    if (info != 0) {
      throw std::runtime_error("Accelerate/LAPACK geev failed");
    }

    EigenResult<DataType> result(n);

    for (size_t i = 0; i < n; ++i) {
      std::span row_span = e_vcs.row_span(i);
      DataType value = wr[i];
      Vector<DataType> eigenvector(row_span.size(), row_span.data());
      result[i] = {std::move(eigenvector), value};
    }
    return result;
  }  // else (real)
}

}  // namespace maf::math::acc
#elifdef OPENBLAS_AVAILABLE
// OpenBLAS does not declare the (Fortran ABI) LAPACK routines through cblas.h.
extern "C" {
void sgeev_(const char *jobvl, const char *jobvr, const int *n, float *a,
            const int *lda, float *wr, float *wi, float *vl, const int *ldvl, float *vr,
            const int *ldvr, float *work, const int *lwork, int *info);
void dgeev_(const char *jobvl, const char *jobvr, const int *n, double *a,
            const int *lda, double *wr, double *wi, double *vl, const int *ldvl,
            double *vr, const int *ldvr, double *work, const int *lwork, int *info);
void cgeev_(const char *jobvl, const char *jobvr, const int *n, std::complex<float> *a,
            const int *lda, std::complex<float> *w, std::complex<float> *vl,
            const int *ldvl, std::complex<float> *vr, const int *ldvr,
            std::complex<float> *work, const int *lwork, float *rwork, int *info);
void zgeev_(const char *jobvl, const char *jobvr, const int *n, std::complex<double> *a,
            const int *lda, std::complex<double> *w, std::complex<double> *vl,
            const int *ldvl, std::complex<double> *vr, const int *ldvr,
            std::complex<double> *work, const int *lwork, double *rwork, int *info);
;
}

namespace maf::math::oblas {

/**
 * @brief Computes the eigendecomposition using LAPACK (geev).
 * @details Mirrors acc::eigen_decompose(). For real DataType the imaginary
 * parts of eigenvalues are dropped (existing behaviour); for complex
 * DataType eigenvalues/eigenvectors are complex.
 */
template <typename DataType, Numeric T>
[[nodiscard]] auto eigen_decompose(const Matrix<T> &a_matrix) {
  const size_t n = a_matrix.row_count();
  auto a_lap = detail::get_working_lapack_matrix<DataType>(a_matrix);
  auto *a = a_lap.data();
  auto nn = static_cast<int>(n);
  static constexpr char JOBVL = 'N';
  static constexpr char JOBVR = 'V';
  int info{0};
  int lwork{-1};

  if constexpr (is_complex_v<DataType>) {
    using S = scalar_type_t<DataType>;
    std::vector<DataType> w(n);
    std::vector<S> rwork(2 * n);
    Matrix<DataType> e_vcs(n, n);
    Matrix<DataType> vl_dummy(n, n);
    DataType wq{0};
    if constexpr (std::is_same_v<DataType, std::complex<float>>) {
      cgeev_(&JOBVL, &JOBVR, &nn, a, &nn, w.data(), vl_dummy.data(), &nn, e_vcs.data(),
             &nn, &wq, &lwork, rwork.data(), &info);
    } else {
      zgeev_(&JOBVL, &JOBVR, &nn, a, &nn, w.data(), vl_dummy.data(), &nn, e_vcs.data(),
             &nn, &wq, &lwork, rwork.data(), &info);
    }
    if (info != 0) {
      throw std::runtime_error("OpenBLAS/LAPACK geev workspace query failed");
    }
    const S wq_real = wq.real();
    lwork = static_cast<int>(std::max<S>(S(1), std::ceil(wq_real)));
    std::vector<DataType> work(static_cast<size_t>(lwork));
    if constexpr (std::is_same_v<DataType, std::complex<float>>) {
      cgeev_(&JOBVL, &JOBVR, &nn, a, &nn, w.data(), vl_dummy.data(), &nn, e_vcs.data(),
             &nn, work.data(), &lwork, rwork.data(), &info);
    } else {
      zgeev_(&JOBVL, &JOBVR, &nn, a, &nn, w.data(), vl_dummy.data(), &nn, e_vcs.data(),
             &nn, work.data(), &lwork, rwork.data(), &info);
    }
    if (info != 0) {
      throw std::runtime_error("OpenBLAS/LAPACK geev failed");
    }
    EigenResult<DataType> result(n);
    for (size_t i = 0; i < n; ++i) {
      std::span row_span = e_vcs.row_span(i);
      Vector<DataType> eigenvector(row_span.size(), row_span.data());
      result[i] = {std::move(eigenvector), w[i]};
    }
    return result;
  } else {
    std::vector<DataType> wr(n);
    std::vector<DataType> wi(n);
    Matrix<DataType> e_vcs(n, n);
    Matrix<DataType> vl_dummy(n, n);
    DataType wq{0};
    if constexpr (std::is_same_v<DataType, float>) {
      sgeev_(&JOBVL, &JOBVR, &nn, a, &nn, wr.data(), wi.data(), vl_dummy.data(), &nn,
             e_vcs.data(), &nn, &wq, &lwork, &info);
    } else {
      dgeev_(&JOBVL, &JOBVR, &nn, a, &nn, wr.data(), wi.data(), vl_dummy.data(), &nn,
             e_vcs.data(), &nn, &wq, &lwork, &info);
    }
    if (info != 0) {
      throw std::runtime_error("OpenBLAS/LAPACK geev workspace query failed");
    }
    lwork = static_cast<int>(std::max<double>(1.0, std::ceil(static_cast<double>(wq))));
    std::vector<DataType> work(static_cast<size_t>(lwork));
    if constexpr (std::is_same_v<DataType, float>) {
      sgeev_(&JOBVL, &JOBVR, &nn, a, &nn, wr.data(), wi.data(), vl_dummy.data(), &nn,
             e_vcs.data(), &nn, work.data(), &lwork, &info);
    } else {
      dgeev_(&JOBVL, &JOBVR, &nn, a, &nn, wr.data(), wi.data(), vl_dummy.data(), &nn,
             e_vcs.data(), &nn, work.data(), &lwork, &info);
    }
    if (info != 0) {
      throw std::runtime_error("OpenBLAS/LAPACK geev failed");
    }
    EigenResult<DataType> result(n);
    for (size_t i = 0; i < n; ++i) {
      std::span row_span = e_vcs.row_span(i);
      Vector<DataType> eigenvector(row_span.size(), row_span.data());
      result[i] = {std::move(eigenvector), wr[i]};
    }
    return result;
  }
}

}  // namespace maf::math::oblas
#endif

#endif  // MAF_BLAS_LAPACK_EIGEN_ROUTINES_H
