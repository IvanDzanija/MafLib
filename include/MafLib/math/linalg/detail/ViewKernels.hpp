#ifndef VIEW_KERNELS_H
#define VIEW_KERNELS_H
#pragma once
#include "MafLib/math/linalg/detail/BlasWrappers/BlasWrapper.hpp"
#include "MafLib/math/linalg/detail/Matrix.hpp"
#include "MafLib/math/linalg/detail/MatrixView.hpp"
#include "MafLib/math/linalg/detail/Vector.hpp"
#include "MafLib/math/linalg/detail/VectorView.hpp"

namespace maf::math::kernels {
enum class OP : uint8 { NOTRANS, TRANS, CONJTRANS };

namespace detail {
template <Numeric T, Numeric U, Numeric R = std::common_type_t<T, U>>
void no_trans_gemv(const MatrixView<T> &A, const VectorView<U> &x, Vector<R> &y);

template <Numeric T, Numeric U, Numeric R = std::common_type_t<T, U>>
void trans_gemv(const VectorView<T> &x, const MatrixView<U> &A, Vector<R> &y);

template <Numeric T, Numeric U, Numeric R = std::common_type_t<T, U>>
void conj_trans_gemv(const VectorView<T> &x, const MatrixView<U> &A, Vector<R> &y);
}  // namespace detail

/** @brief General matrix-vector multiplication (GEMV).
 * @tparam T Numeric type of matrix A.
 * @tparam U Numeric type of vector x.
 *
 * @attention If types of VectorView and MatrixView are the same and are floating-point
 * types, the function will attempt to use optimized BLAS routines if available
 * Otherwise, it will fall back to a manual implementation.
 *
 * @param trans Specifies whether to transpose matrix A.
 * @param A The input matrix.
 * @param x The input vector.
 * @return The resulting vector y = A * x or y = A^T * x.
 */
template <Numeric T, Numeric U>
auto gemv(OP trans, const MatrixView<T> &A, const VectorView<U> &x) {
  using T_value_type = std::remove_cvref_t<T>;
  using U_value_type = std::remove_cvref_t<U>;
  using R = std::common_type_t<T_value_type, U_value_type>;

  size_t out_size = (trans == OP::NOTRANS) ? A.row_count() : A.column_count();
  Vector<R> y(out_size,
              (trans == OP::NOTRANS) ? Orientation::COLUMN : Orientation::ROW);

#ifdef BLAS_AVAILABLE
  if constexpr (std::is_same_v<T_value_type, float> &&
                std::is_same_v<U_value_type, float>) {
    if (trans == OP::NOTRANS) {
      blas::sgemvm(A.row_count(), A.column_count(), A.data(), x.data(),
                   x.get_increment(), y.data(), A.get_stride());
    } else {
      blas::sgevmm(A.row_count(), A.column_count(), A.data(), x.data(),
                   x.get_increment(), y.data(), A.get_stride());
    }
    return y;
  } else if constexpr (std::is_same_v<T_value_type, double> &&
                       std::is_same_v<U_value_type, double>) {
    if (trans == OP::NOTRANS) {
      blas::dgemvm(A.row_count(), A.column_count(), A.data(), x.data(),
                   x.get_increment(), y.data(), A.get_stride());
    } else {
      blas::dgevmm(A.row_count(), A.column_count(), A.data(), x.data(),
                   x.get_increment(), y.data(), A.get_stride());
    }
    return y;
  } else if constexpr (std::is_same_v<T_value_type, std::complex<float>> &&
                       std::is_same_v<U_value_type, std::complex<float>>) {
    if (trans == OP::NOTRANS) {
      blas::cgemvm(A.row_count(), A.column_count(), A.data(), x.data(),
                   x.get_increment(), y.data(), A.get_stride());
    } else if (trans == OP::CONJTRANS) {
      blas::cgemv_conjtrans(A.row_count(), A.column_count(), A.data(), x.data(),
                            x.get_increment(), y.data(), A.get_stride());
    } else {
      blas::cgevmm(A.row_count(), A.column_count(), A.data(), x.data(),
                   x.get_increment(), y.data(), A.get_stride());
    }
    return y;
  } else if constexpr (std::is_same_v<T_value_type, std::complex<double>> &&
                       std::is_same_v<U_value_type, std::complex<double>>) {
    if (trans == OP::NOTRANS) {
      blas::zgemvm(A.row_count(), A.column_count(), A.data(), x.data(),
                   x.get_increment(), y.data(), A.get_stride());
    } else if (trans == OP::CONJTRANS) {
      blas::zgemv_conjtrans(A.row_count(), A.column_count(), A.data(), x.data(),
                            x.get_increment(), y.data(), A.get_stride());
    } else {
      blas::zgevmm(A.row_count(), A.column_count(), A.data(), x.data(),
                   x.get_increment(), y.data(), A.get_stride());
    }
    return y;
  }
#endif

  if (trans == OP::NOTRANS) {
    detail::no_trans_gemv(A, x, y);
  } else if (trans == OP::CONJTRANS) {
    detail::conj_trans_gemv(x, A, y);
  } else {
    detail::trans_gemv(x, A, y);
  }
  return y;
}

/** @brief General rank-1 update (GER).
 * @tparam T Numeric type of matrix A.
 * @tparam U Numeric type of vectors x and y.
 *
 * @attention If types of VectorView and MatrixView are the same and are floating-point
 * types, the function will attempt to use optimized BLAS routines if available
 * Otherwise, it will fall back to a manual implementation.
 *
 * @param A The input matrix to be updated in-place.
 * @param x The first input vector.
 * @param y The second input vector.
 * @param alpha The scalar multiplier for the rank-1 update (default is 1.0).
 */
template <
    Numeric T, Numeric U,
    typename Alpha = std::common_type_t<std::remove_cvref_t<T>, std::remove_cvref_t<U>>>
void ger(MatrixView<T> &A, const VectorView<U> &x, const VectorView<U> &y,
         Alpha alpha = Alpha(1)) {
  using T_value_type = std::remove_cvref_t<T>;
  using U_value_type = std::remove_cvref_t<U>;
  using R = std::common_type_t<T_value_type, U_value_type>;

#ifdef BLAS_AVAILABLE
  if constexpr (std::is_same_v<T_value_type, float> &&
                std::is_same_v<U_value_type, float>) {
    blas::sger(A.row_count(), A.column_count(), static_cast<float>(alpha), x.data(),
               x.get_increment(), y.data(), y.get_increment(), A.data(),
               A.get_stride());
    return;
  } else if constexpr (std::is_same_v<T_value_type, double> &&
                       std::is_same_v<U_value_type, double>) {
    blas::dger(A.row_count(), A.column_count(), static_cast<double>(alpha), x.data(),
               x.get_increment(), y.data(), y.get_increment(), A.data(),
               A.get_stride());
    return;
  } else if constexpr (std::is_same_v<T_value_type, std::complex<float>> &&
                       std::is_same_v<U_value_type, std::complex<float>>) {
    blas::cgeru(A.row_count(), A.column_count(),
                static_cast<std::complex<float>>(alpha), x.data(), x.get_increment(),
                y.data(), y.get_increment(), A.data(), A.get_stride());
    return;
  } else if constexpr (std::is_same_v<T_value_type, std::complex<double>> &&
                       std::is_same_v<U_value_type, std::complex<double>>) {
    blas::zgeru(A.row_count(), A.column_count(),
                static_cast<std::complex<double>>(alpha), x.data(), x.get_increment(),
                y.data(), y.get_increment(), A.data(), A.get_stride());
    return;
  }
#endif

  if (A.row_count() * A.column_count() >= OMP_QUADRATIC_LIMIT) {
#pragma omp parallel for
    for (size_t i = 0; i < A.row_count(); ++i) {
      for (size_t j = 0; j < A.column_count(); ++j) {
        A[i][j] += static_cast<R>(alpha) * static_cast<R>(x[i]) * static_cast<R>(y[j]);
      }
    }
  } else {
    for (size_t i = 0; i < A.row_count(); ++i) {
#pragma omp simd
      for (size_t j = 0; j < A.column_count(); ++j) {
        A[i][j] += static_cast<R>(alpha) * static_cast<R>(x[i]) * static_cast<R>(y[j]);
      }
    }
  }
}

/** @brief Computes the dot product of two vectors.
 * @tparam T Numeric type of vector x.
 * @tparam U Numeric type of vector y.
 *
 * @param x The first input vector.
 * @param y The second input vector.
 * @return The resulting scalar which is the dot product of x and y.
 * @throws std::invalid_argument if dimensions do not match or if orientations
 * are not compatible for dot product (row x column).
 */
template <Numeric T, Numeric U>
auto dot(const VectorView<T> &x, const VectorView<U> &y) {
  using T_value_type = std::remove_cvref_t<T>;
  using U_value_type = std::remove_cvref_t<U>;
  using R = std::common_type_t<T_value_type, U_value_type>;

  size_t n = x.size();
  if (n != y.size()) {
    throw std::invalid_argument("Vectors must be of same size for dot product!");
  }

#ifdef BLAS_AVAILABLE
  if constexpr (std::is_same_v<T_value_type, float> &&
                std::is_same_v<U_value_type, float>) {
    return blas::sdot(n, x.data(), x.get_increment(), y.data(), y.get_increment());
  } else if constexpr (std::is_same_v<T_value_type, double> &&
                       std::is_same_v<U_value_type, double>) {
    return blas::ddot(n, x.data(), x.get_increment(), y.data(), y.get_increment());
  } else if constexpr (std::is_same_v<T_value_type, std::complex<float>> &&
                       std::is_same_v<U_value_type, std::complex<float>>) {
    return blas::cdotc(n, x.data(), x.get_increment(), y.data(), y.get_increment());
  } else if constexpr (std::is_same_v<T_value_type, std::complex<double>> &&
                       std::is_same_v<U_value_type, std::complex<double>>) {
    return blas::zdotc(n, x.data(), x.get_increment(), y.data(), y.get_increment());
  }
#endif

  // Hermitian inner product: conj(x) . y (equals x.y for real types).
  R result(0);
  if (n > OMP_LINEAR_LIMIT) {
#pragma omp parallel for reduction(+ : result)
    for (size_t i = 0; i < n; ++i) {
      result += conj_if_complex(static_cast<R>(x[i])) * static_cast<R>(y[i]);
    }
  } else {
    for (size_t i = 0; i < n; ++i) {
      result += conj_if_complex(static_cast<R>(x[i])) * static_cast<R>(y[i]);
    }
  }
  return result;
}

/** @brief Bilinear dot sum(x_i * y_i) with NO conjugation (matrix product). */
template <Numeric T, Numeric U>
auto bilinear_dot(const VectorView<T> &x, const VectorView<U> &y) {
  using T_value_type = std::remove_cvref_t<T>;
  using U_value_type = std::remove_cvref_t<U>;
  using R = std::common_type_t<T_value_type, U_value_type>;
  size_t n = x.size();
  if (n != y.size()) {
    throw std::invalid_argument("Vectors must be of same size for dot product!");
  }
#ifdef BLAS_AVAILABLE
  if constexpr (std::is_same_v<T_value_type, float> &&
                std::is_same_v<U_value_type, float>) {
    return blas::sdot(n, x.data(), x.get_increment(), y.data(), y.get_increment());
  } else if constexpr (std::is_same_v<T_value_type, double> &&
                       std::is_same_v<U_value_type, double>) {
    return blas::ddot(n, x.data(), x.get_increment(), y.data(), y.get_increment());
  } else if constexpr (std::is_same_v<T_value_type, std::complex<float>> &&
                       std::is_same_v<U_value_type, std::complex<float>>) {
    return blas::cdotu(n, x.data(), x.get_increment(), y.data(), y.get_increment());
  } else if constexpr (std::is_same_v<T_value_type, std::complex<double>> &&
                       std::is_same_v<U_value_type, std::complex<double>>) {
    return blas::zdotu(n, x.data(), x.get_increment(), y.data(), y.get_increment());
  }
#endif
  R result(0);
  for (size_t i = 0; i < n; ++i) {
    result += static_cast<R>(x[i]) * static_cast<R>(y[i]);
  }
  return result;
}

/** @brief Computes the outer product of two vectors.
 * @tparam T Numeric type of vector x.
 * @tparam U Numeric type of vector y.
 *
 * @param x The first input vector.
 * @param y The second input vector.
 * @return The resulting matrix which is the outer product of x and y.
 */
template <Numeric T, Numeric U>
auto outer(const VectorView<T> &x, const VectorView<U> &y) {
  using T_value_type = std::remove_cvref_t<T>;
  using U_value_type = std::remove_cvref_t<U>;
  using R = std::common_type_t<T_value_type, U_value_type>;

  Matrix<R> result(x.size(), y.size());
  if (x.size() * y.size() >= OMP_QUADRATIC_LIMIT) {
#pragma omp parallel for
    for (size_t i = 0; i < x.size(); ++i) {
      for (size_t j = 0; j < y.size(); ++j) {
        result[i][j] = static_cast<R>(x[i]) * static_cast<R>(y[j]);
      }
    }
  } else {
    for (size_t i = 0; i < x.size(); ++i) {
#pragma omp simd
      for (size_t j = 0; j < y.size(); ++j) {
        result[i][j] = static_cast<R>(x[i]) * static_cast<R>(y[j]);
      }
    }
  }
  return result;
}

// Implementations
namespace detail {
template <Numeric T, Numeric U, Numeric R>
void no_trans_gemv(const MatrixView<T> &A, const VectorView<U> &x, Vector<R> &y) {
  // Dimensions are checked higher up the calls.
  if (A.row_count() * A.column_count() >= OMP_QUADRATIC_LIMIT) {
#pragma omp parallel for
    for (size_t i = 0; i < A.row_count(); ++i) {
      auto row = A.row_span(i);
      R sum = 0;
#pragma omp simd
      for (size_t j = 0; j < A.column_count(); ++j) {
        sum += static_cast<R>(row[j]) * static_cast<R>(x[j]);
      }
      y[i] = sum;
    }
  } else {
    for (size_t i = 0; i < A.row_count(); ++i) {
      auto row = A.row_span(i);
      R sum = 0;
#pragma omp simd
      for (size_t j = 0; j < A.column_count(); ++j) {
        sum += static_cast<R>(row[j]) * static_cast<R>(x[j]);
      }
      y[i] = sum;
    }
  }
}

template <Numeric T, Numeric U, Numeric R>
void conj_trans_gemv(const VectorView<T> &x, const MatrixView<U> &A, Vector<R> &y) {
  // y = A^H * x  (conjugate transpose; equals trans_gemv for real types)
  for (size_t j = 0; j < A.column_count(); ++j) {
    R sum = 0;
    for (size_t i = 0; i < A.row_count(); ++i) {
      sum += conj_if_complex(static_cast<R>(A[i][j])) * static_cast<R>(x[i]);
    }
    y[j] = sum;
  }
}

template <Numeric T, Numeric U, Numeric R>
void trans_gemv(const VectorView<T> &x, const MatrixView<U> &A, Vector<R> &y) {
  // Dimensions are checked higher up the calls.
  if (A.row_count() * A.column_count() >= OMP_QUADRATIC_LIMIT) {
#pragma omp parallel for
    for (size_t j = 0; j < A.column_count(); ++j) {
      R sum = 0;
      for (size_t i = 0; i < A.row_count(); ++i) {
        sum += static_cast<R>(x[i]) * static_cast<R>(A[i][j]);
      }
      y[j] = sum;
    }
  } else {
    for (size_t j = 0; j < A.column_count(); ++j) {
      R sum = 0;
      for (size_t i = 0; i < A.row_count(); ++i) {
        sum += static_cast<R>(x[i]) * static_cast<R>(A[i][j]);
      }
      y[j] = sum;
    }
  }
}
}  // namespace detail

}  // namespace maf::math::kernels
#endif
