#ifndef QR_HPP
#define QR_HPP

#pragma once
#include "MafLib/math/linalg/detail/BlasWrappers/LapackRoutines.hpp"
#include "MafLib/math/linalg/detail/Matrix.hpp"
#include "MafLib/math/linalg/detail/MatrixView.hpp"
#include "MafLib/math/linalg/detail/Vector.hpp"
#include "MafLib/math/linalg/detail/VectorView.hpp"
#include "MafLib/math/linalg/detail/ViewKernels.hpp"

/**
 * @brief High-performance QR decomposition using Householder reflections.
 *
 * This header defines the `QR_decomposition` function, which computes the QR
 * decomposition of a given matrix A using Householder reflections. The
 * implementation is designed for performance and numerical stability, and it
 * supports both single and double precision floating point types. The function
 * allows users to choose between returning full or thin versions of the Q and R
 * matrices based on their needs.
 *
 * More information:
 * https://en.wikipedia.org/wiki/QR_decomposition
 */
namespace maf::math {
/**
 * @brief Struct to hold the results of QR decomposition.
 * @tparam T The floating point type of the matrix elements (e.g., float, double).
 * @details This struct contains the orthogonal matrix Q and the upper triangular
 * matrix R resulting from the QR decomposition. The types of Q and R are both
 * Matrix<T>, where T is a floating point type. The user can choose to return
 * either the full or thin versions of Q and R based on their needs when calling
 * the QR_decomposition function.
 */
template <FloatingOrComplex T>
struct QRResult {
  Matrix<T> Q;
  Matrix<T> R;
};

namespace detail {
/**
 * @brief Computes the Householder reflector for a column of A_work.
 * @param A_work The matrix containing the column to reflect. Modified in-place to store
 * the reflector.
 * @param j The index of the column to reflect (0-based).
 * @return The scalar tau for the Householder transformation.
 * @details This function computes the Householder reflector for column j of A_work,
 * which is used to zero out the sub-diagonal elements of that column. The reflector is
 * stored in a compact form: the first element (the "beta" value) is stored in
 * A_work(j,j), and the rest of the reflector vector (the "v" tail) is stored in
 * A_work(j+1..m-1, j). The function returns the scalar tau, which is used in the
 * Householder transformation H = I - tau * v * v^T.
 * @attention The input matrix A_work is modified in-place to store the reflector. The
 * caller should ensure that A_work has enough space to store the reflector and that j
 * is a valid column index.
 */
template <FloatingOrComplex T>
[[nodiscard]] static inline T householder_column(MatrixView<T> a_work, size_t j) {
  const size_t m = a_work.row_count();
  if (j >= m) {
    throw std::out_of_range("Householder column index out of range!");
  }
#if defined(BLAS_AVAILABLE)
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
    return blas::householder_reflector(a_work, j);
  }
#endif
  using S = scalar_type_t<T>;
  // sigma = |x_tail|^2 (real)
  S sigma = S(0);
  for (size_t i = j + 1; i < m; ++i) {
    sigma += norm_sq(a_work[i, j]);
  }

  // Simple case, already in canonical form
  if (sigma == S(0)) {
    return T(0);
  }

  const T alpha = a_work[j, j];
  const S normx = std::sqrt(norm_sq(alpha) + sigma);
  // beta has magnitude ||x|| and phase opposite alpha (stability trick);
  // for real alpha this reduces to (alpha <= 0) ? +normx : -normx.
  T beta;
  if constexpr (is_complex_v<T>) {
    beta = (alpha == T(0)) ? T(-normx) : T(-normx) * (alpha / std::abs(alpha));
  } else {
    beta = (alpha <= S(0)) ? T(normx) : T(-normx);
  }
  const T u0_inv = T(1) / (alpha - beta);
  for (size_t i = j + 1; i < m; ++i) {
    a_work[i, j] *= u0_inv;
  }

  a_work[j, j] = beta;

  S vt_v = S(1);
  for (size_t i = j + 1; i < m; ++i) {
    vt_v += norm_sq(a_work[i, j]);
  }
  return static_cast<T>(S(2) / vt_v);
}

/**
 * @brief Loads the Householder reflector vector from A_work for column j.
 * @param A_work The matrix containing the reflector. The reflector is stored in a
 * compact form: the first element (the "beta" value) is stored in A_work(j,j), and
 * the rest of the reflector vector (the "v" tail) is stored in A_work(j+1..m-1, j).
 * @param j The index of the column for which to load the reflector (0-based).
 * @return A Vector<T> containing the full Householder reflector vector v, where
 * v[0] = 1.0 and v[1..len-1] are loaded from A_work(j+1..m-1, j).
 * @details This function reconstructs the full Householder reflector vector v from
 * its compact storage in A_work. The first element of v is set to 1.0, and the
 * remaining elements are copied from the corresponding entries in A_work. The
 * length of the returned vector is m - j, where m is the number of rows in A_work.
 * @attention The input matrix A_work should have been modified by
 * householder_column() to store the reflector. The caller should ensure that j is a
 * valid column index and that A_work has enough space to store the reflector.
 */
template <FloatingOrComplex T>
[[nodiscard]] static inline Vector<T> load_reflector(const Matrix<T> &a_work,
                                                     size_t j) {
  const size_t m = a_work.row_count();
  const size_t len = m - j;
  Vector<T> v_out(len, Orientation::COLUMN);
  v_out[0] = 1.0;
  for (size_t i = 1; i < len; ++i) {
    v_out[i] = a_work[i + j, j];
  }
  return v_out;
}

/**
 * @brief Internal implementation of QR decomposition (portable fallback).
 * @details Computes Householder reflectors in-place on a copy of the matrix,
 * then extracts R and builds Q from the stored reflectors. Used when no
 * BLAS/LAPACK driver exists for T (e.g. long double, complex<long double>).
 */
template <FloatingOrComplex T>
[[nodiscard]] QRResult<T> _qr_decomposition(const Matrix<T> &a, bool full_q,
                                            bool full_r) {
  const size_t m = a.row_count();
  const size_t n = a.column_count();

  // Smaller dimension determines number of reflectors
  const size_t k = std::min(m, n);

  Matrix<T> a_work(a);
  std::vector<T> tau(k, T(0));

  for (size_t j = 0; j < k; ++j) {
    auto aw_view = a_work.view(0, 0, m, n);

    tau[j] = householder_column(aw_view, j);
    if (tau[j] == T(0)) {
      continue;
    }

    Vector<T> v = load_reflector(a_work, j);
    auto v_view = v.view(0, v.size());

    if (j + 1 < n) {
      auto a_block = a_work.view(j, j + 1, m - j, n - (j + 1));

      // w = A_block^H * v, then conjugate: the update needs the row v^H * A_block,
      // which is w^H (identical to w^T for real types).
      Vector<T> w = kernels::gemv(kernels::OP::CONJTRANS, a_block, v_view);
      for (size_t e = 0; e < w.size(); ++e) {
        w[e] = conj_if_complex(w[e]);
      }
      auto w_view = w.view(0, w.size());

      // A_block = A_block - (v_view * w_view) * tau[j];
      kernels::ger(a_block, v_view, w_view, -tau[j]);
    }
  }

  // Get R
  Matrix<T> r(full_r ? m : k, n);
  for (size_t i = 0; i < r.row_count(); ++i) {
    for (size_t j = i; j < n; ++j) {
      r[i, j] = a_work[i, j];
    }
  }

  // Get Q
  auto q_full = identity_matrix<T>(m);

  for (size_t t = 0; t < k; ++t) {
    const size_t j = (k - 1) - t;
    if (tau[j] == T(0)) {
      continue;
    }

    Vector<T> v = load_reflector(a_work, j);
    auto v_view = v.view(0, v.size());

    auto q_block = q_full.view(j, j, m - j, m - j);

    Vector<T> w = kernels::gemv(kernels::OP::CONJTRANS, q_block, v_view);
    for (size_t e = 0; e < w.size(); ++e) {
      w[e] = conj_if_complex(w[e]);
    }

    kernels::ger(q_block, v_view, w.view(0, w.size()), -tau[j]);
  }

  // Thin or full Q
  Matrix<T> q = full_q ? std::move(q_full) : Matrix<T>(m, k);
  if (!full_q) {
    for (size_t i = 0; i < m; ++i) {
      for (size_t j = 0; j < k; ++j) {
        q[i, j] = q_full[i, j];
      }
    }
  }

  return QRResult<T>{std::move(q), std::move(r)};
}

}  // namespace detail

/**
 * @brief Computes the QR decomposition of a matrix A using Householder reflections.
 * @param A The input matrix to decompose.
 * @param full_Q If true, returns the full m x m orthogonal matrix Q. If false, returns
 * the thin m x k matrix Q (where k = min(m, n)).
 * @param full_R If true, returns the full m x n upper triangular matrix R. If false,
 * returns the thin k x n matrix R (where k = min(m, n)).
 * @return A QRResult<...> containing the matrices Q and R of the decomposition.
 * @details This function performs QR decomposition using Householder reflections. It
 * iteratively computes Householder reflectors to zero out sub-diagonal elements of A,
 * storing the reflectors in-place. After processing all columns, it extracts the upper
 * triangular matrix R and constructs the orthogonal matrix Q from the stored
 * reflectors. When a BLAS backend is available, float/double inputs are dispatched
 * to it; any other floating-point type (e.g., long double) uses this portable
 * implementation. The user can choose to return either the full or thin versions of Q
 * and R based on their needs.
 * @tparam ResultType The floating-point type of Q and R. Defaults to
 * util::float_promote_t<T> (int and smaller promote to float, long and larger
 * to double, floating types pass through). Pass float or double explicitly
 * to pin the promotion target.
 * @throws std::invalid_argument if A is empty or if dimensions are incompatible for
 * decomposition.
 */
template <typename ResultType = void, Numeric T>
[[nodiscard]] auto qr_decompostion(const Matrix<T> &a, bool full_q = false,
                                   bool full_r = false) {
  using TargetType = std::conditional_t<std::is_same_v<ResultType, void>,
                                        util::float_promote_t<T>, ResultType>;

  static_assert(FloatingOrComplex<TargetType>,
                "QR result type must be floating point or complex!");

  if (a.row_count() == 0 || a.column_count() == 0) {
    throw std::invalid_argument("Cannot perform QR decomposition on empty matrix!");
  }

#ifdef BLAS_AVAILABLE
  if constexpr (std::is_same_v<TargetType, float> ||
                std::is_same_v<TargetType, double> ||
                std::is_same_v<TargetType, std::complex<float>> ||
                std::is_same_v<TargetType, std::complex<double>>) {
    return blas::qr_factorize<TargetType>(a, full_q, full_r);
  } else
#endif
  {
    if constexpr (std::is_same_v<TargetType, T>) {
      return detail::_qr_decomposition(a, full_q, full_r);
    } else {
      auto converted = a.template cast<TargetType>();
      return detail::_qr_decomposition(converted, full_q, full_r);
    }
  }
}

}  // namespace maf::math
#endif
