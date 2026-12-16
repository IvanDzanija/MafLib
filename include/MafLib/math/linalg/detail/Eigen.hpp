#ifndef MAF_EIGEN_H
#define MAF_EIGEN_H

#include "MafLib/math/linalg/detail/BlasWrappers/LapackRoutines.hpp"
#include "Matrix.hpp"
#include "Vector.hpp"

#pragma once

namespace maf::math {
template <FloatingOrComplex T>
struct EigenPair {
  Vector<T> eigen_vector;
  T eigen_value;
};

template <FloatingOrComplex T>
using EigenResult = std::vector<EigenPair<T>>;

template <typename ResultType = void, Numeric T>
[[nodiscard]] auto eigen_decomposition(const Matrix<T> &matrix) {
  using TargetType =
      std::conditional_t<std::is_same_v<ResultType, void>,
                         std::conditional_t<FloatingOrComplex<T>, T, double>,
                         ResultType>;

  static_assert(FloatingOrComplex<TargetType>,
                "Eigen result type must be floating point or complex!");

#ifdef BLAS_AVAILABLE
  if constexpr (std::is_same_v<TargetType, float> ||
                std::is_same_v<TargetType, double> ||
                std::is_same_v<TargetType, std::complex<float>> ||
                std::is_same_v<TargetType, std::complex<double>>) {
    return blas::eigen_decompose<TargetType>(matrix);
  } else
#endif
  {
    // No portable fallback exists yet.
    (void)matrix;
    throw std::runtime_error(
        "eigen_decomposition requires a BLAS/LAPACK backend for this type!");
  }
}

}  // namespace maf::math

#endif
