#ifndef MAF_BLAS_LAPACK_COMMON_H
#define MAF_BLAS_LAPACK_COMMON_H

#pragma once
#include "MafLib/main/GlobalHeader.hpp"
#include "MafLib/math/linalg/detail/Matrix.hpp"

/**
 * @file LapackCommon.hpp
 * @brief Shared declarations for the LAPACK backend routines.
 *
 * Holds the forward declarations of the result structs defined in the
 * linalg detail headers (QR.hpp, PLU.hpp, Eigen.hpp) and the row-major
 * to column-major working-matrix conversion used by every routine.
 */
namespace maf::math {
template <FloatingOrComplex T>
struct QRResult;  // Defined in QR.hpp
template <FloatingOrComplex T>
struct PLUResult;  // Defined in PLU.hpp
template <FloatingOrComplex T>
struct EigenPair;  // Defined in Eigen.hpp
template <FloatingOrComplex T>
using EigenResult = std::vector<EigenPair<T>>;  // Defined in Eigen.hpp

namespace detail {
/** @brief Converts given matrix to matrix of correct type. */
template <typename DataType, typename T>
constexpr auto get_working_lapack_matrix(const Matrix<T> &matrix) {
  Matrix<DataType> lap(matrix);
  lap.transpose();
  return lap;
}

}  // namespace detail
}  // namespace maf::math

#endif  // MAF_BLAS_LAPACK_COMMON_H
