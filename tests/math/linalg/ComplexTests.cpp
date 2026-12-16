#include <complex>

#include "ITest.hpp"
#include "MafLib/main/GlobalHeader.hpp"
#include "MafLib/math/linalg/LinAlg.hpp"

namespace maf::test {

using namespace maf;
using namespace util;

using C = std::complex<double>;
using Cf = std::complex<float>;

class ComplexTests : public ITest {
 private:
  // TODO: Testing
  void should_satisfy_numeric_concept_for_complex_types() {
    static_assert(Numeric<C>);
    static_assert(Numeric<Cf>);
    static_assert(Numeric<double>);
    static_assert(!Numeric<std::string>);
    static_assert(is_complex_v<C>);
    static_assert(!is_complex_v<double>);
    static_assert(std::is_same_v<scalar_type_t<C>, double>);
    static_assert(std::is_same_v<scalar_type_t<Cf>, float>);
    static_assert(std::is_same_v<scalar_type_t<double>, double>);
    static_assert(FloatingOrComplex<C>);
    static_assert(FloatingOrComplex<float>);
    static_assert(!FloatingOrComplex<int>);
    assert_true(Numeric<C> && Numeric<Cf>);
  }

  // TODO: Testing
  void should_promote_complex_types_to_themselves() {
    static_assert(std::is_same_v<float_promote_t<C>, C>);
    static_assert(std::is_same_v<float_promote_t<Cf>, Cf>);
    static_assert(std::is_same_v<double_promote_t<C>, C>);
    static_assert(std::is_same_v<double_promote_t<Cf>, Cf>);
    static_assert(std::is_same_v<float_promote_t<int>, float>);
    static_assert(std::is_same_v<float_promote_t<long long>, double>);
    static_assert(std::is_same_v<float_promote_t<double>, double>);
    assert_true(std::is_same_v<float_promote_t<C>, C>);
  }

  // TODO: Testing
  void should_compare_complex_values_with_is_close() {
    assert_true(is_close(C{1.0, 2.0}, C{1.0, 2.0}));
    assert_true(is_close(C{1.0, 2.0}, C{1.0 + 1e-13, 2.0 - 1e-13}));
    assert_true(!is_close(C{1.0, 2.0}, C{1.0, 2.001}));
    assert_true(!is_close(C{1.0, 2.0}, C{2.0, 2.0}));
    // Mixed real/complex comparisons promote to complex.
    assert_true(is_close(C{3.0, 0.0}, 3.0));
    assert_true(is_close(3.0, C{3.0, 0.0}));
    assert_true(!is_close(C{3.0, 1.0}, 3.0));
    assert_true(is_close(Cf{1.0f, 1.0f}, Cf{1.0f, 1.0f}, 1e-5f));
    // Non-finite values are never close (unless exactly equal handled above).
    assert_true(
        !is_close(C{std::numeric_limits<double>::infinity(), 0.0}, C{1.0, 0.0}));
  }

  // TODO: Testing
  void should_conjugate_only_complex_values() {
    assert_true(conj_if_complex(C{1.0, 2.0}) == C{1.0, -2.0});
    assert_true(conj_if_complex(1.5) == 1.5);
    assert_true(is_finite(C{1.0, 2.0}));
    assert_true(!is_finite(C{std::numeric_limits<double>::quiet_NaN(), 0.0}));
  }

  // TODO: Testing
  void should_construct_and_add_complex_vectors() {
    math::Vector<C> v(2);
    v[0] = C{1.0, 2.0};
    v[1] = C{3.0, -1.0};
    ASSERT_SAME_TYPE(v, math::Vector<C>);
    assert_true(v.size() == 2);
    assert_true(v[0] == C{1.0, 2.0});

    math::Vector<C> w(2);
    w[0] = C{0.0, 1.0};
    w[1] = C{1.0, 1.0};
    auto sum = v + w;
    ASSERT_SAME_TYPE(sum, math::Vector<C>);
    assert_true(sum[0] == C{1.0, 3.0});
    assert_true(sum[1] == C{4.0, 0.0});

    // Real vector + complex vector promotes to complex.
    math::Vector<double> r(2);
    r[0] = 1.0;
    r[1] = 2.0;
    auto mixed = r + v;
    ASSERT_SAME_TYPE(mixed, math::Vector<C>);
    assert_true(mixed[0] == C{2.0, 2.0});
    assert_true(mixed[1] == C{5.0, -1.0});

    // Scalar (real and complex) arithmetic.
    auto scaled = v * 2.0;
    ASSERT_SAME_TYPE(scaled, math::Vector<C>);
    assert_true(scaled[0] == C{2.0, 4.0});
    auto scaled2 = C{0.0, 1.0} * v;
    assert_true(scaled2[0] == C{-2.0, 1.0});
  }

  // TODO: Testing
  void should_calculate_complex_norm_as_real_scalar() {
    math::Vector<C> v(2);
    v[0] = C{3.0, 0.0};
    v[1] = C{0.0, 4.0};
    static_assert(std::is_same_v<decltype(v.norm()), double>);
    assert_true(is_close(v.norm(), 5.0));

    v.normalize();
    assert_true(is_close(v.norm(), 1.0));
    assert_true(is_close(v[0], C{0.6, 0.0}));
    assert_true(is_close(v[1], C{0.0, 0.8}));

    // Real norm behaviour unchanged.
    math::Vector<double> r(2);
    r[0] = 3.0;
    r[1] = 4.0;
    assert_true(is_close(r.norm(), 5.0));
  }

  // TODO: Testing
  void should_use_hermitian_dot_but_bilinear_matrix_product() {
    math::Vector<C> x(2, math::Orientation::ROW);
    x[0] = C{1.0, 1.0};
    x[1] = C{2.0, 0.0};
    math::Vector<C> y(2, math::Orientation::COLUMN);
    y[0] = C{3.0, -1.0};
    y[1] = C{1.0, 0.0};

    // Hermitian inner product: conj(x) . y = (1-i)(3-i) + 2 = 4 - 4i.
    assert_true(is_close(x.dot_product(y), C{4.0, -4.0}));
    // Matrix product (1x2)*(2x1): x . y (no conj) = (1+i)(3-i) + 2 = 6 + 2i.
    assert_true(is_close(x * y, C{6.0, 2.0}));
    assert_true(is_close(x.bilinear_dot_product(y), C{6.0, 2.0}));
  }

  // TODO: Testing
  void should_calculate_complex_outer_and_matrix_products() {
    math::Vector<C> col(2, math::Orientation::COLUMN);
    col[0] = C{0.0, 1.0};
    col[1] = C{2.0, 0.0};
    math::Vector<C> row(2, math::Orientation::ROW);
    row[0] = C{1.0, 0.0};
    row[1] = C{0.0, 1.0};
    auto outer = col.outer_product(row);
    ASSERT_SAME_TYPE(outer, math::Matrix<C>);
    assert_true(is_close(outer.at(0, 0), C{0.0, 1.0}));
    assert_true(is_close(outer.at(0, 1), C{-1.0, 0.0}));
    assert_true(is_close(outer.at(1, 1), C{0.0, 2.0}));

    math::Matrix<C> a(2, 2);
    a.at(0, 0) = C{1.0, 1.0};
    a.at(0, 1) = C{2.0, 0.0};
    a.at(1, 0) = C{0.0, 0.0};
    a.at(1, 1) = C{1.0, -1.0};
    // A * (1, i)^T = (1+i + 2i, i(1-i)) = (1+3i, 1+i)
    math::Vector<C> xv(2, math::Orientation::COLUMN);
    xv[0] = C{1.0, 0.0};
    xv[1] = C{0.0, 1.0};
    auto mv = a * xv;
    assert_true(is_close(mv[0], C{1.0, 3.0}));
    assert_true(is_close(mv[1], C{1.0, 1.0}));
    // Row vector * A (bilinear): (1, i) * A = (1+i, 2 + i(1-i)) = (1+i, 3+i)
    math::Vector<C> rv(2, math::Orientation::ROW);
    rv[0] = C{1.0, 0.0};
    rv[1] = C{0.0, 1.0};
    auto vm = rv * a;
    assert_true(vm.orientation() == math::Orientation::ROW);
    assert_true(is_close(vm[0], C{1.0, 1.0}));
    assert_true(is_close(vm[1], C{3.0, 1.0}));

    // Matrix * Matrix (fallback gemm, complex).
    auto aa = a * a;
    assert_true(is_close(aa.at(0, 0), C{0.0, 2.0}));   // (1+i)^2 = 2i
    assert_true(is_close(aa.at(1, 1), C{0.0, -2.0}));  // (1-i)^2 = -2i
  }

  // TODO: Testing
  void should_check_hermitian_and_conjugate_transpose() {
    math::Matrix<C> h(2, 2);
    h.at(0, 0) = C{2.0, 0.0};
    h.at(0, 1) = C{1.0, 1.0};
    h.at(1, 0) = C{1.0, -1.0};
    h.at(1, 1) = C{3.0, 0.0};
    assert_true(h.is_hermitian());
    assert_true(!h.is_symmetric());

    math::Matrix<C> s(2, 2);
    s.at(0, 1) = C{0.0, 1.0};
    s.at(1, 0) = C{0.0, 1.0};
    assert_true(s.is_symmetric());
    assert_true(!s.is_hermitian());

    auto hc = h.conjugate_transposed();
    assert_true(is_close(hc.at(0, 1), C{1.0, 1.0}));
    assert_true(hc.is_hermitian());

    math::Matrix<C> a(2, 2);
    a.at(0, 0) = C{1.0, 1.0};
    a.at(0, 1) = C{2.0, 0.0};
    a.at(1, 0) = C{3.0, 0.0};
    a.at(1, 1) = C{4.0, -1.0};
    auto adj = a.conjugate_transposed();
    assert_true(is_close(adj.at(0, 0), C{1.0, -1.0}));
    assert_true(is_close(adj.at(0, 1), C{3.0, 0.0}));
    assert_true(is_close(adj.at(1, 0), C{2.0, 0.0}));
    assert_true(is_close(adj.at(1, 1), C{4.0, 1.0}));
    // Plain transpose must NOT conjugate.
    auto tr = a.transposed();
    assert_true(is_close(tr.at(0, 0), C{1.0, 1.0}));
    assert_true(is_close(tr.at(1, 1), C{4.0, -1.0}));
  }

  // TODO: Testing
  void should_cast_and_loosely_compare_complex_containers() {
    math::Matrix<double> r(2, 2, {{1.0, 2.0}, {3.0, 4.0}});
    auto c = r.cast<C>();
    ASSERT_SAME_TYPE(c, math::Matrix<C>);
    assert_true(c.at(1, 1) == C{4.0, 0.0});

    math::Vector<C> v(2);
    v[0] = C{1.0, 1.0};
    v[1] = C{2.0, -1.0};
    math::Vector<C> w(2);
    w[0] = C{1.0, 1.0};
    w[1] = C{2.0, -1.0};
    assert_true(math::loosely_equal(v, w));
    assert_true(math::loosely_equal(c, c));
    assert_true(v.is_null() == false);
    math::Vector<C> z(2);
    z.fill(C{0.0, 0.0});
    assert_true(z.is_null());
    v.print();  // must compile/run for complex (smoke only)  // TODO: Testing
  }

  // TODO: Testing
  void should_run_complex_gemv_variants_on_views() {
    math::Matrix<C> a(3, 2);
    a.at(0, 0) = C{1.0, 1.0};
    a.at(0, 1) = C{2.0, 0.0};
    a.at(1, 0) = C{0.0, 0.0};
    a.at(1, 1) = C{1.0, -1.0};
    a.at(2, 0) = C{3.0, 0.0};
    a.at(2, 1) = C{1.0, 0.0};
    auto av = a.view(0, 0, 3, 2);

    math::Vector<C> x2(2);
    x2[0] = C{1.0, -1.0};
    x2[1] = C{2.0, 0.0};
    auto y = math::kernels::gemv(math::kernels::OP::NOTRANS, av, x2.view(0, 2));
    assert_true(is_close(y[0], C{6.0, 0.0}));
    assert_true(is_close(y[1], C{2.0, -2.0}));
    assert_true(is_close(y[2], C{5.0, -3.0}));

    math::Vector<C> x3(3);
    x3[0] = C{1.0, 0.0};
    x3[1] = C{0.0, 1.0};
    x3[2] = C{2.0, 0.0};
    auto yt = math::kernels::gemv(math::kernels::OP::TRANS, av, x3.view(0, 3));
    assert_true(is_close(yt[0], C{7.0, 1.0}));
    assert_true(is_close(yt[1], C{5.0, 1.0}));
    auto yc = math::kernels::gemv(math::kernels::OP::CONJTRANS, av, x3.view(0, 3));
    assert_true(is_close(yc[0], C{7.0, -1.0}));
    assert_true(is_close(yc[1], C{3.0, 1.0}));
  }

  // TODO: Testing
  void should_run_complex_ger_and_dots_on_views() {
    math::Matrix<C> a(2, 2);
    a.fill(C{0.0, 0.0});
    math::Vector<C> x(2);
    x[0] = C{0.0, 1.0};
    x[1] = C{2.0, 0.0};
    math::Vector<C> y(2);
    y[0] = C{1.0, 0.0};
    y[1] = C{1.0, -1.0};
    auto av = a.view(0, 0, 2, 2);
    math::kernels::ger(av, x.view(0, 2), y.view(0, 2), C{1.0, 1.0});
    assert_true(is_close(a.at(0, 0), C{-1.0, 1.0}));
    assert_true(is_close(a.at(0, 1), C{0.0, 2.0}));
    assert_true(is_close(a.at(1, 0), C{2.0, 2.0}));
    assert_true(is_close(a.at(1, 1), C{4.0, 0.0}));

    assert_true(is_close(math::kernels::dot(x.view(0, 2), y.view(0, 2)),
                         C{2.0, -3.0}));  // conj(x).y = -i*1 + 2(1-i) = 2-3i
  }

  // TODO: Testing
  void should_multiply_complex_views() {
    math::Matrix<C> a(2, 2);
    a.at(0, 0) = C{1.0, 1.0};
    a.at(0, 1) = C{2.0, 0.0};
    a.at(1, 0) = C{0.0, 0.0};
    a.at(1, 1) = C{1.0, -1.0};
    math::Vector<C> xv(2, math::Orientation::COLUMN);
    xv[0] = C{1.0, 0.0};
    xv[1] = C{0.0, 1.0};
    // MatrixView * VectorView (bilinear): A * (1,i) = (1+i+2i, i(1-i)) = (1+3i, 1+i)
    auto mv = a.view(0, 0, 2, 2) * xv.view(0, 2);
    assert_true(is_close(mv[0], C{1.0, 3.0}));
    assert_true(is_close(mv[1], C{1.0, 1.0}));

    // Row VectorView * Matrix: (1, i) * A via TRANS gemv in Vector::operator* path is
    // covered in increment 2; here check view operator* (row view * matrix view).
    math::Vector<C> rv(2, math::Orientation::ROW);
    rv[0] = C{1.0, 0.0};
    rv[1] = C{0.0, 1.0};
    auto rvv = rv.view(0, 2);
    auto avv = a.view(0, 0, 2, 2);
    auto vm = rvv * avv;
    assert_true(is_close(vm[0], C{1.0, 1.0}));
    assert_true(is_close(vm[1], C{3.0, 1.0}));

    // View dot via operator* (row * column) must stay bilinear.
    auto d = rv.view(0, 2) * xv.view(0, 2);
    assert_true(is_close(d, C{0.0, 0.0}));  // 1*1 + i*i = 0 (bilinear, no conj)
    auto outer = math::kernels::outer(xv.view(0, 2), rv.view(0, 2));
    assert_true(is_close(outer.at(1, 1), C{-1.0, 0.0}));  // i * i = -1
  }

  // TODO: Testing
  void should_factor_complex_matrix_with_plu() {
    math::Matrix<C> a(3, 3);
    a.at(0, 0) = C{0.0, 0.0};
    a.at(0, 1) = C{0.0, 1.0};
    a.at(0, 2) = C{2.0, 0.0};
    a.at(1, 0) = C{1.0, 1.0};
    a.at(1, 1) = C{3.0, 0.0};
    a.at(1, 2) = C{0.0, -1.0};
    a.at(2, 0) = C{0.0, 2.0};
    a.at(2, 1) = C{1.0, 0.0};
    a.at(2, 2) = C{1.0, 1.0};

    auto res = math::plu(a);
    ASSERT_SAME_TYPE(res.L, math::Matrix<C>);
    ASSERT_SAME_TYPE(res.U, math::Matrix<C>);
    // Reconstruction: P * A == L * U, row i of PA is row P[i] of A.
    auto lu = res.L * res.U;
    bool ok = true;
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        ok = ok && is_close(lu.at(i, j), a.at(res.P[i], j));
      }
    }
    assert_true(ok);
    // L unit lower, U upper.
    assert_true(is_close(res.L.at(0, 0), C{1.0, 0.0}));
    assert_true(is_close(res.L.at(0, 1), C{0.0, 0.0}));
    assert_true(is_close(res.U.at(1, 0), C{0.0, 0.0}));
    assert_true(is_close(res.U.at(2, 0), C{0.0, 0.0}));
    assert_true(is_close(res.U.at(2, 1), C{0.0, 0.0}));
  }

  // TODO: Testing
  void should_calculate_complex_determinant_and_singularity() {
    math::Matrix<C> a(2, 2);
    a.at(0, 0) = C{1.0, 1.0};
    a.at(0, 1) = C{2.0, 0.0};
    a.at(1, 0) = C{3.0, 0.0};
    a.at(1, 1) = C{1.0, -1.0};
    // det = (1+i)(1-i) - 6 = -4
    assert_true(is_close(a.determinant(), C{-4.0, 0.0}));

    math::Matrix<C> d(2, 2);
    d.at(0, 0) = C{0.0, 1.0};
    d.at(1, 1) = C{2.0, 0.0};
    assert_true(is_close(d.determinant(), C{0.0, 2.0}));
    assert_true(!d.is_singular());

    math::Matrix<C> sing(2, 2);
    sing.at(0, 0) = C{1.0, 0.0};
    sing.at(0, 1) = C{0.0, 1.0};
    sing.at(1, 0) = C{0.0, 1.0};
    sing.at(1, 1) = C{-1.0, 0.0};  // det = -1 - i*i = 0
    assert_true(sing.is_singular());
  }

  // TODO: Testing
  void should_factor_hermitian_positive_definite_matrix() {
    math::Matrix<C> a(2, 2);
    a.at(0, 0) = C{4.0, 0.0};
    a.at(0, 1) = C{1.0, 1.0};
    a.at(1, 0) = C{1.0, -1.0};
    a.at(1, 1) = C{3.0, 0.0};

    auto l = math::cholesky(a);
    ASSERT_SAME_TYPE(l, math::Matrix<C>);
    assert_true(is_close(l.at(0, 0), C{2.0, 0.0}));
    assert_true(is_close(l.at(0, 1), C{0.0, 0.0}));
    assert_true(is_close(l.at(1, 0), C{0.5, -0.5}));
    assert_true(is_close(l.at(1, 1), C{std::sqrt(2.5), 0.0}));

    auto recon = l * l.conjugate_transposed();
    assert_true(is_close(recon.at(0, 1), a.at(0, 1)));
    assert_true(is_close(recon.at(1, 0), a.at(1, 0)));
    assert_true(is_close(recon.at(1, 1), a.at(1, 1)));
    assert_true(a.is_positive_definite());
    // det(A) = 12 - |1+i|^2 = 10 (real, via SPD determinant path).
    assert_true(is_close(a.determinant<true>(), C{10.0, 0.0}));
  }

  // TODO: Testing
  void should_reject_non_hermitian_or_non_positive_definite_matrices() {
    math::Matrix<C> non_hermitian(2, 2);
    non_hermitian.at(0, 0) = C{2.0, 0.0};
    non_hermitian.at(0, 1) = C{0.0, 1.0};
    non_hermitian.at(1, 0) = C{0.0, 1.0};
    non_hermitian.at(1, 1) = C{2.0, 0.0};
    assert_throw<std::invalid_argument>([&] { (void)math::cholesky(non_hermitian); });

    math::Matrix<C> not_pd(2, 2);
    not_pd.at(0, 0) = C{1.0, 0.0};
    not_pd.at(0, 1) = C{0.0, 2.0};
    not_pd.at(1, 0) = C{0.0, -2.0};
    not_pd.at(1, 1) = C{1.0, 0.0};
    assert_throw<std::invalid_argument>([&] { (void)math::cholesky(not_pd); });
    assert_true(!not_pd.is_positive_definite());

    // float complex path (fallback arithmetic, looser tolerance).
    math::Matrix<Cf> f(2, 2);
    f.at(0, 0) = Cf{4.0f, 0.0f};
    f.at(0, 1) = Cf{1.0f, 1.0f};
    f.at(1, 0) = Cf{1.0f, -1.0f};
    f.at(1, 1) = Cf{3.0f, 0.0f};
    auto lf = math::cholesky(f);
    auto recon = lf * lf.conjugate_transposed();
    assert_true(is_close(recon.at(0, 1), f.at(0, 1), 1e-4f, 1e-4f));
  }

  // TODO: Testing
  void should_factor_complex_matrix_with_qr() {
    math::Matrix<C> a(3, 2);
    a.at(0, 0) = C{1.0, 1.0};
    a.at(0, 1) = C{2.0, 0.0};
    a.at(1, 0) = C{0.0, 0.0};
    a.at(1, 1) = C{1.0, -1.0};
    a.at(2, 0) = C{3.0, 0.0};
    a.at(2, 1) = C{0.0, 1.0};

    auto res = math::qr_decompostion(a);
    ASSERT_SAME_TYPE(res.Q, math::Matrix<C>);
    assert_true(res.Q.row_count() == 3 && res.Q.column_count() == 2);
    assert_true(res.R.row_count() == 2 && res.R.column_count() == 2);
    assert_true(is_close(res.R.at(1, 0), C{0.0, 0.0}));

    auto recon = res.Q * res.R;
    bool ok = true;
    for (size_t i = 0; i < 3; ++i)
      for (size_t j = 0; j < 2; ++j) ok = ok && is_close(recon.at(i, j), a.at(i, j));
    assert_true(ok);

    // Q must be unitary: Q^H Q = I.
    auto qtq = res.Q.conjugate_transposed() * res.Q;
    assert_true(is_close(qtq.at(0, 0), C{1.0, 0.0}));
    assert_true(is_close(qtq.at(1, 1), C{1.0, 0.0}));
    assert_true(is_close(qtq.at(0, 1), C{0.0, 0.0}));

    auto full = math::qr_decompostion(a, true, true);
    assert_true(full.Q.row_count() == 3 && full.Q.column_count() == 3);
    assert_true(full.R.row_count() == 3 && full.R.column_count() == 2);
    auto recon_full = full.Q * full.R;
    bool ok_full = true;
    for (size_t i = 0; i < 3; ++i)
      for (size_t j = 0; j < 2; ++j)
        ok_full = ok_full && is_close(recon_full.at(i, j), a.at(i, j));
    assert_true(ok_full);
    auto qhq = full.Q.conjugate_transposed() * full.Q;
    assert_true(is_close(qhq.at(2, 2), C{1.0, 0.0}));
  }

  // TODO: Testing
  void should_qr_already_triangular_complex_matrix() {
    math::Matrix<C> a(2, 2);
    a.at(0, 0) = C{1.0, 1.0};
    a.at(0, 1) = C{2.0, 0.0};
    a.at(1, 1) = C{3.0, 0.0};
    auto res = math::qr_decompostion(a);
    auto recon = res.Q * res.R;
    assert_true(is_close(recon.at(0, 0), a.at(0, 0)));
    assert_true(is_close(recon.at(0, 1), a.at(0, 1)));
    assert_true(is_close(recon.at(1, 0), C{0.0, 0.0}));
    assert_true(is_close(recon.at(1, 1), a.at(1, 1)));
  }

  // TODO: Testing
  void should_use_float_complex_blas_paths() {
    math::Matrix<Cf> a(2, 2);
    a.at(0, 0) = Cf{1.0f, 1.0f};
    a.at(0, 1) = Cf{2.0f, 0.0f};
    a.at(1, 0) = Cf{0.0f, 0.0f};
    a.at(1, 1) = Cf{1.0f, -1.0f};
    auto aa = a * a;  // cgemm path
    assert_true(is_close(aa.at(0, 0), Cf{0.0f, 2.0f}, 1e-4f, 1e-4f));
    assert_true(is_close(aa.at(1, 1), Cf{0.0f, -2.0f}, 1e-4f, 1e-4f));

    math::Vector<Cf> x(2, math::Orientation::ROW);
    x[0] = Cf{1.0f, 1.0f};
    x[1] = Cf{2.0f, 0.0f};
    math::Vector<Cf> y(2, math::Orientation::COLUMN);
    y[0] = Cf{3.0f, -1.0f};
    y[1] = Cf{1.0f, 0.0f};
    // Hermitian dot via cdotc: (1-i)(3-i) + 2 = 4-4i
    assert_true(is_close(x.dot_product(y), Cf{4.0f, -4.0f}, 1e-4f, 1e-4f));
    // Bilinear via cdotu: (1+i)(3-i) + 2 = 6+2i
    assert_true(is_close(x * y, Cf{6.0f, 2.0f}, 1e-4f, 1e-4f));

    // cgemvm / cgevmm paths.
    math::Vector<Cf> xv(2, math::Orientation::COLUMN);
    xv[0] = Cf{1.0f, 0.0f};
    xv[1] = Cf{0.0f, 1.0f};
    auto mv = a * xv;
    assert_true(is_close(mv[0], Cf{1.0f, 3.0f}, 1e-4f, 1e-4f));
    math::Vector<Cf> rv(2, math::Orientation::ROW);
    rv[0] = Cf{1.0f, 0.0f};
    rv[1] = Cf{0.0f, 1.0f};
    auto vm = rv * a;
    assert_true(is_close(vm[0], Cf{1.0f, 1.0f}, 1e-4f, 1e-4f));
    assert_true(is_close(vm[1], Cf{3.0f, 1.0f}, 1e-4f, 1e-4f));
  }

  // TODO: Testing
  void should_factor_float_complex_matrix_with_plu() {
    math::Matrix<Cf> a(2, 2);
    a.at(0, 0) = Cf{0.0f, 0.0f};
    a.at(0, 1) = Cf{0.0f, 1.0f};
    a.at(1, 0) = Cf{1.0f, 1.0f};
    a.at(1, 1) = Cf{1.0f, 0.0f};
    auto res = math::plu(a);  // cgetrf path
    auto lu = res.L * res.U;
    bool ok = true;
    for (size_t i = 0; i < 2; ++i)
      for (size_t j = 0; j < 2; ++j)
        ok = ok && is_close(lu.at(i, j), a.at(res.P[i], j), 1e-4f, 1e-4f);
    assert_true(ok);
  }

  // TODO: Testing
  void should_transpose_rectangular_complex_matrix_in_place() {
    math::Matrix<C> a(3, 2);
    a.at(0, 0) = C{1.0, 1.0};
    a.at(0, 1) = C{2.0, 0.0};
    a.at(1, 0) = C{0.0, 0.0};
    a.at(1, 1) = C{1.0, -1.0};
    a.at(2, 0) = C{3.0, 0.0};
    a.at(2, 1) = C{0.0, 1.0};
    a.transpose();
    assert_true(a.row_count() == 2 && a.column_count() == 3);
    assert_true(is_close(a.at(0, 0), C{1.0, 1.0}));
    assert_true(is_close(a.at(0, 1), C{0.0, 0.0}));
    assert_true(is_close(a.at(0, 2), C{3.0, 0.0}));
    assert_true(is_close(a.at(1, 0), C{2.0, 0.0}));
    assert_true(is_close(a.at(1, 1), C{1.0, -1.0}));
    assert_true(is_close(a.at(1, 2), C{0.0, 1.0}));

    // Same latent bug affected other non-BLAS types (e.g. int).
    math::Matrix<int> b(2, 3, {{1, 2, 3}, {4, 5, 6}});
    b.transpose();
    assert_true(b.row_count() == 3 && b.column_count() == 2);
    assert_true(b.at(0, 1) == 4);
    assert_true(b.at(2, 1) == 6);
    assert_true(b.at(2, 0) == 3);
  }

  // TODO: Testing
  void should_decompose_complex_matrices() {
    auto sorted_c = [](std::vector<C> v) {
      std::sort(v.begin(), v.end(), [](const C &a, const C &b) {
        if (a.real() != b.real()) return a.real() < b.real();
        return a.imag() < b.imag();
      });
      return v;
    };
    auto residuals_ok = [](const math::Matrix<C> &a,
                           const math::EigenResult<C> &pairs) {
      for (const auto &pair : pairs) {
        auto av = a * pair.eigen_vector;
        auto lv = pair.eigen_value * pair.eigen_vector;
        for (size_t i = 0; i < av.size(); ++i) {
          if (!is_close(av[i], lv[i])) return false;
        }
      }
      return true;
    };

    // Hermitian [[2, 1+i], [1-i, 2]]: eigenvalues 2 +/- sqrt(2).
    math::Matrix<C> h(2, 2);
    h.at(0, 0) = C{2.0, 0.0};
    h.at(0, 1) = C{1.0, 1.0};
    h.at(1, 0) = C{1.0, -1.0};
    h.at(1, 1) = C{2.0, 0.0};
    auto rh = math::eigen_decomposition(h);
    ASSERT_SAME_TYPE(rh, math::EigenResult<C>);
    assert_true(rh.size() == 2);
    std::vector<C> vals;
    for (auto &pr : rh) vals.push_back(pr.eigen_value);
    vals = sorted_c(vals);
    assert_true(is_close(vals[0], C{2.0 - std::sqrt(2.0), 0.0}));
    assert_true(is_close(vals[1], C{2.0 + std::sqrt(2.0), 0.0}));
    assert_true(residuals_ok(h, rh));

    // Diagonal with a purely imaginary eigenvalue.
    math::Matrix<C> d(2, 2);
    d.at(0, 0) = C{0.0, 1.0};
    d.at(1, 1) = C{2.0, 0.0};
    auto rd = math::eigen_decomposition(d);
    std::vector<C> dvals;
    for (auto &pr : rd) dvals.push_back(pr.eigen_value);
    dvals = sorted_c(dvals);
    assert_true(is_close(dvals[0], C{0.0, 1.0}));
    assert_true(is_close(dvals[1], C{2.0, 0.0}));
    assert_true(residuals_ok(d, rd));

    // float complex diagonal.
    math::Matrix<Cf> f(2, 2);
    f.at(0, 0) = Cf{1.0f, 2.0f};
    f.at(1, 1) = Cf{3.0f, 0.0f};
    auto rf = math::eigen_decomposition(f);
    ASSERT_SAME_TYPE(rf, math::EigenResult<Cf>);
    bool found_i = false, found_3 = false;
    for (auto &pr : rf) {
      found_i = found_i || is_close(pr.eigen_value, Cf{1.0f, 2.0f}, 1e-4f, 1e-4f);
      found_3 = found_3 || is_close(pr.eigen_value, Cf{3.0f, 0.0f}, 1e-4f, 1e-4f);
    }
    assert_true(found_i && found_3);
  }

  // TODO: Testing
  void should_support_complex_long_double_via_fallback_paths() {
    using Cl = std::complex<long double>;
    // No BLAS/LAPACK driver exists for complex<long double>: these exercise
    // the generic (non-BLAS) implementations.
    math::Vector<Cl> v(2);
    v[0] = Cl{3.0L, 0.0L};
    v[1] = Cl{0.0L, 4.0L};
    assert_true(is_close(v.norm(), 5.0L));
    math::Vector<Cl> w(2);
    w[0] = Cl{1.0L, 1.0L};
    w[1] = Cl{0.0L, 0.0L};
    assert_true(is_close(v.dot_product(w), Cl{3.0L, 3.0L}));  // conj(v).w

    math::Matrix<Cl> a(2, 2);
    a.at(0, 0) = Cl{4.0L, 0.0L};
    a.at(0, 1) = Cl{1.0L, 1.0L};
    a.at(1, 0) = Cl{1.0L, -1.0L};
    a.at(1, 1) = Cl{3.0L, 0.0L};
    auto l = math::cholesky(a);
    auto recon_l = l * l.conjugate_transposed();
    assert_true(is_close(recon_l.at(0, 1), a.at(0, 1), 1e-12L, 1e-12L));

    auto plu_res = math::plu(a);
    auto lu = plu_res.L * plu_res.U;
    bool ok = true;
    for (size_t i = 0; i < 2; ++i)
      for (size_t j = 0; j < 2; ++j)
        ok = ok && is_close(lu.at(i, j), a.at(plu_res.P[i], j), 1e-12L, 1e-12L);
    assert_true(ok);

    math::Matrix<Cl> qdata(3, 2);
    qdata.at(0, 0) = Cl{1.0L, 1.0L};
    qdata.at(0, 1) = Cl{2.0L, 0.0L};
    qdata.at(1, 0) = Cl{0.0L, 0.0L};
    qdata.at(1, 1) = Cl{1.0L, -1.0L};
    qdata.at(2, 0) = Cl{3.0L, 0.0L};
    qdata.at(2, 1) = Cl{0.0L, 1.0L};
    auto qr = math::qr_decompostion(qdata);
    auto recon_q = qr.Q * qr.R;
    bool ok_q = true;
    for (size_t i = 0; i < 3; ++i)
      for (size_t j = 0; j < 2; ++j)
        ok_q = ok_q && is_close(recon_q.at(i, j), qdata.at(i, j), 1e-12L, 1e-12L);
    assert_true(ok_q);
  }

 public:
  std::vector<TestTask> get_tests() override {
    return {
        [this] {
          should_satisfy_numeric_concept_for_complex_types();
        },                                                           // TODO: Testing
        [this] { should_promote_complex_types_to_themselves(); },    // TODO: Testing
        [this] { should_compare_complex_values_with_is_close(); },   // TODO: Testing
        [this] { should_conjugate_only_complex_values(); },          // TODO: Testing
        [this] { should_construct_and_add_complex_vectors(); },      // TODO: Testing
        [this] { should_calculate_complex_norm_as_real_scalar(); },  // TODO: Testing
        [this] {
          should_use_hermitian_dot_but_bilinear_matrix_product();
        },  // TODO: Testing
        [this] {
          should_calculate_complex_outer_and_matrix_products();
        },                                                             // TODO: Testing
        [this] { should_check_hermitian_and_conjugate_transpose(); },  // TODO: Testing
        [this] {
          should_cast_and_loosely_compare_complex_containers();
        },                                                        // TODO: Testing
        [this] { should_run_complex_gemv_variants_on_views(); },  // TODO: Testing
        [this] { should_run_complex_ger_and_dots_on_views(); },   // TODO: Testing
        [this] { should_multiply_complex_views(); },              // TODO: Testing
        [this] { should_factor_complex_matrix_with_plu(); },      // TODO: Testing
        [this] {
          should_calculate_complex_determinant_and_singularity();
        },  // TODO: Testing
        [this] {
          should_factor_hermitian_positive_definite_matrix();
        },  // TODO: Testing
        [this] {
          should_reject_non_hermitian_or_non_positive_definite_matrices();
        },                                                          // TODO: Testing
        [this] { should_factor_complex_matrix_with_qr(); },         // TODO: Testing
        [this] { should_qr_already_triangular_complex_matrix(); },  // TODO: Testing
        [this] { should_use_float_complex_blas_paths(); },          // TODO: Testing
        [this] { should_factor_float_complex_matrix_with_plu(); },  // TODO: Testing
        [this] {
          should_transpose_rectangular_complex_matrix_in_place();
        },                                                // TODO: Testing
        [this] { should_decompose_complex_matrices(); },  // TODO: Testing
        [this] {
          should_support_complex_long_double_via_fallback_paths();
        },  // TODO: Testing
    };
  }
};

}  // namespace maf::test
