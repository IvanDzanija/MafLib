#include "ComplexTests.cpp"  // TODO: Testing
#include "EigenTests.cpp"
#include "MatrixTests.cpp"
#include "TestRunner.hpp"
#include "VectorTests.cpp"
#include "ViewTests.cpp"

int main() {
  maf::test::TestRunner runner;
  std::cout << "=== Running linear algebra tests! ===\n";
  runner.add_suite(std::make_unique<maf::test::MatrixTests>());  // TODO: Testing
  runner.add_suite(std::make_unique<maf::test::VectorTests>());  // TODO: Testing
  runner.add_suite(std::make_unique<maf::test::ViewTests>());    // TODO: Testing
  runner.add_suite(std::make_unique<maf::test::EigenTests>());
  runner.add_suite(std::make_unique<maf::test::ComplexTests>());  // TODO: Testing

  runner.run_all_parallel();

  return 0;
}
