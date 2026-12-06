// tests/test_version.cpp
//
// Skeleton sanity check only (CMake step, before any physics): proves the
// static library target builds and links, and that the fixed-size linear
// algebra header is reachable from the test executable's include path.

#include "doctest.h"
#include "linalg.hpp"
#include "version.hpp"

TEST_CASE("skeleton: library version string is non-empty") {
  CHECK_FALSE(lca::fea::version().empty());
}

TEST_CASE("skeleton: fixed-size linear algebra reports the identity invariants") {
  const lca::fea::Mat3 I = lca::fea::Mat3::Identity();
  CHECK(I.determinant() == doctest::Approx(1.0));
  CHECK(I.trace() == doctest::Approx(3.0));
}
