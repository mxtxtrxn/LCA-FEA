// src/linalg.hpp
//
// Minimal fixed-size linear algebra for the dimensions this project uses:
// 3-vectors, 3x3 matrices, and the two small element arrays (8x1 and 8x3).
//
// Header-only and dependency-free. The types are deliberately plain:
// contiguous doubles, no expression templates, no dynamic allocation. Every
// operation is short enough to inspect line by line, which is what the
// verification suite relies on when it compares analytical results against
// closed-form values and finite differences.

#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace lca::fea {

// ---------------------------------------------------------------------------
// 3-vector
// ---------------------------------------------------------------------------

class Vec3 {
 public:
  double data[3] = {0.0, 0.0, 0.0};

  Vec3() = default;
  Vec3(double x, double y, double z) : data{x, y, z} {}

  double& operator[](int i) { return data[i]; }
  double operator[](int i) const { return data[i]; }

  double& x() { return data[0]; }
  double& y() { return data[1]; }
  double& z() { return data[2]; }
  double x() const { return data[0]; }
  double y() const { return data[1]; }
  double z() const { return data[2]; }

  static Vec3 UnitX() { return Vec3(1.0, 0.0, 0.0); }
  static Vec3 UnitY() { return Vec3(0.0, 1.0, 0.0); }
  static Vec3 UnitZ() { return Vec3(0.0, 0.0, 1.0); }

  double dot(const Vec3& other) const {
    return data[0] * other.data[0] + data[1] * other.data[1] + data[2] * other.data[2];
  }

  double squaredNorm() const { return dot(*this); }
  double norm() const { return std::sqrt(squaredNorm()); }

  Vec3 normalized() const {
    const double n = norm();
    if (n == 0.0) {
      throw std::domain_error("Vec3::normalized: zero-length vector");
    }
    return (*this) / n;
  }

  Vec3 operator+(const Vec3& other) const {
    return Vec3(data[0] + other.data[0], data[1] + other.data[1], data[2] + other.data[2]);
  }
  Vec3 operator-(const Vec3& other) const {
    return Vec3(data[0] - other.data[0], data[1] - other.data[1], data[2] - other.data[2]);
  }
  Vec3 operator-() const { return Vec3(-data[0], -data[1], -data[2]); }
  Vec3 operator*(double s) const { return Vec3(data[0] * s, data[1] * s, data[2] * s); }
  Vec3 operator/(double s) const { return Vec3(data[0] / s, data[1] / s, data[2] / s); }

  Vec3& operator+=(const Vec3& other) {
    for (int i = 0; i < 3; ++i) data[i] += other.data[i];
    return *this;
  }
  Vec3& operator-=(const Vec3& other) {
    for (int i = 0; i < 3; ++i) data[i] -= other.data[i];
    return *this;
  }

  friend Vec3 operator*(double s, const Vec3& v) { return v * s; }
};

// ---------------------------------------------------------------------------
// 3x3 matrix
// ---------------------------------------------------------------------------

class Mat3 {
 public:
  double data[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};

  Mat3() = default;

  static Mat3 Zero() { return Mat3(); }

  static Mat3 Identity() {
    Mat3 m;
    m.data[0][0] = 1.0;
    m.data[1][1] = 1.0;
    m.data[2][2] = 1.0;
    return m;
  }

  double& operator()(int i, int j) { return data[i][j]; }
  double operator()(int i, int j) const { return data[i][j]; }

  Mat3 transpose() const {
    Mat3 r;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) r.data[i][j] = data[j][i];
    }
    return r;
  }

  double trace() const { return data[0][0] + data[1][1] + data[2][2]; }

  double determinant() const {
    return data[0][0] * (data[1][1] * data[2][2] - data[1][2] * data[2][1]) -
           data[0][1] * (data[1][0] * data[2][2] - data[1][2] * data[2][0]) +
           data[0][2] * (data[1][0] * data[2][1] - data[1][1] * data[2][0]);
  }

  Mat3 inverse() const {
    const double det = determinant();
    if (det == 0.0) {
      throw std::domain_error("Mat3::inverse: singular matrix");
    }

    // Cofactor matrix (already carries the checkerboard signs).
    Mat3 cof;
    cof.data[0][0] = (data[1][1] * data[2][2] - data[1][2] * data[2][1]);
    cof.data[0][1] = -(data[1][0] * data[2][2] - data[1][2] * data[2][0]);
    cof.data[0][2] = (data[1][0] * data[2][1] - data[1][1] * data[2][0]);
    cof.data[1][0] = -(data[0][1] * data[2][2] - data[0][2] * data[2][1]);
    cof.data[1][1] = (data[0][0] * data[2][2] - data[0][2] * data[2][0]);
    cof.data[1][2] = -(data[0][0] * data[2][1] - data[0][1] * data[2][0]);
    cof.data[2][0] = (data[0][1] * data[1][2] - data[0][2] * data[1][1]);
    cof.data[2][1] = -(data[0][0] * data[1][2] - data[0][2] * data[1][0]);
    cof.data[2][2] = (data[0][0] * data[1][1] - data[0][1] * data[1][0]);

    // inverse = adjugate / det, and the adjugate is the transpose of the
    // cofactor matrix.
    Mat3 inv;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) inv.data[i][j] = cof.data[j][i] / det;
    }
    return inv;
  }

  /// Frobenius norm, used by the convergence comparisons in the tests.
  double norm() const {
    double sum = 0.0;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) sum += data[i][j] * data[i][j];
    }
    return std::sqrt(sum);
  }

  /// Relative comparison with an absolute floor, so that near-zero matrices
  /// are not compared against a vanishing scale.
  bool isApprox(const Mat3& other, double tolerance) const {
    const double diff = (*this - other).norm();
    const double scale = std::max(1.0, std::min(norm(), other.norm()));
    return diff <= tolerance * scale;
  }

  bool isZero(double tolerance) const { return norm() <= tolerance; }

  Mat3 operator+(const Mat3& other) const {
    Mat3 r;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) r.data[i][j] = data[i][j] + other.data[i][j];
    }
    return r;
  }

  Mat3 operator-(const Mat3& other) const {
    Mat3 r;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) r.data[i][j] = data[i][j] - other.data[i][j];
    }
    return r;
  }

  Mat3 operator-() const {
    Mat3 r;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) r.data[i][j] = -data[i][j];
    }
    return r;
  }

  Mat3 operator*(double s) const {
    Mat3 r;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) r.data[i][j] = data[i][j] * s;
    }
    return r;
  }

  Mat3 operator/(double s) const { return (*this) * (1.0 / s); }

  Mat3& operator+=(const Mat3& other) {
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) data[i][j] += other.data[i][j];
    }
    return *this;
  }

  Mat3& operator-=(const Mat3& other) {
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) data[i][j] -= other.data[i][j];
    }
    return *this;
  }

  Mat3 operator*(const Mat3& other) const {
    Mat3 r;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        double sum = 0.0;
        for (int k = 0; k < 3; ++k) sum += data[i][k] * other.data[k][j];
        r.data[i][j] = sum;
      }
    }
    return r;
  }

  Vec3 operator*(const Vec3& v) const {
    Vec3 r;
    for (int i = 0; i < 3; ++i) {
      r.data[i] = data[i][0] * v[0] + data[i][1] * v[1] + data[i][2] * v[2];
    }
    return r;
  }

  friend Mat3 operator*(double s, const Mat3& m) { return m * s; }
};

/// Outer product a (x) b, i.e. (a b^T)_ij = a_i b_j.
inline Mat3 outer(const Vec3& a, const Vec3& b) {
  Mat3 r;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) r.data[i][j] = a[i] * b[j];
  }
  return r;
}

/// Full double contraction A : B = sum_ij A_ij B_ij.
inline double contraction(const Mat3& a, const Mat3& b) {
  double sum = 0.0;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) sum += a(i, j) * b(i, j);
  }
  return sum;
}

// ---------------------------------------------------------------------------
// Small element arrays: 8x1 (nodal shape functions) and 8x3 (gradients)
// ---------------------------------------------------------------------------

class Vec8 {
 public:
  double data[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

  Vec8() = default;

  double& operator()(int i) { return data[i]; }
  double operator()(int i) const { return data[i]; }

  double sum() const {
    double s = 0.0;
    for (int i = 0; i < 8; ++i) s += data[i];
    return s;
  }
};

class Mat83 {
 public:
  double data[8][3] = {};

  Mat83() = default;

  double& operator()(int a, int j) { return data[a][j]; }
  double operator()(int a, int j) const { return data[a][j]; }

  /// Sum over the node index for each of the three coordinate directions.
  Vec3 columnSums() const {
    Vec3 r;
    for (int a = 0; a < 8; ++a) {
      for (int j = 0; j < 3; ++j) r[j] += data[a][j];
    }
    return r;
  }
};

}  // namespace lca::fea
