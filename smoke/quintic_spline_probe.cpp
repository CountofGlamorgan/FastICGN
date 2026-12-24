/*
 * Copyright (c) 2026 Chonglang Wang
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 */

// --interp quintic against a double-precision reference written from the
// definitions. Nothing is shared with the kernels:
//   coefficients  solve "the spline passes through every pixel" as a linear
//                 system; the GPU convolves with a truncated inverse filter
//   B5            its recurrence; the GPU evaluates expanded polynomials
//   IC-GN         a fixed-point test: at the parameters a kernel returned, one
//                 more increment, computed here, must be zero to rounding. The
//                 cubic mode's solutions must fail the same test.
// Then: the same bytes from a borrowed target and after any change of mode or
// image size, no loan between quintic and cubic solvers, and the same
// zncc = -3 set as the cubic modes. Targets already on
// the device are in smoke/c_api_dlpack_probe.cpp, the resident loop in
// smoke/run_sequence_loop_parity.py.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <cuda_runtime.h>

#include "icgn2d1_cuda_mvp.h"
#include "icgn2d2_cuda.h"
#include "oc_image.h"
#include "oc_poi.h"
#include "quintic_bspline_cuda.h"

namespace
{

using opencorr::CudaInterpMode;
using opencorr::ICGN2D1CudaMvp;
using opencorr::ICGN2D1IterationKernelMode;
using opencorr::Image2D;
using opencorr::POI2D;
using opencorr_gpu::ICGN2D2Cuda;
using Eigen::MatrixXd;
using Eigen::VectorXd;
using Pois = std::vector<POI2D>;

constexpr float kConv = 1e-4f;
constexpr int kMaxIter = 40;

int failures = 0;

void check(bool ok, const std::string& what)
{
  failures += !ok;
  std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

template <class... Args>
std::string text(const char* format, Args... args)
{
  char buffer[256];
  std::snprintf(buffer, sizeof buffer, format, args...);
  return buffer;
}

void cuda(cudaError_t status)
{
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// ------------------------------------------------------------- reference

int mirror(int i, int n)
{
  while (i < 0 || i >= n) i = i < 0 ? -i : 2 * (n - 1) - i;
  return i;
}

double bspline(int degree, double x)
{
  if (degree == 0) return x >= -0.5 && x < 0.5 ? 1.0 : 0.0;
  const double half = 0.5 * (degree + 1);
  return ((half + x) * bspline(degree - 1, x + 0.5) + (half - x) * bspline(degree - 1, x - 0.5)) / degree;
}

// Spline values at the n pixels of a mirrored line, as a matrix on its coefficients.
MatrixXd collocation(int n)
{
  MatrixXd a = MatrixXd::Zero(n, n);
  for (int i = 0; i < n; ++i)
    for (int k = -2; k <= 2; ++k) a(i, mirror(i + k, n)) += bspline(5, k);
  return a;
}

struct Spline
{
  MatrixXd c; // rows are y

  explicit Spline(const Image2D& image)
  {
    const MatrixXd half = collocation(image.height).partialPivLu().solve(image.eg_mat.cast<double>());
    c = collocation(image.width).partialPivLu().solve(half.transpose()).transpose();
  }

  double operator()(double x, double y) const
  {
    const int ix = static_cast<int>(std::floor(x)), iy = static_cast<int>(std::floor(y));
    double wx[6], sum = 0.0;
    for (int i = 0; i < 6; ++i) wx[i] = bspline(5, x - (ix - 2 + i));
    for (int j = 0; j < 6; ++j)
    {
      const int row = mirror(iy - 2 + j, static_cast<int>(c.rows()));
      double line = 0.0;
      for (int i = 0; i < 6; ++i) line += wx[i] * c(row, mirror(ix - 2 + i, static_cast<int>(c.cols())));
      sum += bspline(5, y - (iy - 2 + j)) * line;
    }
    return sum;
  }
};

struct Residual
{
  double step; // largest change of u or v over the subset that one more increment would make, px
  double zncc;
};

// One IC-GN increment at the parameters of `poi`, for shape order 1 or 2.
template <class Sample>
Residual residual(const Image2D& ref, const Sample& target, const POI2D& poi, int radius, int order)
{
  const int m = order == 1 ? 3 : 6, side = 2 * radius + 1, n = side * side;
  const float* p = poi.deformation.p; // u ux uy uxx uxy uyy v vx vy vxx vxy vyy
  const auto g = [&](int y, int x) { return static_cast<double>(ref.eg_mat(y, x)); };
  MatrixXd jacobian(n, 2 * m), shape(n, m);
  VectorXd f(n), t(n);
  for (int k = 0; k < n; ++k)
  {
    const int dx = k % side - radius, dy = k / side - radius;
    const int x = static_cast<int>(poi.x) + dx, y = static_cast<int>(poi.y) + dy;
    const double basis[6] = {1.0, double(dx), double(dy), 0.5 * dx * dx, double(dx) * dy, 0.5 * dy * dy};
    const double gx = (8.0 * (g(y, x + 1) - g(y, x - 1)) - (g(y, x + 2) - g(y, x - 2))) / 12.0;
    const double gy = (8.0 * (g(y + 1, x) - g(y - 1, x)) - (g(y + 2, x) - g(y - 2, x))) / 12.0;
    double u = 0.0, v = 0.0;
    for (int i = 0; i < m; ++i)
    {
      shape(k, i) = basis[i];
      jacobian(k, i) = gx * basis[i];
      jacobian(k, m + i) = gy * basis[i];
      u += p[i] * basis[i];
      v += p[6 + i] * basis[i];
    }
    f(k) = g(y, x);
    t(k) = target(x + u, y + v);
  }
  f.array() -= f.mean();
  t.array() -= t.mean();
  const VectorXd error = t * (f.norm() / t.norm()) - f;
  const VectorXd dp = (jacobian.transpose() * jacobian).ldlt().solve(jacobian.transpose() * error);
  return {std::max((shape * dp.head(m)).cwiseAbs().maxCoeff(), (shape * dp.tail(m)).cwiseAbs().maxCoeff()),
          f.dot(t) / (f.norm() * t.norm())};
}

// ------------------------------------------------------------ images, POIs

// Fine speckle (Gaussian sigma 0.9 px), evaluated analytically where the
// displacement field brings each target pixel from.
struct Speckle
{
  int width, height;
  std::vector<std::array<double, 3>> dots;

  Speckle(int w, int h, unsigned seed) : width(w), height(h)
  {
    std::mt19937 rng(seed);
    const auto uniform = [&](double a, double b) { return a + (b - a) * rng() / 4294967296.0; };
    for (int i = 0; i < w * h / 6; ++i) dots.push_back({uniform(-8, w + 8), uniform(-8, h + 8), uniform(20, 70)});
  }

  // order 0: the reference; 1 and 2: affine and quadratic displacement.
  Image2D render(int order) const
  {
    std::vector<std::vector<int>> cells(static_cast<size_t>((width / 8 + 4) * (height / 8 + 4)));
    const auto cell = [&](double x, double y) {
      const int cx = std::clamp(static_cast<int>(std::floor(x / 8)) + 1, 0, width / 8 + 3);
      const int cy = std::clamp(static_cast<int>(std::floor(y / 8)) + 1, 0, height / 8 + 3);
      return static_cast<size_t>(cy * (width / 8 + 4) + cx);
    };
    for (size_t i = 0; i < dots.size(); ++i) cells[cell(dots[i][0], dots[i][1])].push_back(static_cast<int>(i));
    Image2D image(width, height);
    for (int y = 0; y < height; ++y)
      for (int x = 0; x < width; ++x)
      {
        double px = x, py = y;
        for (int it = 0; order > 0 && it < 20; ++it)
        {
          const double a = px - width / 2, b = py - height / 2, q = order == 2 ? 1e-4 : 0.0;
          px = x - (0.37 + 0.004 * a - 0.003 * b + q * (0.5 * a * a - 0.6 * a * b));
          py = y - (-0.61 + 0.002 * a + 0.005 * b + q * (0.4 * a * b - 0.7 * b * b));
        }
        double value = 40.0;
        for (int j = -8; j <= 8; j += 8)
          for (int i = -8; i <= 8; i += 8)
          {
            if (px + i < -8 || py + j < -8 || px + i >= width + 16 || py + j >= height + 16) continue;
            for (const int d : cells[cell(px + i, py + j)])
            {
              const double r2 = std::pow(px - dots[d][0], 2) + std::pow(py - dots[d][1], 2);
              value += dots[d][2] * std::exp(-r2 / (2 * 0.9 * 0.9));
            }
          }
        image.eg_mat(y, x) = static_cast<float>(value);
      }
    return image;
  }
};

Pois grid(const Image2D& image, int margin, int step)
{
  Pois pois;
  for (int y = margin; y < image.height - margin; y += step)
    for (int x = margin; x < image.width - margin; x += step) pois.emplace_back(x, y);
  return pois;
}

bool same(const Pois& a, const Pois& b)
{
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (std::memcmp(a[i].deformation.p, b[i].deformation.p, sizeof a[i].deformation.p) != 0 ||
        std::memcmp(&a[i].result.zncc, &b[i].result.zncc, sizeof(float)) != 0)
      return false;
  return true;
}

// One vocabulary for the two solvers.
struct First
{
  ICGN2D1CudaMvp solver;
  First(int radius, CudaInterpMode mode, int max_iter = kMaxIter,
        ICGN2D1IterationKernelMode kernel = ICGN2D1IterationKernelMode::Warp)
      : solver(radius, radius, kConv, max_iter)
  {
    solver.setIterationKernelMode(kernel);
    solver.setInterpMode(mode);
  }
  void mode(CudaInterpMode m) { solver.setInterpMode(m); }
};

struct Second
{
  ICGN2D2Cuda solver;
  Second(int radius, CudaInterpMode m, int max_iter = kMaxIter) : solver(radius, radius, kConv, max_iter) { mode(m); }
  void mode(CudaInterpMode m) { solver.setInterpMode(static_cast<opencorr_gpu::InterpMode>(m)); }
};

template <class Case>
Pois solve(Case& c, const Image2D& ref, const Image2D& tar, Pois pois)
{
  c.solver.setImages(ref, tar);
  c.solver.compute(pois);
  return pois;
}

struct DeviceImage
{
  float* data = nullptr;
  explicit DeviceImage(const Image2D& image)
  {
    const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> rows = image.eg_mat;
    cuda(cudaMalloc(&data, sizeof(float) * rows.size()));
    cuda(cudaMemcpy(data, rows.data(), sizeof(float) * rows.size(), cudaMemcpyHostToDevice));
  }
  ~DeviceImage() { cudaFree(data); }
};

// ----------------------------------------------------------------- tests

void testCoefficients(int width, int height)
{
  const Image2D image = Speckle(width, height, 5).render(0);
  const DeviceImage on_device(image);
  std::vector<float> host(opencorr_gpu::quinticCoefficientFloats(width, height));
  float* buffer = nullptr;
  cuda(cudaMalloc(&buffer, sizeof(float) * opencorr_gpu::quinticBufferFloats(width, height)));
  opencorr_gpu::prefilterQuintic(on_device.data, width, height, buffer, nullptr);
  cuda(cudaMemcpy(host.data(), buffer, sizeof(float) * host.size(), cudaMemcpyDeviceToHost));
  cudaFree(buffer);

  const Spline spline(image);
  const int pad = opencorr_gpu::kQuinticPad;
  const float* origin = opencorr_gpu::quinticOrigin(host.data(), width);
  double worst = 0.0;
  for (int y = -pad; y < height + pad; ++y)
    for (int x = -pad; x < width + pad; ++x)
      worst = std::max(worst, std::fabs(origin[y * (width + 2 * pad) + x] - spline.c(mirror(y, height), mirror(x, width))));
  const double range = image.eg_mat.maxCoeff() - image.eg_mat.minCoeff();
  check(worst < 5e-6 * range, text("coefficients %dx%d, pad included: largest error %.1e of the grey range", width, height, worst / range));
}

template <class Case>
void testFixedPoint(const char* name, Case& quintic, Case* cubic, int radius, int order,
                    const Image2D& ref, const Image2D& tar, const Spline& spline, int step)
{
  const Pois pois = grid(ref, radius + 6, step);
  const auto worst = [&](const Pois& solved) {
    Residual w{0.0, 0.0};
    for (const POI2D& poi : solved)
    {
      if (!(poi.result.zncc > 0.9f)) return Residual{1.0, 1.0};
      const Residual r = residual(ref, spline, poi, radius, order);
      w.step = std::max(w.step, r.step);
      w.zncc = std::max(w.zncc, std::fabs(r.zncc - poi.result.zncc));
    }
    return w;
  };
  const Residual q = worst(solve(quintic, ref, tar, pois));
  check(q.step < 2e-4 && q.zncc < 2e-6,
        text("%s radius %d, %zu POIs: remaining increment %.1e px, zncc off by %.1e", name, radius, pois.size(), q.step, q.zncc));
  if (cubic != nullptr)
  {
    const Residual c = worst(solve(*cubic, ref, tar, pois));
    check(c.step > 2e-3 && c.step < 0.5, text("%s radius %d, control: the cubic solution is %.1e px away", name, radius, c.step));
  }
}

template <class Case>
void testPaths(const char* name, const Image2D& ref, const Image2D& tar, const Image2D& ref2, const Image2D& tar2)
{
  const int radius = 7;
  const auto fresh = [&](CudaInterpMode mode, const Image2D& r, const Image2D& t) {
    Case c(radius, mode);
    return solve(c, r, t, grid(r, 16, 9));
  };
  const Pois quintic = fresh(CudaInterpMode::Quintic, ref, tar), lut = fresh(CudaInterpMode::Lut, ref, tar);
  const Pois onthefly = fresh(CudaInterpMode::OnTheFly, ref, tar), other = fresh(CudaInterpMode::Quintic, ref2, tar2);
  check(!same(quintic, lut), text("%s: quintic and cubic differ", name));

  Case c(radius, CudaInterpMode::Quintic);
  bool ok = same(solve(c, ref, tar, grid(ref, 16, 9)), quintic);
  for (const CudaInterpMode mode : {CudaInterpMode::Lut, CudaInterpMode::Quintic, CudaInterpMode::OnTheFly,
                                    CudaInterpMode::Quintic, CudaInterpMode::Lut, CudaInterpMode::OnTheFly})
  {
    c.mode(mode);
    const Pois& expected = mode == CudaInterpMode::Quintic ? quintic : mode == CudaInterpMode::Lut ? lut : onthefly;
    ok = ok && same(solve(c, ref, tar, grid(ref, 16, 9)), expected);
  }
  check(ok, text("%s: switching modes on one solver == fresh solvers", name));

  c.mode(CudaInterpMode::Quintic);
  ok = same(solve(c, ref2, tar2, grid(ref2, 16, 9)), other) && same(solve(c, ref, tar, grid(ref, 16, 9)), quintic) &&
       same(solve(c, ref2, tar2, grid(ref2, 16, 9)), other);
  check(ok, text("%s: image size up, down and up again", name));
}

void testBorrowedTarget(const Image2D& ref, const Image2D& tar, const Image2D& tar_b)
{
  First donor(7, CudaInterpMode::Quintic), borrower(7, CudaInterpMode::Quintic);
  const Pois a = solve(donor, ref, tar, grid(ref, 16, 9));
  borrower.solver.setImages(ref, ref);
  borrower.solver.adoptPreparedTar(donor.solver);
  Pois pois = grid(ref, 16, 9);
  borrower.solver.compute(pois);
  check(same(pois, a), "first order: borrowed target == own target");

  donor.solver.setTarImage(tar_b);
  Pois b = grid(ref, 16, 9);
  donor.solver.compute(b);
  borrower.solver.adoptPreparedTar(donor.solver);
  pois = grid(ref, 16, 9);
  borrower.solver.compute(pois);
  check(same(pois, b) && !same(a, b), "first order: the borrower follows the donor to the next frame");
}

template <class Call>
bool throws(Call&& call)
{
  try
  {
    call();
  }
  catch (const std::runtime_error&)
  {
    return true;
  }
  return false;
}

// A solver must never compute with another interpolant than interpMode() says,
// so quintic and cubic solvers cannot share a target, in either direction and
// whichever of the two changes its mode later.
void testBorrowAcrossInterpolants(const Image2D& ref, const Image2D& tar, const Image2D& tar_b)
{
  const auto fresh = [&](CudaInterpMode mode, const Image2D& t) {
    First c(7, mode);
    return solve(c, ref, t, grid(ref, 16, 9));
  };
  const auto compute = [&](First& c) {
    Pois pois = grid(ref, 16, 9);
    c.solver.compute(pois);
    return pois;
  };
  const CudaInterpMode cubics[] = {CudaInterpMode::Auto, CudaInterpMode::Lut, CudaInterpMode::OnTheFly};

  bool refused = true, intact = true, shared = true;
  for (const CudaInterpMode cubic : cubics)
    for (const bool donor_quintic : {false, true})
    {
      const CudaInterpMode mine = donor_quintic ? cubic : CudaInterpMode::Quintic;
      First donor(7, donor_quintic ? CudaInterpMode::Quintic : cubic), borrower(7, mine);
      solve(donor, ref, tar, grid(ref, 16, 9));
      solve(borrower, ref, tar_b, grid(ref, 16, 9));
      refused = refused && throws([&] { borrower.solver.adoptPreparedTar(donor.solver); });
      intact = intact && same(compute(borrower), fresh(mine, tar_b));
    }
  check(refused, "first order: quintic and cubic solvers refuse each other's target");
  check(intact, "first order: a refused borrower keeps its own target");
  for (const CudaInterpMode mode : cubics)
    for (const CudaInterpMode other : cubics)
    {
      First donor(7, mode), borrower(7, other);
      const Pois expected = solve(donor, ref, tar, grid(ref, 16, 9));
      borrower.solver.setImages(ref, ref);
      borrower.solver.adoptPreparedTar(donor.solver);
      shared = shared && same(compute(borrower), expected);
    }
  check(shared, "first order: auto, lut and onthefly still share targets");

  bool dropped = true, again = true;
  for (const bool to_quintic : {false, true})
    for (const bool donor_changes : {false, true})
    {
      const CudaInterpMode before = to_quintic ? CudaInterpMode::Auto : CudaInterpMode::Quintic;
      const CudaInterpMode after = to_quintic ? CudaInterpMode::Quintic : CudaInterpMode::Auto;
      First donor(7, before), borrower(7, before);
      solve(donor, ref, tar, grid(ref, 16, 9));
      borrower.solver.setImages(ref, ref);
      borrower.solver.adoptPreparedTar(donor.solver);
      (donor_changes ? donor : borrower).mode(after);
      solve(donor, ref, tar_b, grid(ref, 16, 9));
      dropped = dropped && throws([&] { compute(borrower); });
      (donor_changes ? borrower : donor).mode(after);
      const Pois expected = solve(donor, ref, tar_b, grid(ref, 16, 9));
      borrower.solver.adoptPreparedTar(donor.solver);
      again = again && same(compute(borrower), expected) && same(expected, fresh(after, tar_b));
    }
  check(dropped, "first order: a mode change on either side ends the loan, the borrower's compute() throws");
  check(again, "first order: the loan works again once both sides have the same mode");
}

// With one iteration the only out-of-bounds test runs at the initial guess, so
// the rejected set has to be the documented predicate exactly.
template <class Case>
void testRejection(const char* name, const Image2D& ref, const Image2D& tar)
{
  const int radius = 7;
  Pois pois;
  for (int y = radius + 2; y <= ref.height - 3 - radius; y += (y < 20 || y > ref.height - 24) ? 1 : 13)
    for (int x = radius + 2; x <= ref.width - 3 - radius; x += (x < 20 || x > ref.width - 24) ? 1 : 13)
    {
      POI2D poi(x, y);
      poi.deformation.u = static_cast<float>((x * 7 + y * 3) % 33 - 16) / 4.0f;
      poi.deformation.v = static_cast<float>((x * 5 + y * 11) % 33 - 16) / 4.0f;
      pois.push_back(poi);
    }
  Case quintic(radius, CudaInterpMode::Quintic, 1), cubic(radius, CudaInterpMode::Lut, 1);
  const Pois q = solve(quintic, ref, tar, pois), l = solve(cubic, ref, tar, pois);
  size_t rejected = 0, wrong = 0, finite = 0;
  for (size_t i = 0; i < pois.size(); ++i)
  {
    const float gx = pois[i].x + pois[i].deformation.u, gy = pois[i].y + pois[i].deformation.v;
    const bool out = gx - radius < 1 || gy - radius < 1 || gx + radius >= ref.width - 2 || gy + radius >= ref.height - 2;
    rejected += out;
    wrong += (q[i].result.zncc == -3.0f) != out || (l[i].result.zncc == -3.0f) != out;
    finite += std::isfinite(q[i].deformation.u) && std::isfinite(q[i].result.zncc);
  }
  check(wrong == 0 && rejected > pois.size() / 20 && rejected < pois.size() / 2 && finite == pois.size(),
        text("%s: zncc = -3 for %zu of %zu POIs, as documented and as in the cubic mode (%zu wrong)", name, rejected, pois.size(), wrong));
}

int run()
{
  for (const auto& size : {std::pair<int, int>{211, 163}, {64, 48}, {9, 7}}) testCoefficients(size.first, size.second);

  const Speckle speckle(211, 163, 11), speckle2(240, 180, 12);
  const Image2D ref = speckle.render(0), affine = speckle.render(1), quadratic = speckle.render(2);
  const Image2D ref2 = speckle2.render(0), tar2 = speckle2.render(1);
  const Spline affine_spline(affine), quadratic_spline(quadratic);

  // Radii 7, 15 and 40: samples cached in registers, in shared memory, not at
  // all (4 x 81^2 floats exceed it, and so does the legacy kernel's subset).
  for (const int radius : {7, 15, 40})
  {
    const int step = radius == 40 ? 23 : 17;
    First warp(radius, CudaInterpMode::Quintic), cubic(radius, CudaInterpMode::Lut);
    testFixedPoint("first order, warp kernel,", warp, &cubic, radius, 1, ref, affine, affine_spline, step);
    if (radius < 40)
    {
      First legacy(radius, CudaInterpMode::Quintic, kMaxIter, ICGN2D1IterationKernelMode::Legacy);
      testFixedPoint("first order, legacy kernel,", legacy, static_cast<First*>(nullptr), radius, 1, ref, affine, affine_spline, step);
    }
    Second second(radius, CudaInterpMode::Quintic), second_cubic(radius, CudaInterpMode::Lut);
    testFixedPoint("second order,", second, &second_cubic, radius, 2, ref, quadratic, quadratic_spline, step);
  }

  testPaths<First>("first order", ref, affine, ref2, tar2);
  testPaths<Second>("second order", ref, quadratic, ref2, tar2);
  testBorrowedTarget(ref, affine, quadratic);
  testBorrowAcrossInterpolants(ref, affine, quadratic);
  testRejection<First>("first order", ref, affine);
  testRejection<Second>("second order", ref, quadratic);
  return failures;
}

} // namespace

int main()
{
  try
  {
    run();
  }
  catch (const std::exception& ex)
  {
    std::printf("FAIL  exception: %s\n", ex.what());
    return 1;
  }
  std::printf(failures == 0 ? "QUINTIC SPLINE PROBE PASS\n" : "QUINTIC SPLINE PROBE: %d FAILED\n", failures);
  return failures == 0 ? 0 : 1;
}
