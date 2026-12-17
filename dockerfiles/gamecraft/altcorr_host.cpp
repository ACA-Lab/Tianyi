#include <cnrt.h>
#include <cstddef>
#include <cstdint>
#include <limits>

extern "C" void altcorr_fp32(const float*, const float*, const float*,
                                     float*, unsigned, unsigned, unsigned);

namespace {
constexpr unsigned kMaxEdges = 64, kH = 42, kW = 72, kC = 128, kBins = 49, kTasks = 64;
constexpr int kBadArgument = -100;
constexpr unsigned kRightHW[][2] = {{42, 72}, {21, 36}, {10, 18}, {5, 9}};
static_assert(kMaxEdges * kH * kW * kC <= std::numeric_limits<int32_t>::max());
static_assert(kMaxEdges * kBins * kH * kW <= std::numeric_limits<int32_t>::max());
constexpr int kEmptyUnresolved = -101;

struct Span {
  const void* pointer;
  std::size_t bytes, alignment;
  std::uintptr_t begin() const { return reinterpret_cast<std::uintptr_t>(pointer); }
  bool valid() const {
    return begin() && begin() % alignment == 0 &&
           begin() <= std::numeric_limits<std::uintptr_t>::max() - bytes;
  }
};

bool disjoint(const Span& a, const Span& b) {
  return a.begin() + a.bytes <= b.begin() || b.begin() + b.bytes <= a.begin();
}
}  // namespace

extern "C" std::uint32_t altcorr_abi_version() { return 0x00010001; }
extern "C" std::uint32_t altcorr_tasks() { return kTasks; }

extern "C" int altcorr_enqueue(const float* left, const float* right,
    const float* coords, float* output, unsigned level, unsigned edges,
    unsigned samples, void* queue) {
  if (!queue || level >= 4 || edges > kMaxEdges || samples != 1) return kBadArgument;
  if (edges == 0) return kEmptyUnresolved;
  const std::size_t count = edges;
  unsigned right_h = kRightHW[level][0], right_w = kRightHW[level][1];
  const Span spans[] = {
      {left, count * kH * kW * kC * sizeof(float), 128},
      {right, count * right_h * right_w * kC * sizeof(float), 128},
      {coords, count * kH * kW * 2 * sizeof(float), 4},
      {output, count * kBins * kH * kW * sizeof(float), 4},
  };
  for (unsigned i = 0; i < 4; ++i) {
    if (!spans[i].valid()) return kBadArgument;
    for (unsigned j = 0; j < i; ++j) {
      if (!disjoint(spans[i], spans[j])) return kBadArgument;
    }
  }

  void* args[] = {&left, &right, &coords, &output, &right_h, &right_w, &edges};
  const cnrtDim3_t dim = {kTasks, 1, 1};
  return static_cast<int>(cnrtInvokeKernel(reinterpret_cast<const void*>(&altcorr_fp32),
      dim, cnrtFuncTypeBlock, args, 0, static_cast<cnrtQueue_t>(queue)));
}
