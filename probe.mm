// metal-bank-probe: measure threadgroup-memory bank conflicts on Apple GPUs.
//
// Every simdgroup of a large grid repeatedly loads (or stores) threadgroup memory at a per-lane byte offset pattern
// chosen by the host. The GPU time of a pattern, divided by that of a conflict-free pattern of the same access width,
// says how many passes the hardware needs per access. Next to each measurement the tool prints what a banked model
// predicts (default 32 banks of 4 bytes), so a mismatch shows the model is wrong.
//
//   probe [sweep] [--iters N] [--banks B] [--bank-bytes W]   stride sweeps at 4, 8 and 16 bytes, loads and stores
//   probe cases   [--iters N]                                 common layouts, naive and fixed
//   probe pattern load|store 2|4|8|16 o0,...,o31 [--iters N] one pattern of 32 byte offsets (multiples of the width)
//
// Build: make   (or: clang++ -std=c++20 -O2 -fobjc-arc probe.mm -framework Metal -framework Foundation -o probe)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

const char *kSource = R"METAL(
#include <metal_stdlib>
using namespace metal;
struct Params { uint iters; uint zero; uint bytes; uint offsets[32]; };

inline uint first(ushort x) { return x; }
inline uint first(uint x) { return x; }
inline uint first(uint2 x) { return x.x; }
inline uint first(uint4 x) { return x.x; }

// Eight independent accesses an iteration, 1 KiB apart (a multiple of any plausible bank period, so all eight see
// the same pattern), at the lane's offset plus v: v is 0 at run time but depends on the previous iteration's
// values, so the compiler can neither hoist nor merge the accesses.
template <typename T>
inline void loads(threadgroup uchar *mem, constant Params &p, uint lane, device uint *out, uint gid) {
  uint v = 0, acc = 0;
  const uint base = p.offsets[lane];
  for (uint it = 0; it < p.iters; ++it) {
    uint s = 0;
#pragma unroll
    for (uint k = 0; k < 8; ++k) s += first(*reinterpret_cast<threadgroup T *>(mem + base + k * 1024 + v));
    acc += s;
    v = s & p.zero;
  }
  if (acc == 0xdeadbeef) out[gid] = acc;
}

template <typename T>
inline void stores(threadgroup uchar *mem, constant Params &p, uint lane, uint tid, device uint *out, uint gid) {
  const uint base = p.offsets[lane];
  uint v = p.zero;
  for (uint it = 0; it < p.iters; ++it) {
#pragma unroll
    for (uint k = 0; k < 8; ++k) *reinterpret_cast<threadgroup T *>(mem + base + k * 1024 + v) = T(it + k);
    v = (v + it) & p.zero;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  out[gid] = reinterpret_cast<threadgroup uint *>(mem)[tid];
}

#define KERNELS(NAME, T)                                                                                      \
  kernel void load_##NAME(device uint *out [[buffer(0)]], constant Params &p [[buffer(1)]],                 \
                          threadgroup uchar *mem [[threadgroup(0)]],                                        \
                          uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],  \
                          uint gid [[thread_position_in_grid]], uint threads [[threads_per_threadgroup]]) { \
    for (uint i = tid; i < p.bytes / 4; i += threads) reinterpret_cast<threadgroup uint *>(mem)[i] = 0;       \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                        \
    loads<T>(mem, p, lane, out, gid);                                                                       \
  }                                                                                                         \
  kernel void store_##NAME(device uint *out [[buffer(0)]], constant Params &p [[buffer(1)]],                \
                           threadgroup uchar *mem [[threadgroup(0)]],                                       \
                           uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
                           uint gid [[thread_position_in_grid]]) {                                         \
    stores<T>(mem, p, lane, tid, out, gid);                                                                 \
  }
KERNELS(2, ushort)
KERNELS(4, uint)
KERNELS(8, uint2)
KERNELS(16, uint4)
)METAL";

struct Params {
  uint32_t iters, zero, bytes;
  uint32_t offsets[32];
};

// Threadgroup memory a pattern needs: its lane offsets plus 8 accesses 1 KiB apart, in 16 KiB steps (16 or 32 KiB),
// so a pattern and its baseline run at the same size and occupancy.
uint32_t threadgroupBytes(uint32_t maxOffset) { return maxOffset + 7 * 1024 + 16 <= 16384 ? 16384 : 32768; }

using Offsets = std::vector<uint32_t>;

// Passes a banked memory of `banks` banks of `bankBytes` bytes needs for one access of `width` bytes a lane at these
// byte offsets, over the fewest a conflict-free access needs: a bank serves one distinct word a pass, and lanes on
// the same word share it (broadcast).
double modelRatio(const Offsets &offsets, uint32_t width, uint32_t banks, uint32_t bankBytes) {
  std::map<uint32_t, std::set<uint32_t>> words;
  for (uint32_t o : offsets)
    for (uint32_t b = 0; b < width; b += bankBytes) {
      const uint32_t word = (o + b) / bankBytes;
      words[word % banks].insert(word);
    }
  size_t passes = 0;
  for (const auto &[bank, set] : words) passes = std::max(passes, set.size());
  const double fewest = std::max(1.0, double(offsets.size()) * width / (double(banks) * bankBytes));
  return passes / fewest;
}

struct Probe {
  id<MTLDevice> device;
  id<MTLLibrary> library;
  id<MTLCommandQueue> queue;
  id<MTLBuffer> out;
  uint32_t iters = 2000, groups = 512, threads = 256;
  uint32_t banks = 32, bankBytes = 4;
  std::map<std::string, id<MTLComputePipelineState>> pipelines;

  Probe() {
    device = MTLCreateSystemDefaultDevice();
    if (!device) {
      fprintf(stderr, "no Metal device\n");
      exit(1);
    }
    NSError *error = nil;
    library = [device newLibraryWithSource:@(kSource) options:[MTLCompileOptions new] error:&error];
    if (!library) {
      fprintf(stderr, "compile: %s\n", error.localizedDescription.UTF8String);
      exit(1);
    }
    queue = [device newCommandQueue];
    out = [device newBufferWithLength:size_t(groups) * threads * 4 options:MTLResourceStorageModeShared];
  }

  id<MTLComputePipelineState> pipeline(const std::string &op, uint32_t width) {
    const std::string name = op + "_" + std::to_string(width);
    auto it = pipelines.find(name);
    if (it != pipelines.end()) return it->second;
    NSError *error = nil;
    id<MTLFunction> f = [library newFunctionWithName:@(name.c_str())];
    id<MTLComputePipelineState> ps = f ? [device newComputePipelineStateWithFunction:f error:&error] : nil;
    if (!ps) {
      fprintf(stderr, "pipeline %s: %s\n", name.c_str(), error ? error.localizedDescription.UTF8String : "missing");
      exit(1);
    }
    return pipelines[name] = ps;
  }

  // Median GPU ms of `reps` commands of the pattern.
  double time(const std::string &op, uint32_t width, const Offsets &offsets, int reps = 7, uint32_t bytes = 0) {
    if (!bytes) bytes = threadgroupBytes(*std::max_element(offsets.begin(), offsets.end()));
    Params p{iters, 0, bytes, {}};
    for (int l = 0; l < 32; ++l) p.offsets[l] = offsets[l];
    id<MTLComputePipelineState> ps = pipeline(op, width);
    std::vector<double> ms;
    for (int r = 0; r < reps; ++r) {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:ps];
      [enc setBuffer:out offset:0 atIndex:0];
      [enc setBytes:&p length:sizeof(p) atIndex:1];
      [enc setThreadgroupMemoryLength:bytes atIndex:0];
      [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      ms.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3);
    }
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];
  }

  // A conflict-free pattern of the width: lane l at l * width.
  double baseline(const std::string &op, uint32_t width, uint32_t bytes = 16384) {
    Offsets unit(32);
    for (int l = 0; l < 32; ++l) unit[l] = l * width;
    time(op, width, unit, 3, bytes);  // warm up
    return time(op, width, unit, 7, bytes);
  }

  void check(const Offsets &offsets, uint32_t width) {
    for (uint32_t o : offsets)
      if (o % width || o + 7 * 1024 + width > 32768) {
        fprintf(stderr, "offset %u: must be a multiple of %u and below 25 KiB\n", o, width);
        exit(1);
      }
  }
};

void sweep(Probe &probe) {
  printf("%s: %u threadgroups x %u threads, %u iterations x 8 accesses a thread\n", probe.device.name.UTF8String,
         probe.groups, probe.threads, probe.iters);
  printf("time relative to lane l at l*width (measured), and the %u x %u B bank model's passes over the fewest\n",
         probe.banks, probe.bankBytes);
  for (const char *op : {"load", "store"})
    for (uint32_t width : {2u, 4u, 8u, 16u}) {
      const double base = probe.baseline(op, width);
      printf("\n%s %u B, lane l at l*stride*%u B (baseline %.3f ms)\n  %6s %9s %7s\n", op, width, width, base, "stride",
             "measured", "model");
      std::vector<uint32_t> strides;
      const uint32_t most = 8192 / (31 * width);
      for (uint32_t s = 1; s <= std::min<uint32_t>(most, 36); ++s) strides.push_back(s);
      for (uint32_t s : {48u, 64u, 65u})
        if (s <= most) strides.push_back(s);
      for (uint32_t s : strides) {
        Offsets off(32);
        for (int l = 0; l < 32; ++l) off[l] = l * s * width;
        printf("  %6u %9.2f %7.2f\n", s, probe.time(op, width, off) / base,
               modelRatio(off, width, probe.banks, probe.bankBytes));
      }
      const Offsets same(32, 0);
      printf("  %6s %9.2f %7.2f\n", "bcast", probe.time(op, width, same) / base,
             modelRatio(same, width, probe.banks, probe.bankBytes));
    }
}

struct Case {
  std::string name;
  uint32_t width;
  Offsets offsets;
};

// Common layouts, each as written naively and with the usual fix. Each lists one simdgroup access: the byte
// offset of each of its 32 lanes.
std::vector<Case> cases() {
  std::vector<Case> all;
  // Two rows a simdgroup, 16 lanes a row, a 16-byte vector a lane: rows of P vectors (32 = 512 B, unpadded).
  for (uint32_t P : {32u, 33u, 34u}) {
    Offsets off(32);
    for (int l = 0; l < 32; ++l) off[l] = ((l / 16) * P + l % 16) * 16;
    all.push_back({"2 rows x 16 lanes, uint4, pitch " + std::to_string(P), 16, off});
  }
  // A column of a row-major 4-byte tile: lane l writes row l, so lanes are a row pitch of P words apart.
  for (uint32_t P : {16u, 17u, 20u, 32u, 33u}) {
    Offsets off(32);
    for (int l = 0; l < 32; ++l) off[l] = l * P * 4;
    all.push_back({"column of a tile, pitch " + std::to_string(P) + " words", 4, off});
  }
  // The same 32-word rows, column c XOR-swizzled by the row: word 32 l + (c ^ l).
  {
    Offsets off(32);
    for (int l = 0; l < 32; ++l) off[l] = (32 * l + (3 ^ l)) * 4;
    all.push_back({"column of a tile, pitch 32, XOR swizzle", 4, off});
  }
  // A transposed 2-byte store: 16 lanes write element d = 16 l + e of rows of 32 two-byte elements.
  {
    Offsets off(32);
    for (int l = 0; l < 32; ++l) off[l] = ((16 * (l % 16)) * 32 + l / 16) * 2;
    all.push_back({"2-byte transpose, rows 16 apart", 2, off});
  }
  return all;
}

void runCases(Probe &probe, const std::vector<Case> &list) {
  printf("%s: %u iterations; time relative to lane l at l*width, and the %u x %u B model\n", probe.device.name.UTF8String,
         probe.iters, probe.banks, probe.bankBytes);
  printf("  %-36s %5s %9s %9s %7s\n", "case", "width", "load", "store", "model");
  std::map<uint32_t, std::pair<double, double>> base;
  for (const Case &c : list) {
    probe.check(c.offsets, c.width);
    const uint32_t bytes = threadgroupBytes(*std::max_element(c.offsets.begin(), c.offsets.end()));
    const uint32_t key = c.width * 65536 + bytes;
    if (!base.count(key)) base[key] = {probe.baseline("load", c.width, bytes), probe.baseline("store", c.width, bytes)};
    printf("  %-36s %5u %9.2f %9.2f %7.2f\n", c.name.c_str(), c.width,
           probe.time("load", c.width, c.offsets) / base[key].first,
           probe.time("store", c.width, c.offsets) / base[key].second,
           modelRatio(c.offsets, c.width, probe.banks, probe.bankBytes));
  }
}

int usage() {
  fprintf(stderr,
          "usage: probe [sweep|cases] [--iters N] [--banks B] [--bank-bytes W]\n"
          "       probe pattern load|store 2|4|8|16 o0,o1,...,o31 [--iters N]\n");
  return 2;
}

}  // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    std::vector<std::string> args(argv + 1, argv + argc);
    Probe probe;
    std::vector<std::string> positional;
    for (size_t i = 0; i < args.size(); ++i) {
      if (args[i] == "--iters" && i + 1 < args.size()) probe.iters = std::stoul(args[++i]);
      else if (args[i] == "--banks" && i + 1 < args.size()) probe.banks = std::stoul(args[++i]);
      else if (args[i] == "--bank-bytes" && i + 1 < args.size()) probe.bankBytes = std::stoul(args[++i]);
      else if (args[i].starts_with("--")) return usage();
      else positional.push_back(args[i]);
    }
    const std::string mode = positional.empty() ? "sweep" : positional[0];
    if (mode == "sweep") sweep(probe);
    else if (mode == "cases") runCases(probe, cases());
    else if (mode == "pattern") {
      if (positional.size() != 4 || (positional[1] != "load" && positional[1] != "store")) return usage();
      const uint32_t width = std::stoul(positional[2]);
      if (width != 2 && width != 4 && width != 8 && width != 16) return usage();
      Offsets off;
      std::stringstream list(positional[3]);
      for (std::string item; std::getline(list, item, ',');) off.push_back(std::stoul(item));
      if (off.size() != 32) {
        fprintf(stderr, "need 32 offsets, got %zu\n", off.size());
        return 2;
      }
      probe.check(off, width);
      const double base =
          probe.baseline(positional[1], width, threadgroupBytes(*std::max_element(off.begin(), off.end())));
      printf("%s %u B: measured %.2f, %u x %u B model %.2f (baseline %.3f ms)\n", positional[1].c_str(), width,
             probe.time(positional[1], width, off) / base, probe.banks, probe.bankBytes,
             modelRatio(off, width, probe.banks, probe.bankBytes), base);
    } else return usage();
  }
  return 0;
}
