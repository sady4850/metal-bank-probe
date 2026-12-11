// metal-bank-probe: measure threadgroup-memory bank conflicts on Apple GPUs.
//
// Simdgroups of a large grid repeatedly load (or store) threadgroup memory at a per-lane byte offset pattern chosen
// by the host. A pattern's GPU time over that of the contiguous pattern of the same access width (lane l at
// l * width), timed in alternation with it, is its slowdown. Next to each measurement the tool prints what a banked
// model predicts (default 32 banks of 4 bytes), so a mismatch shows the model is wrong.
//
//   probe [sweep]                   stride sweeps at 2, 4, 8 and 16 bytes, loads and stores
//   probe cases                     common layouts, naive and fixed
//   probe phases                    which lanes of a wide access share a pass
//   probe pattern load|store W SPEC one pattern: SPEC is 32 comma-separated byte offsets or an expression in l
//                                   (the lane), e.g. 'l*128' or '(l%16)*16 + (l/16)*528'
//   probe env                       the device and the settings a run uses
// Options: --iters N (2000) --reps N (9) --simdgroups N (8 a threadgroup) --mask HEX (all lanes)
//          --banks B (32) --bank-bytes W (4) --csv FILE (append rows)
//
// Build: make   (or: clang++ -std=c++20 -O2 -fobjc-arc probe.mm -framework Metal -framework Foundation -o probe)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

const char *kSource = R"METAL(
#include <metal_stdlib>
using namespace metal;
struct Params { uint iters; uint zero; uint bytes; uint mask; uint seed; uint region; uint pad[2]; uint offsets[32]; };

// Every component of a loaded value feeds the sum, so a wide load cannot be narrowed.
inline uint fold(ushort x) { return x; }
inline uint fold(uint x) { return x; }
inline uint fold(uint2 x) { return x.x + x.y; }
inline uint fold(uint4 x) { return x.x + x.y + x.z + x.w; }

// The threadgroup memory holds run-time data before any access.
inline void fill(threadgroup uchar *mem, constant Params &p, uint tid, uint threads) {
  threadgroup uint *words = reinterpret_cast<threadgroup uint *>(mem);
  for (uint i = tid; i < p.bytes / 4; i += threads) words[i] = p.seed + i * 2654435761u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Eight independent accesses an iteration, 1 KiB apart (a multiple of any plausible bank period, so all eight see
// the same pattern), at the lane's offset plus v: v is 0 at run time but depends on the previous iteration's
// values, so the compiler can neither hoist nor merge the accesses. Lanes outside p.mask do not access.
template <typename T>
inline uint loads(threadgroup uchar *mem, constant Params &p, uint lane) {
  if (!((p.mask >> lane) & 1u)) return 0;
  uint v = 0, acc = 0;
  const uint base = p.offsets[lane];
  for (uint it = 0; it < p.iters; ++it) {
    uint s = 0;
#pragma unroll
    for (uint k = 0; k < 8; ++k) s += fold(*reinterpret_cast<threadgroup T *>(mem + base + k * 1024 + v));
    acc += s;
    v = s & p.zero;
  }
  return acc;
}

// Stores of run-time values: each simdgroup in its own region (p.region bytes, a multiple of 128, so every region
// sees the same banks), so no two simdgroups write one address. The eight stores of an iteration go to the same
// addresses through eight different run-time zeros, so the compiler cannot prove them equal and drop seven. The
// checksum over the whole memory afterwards keeps them all.
template <typename T>
inline void stores(threadgroup uchar *mem, constant Params &p, uint lane, uint simdgroup) {
  if (!((p.mask >> lane) & 1u)) return;
  const uint base = p.offsets[lane] + simdgroup * p.region;
  uint v = p.zero;
  for (uint it = 0; it < p.iters; ++it) {
#pragma unroll
    for (uint k = 0; k < 8; ++k)
      *reinterpret_cast<threadgroup T *>(mem + base + ((v + k) & p.zero)) = T(p.seed + it + k);
    v += it;
  }
}

inline uint checksum(threadgroup uchar *mem, constant Params &p, uint tid, uint threads) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup const uint *words = reinterpret_cast<threadgroup const uint *>(mem);
  uint sum = 0;
  for (uint i = tid; i < p.bytes / 4; i += threads) sum += words[i];
  return sum;
}

#define KERNELS(NAME, T)                                                                                       \
  kernel void load_##NAME(device uint *out [[buffer(0)]], constant Params &p [[buffer(1)]],                  \
                          threadgroup uchar *mem [[threadgroup(0)]], uint tid [[thread_index_in_threadgroup]], \
                          uint lane [[thread_index_in_simdgroup]], uint gid [[thread_position_in_grid]],      \
                          uint threads [[threads_per_threadgroup]]) {                                        \
    fill(mem, p, tid, threads);                                                                              \
    out[gid] = loads<T>(mem, p, lane);                                                                       \
  }                                                                                                          \
  kernel void store_##NAME(device uint *out [[buffer(0)]], constant Params &p [[buffer(1)]],                 \
                           threadgroup uchar *mem [[threadgroup(0)]], uint tid [[thread_index_in_threadgroup]], \
                           uint lane [[thread_index_in_simdgroup]], uint gid [[thread_position_in_grid]],     \
                           uint threads [[threads_per_threadgroup]],                                          \
                           uint simdgroup [[simdgroup_index_in_threadgroup]]) {                              \
    fill(mem, p, tid, threads);                                                                              \
    stores<T>(mem, p, lane, simdgroup);                                                                      \
    out[gid] = checksum(mem, p, tid, threads);                                                               \
  }
KERNELS(2, ushort)
KERNELS(4, uint)
KERNELS(8, uint2)
KERNELS(16, uint4)
)METAL";

struct Params {
  uint32_t iters, zero, bytes, mask, seed, region, pad[2];
  uint32_t offsets[32];
};

using Offsets = std::vector<uint32_t>;
constexpr uint32_t kAllLanes = 0xffffffffu;
constexpr uint32_t kSpan = 7 * 1024;  // the 8 accesses' spread past a lane's offset
constexpr uint32_t kMaxBytes = 32768;
constexpr uint32_t kTotalSimdgroups = 4096;  // a grid's simdgroups, whatever their threadgroups

// ---- arguments -------------------------------------------------------------------------------------------------

uint32_t parseUnsigned(const std::string &text, const char *what) {
  uint64_t value = 0;
  const char *first = text.data(), *last = text.data() + text.size();
  int base = 10;
  if (text.size() > 2 && text[0] == '0' && (text[1] == 'x' || text[1] == 'X')) first += 2, base = 16;
  const auto [end, error] = std::from_chars(first, last, value, base);
  if (error != std::errc() || end != last || first == last || value > 0xffffffffull)
    throw std::invalid_argument(std::string("bad ") + what + ": '" + text + "'");
  return uint32_t(value);
}

// An integer expression in the lane l (or "lane"): + - * / % & | ^ << >> ( ) and unary -, decimal or 0x numbers,
// with C's precedence.
class Expression {
 public:
  explicit Expression(std::string text) : text_(std::move(text)) {}
  int64_t at(int64_t lane) {
    lane_ = lane;
    pos_ = 0;
    const int64_t value = parseOr();
    skip();
    if (pos_ != text_.size()) fail("unexpected '" + text_.substr(pos_) + "'");
    return value;
  }

 private:
  std::string text_;
  size_t pos_ = 0;
  int64_t lane_ = 0;
  [[noreturn]] void fail(const std::string &why) { throw std::invalid_argument("expression '" + text_ + "': " + why); }
  void skip() {
    while (pos_ < text_.size() && std::isspace(static_cast<unsigned char>(text_[pos_]))) ++pos_;
  }
  bool eat(const char *op) {
    skip();
    const size_t n = strlen(op);
    if (text_.compare(pos_, n, op) != 0) return false;
    pos_ += n;
    return true;
  }
  int64_t parseOr() {
    int64_t v = parseXor();
    while (eat("|")) v |= parseXor();
    return v;
  }
  int64_t parseXor() {
    int64_t v = parseAnd();
    while (eat("^")) v ^= parseAnd();
    return v;
  }
  int64_t parseAnd() {
    int64_t v = parseShift();
    while (eat("&")) v &= parseShift();
    return v;
  }
  int64_t parseShift() {
    int64_t v = parseSum();
    while (true) {
      if (eat("<<")) v <<= parseSum();
      else if (eat(">>")) v >>= parseSum();
      else return v;
    }
  }
  int64_t parseSum() {
    int64_t v = parseProduct();
    while (true) {
      if (eat("+")) v += parseProduct();
      else if (eat("-")) v -= parseProduct();
      else return v;
    }
  }
  int64_t parseProduct() {
    int64_t v = parseUnary();
    while (true) {
      if (eat("*")) v *= parseUnary();
      else if (eat("/")) v = divide(v, parseUnary(), false);
      else if (eat("%")) v = divide(v, parseUnary(), true);
      else return v;
    }
  }
  int64_t divide(int64_t a, int64_t b, bool remainder) {
    if (b == 0) fail("division by zero");
    return remainder ? a % b : a / b;
  }
  int64_t parseUnary() {
    if (eat("-")) return -parseUnary();
    if (eat("(")) {
      const int64_t v = parseOr();
      if (!eat(")")) fail("missing ')'");
      return v;
    }
    skip();
    if (text_.compare(pos_, 4, "lane") == 0) return pos_ += 4, lane_;
    if (pos_ < text_.size() && text_[pos_] == 'l') return ++pos_, lane_;
    size_t end = pos_;
    while (end < text_.size() && std::isalnum(static_cast<unsigned char>(text_[end]))) ++end;
    if (end == pos_) fail("expected a number, 'l' or '('");
    const std::string number = text_.substr(pos_, end - pos_);
    pos_ = end;
    return parseUnsigned(number, "number");
  }
};

Offsets parseOffsets(const std::string &spec) {
  Offsets off;
  if (spec.find(',') != std::string::npos) {
    std::stringstream list(spec);
    for (std::string item; std::getline(list, item, ',');) off.push_back(parseUnsigned(item, "offset"));
    if (off.size() != 32) throw std::invalid_argument("need 32 offsets, got " + std::to_string(off.size()));
    return off;
  }
  Expression e(spec);
  for (int l = 0; l < 32; ++l) {
    const int64_t v = e.at(l);
    if (v < 0 || v > 0xffffffffll) throw std::invalid_argument("offset of lane " + std::to_string(l) + " out of range");
    off.push_back(uint32_t(v));
  }
  return off;
}

// ---- the model -------------------------------------------------------------------------------------------------

struct Model {
  uint32_t banks = 32, bankBytes = 4;

  // Passes one access needs: each bank serves one distinct word a pass, and lanes on the same word share it.
  // Stores where two lanes touch one word are not modeled (nullopt): whether they merge is what the probe measures.
  std::optional<double> passes(const Offsets &offsets, uint32_t width, uint32_t mask, bool store) const {
    std::map<uint32_t, std::set<uint32_t>> perBank;
    std::map<uint32_t, int> lanesOnWord;
    for (int l = 0; l < 32; ++l) {
      if (!((mask >> l) & 1u)) continue;
      const uint32_t o = offsets[l];
      for (uint32_t w = o / bankBytes; w <= (o + width - 1) / bankBytes; ++w) {
        perBank[w % banks].insert(w);
        ++lanesOnWord[w];
      }
    }
    if (store)
      for (const auto &[word, lanes] : lanesOnWord)
        if (lanes > 1) return std::nullopt;
    size_t most = 0;
    for (const auto &[bank, words] : perBank) most = std::max(most, words.size());
    return double(most);
  }

  // The pattern's passes over the contiguous pattern's, both with all lanes.
  std::optional<double> ratio(const Offsets &offsets, uint32_t width, uint32_t mask, bool store) const {
    const auto mine = passes(offsets, width, mask, store);
    const auto base = passes(contiguous(width), width, kAllLanes, false);
    if (!mine || !base) return std::nullopt;
    return *mine / *base;
  }

  static Offsets contiguous(uint32_t width) {
    Offsets unit(32);
    for (int l = 0; l < 32; ++l) unit[l] = l * width;
    return unit;
  }
};

std::string show(std::optional<double> v) {
  if (!v) return "-";
  char buf[32];
  snprintf(buf, sizeof buf, "%.2f", *v);
  return buf;
}

// ---- the probe -------------------------------------------------------------------------------------------------

struct Settings {
  uint32_t iters = 2000, reps = 9, loadSimdgroups = 8, storeSimdgroups = 8, mask = kAllLanes;
  bool simdgroupsSet = false;
  std::string csv;
};

struct Sample {
  double ratio, low, high, ms, baseMs;
  uint32_t simdgroups;
};

// How a pattern and its reference run: threadgroup memory (16 or 32 KiB, the same for both, so occupancy matches),
// and for stores each simdgroup's region and the simdgroups a threadgroup whose regions fit.
struct Launch {
  uint32_t bytes, region, simdgroups;
};

uint32_t most(const Offsets &a, const Offsets &b) {
  return std::max(*std::max_element(a.begin(), a.end()), *std::max_element(b.begin(), b.end()));
}

struct Probe {
  id<MTLDevice> device;
  id<MTLLibrary> library;
  id<MTLCommandQueue> queue;
  id<MTLBuffer> out;
  Settings settings;
  Model model;
  std::map<std::string, id<MTLComputePipelineState>> pipelines;
  FILE *csv = nullptr;

  Probe(const Settings &s, const Model &m) : settings(s), model(m) {
    device = MTLCreateSystemDefaultDevice();
    if (!device) throw std::runtime_error("no Metal device");
    NSError *error = nil;
    library = [device newLibraryWithSource:@(kSource) options:[MTLCompileOptions new] error:&error];
    if (!library) throw std::runtime_error(std::string("compile: ") + error.localizedDescription.UTF8String);
    queue = [device newCommandQueue];
    out = [device newBufferWithLength:size_t(kTotalSimdgroups) * 32 * 4 options:MTLResourceStorageModeShared];
    if (device.maxThreadgroupMemoryLength < kMaxBytes)
      fprintf(stderr, "note: this device allows %lu B of threadgroup memory; patterns past it are refused\n",
              (unsigned long)device.maxThreadgroupMemoryLength);
    if (!settings.csv.empty()) {
      csv = fopen(settings.csv.c_str(), "a");
      if (!csv) throw std::runtime_error("cannot open " + settings.csv);
    }
  }
  ~Probe() {
    if (csv) fclose(csv);
  }

  Launch launch(const std::string &op, uint32_t width, const Offsets &a, const Offsets &b) const {
    const uint32_t top = most(a, b);
    if (op == "load") return {top + kSpan + 16 <= 16384 ? 16384 : kMaxBytes, 0, settings.loadSimdgroups};
    const uint32_t region = (top + width + 127) / 128 * 128;
    uint32_t sg = settings.storeSimdgroups;
    while (sg > 1 && region * sg > kMaxBytes) sg /= 2;
    return {region * sg <= 16384 ? 16384 : kMaxBytes, region, sg};
  }

  id<MTLComputePipelineState> pipeline(const std::string &op, uint32_t width) {
    const std::string name = op + "_" + std::to_string(width);
    if (auto it = pipelines.find(name); it != pipelines.end()) return it->second;
    NSError *error = nil;
    id<MTLFunction> f = [library newFunctionWithName:@(name.c_str())];
    id<MTLComputePipelineState> ps = f ? [device newComputePipelineStateWithFunction:f error:&error] : nil;
    if (!ps)
      throw std::runtime_error("pipeline " + name + ": " + (error ? error.localizedDescription.UTF8String : "missing"));
    if (ps.maxTotalThreadsPerThreadgroup < 32 * std::max(settings.loadSimdgroups, settings.storeSimdgroups))
      throw std::runtime_error("pipeline " + name + " takes at most " +
                               std::to_string(ps.maxTotalThreadsPerThreadgroup) + " threads a threadgroup");
    return pipelines[name] = ps;
  }

  void check(const std::string &op, const Offsets &offsets, uint32_t width) const {
    const uint32_t span = op == "load" ? kSpan : 0;
    for (uint32_t o : offsets)
      if (o % width || uint64_t(o) + span + width > kMaxBytes)
        throw std::invalid_argument("offset " + std::to_string(o) + ": must be a multiple of " + std::to_string(width) +
                                    " and at most " + std::to_string(kMaxBytes - span - width) + " for a " + op);
    if (device.maxThreadgroupMemoryLength < launch(op, width, offsets, offsets).bytes)
      throw std::invalid_argument("pattern needs more threadgroup memory than the device allows");
  }

  // GPU ms of one command of the pattern.
  double once(const std::string &op, uint32_t width, const Offsets &offsets, uint32_t mask, const Launch &how) {
    const uint32_t bytes = how.bytes, sg = how.simdgroups;
    Params p{settings.iters, 0, bytes, mask, 0x9e3779b9u, how.region, {}, {}};
    for (int l = 0; l < 32; ++l) p.offsets[l] = offsets[l];
    id<MTLComputePipelineState> ps = pipeline(op, width);
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:out offset:0 atIndex:0];
    [enc setBytes:&p length:sizeof(p) atIndex:1];
    [enc setThreadgroupMemoryLength:bytes atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(kTotalSimdgroups / sg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * sg, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted || cb.GPUEndTime <= cb.GPUStartTime)
      throw std::runtime_error("command failed" +
                               (cb.error ? std::string(": ") + cb.error.localizedDescription.UTF8String : ""));
    return (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
  }

  // Bring the GPU clocks up: the contiguous pattern for at least half a second.
  void warm(const std::string &op, uint32_t width) {
    const Offsets unit = Model::contiguous(width);
    NSDate *start = [NSDate date];
    const Launch how = launch(op, width, unit, unit);
    while ([[NSDate date] timeIntervalSinceDate:start] < 0.5) once(op, width, unit, kAllLanes, how);
  }

  // The pattern against a reference (default: the contiguous pattern, all lanes), alternated in each of `reps`
  // rounds in alternating order, both at the larger of their threadgroup memory sizes: the median of the rounds'
  // ratios, their least and most, and the median ms of each.
  Sample paired(const std::string &op, uint32_t width, const Offsets &offsets, uint32_t mask,
                const Offsets *reference = nullptr, uint32_t referenceMask = kAllLanes) {
    check(op, offsets, width);
    const Offsets unit = Model::contiguous(width);
    const Offsets &ref = reference ? *reference : unit;
    const Launch how = launch(op, width, offsets, ref);
    std::vector<double> ratios, ms, base;
    for (uint32_t r = 0; r < settings.reps; ++r) {
      double b, t;
      if (r % 2) {
        t = once(op, width, offsets, mask, how);
        b = once(op, width, ref, referenceMask, how);
      } else {
        b = once(op, width, ref, referenceMask, how);
        t = once(op, width, offsets, mask, how);
      }
      ratios.push_back(t / b);
      ms.push_back(t);
      base.push_back(b);
    }
    const auto median = [](std::vector<double> v) {
      std::sort(v.begin(), v.end());
      return v[v.size() / 2];
    };
    return {median(ratios), *std::min_element(ratios.begin(), ratios.end()),
            *std::max_element(ratios.begin(), ratios.end()), median(ms), median(base), how.simdgroups};
  }

  void row(const std::string &mode, const std::string &op, uint32_t width, const std::string &label, const Sample &s,
           std::optional<double> predicted) {
    if (!csv) return;
    fprintf(csv, "%s,%s,%s,%u,\"%s\",%.4f,%.4f,%.4f,%.4f,%.4f,%s,%u,%u,%u\n", device.name.UTF8String, mode.c_str(),
            op.c_str(), width, label.c_str(), s.ratio, s.low, s.high, s.ms, s.baseMs, show(predicted).c_str(),
            settings.iters, settings.reps, s.simdgroups);
  }

  void header() const {
    printf("%s: %u simdgroups a grid, loads %u and stores up to %u a threadgroup (each store simdgroup in its own "
           "region), %u iterations x 8 accesses a lane, %u paired rounds\n",
           device.name.UTF8String, kTotalSimdgroups, settings.loadSimdgroups, settings.storeSimdgroups,
           settings.iters, settings.reps);
    printf("slowdown: the pattern's GPU time over the contiguous pattern's (median of the rounds, least-most); "
           "model: the %u x %u B model's passes over the contiguous pattern's\n",
           model.banks, model.bankBytes);
  }
};

// ---- modes -----------------------------------------------------------------------------------------------------

Offsets strided(uint32_t stride, uint32_t width) {
  Offsets off(32);
  for (uint32_t l = 0; l < 32; ++l) off[l] = l * stride * width;
  return off;
}

void sweep(Probe &probe) {
  probe.header();
  std::mt19937 shuffle(42);
  for (const char *op : {"load", "store"})
    for (uint32_t width : {2u, 4u, 8u, 16u}) {
      const bool store = std::string(op) == "store";
      probe.warm(op, width);
      std::vector<uint32_t> strides;
      const uint32_t most = (kMaxBytes - kSpan - width) / (31 * width);
      for (uint32_t s = 1; s <= std::min<uint32_t>(most, 36); ++s) strides.push_back(s);
      for (uint32_t s : {48u, 64u, 65u, 128u, 129u})
        if (s <= most) strides.push_back(s);
      // Measured in a shuffled order, so drift does not follow the stride.
      std::vector<uint32_t> order = strides;
      std::shuffle(order.begin(), order.end(), shuffle);
      std::map<uint32_t, Sample> samples;
      for (uint32_t s : order) samples[s] = probe.paired(op, width, strided(s, width), kAllLanes);
      printf("\n%s %u B, lane l at l*stride*%u B\n  %6s %9s %15s %9s %9s %7s\n", op, width, width, "stride", "slowdown",
             "least-most", "ms", "base ms", "model");
      for (uint32_t s : strides) {
        const auto predicted = probe.model.ratio(strided(s, width), width, kAllLanes, store);
        const Sample &x = samples[s];
        printf("  %6u %9.2f %7.2f-%-7.2f %9.3f %9.3f %7s\n", s, x.ratio, x.low, x.high, x.ms, x.baseMs,
               show(predicted).c_str());
        probe.row("sweep", op, width, "stride " + std::to_string(s), x, predicted);
      }
      const Offsets same(32, 0);
      const Sample x = probe.paired(op, width, same, kAllLanes);
      const auto predicted = probe.model.ratio(same, width, kAllLanes, store);
      printf("  %6s %9.2f %7.2f-%-7.2f %9.3f %9.3f %7s\n", "bcast", x.ratio, x.low, x.high, x.ms, x.baseMs,
             show(predicted).c_str());
      probe.row("sweep", op, width, "one address", x, predicted);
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
  const auto lanes = [](auto f) {
    Offsets off(32);
    for (uint32_t l = 0; l < 32; ++l) off[l] = f(l);
    return off;
  };
  // Two rows a simdgroup, 16 lanes a row, each lane every other 16-byte vector of its row (the first of a pair):
  // rows of P vectors (32 = 512 B, unpadded).
  for (uint32_t P : {32u, 33u, 34u})
    all.push_back({"2 rows x 16 lanes, every other uint4, pitch " + std::to_string(P), 16,
                   lanes([&](uint32_t l) { return ((l / 16) * P + 2 * (l % 16)) * 16; })});
  // A column of a row-major 4-byte tile: lane l takes row l, so lanes are a row pitch of P words apart.
  for (uint32_t P : {16u, 17u, 20u, 32u, 33u})
    all.push_back({"column of a tile, pitch " + std::to_string(P) + " words", 4,
                   lanes([&](uint32_t l) { return l * P * 4; })});
  // The same 32-word rows, column c XOR-swizzled by the row: word 32 l + (c ^ l).
  all.push_back({"column of a tile, pitch 32, XOR swizzle", 4, lanes([](uint32_t l) { return (32 * l + (3 ^ l)) * 4; })});
  // A transposed 2-byte store: lanes write element 16 (l % 16) of rows of 32 two-byte elements, two rows a pair.
  all.push_back({"2-byte transpose, rows 16 apart", 2,
                 lanes([](uint32_t l) { return ((16 * (l % 16)) * 32 + l / 16) * 2; })});
  // Its usual fix: the row's 8-element chunks XOR-swizzled by (row >> 4) & 7.
  all.push_back({"2-byte transpose, XOR swizzle", 2, lanes([](uint32_t l) {
                   const uint32_t row = 16 * (l % 16), t = l / 16;
                   return (8 * ((4 * row + (t >> 3)) ^ ((row >> 4) & 7)) + (t & 7)) * 2;
                 })});
  return all;
}

void runCases(Probe &probe) {
  probe.header();
  printf("  %-40s %5s %9s %15s %9s %15s %7s %7s\n", "case", "width", "load", "least-most", "store", "least-most",
         "model L", "model S");
  for (uint32_t width : {2u, 4u, 16u}) probe.warm("load", width), probe.warm("store", width);
  for (const Case &c : cases()) {
    const Sample l = probe.paired("load", c.width, c.offsets, kAllLanes);
    const Sample s = probe.paired("store", c.width, c.offsets, kAllLanes);
    const auto ml = probe.model.ratio(c.offsets, c.width, kAllLanes, false);
    const auto ms = probe.model.ratio(c.offsets, c.width, kAllLanes, true);
    printf("  %-40s %5u %9.2f %7.2f-%-7.2f %9.2f %7.2f-%-7.2f %7s %7s\n", c.name.c_str(), c.width, l.ratio, l.low,
           l.high, s.ratio, s.low, s.high, show(ml).c_str(), show(ms).c_str());
    probe.row("cases", "load", c.width, c.name, l, ml);
    probe.row("cases", "store", c.width, c.name, s, ms);
  }
}

// Which lanes of an access share a pass: with only lanes 0 and k active, lane k at an address in lane 0's banks
// (128 B on) against one in other banks (`width` B on). If lanes 0 and k are served in one pass, the conflict costs
// a second pass (slowdown near 2 if the access is bound by its passes); if they are served in different passes
// anyway, it costs nothing (near 1).
void phases(Probe &probe) {
  probe.header();
  printf("lanes 0 and k active; lane k at 128 B (lane 0's banks) against lane k at `width` B (other banks)\n");
  for (const char *op : {"load", "store"})
    for (uint32_t width : {4u, 8u, 16u}) {
      probe.warm(op, width);
      printf("\n%s %u B\n  %4s %9s %15s\n", op, width, "k", "slowdown", "least-most");
      for (uint32_t k : {1u, 2u, 3u, 4u, 7u, 8u, 12u, 15u, 16u, 24u, 31u}) {
        Offsets conflict(32, 0), apart(32, 0);
        conflict[k] = 128;
        apart[k] = width;
        const uint32_t mask = 1u | (1u << k);
        const Sample x = probe.paired(op, width, conflict, mask, &apart, mask);
        printf("  %4u %9.2f %7.2f-%-7.2f\n", k, x.ratio, x.low, x.high);
        probe.row("phases", op, width, "lanes 0," + std::to_string(k), x, std::nullopt);
      }
    }
}

void env(Probe &probe) {
  id<MTLDevice> d = probe.device;
  printf("device: %s\n", d.name.UTF8String);
  printf("families:");
  const std::pair<MTLGPUFamily, const char *> families[] = {
      {MTLGPUFamilyApple6, "Apple6"}, {MTLGPUFamilyApple7, "Apple7"}, {MTLGPUFamilyApple8, "Apple8"},
      {MTLGPUFamilyApple9, "Apple9"}};
  for (const auto &[family, name] : families)
    if ([d supportsFamily:family]) printf(" %s", name);
  printf("\nmax threadgroup memory: %lu B\n", (unsigned long)d.maxThreadgroupMemoryLength);
  printf("os: %s\n", NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String);
  const char *thermal[] = {"nominal", "fair", "serious", "critical"};
  printf("thermal state: %s\n", thermal[std::min<long>(3, long(NSProcessInfo.processInfo.thermalState))]);
  printf("low power mode: %s\n", NSProcessInfo.processInfo.lowPowerModeEnabled ? "on" : "off");
  printf("simd width: %lu\n", (unsigned long)probe.pipeline("load", 16).threadExecutionWidth);
  printf("settings: iters %u, reps %u, loads %u and stores %u simdgroups a threadgroup, %u a grid, model %u x %u B\n",
         probe.settings.iters, probe.settings.reps, probe.settings.loadSimdgroups, probe.settings.storeSimdgroups,
         kTotalSimdgroups, probe.model.banks, probe.model.bankBytes);
}

int usage() {
  fprintf(stderr,
          "usage: probe [sweep|cases|phases|env] [options]\n"
          "       probe pattern load|store 2|4|8|16 SPEC [options]   SPEC: 32 comma-separated byte offsets, or an\n"
          "                                                          expression in l such as 'l*128'\n"
          "options: --iters N --reps N --simdgroups N --mask HEX --banks B --bank-bytes W --csv FILE\n");
  return 2;
}

}  // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      Settings settings;
      Model model;
      std::vector<std::string> positional;
      const std::vector<std::string> args(argv + 1, argv + argc);
      for (size_t i = 0; i < args.size(); ++i) {
        const std::string &a = args[i];
        const auto value = [&](const char *what) {
          if (i + 1 >= args.size()) throw std::invalid_argument(std::string(what) + " needs a value");
          return args[++i];
        };
        if (a == "--iters") settings.iters = parseUnsigned(value("--iters"), "--iters");
        else if (a == "--reps") settings.reps = parseUnsigned(value("--reps"), "--reps");
        else if (a == "--simdgroups") {
          settings.loadSimdgroups = settings.storeSimdgroups = parseUnsigned(value("--simdgroups"), "--simdgroups");
          settings.simdgroupsSet = true;
        } else if (a == "--mask") settings.mask = parseUnsigned(value("--mask"), "--mask");
        else if (a == "--banks") model.banks = parseUnsigned(value("--banks"), "--banks");
        else if (a == "--bank-bytes") model.bankBytes = parseUnsigned(value("--bank-bytes"), "--bank-bytes");
        else if (a == "--csv") settings.csv = value("--csv");
        else if (a.rfind("--", 0) == 0) return usage();
        else positional.push_back(a);
      }
      if (settings.iters < 1 || settings.iters > 10000000) throw std::invalid_argument("--iters: 1 to 10^7");
      if (settings.reps < 3 || settings.reps > 1001) throw std::invalid_argument("--reps: 3 to 1001");
      for (uint32_t sg : {settings.loadSimdgroups, settings.storeSimdgroups})
        if (sg < 1 || sg > 32 || kTotalSimdgroups % sg) throw std::invalid_argument("--simdgroups: 1, 2, 4, 8, 16 or 32");
      if (settings.mask == 0) throw std::invalid_argument("--mask: at least one lane");
      if (model.banks < 1 || model.bankBytes < 1) throw std::invalid_argument("--banks and --bank-bytes: at least 1");

      const std::string mode = positional.empty() ? "sweep" : positional[0];
      if (mode == "pattern" && positional.size() != 4) return usage();
      if (mode != "pattern" && positional.size() > 1) return usage();
      Probe probe(settings, model);
      if (mode == "sweep") sweep(probe);
      else if (mode == "cases") runCases(probe);
      else if (mode == "phases") phases(probe);
      else if (mode == "env") env(probe);
      else if (mode == "pattern") {
        const std::string &op = positional[1];
        if (op != "load" && op != "store") return usage();
        const uint32_t width = parseUnsigned(positional[2], "width");
        if (width != 2 && width != 4 && width != 8 && width != 16) return usage();
        const Offsets off = parseOffsets(positional[3]);
        probe.warm(op, width);
        const Sample x = probe.paired(op, width, off, settings.mask);
        const auto predicted = model.ratio(off, width, settings.mask, op == "store");
        printf("%s %u B: slowdown %.2f (%.2f-%.2f), %.3f ms against %.3f ms; %u x %u B model %s\n", op.c_str(), width,
               x.ratio, x.low, x.high, x.ms, x.baseMs, model.banks, model.bankBytes, show(predicted).c_str());
        probe.row("pattern", op, width, positional[3], x, predicted);
      } else return usage();
    } catch (const std::exception &e) {
      fprintf(stderr, "probe: %s\n", e.what());
      return 1;
    }
  }
  return 0;
}
