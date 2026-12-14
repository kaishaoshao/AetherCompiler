//===----------------------------------------------------------------------===//
// Freestanding RISC-V 64-bit Linux Runtime for AetherCompiler Midend
//
// Zero glibc / zero cross-gcc dependency: links directly with
// `clang-19 --target=riscv64-unknown-linux-gnu -ffreestanding -nostdlib -fuse-ld=lld-19`
// into a static RV64GC / RV64GCV Linux ELF executable runnable on QEMU or real silicon!
//===----------------------------------------------------------------------===//

#include <stddef.h>
#include <stdint.h>

// --- Raw Linux RISC-V 64-bit Syscalls ---
static inline long rv_syscall3(long num, long a0, long a1, long a2) {
  register long r0 __asm__("a0") = a0;
  register long r1 __asm__("a1") = a1;
  register long r2 __asm__("a2") = a2;
  register long r7 __asm__("a7") = num;
  __asm__ volatile("ecall" : "+r"(r0) : "r"(r1), "r"(r2), "r"(r7) : "memory");
  return r0;
}

void rv_exit(int code) {
  rv_syscall3(93 /* SYS_exit */, (long)code, 0, 0);
  __builtin_unreachable();
}

void rv_read_exact(int fd, void *buf, size_t n) {
  uint8_t *p = (uint8_t *)buf;
  size_t got = 0;
  while (got < n) {
    long r = rv_syscall3(63 /* SYS_read */, (long)fd, (long)(p + got), (long)(n - got));
    if (r <= 0) rv_exit(101);
    got += (size_t)r;
  }
}

void rv_write_exact(int fd, const void *buf, size_t n) {
  const uint8_t *p = (const uint8_t *)buf;
  size_t sent = 0;
  while (sent < n) {
    long r = rv_syscall3(64 /* SYS_write */, (long)fd, (long)(p + sent), (long)(n - sent));
    if (r <= 0) rv_exit(102);
    sent += (size_t)r;
  }
}

// --- Static 32 MB Bump Arena Allocator (64-byte aligned for RVV vector loads!) ---
#define AETHER_RV_HEAP_BYTES (32u * 1024u * 1024u)
static uint8_t g_heap[AETHER_RV_HEAP_BYTES] __attribute__((aligned(64)));
static size_t g_heap_off = 0;

void *malloc(size_t size) {
  size_t aligned = (size + 63u) & ~(size_t)63u;
  if (aligned == 0) aligned = 64;
  if (g_heap_off + aligned > AETHER_RV_HEAP_BYTES) rv_exit(103);
  void *ptr = &g_heap[g_heap_off];
  g_heap_off += aligned;
  return ptr;
}

void *aligned_alloc(size_t alignment, size_t size) {
  size_t a = alignment < 64 ? 64 : alignment;
  size_t start = (g_heap_off + (a - 1u)) & ~(a - 1u);
  if (start + size > AETHER_RV_HEAP_BYTES) rv_exit(103);
  g_heap_off = start + size;
  return &g_heap[start];
}

void free(void *ptr) { (void)ptr; }

// --- Freestanding Memory Primitives ---
void *memcpy(void *dst, const void *src, size_t n) {
  uint8_t *d = (uint8_t *)dst;
  const uint8_t *s = (const uint8_t *)src;
  for (size_t i = 0; i < n; ++i) d[i] = s[i];
  return dst;
}

void *memset(void *dst, int c, size_t n) {
  uint8_t *d = (uint8_t *)dst;
  uint8_t v = (uint8_t)c;
  for (size_t i = 0; i < n; ++i) d[i] = v;
  return dst;
}

void *memmove(void *dst, const void *src, size_t n) {
  uint8_t *d = (uint8_t *)dst;
  const uint8_t *s = (const uint8_t *)src;
  if (d < s) {
    for (size_t i = 0; i < n; ++i) d[i] = s[i];
  } else if (d > s) {
    for (size_t i = n; i > 0; --i) d[i - 1] = s[i - 1];
  }
  return dst;
}

// --- MLIR C Runner Utils: strided memrefCopy ---
typedef struct {
  int64_t rank;
  void *descriptor;
} UnrankedMemRefType;

static void copy_strided_rec(int64_t dim, int64_t rank, int64_t elemSize,
                             const int64_t *sizes, const int64_t *srcStrides,
                             const int64_t *dstStrides, const uint8_t *src,
                             uint8_t *dst) {
  if (dim == rank) {
    memcpy(dst, src, (size_t)elemSize);
    return;
  }
  int64_t n = sizes[dim];
  int64_t ss = srcStrides[dim] * elemSize;
  int64_t ds = dstStrides[dim] * elemSize;
  for (int64_t i = 0; i < n; ++i) {
    copy_strided_rec(dim + 1, rank, elemSize, sizes, srcStrides, dstStrides,
                     src + i * ss, dst + i * ds);
  }
}

void memrefCopy(int64_t elemSize, UnrankedMemRefType *src, UnrankedMemRefType *dst) {
  int64_t rank = src->rank;
  int64_t *sDesc = (int64_t *)src->descriptor;
  int64_t *dDesc = (int64_t *)dst->descriptor;
  // Layout: [allocated_ptr, aligned_ptr, offset, sizes[rank], strides[rank]]
  const uint8_t *sBase = (const uint8_t *)(uintptr_t)sDesc[1] + sDesc[2] * elemSize;
  uint8_t *dBase = (uint8_t *)(uintptr_t)dDesc[1] + dDesc[2] * elemSize;
  if (rank == 0) {
    memcpy(dBase, sBase, (size_t)elemSize);
    return;
  }
  const int64_t *sizes = &sDesc[3];
  const int64_t *sStrides = &sDesc[3 + rank];
  const int64_t *dStrides = &dDesc[3 + rank];
  copy_strided_rec(0, rank, elemSize, sizes, sStrides, dStrides, sBase, dBase);
}

// --- Accurate Single-Precision Math (Hardware fsqrt.s + Minimax expf/tanhf) ---
float sqrtf(float x) {
  float y;
  __asm__("fsqrt.s %0, %1" : "=f"(y) : "f"(x));
  return y;
}

double sqrt(double x) {
  double y;
  __asm__("fsqrt.d %0, %1" : "=f"(y) : "f"(x));
  return y;
}

float expf(float x) {
  if (x > 88.37626f) return 3.4028234e38f;
  if (x < -87.33654f) return 0.0f;
  const float inv_ln2 = 1.4426950408889634f;
  const float ln2_hi = 0.693359375f;
  const float ln2_lo = -2.12194440e-4f;
  float kf = x * inv_ln2;
  int32_t k = (int32_t)(kf >= 0.0f ? (kf + 0.5f) : (kf - 0.5f));
  float fk = (float)k;
  float r = (x - fk * ln2_hi) - fk * ln2_lo;
  // Degree-6 Taylor/minimax polynomial on [-ln2/2, ln2/2]
  float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * (0.008333334f + r * 0.001388889f)))));
  union { uint32_t u; float f; } scale;
  scale.u = (uint32_t)(k + 127) << 23;
  return p * scale.f;
}

float tanhf(float x) {
  if (x > 10.0f) return 1.0f;
  if (x < -10.0f) return -1.0f;
  float e2x = expf(2.0f * x);
  return (e2x - 1.0f) / (e2x + 1.0f);
}

float fabsf(float x) { return x < 0.0f ? -x : x; }

// Entry point calls harness-generated `aether_rv_main()`
extern int aether_rv_main(void);

void _start(void) {
  int rc = aether_rv_main();
  rv_exit(rc);
}
