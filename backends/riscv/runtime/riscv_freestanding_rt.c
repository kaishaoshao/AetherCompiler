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

static inline long rv_syscall6(long num, long a0, long a1, long a2, long a3, long a4, long a5) {
  register long r0 __asm__("a0") = a0;
  register long r1 __asm__("a1") = a1;
  register long r2 __asm__("a2") = a2;
  register long r3 __asm__("a3") = a3;
  register long r4 __asm__("a4") = a4;
  register long r5 __asm__("a5") = a5;
  register long r7 __asm__("a7") = num;
  __asm__ volatile("ecall"
                   : "+r"(r0)
                   : "r"(r1), "r"(r2), "r"(r3), "r"(r4), "r"(r5), "r"(r7)
                   : "memory");
  return r0;
}

void rv_exit(int code);

int rv_open_ro(const char *path) {
  long fd = rv_syscall6(56 /* SYS_openat */, -100 /* AT_FDCWD */, (long)path, 0 /* O_RDONLY */, 0, 0, 0);
  if (fd < 0) rv_exit(103);
  return (int)fd;
}

void *rv_mmap_ro(int fd, size_t len) {
  long addr = rv_syscall6(222 /* SYS_mmap */, 0, (long)len, 1 /* PROT_READ */, 2 /* MAP_PRIVATE */, (long)fd, 0);
  if (addr < 0 && addr > -4096) rv_exit(104);
  return (void *)addr;
}

void rv_munmap(void *ptr, size_t len) {
  rv_syscall6(215 /* SYS_munmap */, (long)ptr, (long)len, 0, 0, 0, 0);
}

void rv_close(int fd) {
  rv_syscall3(57 /* SYS_close */, (long)fd, 0, 0);
}

void rv_exit(int code) {
  rv_syscall3(94 /* SYS_exit_group */, (long)code, 0, 0);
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

// --- Static 32 MB Free-List Arena Allocator (64-byte aligned for RVV + live peak telemetry!) ---
#define AETHER_RV_HEAP_BYTES (384u * 1024u * 1024u)
#define AETHER_BLK_MAGIC 0xAE74E8015A5A5A5AULL

typedef struct AetherBlkHdr {
  size_t size;
  struct AetherBlkHdr *next_free;
  uint64_t magic;
  uint64_t _pad[5]; // Exact 64 bytes so payload is always 64-byte aligned
} AetherBlkHdr;

static uint8_t g_heap[AETHER_RV_HEAP_BYTES] __attribute__((aligned(64)));
static size_t g_heap_off = 0;
static AetherBlkHdr *g_free_list = NULL;
static size_t g_live_bytes = 0;
static size_t g_peak_bytes = 0;
static size_t g_total_alloc_bytes = 0;
static size_t g_alloc_count = 0;
static size_t g_free_count = 0;
static size_t g_model_live_bytes = 0;
static size_t g_model_peak_bytes = 0;
static size_t g_model_alloc_count = 0;
static size_t g_model_free_count = 0;
static int g_in_model = 0;

void aether_rv_begin_model(void) {
  g_in_model = 1;
  g_model_live_bytes = 0;
  g_model_peak_bytes = 0;
  g_model_alloc_count = 0;
  g_model_free_count = 0;
}

void aether_rv_end_model(void) {
  g_in_model = 0;
}

void *malloc(size_t size) {
  size_t req = (size + 63u) & ~(size_t)63u;
  if (req == 0) req = 64;

  // First-fit reuse from free list (enabled when MLIR buffer-deallocation emits free())
  AetherBlkHdr **pp = &g_free_list;
  while (*pp != NULL) {
    AetherBlkHdr *blk = *pp;
    if (blk->size >= req) {
      *pp = blk->next_free;
      blk->next_free = NULL;
      g_live_bytes += blk->size;
      if (g_live_bytes > g_peak_bytes) g_peak_bytes = g_live_bytes;
      g_total_alloc_bytes += blk->size;
      g_alloc_count += 1;
      if (g_in_model) {
        g_model_live_bytes += blk->size;
        if (g_model_live_bytes > g_model_peak_bytes) g_model_peak_bytes = g_model_live_bytes;
        g_model_alloc_count += 1;
      }
      return (void *)(blk + 1);
    }
    pp = &blk->next_free;
  }

  size_t total = sizeof(AetherBlkHdr) + req;
  if (g_heap_off + total > AETHER_RV_HEAP_BYTES) rv_exit(103);
  AetherBlkHdr *hdr = (AetherBlkHdr *)&g_heap[g_heap_off];
  g_heap_off += total;
  hdr->size = req;
  hdr->next_free = NULL;
  hdr->magic = AETHER_BLK_MAGIC;
  g_live_bytes += req;
  if (g_live_bytes > g_peak_bytes) g_peak_bytes = g_live_bytes;
  g_total_alloc_bytes += req;
  g_alloc_count += 1;
  if (g_in_model) {
    g_model_live_bytes += req;
    if (g_model_live_bytes > g_model_peak_bytes) g_model_peak_bytes = g_model_live_bytes;
    g_model_alloc_count += 1;
  }
  return (void *)(hdr + 1);
}

void *aligned_alloc(size_t alignment, size_t size) {
  (void)alignment;
  return malloc(size);
}

void free(void *ptr) {
  if (ptr == NULL) return;
  uintptr_t p = (uintptr_t)ptr;
  uintptr_t base = (uintptr_t)&g_heap[0];
  if (p < base + sizeof(AetherBlkHdr) || p >= base + AETHER_RV_HEAP_BYTES) return;
  AetherBlkHdr *hdr = ((AetherBlkHdr *)ptr) - 1;
  if (hdr->magic != AETHER_BLK_MAGIC) return;
  if (g_live_bytes >= hdr->size) g_live_bytes -= hdr->size;
  g_free_count += 1;
  if (g_in_model) {
    if (g_model_live_bytes >= hdr->size) g_model_live_bytes -= hdr->size;
    g_model_free_count += 1;
  }
  hdr->next_free = g_free_list;
  g_free_list = hdr;
}

static void rv_write_str(int fd, const char *s) {
  size_t n = 0;
  while (s[n] != '\0') ++n;
  if (n > 0) rv_write_exact(fd, s, n);
}

static void rv_write_u64(int fd, uint64_t v) {
  char buf[24];
  int i = 0;
  if (v == 0) {
    buf[i++] = '0';
  } else {
    char rev[24];
    int j = 0;
    while (v > 0) {
      rev[j++] = (char)('0' + (v % 10u));
      v /= 10u;
    }
    while (j > 0) buf[i++] = rev[--j];
  }
  rv_write_exact(fd, buf, (size_t)i);
}

static int g_aether_rv_threads = 1;

static void rv_emit_mem_telemetry(void) {
  rv_write_str(2, "AETHER_RV_MEM peak_bytes=");
  rv_write_u64(2, (uint64_t)g_peak_bytes);
  rv_write_str(2, " total_alloc_bytes=");
  rv_write_u64(2, (uint64_t)g_total_alloc_bytes);
  rv_write_str(2, " arena_hwm_bytes=");
  rv_write_u64(2, (uint64_t)g_heap_off);
  rv_write_str(2, " alloc_count=");
  rv_write_u64(2, (uint64_t)g_alloc_count);
  rv_write_str(2, " free_count=");
  rv_write_u64(2, (uint64_t)g_free_count);
  rv_write_str(2, " model_peak_bytes=");
  rv_write_u64(2, (uint64_t)g_model_peak_bytes);
  rv_write_str(2, " model_alloc_count=");
  rv_write_u64(2, (uint64_t)g_model_alloc_count);
  rv_write_str(2, " model_free_count=");
  rv_write_u64(2, (uint64_t)g_model_free_count);
  rv_write_str(2, " threads=");
  rv_write_u64(2, (uint64_t)g_aether_rv_threads);
  rv_write_str(2, "\n");
}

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

float logf(float x) {
  if (x <= 0.0f) return -88.0f;
  union { float f; uint32_t u; } v;
  v.f = x;
  int32_t e = (int32_t)((v.u >> 23) & 0xFFu) - 127;
  v.u = (v.u & 0x007FFFFFu) | 0x3F800000u; // mantissa in [1, 2)
  float m = v.f;
  if (m > 1.41421356f) {
    m *= 0.5f;
    e += 1;
  }
  float y = (m - 1.0f) / (m + 1.0f);
  float y2 = y * y;
  float ln_m = 2.0f * y * (1.0f + y2 * (0.33333334f + y2 * (0.20000000f + y2 * (0.14285715f + y2 * (0.11111111f + y2 * 0.09090909f)))));
  return (float)e * 0.6931471805599453f + ln_m;
}

float fabsf(float x) { return x < 0.0f ? -x : x; }

// Freestanding env parser for `AETHER_RV_THREADS=<1..4>` (zero glibc!)

int aether_rv_get_num_threads(void) {
  return g_aether_rv_threads;
}

static int rv_startswith(const char *s, const char *pfx) {
  while (*pfx) {
    if (*s++ != *pfx++) return 0;
  }
  return 1;
}

static void rv_parse_env_threads(long *init_sp) {
  if (!init_sp) return;
  long argc = init_sp[0];
  if (argc < 0 || argc > 1024) return;
  const char **envp = (const char **)(init_sp + 2 + argc);
  for (int i = 0; i < 2048 && envp[i] != (const char *)0; ++i) {
    if (rv_startswith(envp[i], "AETHER_RV_THREADS=")) {
      const char *v = envp[i] + 18;
      int n = 0;
      while (*v >= '0' && *v <= '9') {
        n = n * 10 + (*v - '0');
        ++v;
      }
      if (n >= 1 && n <= 4) g_aether_rv_threads = n;
      else if (n > 4) g_aether_rv_threads = 4;
      break;
    }
  }
}

// Entry point calls harness-generated `aether_rv_main()`
extern int aether_rv_main(void);

void aether_rv_start_c(long *init_sp) {
  rv_parse_env_threads(init_sp);
  int rc = aether_rv_main();
  rv_emit_mem_telemetry();
  rv_exit(rc);
}

__attribute__((naked)) void _start(void) {
  __asm__ volatile(
      "mv a0, sp\n"
      "tail aether_rv_start_c\n"
  );
}
