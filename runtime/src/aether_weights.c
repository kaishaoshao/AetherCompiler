#define _POSIX_C_SOURCE 200809L
#include "aether/weights.h"

#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
  char magic[8];
  uint32_t version;
  uint32_t num_tensors;
  uint64_t data_offset;
  uint64_t total_bytes;
} AetherWHeader;

typedef struct {
  char name[128];
  int32_t dtype;
  int32_t rank;
  int64_t shape[AETHER_MAX_RANK];
  uint64_t offset;
  uint64_t nbytes;
} AetherWEntry;

struct aether_weight_bundle {
  int fd;
  uint8_t *base;
  size_t file_size;
  uint32_t num_tensors;
  const AetherWEntry *entries;
};

aether_status_t aether_weights_open(const char *path, aether_weight_bundle_t **out_bundle) {
  if (!path || !out_bundle) return AETHER_ERR_INVALID_ARG;
  *out_bundle = NULL;
  int fd = open(path, O_RDONLY);
  if (fd < 0) return AETHER_ERR_IO;
  struct stat st;
  if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(AetherWHeader)) {
    close(fd);
    return AETHER_ERR_IO;
  }
  void *m = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  if (m == MAP_FAILED) {
    close(fd);
    return AETHER_ERR_IO;
  }
  const AetherWHeader *hdr = (const AetherWHeader *)m;
  if (memcmp(hdr->magic, AETHER_WEIGHTS_MAGIC, 8) != 0 || hdr->version != 1u) {
    munmap(m, (size_t)st.st_size);
    close(fd);
    return AETHER_ERR_PARSE;
  }
  size_t toc_end = sizeof(AetherWHeader) + (size_t)hdr->num_tensors * sizeof(AetherWEntry);
  if (toc_end > (size_t)st.st_size || hdr->data_offset > (uint64_t)st.st_size) {
    munmap(m, (size_t)st.st_size);
    close(fd);
    return AETHER_ERR_PARSE;
  }
  aether_weight_bundle_t *b = (aether_weight_bundle_t *)calloc(1, sizeof(aether_weight_bundle_t));
  if (!b) {
    munmap(m, (size_t)st.st_size);
    close(fd);
    return AETHER_ERR_OOM;
  }
  b->fd = fd;
  b->base = (uint8_t *)m;
  b->file_size = (size_t)st.st_size;
  b->num_tensors = hdr->num_tensors;
  b->entries = (const AetherWEntry *)(b->base + sizeof(AetherWHeader));
  *out_bundle = b;
  return AETHER_OK;
}

int32_t aether_weights_count(const aether_weight_bundle_t *bundle) {
  return bundle ? (int32_t)bundle->num_tensors : 0;
}

aether_status_t aether_weights_bind_all(aether_session_t *session,
                                        const aether_weight_bundle_t *bundle,
                                        int32_t *out_bound_count) {
  if (!session || !bundle) return AETHER_ERR_INVALID_ARG;
  int32_t bound = 0;
  for (uint32_t i = 0; i < bundle->num_tensors; ++i) {
    const AetherWEntry *e = &bundle->entries[i];
    if (e->offset + e->nbytes > (uint64_t)bundle->file_size) return AETHER_ERR_PARSE;
    aether_tensor_desc_t td;
    memset(&td, 0, sizeof(td));
    td.data = (void *)(bundle->base + e->offset);
    td.dtype = (aether_dtype_t)e->dtype;
    td.rank = e->rank;
    for (int32_t d = 0; d < e->rank && d < AETHER_MAX_RANK; ++d) td.shape[d] = e->shape[d];
    aether_status_t st = aether_session_set_weight(session, e->name, &td);
    if (st == AETHER_OK) bound++;
  }
  if (out_bound_count) *out_bound_count = bound;
  return AETHER_OK;
}

void aether_weights_close(aether_weight_bundle_t *bundle) {
  if (!bundle) return;
  if (bundle->base) munmap(bundle->base, bundle->file_size);
  if (bundle->fd >= 0) close(bundle->fd);
  free(bundle);
}
