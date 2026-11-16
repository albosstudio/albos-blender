/* SPDX-FileCopyrightText: 2017 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup draw
 *
 * \brief Volume API for render engines
 */

#include <cstring>

#include "MEM_guardedalloc.h"

#include "BLI_array.hh"
#include "BLI_listbase.h"
#include "BLI_math_vector.h"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"
#include "BLI_math_matrix.hh"
#include "BLI_string.h"
#include "BLI_utildefines.h"

#include "DNA_scene_types.h"
#include "DNA_volume_types.h"

#include "BKE_global.hh"
#include "BKE_volume.hh"
#include "BKE_volume_grid_fwd.hh"
#include "BKE_volume_render.hh"

#include "GPU_attribute_convert.hh"
#include "GPU_batch.hh"
#include "GPU_capabilities.hh"
#include "GPU_texture.hh"

#include "DRW_render.hh"

#include "draw_cache.hh"      /* own include */
#include "draw_cache_impl.hh" /* own include */

namespace blender::draw {

static void volume_batch_cache_clear(Volume *volume);

/* ---------------------------------------------------------------------- */
/* Volume gpu::Batch Cache */

struct VolumeBatchCache {
  /* 3D textures */
  ListBaseT<DRWVolumeGrid> grids;

  /* Wireframe */
  struct {
    gpu::VertBuf *pos_nor_in_order;
    gpu::Batch *batch;
  } face_wire;

  /* Surface for selection */
  gpu::Batch *selection_surface;

  /* settings to determine if cache is invalid */
  bool is_dirty;
};

/* gpu::Batch cache management. */

static bool volume_batch_cache_valid(Volume *volume)
{
  VolumeBatchCache *cache = volume->batch_cache;
  return (cache && cache->is_dirty == false);
}

static void volume_batch_cache_init(Volume *volume)
{
  VolumeBatchCache *cache = volume->batch_cache;

  if (!cache) {
    volume->batch_cache = cache = MEM_new_zeroed<VolumeBatchCache>(__func__);
  }
  else {
    memset(cache, 0, sizeof(*cache));
  }

  cache->is_dirty = false;
}

void DRW_volume_batch_cache_validate(Volume *volume)
{
  if (!volume_batch_cache_valid(volume)) {
    volume_batch_cache_clear(volume);
    volume_batch_cache_init(volume);
  }
}

static VolumeBatchCache *volume_batch_cache_get(Volume *volume)
{
  DRW_volume_batch_cache_validate(volume);
  return volume->batch_cache;
}

void DRW_volume_batch_cache_dirty_tag(Volume *volume, int mode)
{
  VolumeBatchCache *cache = volume->batch_cache;
  if (cache == nullptr) {
    return;
  }
  switch (mode) {
    case BKE_VOLUME_BATCH_DIRTY_ALL:
      cache->is_dirty = true;
      break;
    default:
      BLI_assert(0);
  }
}

static void volume_batch_cache_clear(Volume *volume)
{
  VolumeBatchCache *cache = volume->batch_cache;
  if (!cache) {
    return;
  }

  for (DRWVolumeGrid &grid : cache->grids) {
    MEM_SAFE_DELETE(grid.name);
    GPU_TEXTURE_FREE_SAFE(grid.texture);
    MEM_SAFE_DELETE(grid.densities);
    GPU_TEXTURE_FREE_SAFE(grid.shadow_texture);
  }
  cache->grids.free_no_destruct();

  GPU_VERTBUF_DISCARD_SAFE(cache->face_wire.pos_nor_in_order);
  GPU_BATCH_DISCARD_SAFE(cache->face_wire.batch);
  GPU_BATCH_DISCARD_SAFE(cache->selection_surface);
}

void DRW_volume_batch_cache_free(Volume *volume)
{
  volume_batch_cache_clear(volume);
  MEM_SAFE_DELETE(volume->batch_cache);
}
struct VolumeWireframeUserData {
  Volume *volume;
  Scene *scene;
};

static void drw_volume_wireframe_cb(
    void *userdata, const float (*verts)[3], const int (*edges)[2], int totvert, int totedge)
{
  VolumeWireframeUserData *data = static_cast<VolumeWireframeUserData *>(userdata);
  Scene *scene = data->scene;
  Volume *volume = data->volume;
  VolumeBatchCache *cache = volume->batch_cache;
  const bool do_hq_normals = (scene->r.perf_flag & SCE_PERF_HQ_NORMALS) != 0 ||
                             GPU_use_hq_normals_workaround();

  /* Create vertex buffer. */
  static struct {
    uint pos_id, nor_id;
    uint pos_hq_id, nor_hq_id;
  } attr_id;

  static const GPUVertFormat format = [&]() {
    GPUVertFormat format{};
    attr_id.pos_id = GPU_vertformat_attr_add(&format, "pos", gpu::VertAttrType::SFLOAT_32_32_32);
    attr_id.nor_id = GPU_vertformat_attr_add(&format, "nor", gpu::VertAttrType::SNORM_10_10_10_2);
    return format;
  }();

  static const GPUVertFormat format_hq = [&]() {
    GPUVertFormat format{};
    attr_id.pos_hq_id = GPU_vertformat_attr_add(
        &format, "pos", gpu::VertAttrType::SFLOAT_32_32_32);
    attr_id.nor_hq_id = GPU_vertformat_attr_add(
        &format, "nor", gpu::VertAttrType::SNORM_16_16_16_16);
    return format;
  }();

  uint pos_id = do_hq_normals ? attr_id.pos_hq_id : attr_id.pos_id;
  uint nor_id = do_hq_normals ? attr_id.nor_hq_id : attr_id.nor_id;

  cache->face_wire.pos_nor_in_order = GPU_vertbuf_create_with_format(do_hq_normals ? format_hq :
                                                                                     format);
  GPU_vertbuf_data_alloc(*cache->face_wire.pos_nor_in_order, totvert);
  GPU_vertbuf_attr_fill(cache->face_wire.pos_nor_in_order, pos_id, verts);
  const float3 normal(1.0f, 0.0f, 0.0f);
  if (do_hq_normals) {
    const gpu::PackedNormal packed_normal = gpu::convert_normal<gpu::PackedNormal>(normal);
    GPU_vertbuf_attr_fill_stride(cache->face_wire.pos_nor_in_order, nor_id, 0, &packed_normal);
  }
  else {
    const short4 packed_normal = gpu::convert_normal<short4>(normal);
    GPU_vertbuf_attr_fill_stride(cache->face_wire.pos_nor_in_order, nor_id, 0, &packed_normal);
  }

  /* Create wiredata. */
  gpu::VertBuf *vbo_wiredata = GPU_vertbuf_calloc();
  DRW_vertbuf_create_wiredata(vbo_wiredata, totvert);

  if (volume->display.wireframe_type == VOLUME_WIREFRAME_POINTS) {
    /* Create batch. */
    cache->face_wire.batch = GPU_batch_create(
        GPU_PRIM_POINTS, cache->face_wire.pos_nor_in_order, nullptr);
  }
  else {
    /* Create edge index buffer. */
    GPUIndexBufBuilder elb;
    GPU_indexbuf_init(&elb, GPU_PRIM_LINES, totedge, totvert);
    for (int i = 0; i < totedge; i++) {
      GPU_indexbuf_add_line_verts(&elb, edges[i][0], edges[i][1]);
    }
    gpu::IndexBuf *ibo = GPU_indexbuf_build(&elb);

    /* Create batch. */
    cache->face_wire.batch = GPU_batch_create_ex(
        GPU_PRIM_LINES, cache->face_wire.pos_nor_in_order, ibo, GPU_BATCH_OWNS_INDEX);
  }

  GPU_batch_vertbuf_add(cache->face_wire.batch, vbo_wiredata, true);
}

gpu::Batch *DRW_volume_batch_cache_get_wireframes_face(Volume *volume)
{
  if (volume->display.wireframe_type == VOLUME_WIREFRAME_NONE) {
    return nullptr;
  }

  VolumeBatchCache *cache = volume_batch_cache_get(volume);

  if (cache->face_wire.batch == nullptr) {
    const bke::VolumeGridData *volume_grid = BKE_volume_grid_active_get_for_read(volume);
    if (volume_grid == nullptr) {
      return nullptr;
    }

    /* Create wireframe from OpenVDB tree. */
    const DRWContext *draw_ctx = DRW_context_get();
    VolumeWireframeUserData userdata;
    userdata.volume = volume;
    userdata.scene = draw_ctx->scene;
    BKE_volume_grid_wireframe(volume, volume_grid, drw_volume_wireframe_cb, &userdata);
  }

  return cache->face_wire.batch;
}

static void drw_volume_selection_surface_cb(
    void *userdata, float (*verts)[3], int (*tris)[3], int totvert, int tottris)
{
  Volume *volume = static_cast<Volume *>(userdata);
  VolumeBatchCache *cache = volume->batch_cache;

  static uint pos_id;
  static const GPUVertFormat format = [&]() {
    GPUVertFormat format{};
    pos_id = GPU_vertformat_attr_add(&format, "pos", gpu::VertAttrType::SFLOAT_32_32_32);
    return format;
  }();

  /* Create vertex buffer. */
  gpu::VertBuf *vbo_surface = GPU_vertbuf_create_with_format(format);
  GPU_vertbuf_data_alloc(*vbo_surface, totvert);
  GPU_vertbuf_attr_fill(vbo_surface, pos_id, verts);

  /* Create index buffer. */
  GPUIndexBufBuilder elb;
  GPU_indexbuf_init(&elb, GPU_PRIM_TRIS, tottris, totvert);
  for (int i = 0; i < tottris; i++) {
    GPU_indexbuf_add_tri_verts(&elb, UNPACK3(tris[i]));
  }
  gpu::IndexBuf *ibo_surface = GPU_indexbuf_build(&elb);

  cache->selection_surface = GPU_batch_create_ex(
      GPU_PRIM_TRIS, vbo_surface, ibo_surface, GPU_BATCH_OWNS_VBO | GPU_BATCH_OWNS_INDEX);
}

gpu::Batch *DRW_volume_batch_cache_get_selection_surface(Volume *volume)
{
  VolumeBatchCache *cache = volume_batch_cache_get(volume);
  if (cache->selection_surface == nullptr) {
    const bke::VolumeGridData *volume_grid = BKE_volume_grid_active_get_for_read(volume);
    if (volume_grid == nullptr) {
      return nullptr;
    }
    BKE_volume_grid_selection_surface(
        volume, volume_grid, drw_volume_selection_surface_cb, volume);
  }
  return cache->selection_surface;
}

static DRWVolumeGrid *volume_grid_cache_get(const Volume *volume,
                                            const bke::VolumeGridData *grid,
                                            VolumeBatchCache *cache)
{
  const std::string name = bke::volume_grid::get_name(*grid);

  /* Return cached grid. */
  for (DRWVolumeGrid &cache_grid : cache->grids) {
    if (cache_grid.name == name) {
      return &cache_grid;
    }
  }

  /* Allocate new grid. */
  DRWVolumeGrid *cache_grid = MEM_new_zeroed<DRWVolumeGrid>(__func__);
  cache_grid->name = BLI_strdup(name.c_str());
  BLI_addtail(&cache->grids, cache_grid);

  /* TODO: can we load this earlier, avoid accessing the global and take
   * advantage of dependency graph multi-threading? */
  BKE_volume_load(volume, G.main);

  /* Test if we support textures with the number of channels. */
  size_t channels = bke::volume_grid::get_channels_num(bke::volume_grid::get_type(*grid));
  if (!ELEM(channels, 1, 3)) {
    return cache_grid;
  }

  DenseFloatVolumeGrid dense_grid;
  if (BKE_volume_grid_dense_floats(volume, grid, &dense_grid)) {
    cache_grid->texture_to_object = float4x4(dense_grid.texture_to_object);
    cache_grid->object_to_texture = math::invert(cache_grid->texture_to_object);

    /* Create GPU texture. */
    gpu::TextureFormat format = (channels == 3) ? gpu::TextureFormat::SFLOAT_16_16_16 :
                                                  gpu::TextureFormat::SFLOAT_16;
    cache_grid->texture = GPU_texture_create_3d("volume_grid",
                                                UNPACK3(dense_grid.resolution),
                                                1,
                                                format,
                                                GPU_TEXTURE_USAGE_SHADER_READ,
                                                dense_grid.voxels);
    /* The texture can be null if the resolution along one axis is larger than
     * GL_MAX_3D_TEXTURE_SIZE. */
    if (cache_grid->texture != nullptr) {
      GPU_texture_swizzle_set(cache_grid->texture, (channels == 3) ? "rgb1" : "rrr1");
      GPU_texture_extend_mode(cache_grid->texture, GPU_SAMPLER_EXTEND_MODE_CLAMP_TO_BORDER);
      if (channels == 1) {
        /* Albos build: keep the densities for viewport volume lighting. */
        const size_t n = size_t(dense_grid.resolution[0]) * dense_grid.resolution[1] *
                         dense_grid.resolution[2];
        cache_grid->densities = MEM_new_array_uninitialized<float>(n, __func__);
        memcpy(cache_grid->densities, dense_grid.voxels, n * sizeof(float));
        copy_v3_v3_int(cache_grid->resolution, dense_grid.resolution);
      }
      BKE_volume_dense_float_grid_clear(&dense_grid);
    }
    else {
      MEM_delete(dense_grid.voxels);
      printf("Error: Could not allocate 3D texture for volume.\n");
    }
  }

  return cache_grid;
}

DRWVolumeGrid *DRW_volume_batch_cache_get_grid(Volume *volume,
                                               const bke::VolumeGridData *volume_grid)
{
  VolumeBatchCache *cache = volume_batch_cache_get(volume);
  DRWVolumeGrid *grid = volume_grid_cache_get(volume, volume_grid, cache);
  return (grid->texture != nullptr) ? grid : nullptr;
}

/* Albos build: light transmittance for one directional light, swept slice by slice away from
 * the light. Each voxel takes the transmittance of the point one slice closer to the light and
 * dims it by the density in between, so the cost is one lookup per voxel. */
static void volume_shadow_sweep(const float *rho,
                                const int3 res,
                                const float3 dir,
                                const float extinction,
                                MutableSpan<float> T)
{
  int a = 0;
  for (int k = 1; k < 3; k++) {
    if (fabsf(dir[k]) > fabsf(dir[a])) {
      a = k;
    }
  }
  const int b = (a + 1) % 3, c = (a + 2) % 3;
  /* Step to the neighbouring slice towards the light. */
  const float3 step = dir / fabsf(dir[a]);
  const float step_len = math::length(step);
  const int sign = dir[a] > 0.0f ? 1 : -1;
  const int64_t stride[3] = {1, res.x, int64_t(res.x) * res.y};

  auto index = [&](const int ia, const int ib, const int ic) {
    return ia * stride[a] + ib * stride[b] + ic * stride[c];
  };
  /* Bilinear lookup of field f within slice ia; outside the grid there's no smoke. */
  auto lookup = [&](const float *f, const int ia, const float fb, const float fc, const float outside) {
    const int b0 = int(floorf(fb)), c0 = int(floorf(fc));
    const float tb = fb - b0, tc = fc - c0;
    float v = 0.0f;
    for (int k = 0; k < 4; k++) {
      const int ib = b0 + (k & 1), ic = c0 + (k >> 1);
      const float w = ((k & 1) ? tb : 1.0f - tb) * ((k >> 1) ? tc : 1.0f - tc);
      const bool in = ib >= 0 && ib < res[b] && ic >= 0 && ic < res[c];
      v += w * (in ? f[index(ia, ib, ic)] : outside);
    }
    return v;
  };

  const int first = sign > 0 ? res[a] - 1 : 0;
  for (int n = 0; n < res[a]; n++) {
    const int ia = first - sign * n;
    const int up = ia + sign;
    threading::parallel_for(IndexRange(res[c]), 8, [&](const IndexRange range) {
      for (const int ic : range) {
        for (int ib = 0; ib < res[b]; ib++) {
          const int64_t i = index(ia, ib, ic);
          if (up < 0 || up >= res[a]) {
            T[i] = 1.0f;
            continue;
          }
          const float fb = ib + step[b], fc = ic + step[c];
          const float t_up = lookup(T.data(), up, fb, fc, 1.0f);
          const float rho_up = lookup(rho, up, fb, fc, 0.0f);
          const float rho_mid = 0.5f * (rho[i] + rho_up);
          T[i] = t_up * expf(-extinction * std::max(0.0f, rho_mid) * step_len);
        }
      }
    });
  }
}

gpu::Texture *DRW_volume_grid_shadow_get(DRWVolumeGrid *grid,
                                         const Span<float4> lights,
                                         const float extinction)
{
  if (grid == nullptr || grid->densities == nullptr || lights.is_empty()) {
    return nullptr;
  }
  float key[17] = {0.0f};
  key[0] = extinction;
  const int num = std::min<int>(int(lights.size()), 4);
  for (int l = 0; l < num; l++) {
    copy_v4_v4(&key[1 + 4 * l], lights[l]);
  }
  if (grid->shadow_texture && memcmp(key, grid->shadow_key, sizeof(key)) == 0) {
    return grid->shadow_texture;
  }
  GPU_TEXTURE_FREE_SAFE(grid->shadow_texture);
  memcpy(grid->shadow_key, key, sizeof(key));

  const int3 res(grid->resolution[0], grid->resolution[1], grid->resolution[2]);
  const int64_t n = int64_t(res.x) * res.y * res.z;
  Array<float> result(n, 0.0f);
  Array<float> T(n);
  float total = 0.0f;
  for (int l = 0; l < num; l++) {
    const float3 dir = math::normalize(float3(lights[l]));
    const float w = std::max(1e-4f, lights[l].w);
    volume_shadow_sweep(grid->densities, res, dir, extinction, T);
    threading::parallel_for(IndexRange(n), 1 << 16, [&](const IndexRange range) {
      for (const int64_t i : range) {
        result[i] += w * T[i];
      }
    });
    total += w;
  }
  threading::parallel_for(IndexRange(n), 1 << 16, [&](const IndexRange range) {
    for (const int64_t i : range) {
      result[i] /= total;
    }
  });
  grid->shadow_texture = GPU_texture_create_3d("volume_shadow",
                                               UNPACK3(res),
                                               1,
                                               gpu::TextureFormat::SFLOAT_16,
                                               GPU_TEXTURE_USAGE_SHADER_READ,
                                               result.data());
  if (grid->shadow_texture) {
    GPU_texture_swizzle_set(grid->shadow_texture, "rrr1");
    GPU_texture_extend_mode(grid->shadow_texture, GPU_SAMPLER_EXTEND_MODE_EXTEND);
  }
  return grid->shadow_texture;
}

}  // namespace blender::draw
