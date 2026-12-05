/* SPDX-FileCopyrightText: 2026 Thomas Albos
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Albos build: where points were on earlier frames, for the Compute Velocity and Trail nodes.
 *
 * Each node (per object, per use of its node group, per depsgraph) keeps the points it saw on its
 * last evaluations: their positions in the object's space and the object's transform then, so
 * object animation counts as movement too. Points are matched between frames by their "id"
 * attribute when there is one, else by their index. Like a simulation, this needs the frames to
 * be played forward: jumping more than two frames, or back, starts over. */

#pragma once

#include <memory>
#include <mutex>

#include "DNA_scene_types.h"

#include "BLI_compute_context.hh"
#include "BLI_map.hh"
#include "BLI_math_matrix.hh"
#include "BLI_task.hh"

#include "BKE_attribute.hh"
#include "BKE_scene.hh"

#include "DEG_depsgraph_query.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::albos_point_history {

struct Sample {
  double time = 0.0;
  float4x4 to_world = float4x4::identity();
  Array<float3> positions;
  /** Empty when the points have no "id" attribute. */
  Array<int> ids;
  Map<int, int> index_of_id;
};

using SamplePtr = std::shared_ptr<const Sample>;

struct Clock {
  /** Scene time in seconds (with the subframe). */
  double time = 0.0;
  /** One frame, in seconds. */
  double frame = 1.0 / 24.0;
};

inline std::optional<Clock> scene_clock(const GeoNodeExecParams &params)
{
  const Depsgraph *depsgraph = params.depsgraph();
  if (depsgraph == nullptr) {
    return std::nullopt;
  }
  const Scene *scene = DEG_get_input_scene(depsgraph);
  const double fps = double(scene->r.frs_sec) / double(scene->r.frs_sec_base);
  if (!(fps > 0.0)) {
    return std::nullopt;
  }
  return Clock{double(BKE_scene_ctime_get(scene)) / fps, 1.0 / fps};
}

/** One history per node, object, node group use, geometry type and depsgraph. */
template<size_t N>
inline std::optional<ComputeContextHash> history_key(const GeoNodeExecParams &params,
                                                     const char (&salt)[N],
                                                     const int component)
{
  const GeoNodesUserData *user_data = params.user_data();
  if (user_data == nullptr || user_data->compute_context == nullptr) {
    return std::nullopt;
  }
  const Object *self = params.self_object();
  return ComputeContextHash::from(user_data->compute_context,
                                  salt,
                                  params.node().identifier,
                                  component,
                                  self ? self->id.session_uid : 0u,
                                  params.depsgraph());
}

inline std::shared_ptr<Sample> make_sample(const double time,
                                           const float4x4 &to_world,
                                           const Span<float3> positions,
                                           const bke::AttributeAccessor attributes)
{
  auto sample = std::make_shared<Sample>();
  sample->time = time;
  sample->to_world = to_world;
  sample->positions = Array<float3>(positions);
  if (const VArray<int> ids = *attributes.lookup<int>("id", bke::AttrDomain::Point)) {
    sample->ids.reinitialize(ids.size());
    ids.materialize(sample->ids);
    sample->index_of_id.reserve(ids.size());
    for (const int i : sample->ids.index_range()) {
      sample->index_of_id.add(sample->ids[i], i);
    }
  }
  return sample;
}

/**
 * Adds the current points to the history and returns it, oldest first, ending with them. Keeps
 * what covers `window` seconds before now. Samples from later times (after jumping back) are
 * dropped, and a gap of more than two frames starts over.
 */
inline Vector<SamplePtr> update_history(const ComputeContextHash &key,
                                        std::shared_ptr<Sample> current,
                                        const Clock &clock,
                                        const double window)
{
  static std::mutex mutex;
  static Map<ComputeContextHash, Vector<SamplePtr>> histories;

  const double t = current->time;
  const double eps = 1e-4 * clock.frame;
  std::lock_guard lock(mutex);
  if (histories.size() > 512 && !histories.contains(key)) {
    histories.clear();
  }
  Vector<SamplePtr> &samples = histories.lookup_or_add_default(key);
  /* Same time again (a setting changed) or later times (played back): forget those. */
  while (!samples.is_empty() && samples.last()->time > t - eps) {
    samples.pop_last();
  }
  if (!samples.is_empty() && t - samples.last()->time > 2.0 * clock.frame + eps) {
    samples.clear();
  }
  /* Older than needed. */
  int drop = 0;
  while (drop + 1 < samples.size() && samples[drop + 1]->time <= t - window - eps) {
    drop++;
  }
  samples.remove(0, drop);
  samples.append(std::move(current));
  return samples;
}

/** For each current point, its index in `sample`, or -1 when it isn't there. */
inline Array<int> match_points(const Sample &current, const Sample &sample)
{
  const int n = current.positions.size();
  Array<int> indices(n, -1);
  if (!current.ids.is_empty() && !sample.ids.is_empty()) {
    threading::parallel_for(IndexRange(n), 4096, [&](const IndexRange range) {
      for (const int i : range) {
        indices[i] = sample.index_of_id.lookup_default(current.ids[i], -1);
      }
    });
  }
  else if (sample.positions.size() == n) {
    threading::parallel_for(IndexRange(n), 4096, [&](const IndexRange range) {
      for (const int i : range) {
        indices[i] = i;
      }
    });
  }
  return indices;
}

}  // namespace blender::nodes::albos_point_history
