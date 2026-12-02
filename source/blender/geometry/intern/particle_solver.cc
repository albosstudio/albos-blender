/* SPDX-FileCopyrightText: 2026 Thomas Albos
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Albos build: position based particle solver (Macklin et al., "Unified Particle Physics for
 * Real-Time Applications", 2014; and "Small Steps in Physics Simulation", 2019).
 *
 * Each call (one frame) runs `substeps` small steps. A step predicts positions from the
 * velocities, then moves the particles apart where they overlap (each other and the collider)
 * for `iterations` passes, with friction that keeps resting contacts from sliding: that is what
 * makes grains pile up instead of flowing like a liquid. The new velocity is the distance moved
 * divided by the step.
 *
 * Stability: lower particles count as heavier while contacts are solved (stacking), each
 * contact's friction grows with how far it has pushed over the passes of a step (like a contact
 * force), collisions never make particles faster than they came in (plus a little), very slow
 * particles come to rest, and fast frames get extra steps (up to 4x Substeps).
 *
 * Speed: particles are put in spatial order for the frame (neighbours sit close in memory), and
 * the neighbour pairs are found once and reused until particles have moved, relative to each
 * other, more than half a "skin" distance. Each pass works per particle (Jacobi: corrections from
 * all of its contacts are averaged), so it runs on every core and the result doesn't depend on
 * the number of threads.
 */

#include "GEO_particle_solver.hh"

#include "BLI_array.hh"
#include "BLI_kdopbvh.hh"
#include "BLI_math_vector.hh"
#include "BLI_sort.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "BKE_attribute.hh"
#include "BKE_bvhutils.hh"
#include "BKE_mesh.hh"

#include "DNA_mesh_types.h"

#include "atomic_ops.h"

#include <algorithm>
#include <cmath>
#include <climits>

namespace blender::geometry {

namespace {

/** Over-relaxation of the averaged corrections (a particle touching several others moves by up
 * to this times their average, never more than their sum). */
constexpr float RELAXATION = 1.0f;
/** Extra search distance for neighbour pairs, in largest particle radii. */
constexpr float SKIN_RADII = 0.5f;
constexpr int GRAIN = 2048;
/** Stacking: while solving contacts, a particle one diameter lower counts as e^STACKING times
 * heavier (Macklin et al. 2014, mass scaling), so a pile stands on its lower particles at once
 * instead of squashing down layer by layer. */
constexpr float STACKING = 2.0f;
/** Overlap (as a share of the touching distance) the start-of-frame settling leaves alone. */
constexpr float SETTLE_SLOP = 0.05f;
/** Collisions may leave a particle faster than it came in by at most this many largest radii
 * per frame of time: pushing deep overlaps apart doesn't fling particles away, and tiny
 * corrections in resting piles don't add up to jitter (whatever the number of steps). */
constexpr float SEPARATION_RADII = 0.25f;
/** Steps per frame grow (up to this times Substeps) so the fastest particle moves at most this
 * many radii per step: fast particles don't skip through each other or thin colliders. */
constexpr int MAX_SUBSTEP_FACTOR = 4;
constexpr float MAX_STEP_RADII = 1.0f;
/** Particles slower than this many largest radii per frame of time come to rest. */
constexpr float REST_RADII = 0.05f;
/** Friction is applied (and builds up) in this many passes of a step; the passes after it only
 * push overlaps apart. More passes (Constraint Iterations) then pack particles tighter without
 * also making them stickier. */
constexpr int FRICTION_PASSES = 4;

uint32_t cell_hash(const int3 c)
{
  return (uint32_t(c.x) * 73856093u) ^ (uint32_t(c.y) * 19349663u) ^ (uint32_t(c.z) * 83492791u);
}

int3 cell_of(const float3 &p, const float inv_cell)
{
  return int3(int(std::floor(p.x * inv_cell)), int(std::floor(p.y * inv_cell)), int(std::floor(p.z * inv_cell)));
}

/** Interleaves the low 21 bits of each cell coordinate (Morton order), for spatial sorting. */
uint64_t morton(const int3 c)
{
  auto spread = [](uint64_t v) {
    v &= 0x1FFFFF;
    v = (v | v << 32) & 0x1F00000000FFFFull;
    v = (v | v << 16) & 0x1F0000FF0000FFull;
    v = (v | v << 8) & 0x100F00F00F00F00Full;
    v = (v | v << 4) & 0x10C30C30C30C30C3ull;
    v = (v | v << 2) & 0x1249249249249249ull;
    return v;
  };
  const uint64_t o = 1 << 20;
  return spread(uint64_t(c.x) + o) | spread(uint64_t(c.y) + o) << 1 | spread(uint64_t(c.z) + o) << 2;
}

/** For each particle, the particles within the sum of their radii plus the skin. */
struct Neighbours {
  Array<int> offsets;
  Array<int> others;
  Array<float3> built_at;
  float skin = 0.0f;
};

void find_neighbours(const Span<float3> p,
                     const Span<float> r,
                     const float r_max,
                     const float skin,
                     Neighbours &result)
{
  const int n = int(p.size());
  const float cell = 2.0f * r_max + skin;
  const float inv_cell = 1.0f / cell;

  /* Cells: a plain grid over the particles' bounds when that is small enough (neighbouring cells
   * of a row are then next to each other in memory), else hashed buckets (particles spread far
   * apart). */
  Array<int3> cells(n);
  struct Bounds {
    int3 lo, hi;
  };
  const Bounds b = threading::parallel_reduce(
      IndexRange(n),
      GRAIN,
      Bounds{int3(INT_MAX), int3(INT_MIN)},
      [&](const IndexRange range, Bounds acc) {
        for (const int i : range) {
          cells[i] = cell_of(p[i], inv_cell);
          acc.lo = math::min(acc.lo, cells[i]);
          acc.hi = math::max(acc.hi, cells[i]);
        }
        return acc;
      },
      [](const Bounds &a, const Bounds &c) {
        return Bounds{math::min(a.lo, c.lo), math::max(a.hi, c.hi)};
      });
  const int64_t dx = int64_t(b.hi.x) - b.lo.x + 1, dy = int64_t(b.hi.y) - b.lo.y + 1,
                dz = int64_t(b.hi.z) - b.lo.z + 1;
  const bool dense = dx * dy * dz <= 4 * int64_t(n) + 4096;
  uint32_t table;
  uint32_t mask = 0;
  if (dense) {
    table = uint32_t(dx * dy * dz);
  }
  else {
    table = 1024;
    while (table < uint32_t(2 * n)) {
      table <<= 1;
    }
    mask = table - 1;
  }
  auto bucket_of = [&](const int3 c) -> uint32_t {
    if (dense) {
      return uint32_t((c.x - b.lo.x) + dx * ((c.y - b.lo.y) + dy * int64_t(c.z - b.lo.z)));
    }
    return cell_hash(c) & mask;
  };

  /* Particles by bucket (a counting sort), with their positions and radii copied in that order so
   * the searches below read memory in sequence. */
  Array<uint32_t> bucket(n);
  Array<int32_t> start(table + 1, 0);
  threading::parallel_for(IndexRange(n), GRAIN, [&](const IndexRange range) {
    for (const int i : range) {
      bucket[i] = bucket_of(cells[i]);
      atomic_fetch_and_add_int32(&start[bucket[i] + 1], 1);
    }
  });
  for (uint32_t k = 0; k < table; k++) {
    start[k + 1] += start[k];
  }
  Array<int32_t> cursor(start.as_span().drop_back(1));
  Array<int> sorted(n);
  threading::parallel_for(IndexRange(n), GRAIN, [&](const IndexRange range) {
    for (const int i : range) {
      sorted[atomic_fetch_and_add_int32(&cursor[bucket[i]], 1)] = i;
    }
  });
  Array<float4> packed(n);
  threading::parallel_for(IndexRange(n), GRAIN, [&](const IndexRange range) {
    for (const int k : range) {
      const int i = sorted[k];
      packed[k] = float4(p[i].x, p[i].y, p[i].z, r[i]);
    }
  });

  /* Neighbour lists, chunk by chunk, then joined in particle order. Each list is sorted, so the
   * result doesn't depend on the order threads filled the buckets in. */
  const int chunk_size = 4096;
  const int chunks = (n + chunk_size - 1) / chunk_size;
  Array<Vector<int>> chunk_others(chunks);
  Array<int> counts(n);
  threading::parallel_for(IndexRange(chunks), 1, [&](const IndexRange chunk_range) {
    for (const int c : chunk_range) {
      Vector<int> &out = chunk_others[c];
      const IndexRange range = IndexRange(c * chunk_size, std::min(chunk_size, n - c * chunk_size));
      for (const int i : range) {
        const float3 pi = p[i];
        const float ri = r[i] + skin;
        const int before = int(out.size());
        auto scan = [&](const int from, const int to) {
          for (int k = from; k < to; k++) {
            const float4 q = packed[k];
            const float reach = ri + q.w;
            const float ex = q.x - pi.x, ey = q.y - pi.y, ez = q.z - pi.z;
            if (ex * ex + ey * ey + ez * ez < reach * reach) {
              const int j = sorted[k];
              if (j != i) {
                out.append(j);
              }
            }
          }
        };
        const int3 home = cells[i];
        if (dense) {
          const int x0 = std::max(home.x - 1, b.lo.x), x1 = std::min(home.x + 1, b.hi.x);
          for (int z = std::max(home.z - 1, b.lo.z); z <= std::min(home.z + 1, b.hi.z); z++) {
            for (int y = std::max(home.y - 1, b.lo.y); y <= std::min(home.y + 1, b.hi.y); y++) {
              /* Three cells of a row in one go. */
              scan(start[bucket_of(int3(x0, y, z))], start[bucket_of(int3(x1, y, z)) + 1]);
            }
          }
        }
        else {
          uint32_t buckets[27];
          int num = 0;
          for (int z = -1; z <= 1; z++) {
            for (int y = -1; y <= 1; y++) {
              for (int x = -1; x <= 1; x++) {
                buckets[num++] = bucket_of(home + int3(x, y, z));
              }
            }
          }
          /* Different cells can share a bucket: visit each bucket once. */
          std::sort(buckets, buckets + num);
          num = int(std::unique(buckets, buckets + num) - buckets);
          for (int k = 0; k < num; k++) {
            scan(start[buckets[k]], start[buckets[k] + 1]);
          }
        }
        std::sort(out.begin() + before, out.end());
        counts[i] = int(out.size()) - before;
      }
    }
  });
  result.offsets.reinitialize(n + 1);
  result.offsets[0] = 0;
  for (int i = 0; i < n; i++) {
    result.offsets[i + 1] = result.offsets[i] + counts[i];
  }
  result.others.reinitialize(result.offsets[n]);
  threading::parallel_for(IndexRange(chunks), 1, [&](const IndexRange chunk_range) {
    for (const int c : chunk_range) {
      const int first = result.offsets[c * chunk_size];
      std::copy(chunk_others[c].begin(), chunk_others[c].end(), result.others.begin() + first);
    }
  });
  result.built_at = Array<float3>(p);
  result.skin = skin;
}

/**
 * How far particles have moved since the neighbour lists were built, not counting motion they all
 * share. A pair's distance changes by at most twice this, so lists stay valid while it is under
 * half the skin, also for a whole pile falling together (no rebuild needed).
 */
float max_moved(const Span<float3> p, const Span<float3> built_at)
{
  const int n = int(p.size());
  const double3 sum = threading::parallel_reduce(
      p.index_range(),
      GRAIN,
      double3(0.0),
      [&](const IndexRange range, double3 acc) {
        for (const int i : range) {
          acc += double3(p[i] - built_at[i]);
        }
        return acc;
      },
      [](const double3 &a, const double3 &b) { return a + b; });
  const float3 shared = float3(sum / double(std::max(n, 1)));
  return std::sqrt(threading::parallel_reduce(
      p.index_range(),
      GRAIN,
      0.0f,
      [&](const IndexRange range, float m) {
        for (const int i : range) {
          m = std::max(m, math::length_squared(p[i] - built_at[i] - shared));
        }
        return m;
      },
      [](const float a, const float b) { return std::max(a, b); }));
}

/** The collider surface near a particle, as a plane: `normal` is zero when there is none. */
struct ContactPlane {
  float3 point;
  float3 normal;
  float3 velocity;
};

struct Collider {
  const Mesh *mesh = nullptr;
  bke::BVHTreeFromMesh bvh;
  Span<int3> tris;
  Span<int> corner_verts;
  /* Per vertex (empty when the collider doesn't move), and the fastest of them. */
  Span<float3> velocity;
  float max_speed = 0.0f;

  Collider(const Mesh *m, const Span<float3> velocities)
  {
    if (m == nullptr || m->faces_num == 0) {
      return;
    }
    mesh = m;
    bvh = m->bvh_corner_tris();
    tris = m->corner_tris();
    corner_verts = m->corner_verts();
    if (velocities.size() == m->verts_num) {
      max_speed = std::sqrt(threading::parallel_reduce(
          velocities.index_range(),
          GRAIN,
          0.0f,
          [&](const IndexRange range, float m) {
            for (const int i : range) {
              m = std::max(m, math::length_squared(velocities[i]));
            }
            return m;
          },
          [](const float a, const float b) { return std::max(a, b); }));
      if (max_speed > 0.0f) {
        velocity = velocities;
      }
    }
  }

  bool exists() const
  {
    return mesh != nullptr && bvh.tree != nullptr;
  }

  /** The surface within `reach` of p, if any (where the collider is at the end of the step). */
  ContactPlane nearest(const float3 &p, const float reach) const
  {
    ContactPlane c{float3(0.0f), float3(0.0f), float3(0.0f)};
    BVHTreeNearest nearest;
    nearest.index = -1;
    nearest.dist_sq = reach * reach;
    BLI_bvhtree_find_nearest(bvh.tree,
                             p,
                             &nearest,
                             bvh.nearest_callback,
                             const_cast<bke::BVHTreeFromMesh *>(&bvh));
    if (nearest.index < 0) {
      return c;
    }
    const float3 q(nearest.co);
    const float3 face_normal = math::normalize(float3(nearest.no));
    const float3 d = p - q;
    const float dist = math::length(d);
    /* Outside: the direction to the closest point (right at edges and corners too). Inside, or
     * right on the surface: the triangle's normal. */
    c.normal = (math::dot(d, face_normal) > 0.0f && dist > 1e-7f) ? d / dist : face_normal;
    c.point = q;
    if (!velocity.is_empty()) {
      const int3 &tri = tris[nearest.index];
      c.velocity = (velocity[corner_verts[tri[0]]] + velocity[corner_verts[tri[1]]] +
                    velocity[corner_verts[tri[2]]]) /
                   3.0f;
    }
    return c;
  }

  /**
   * The surface within `reach` of p where the collider was `behind` seconds before the end of the
   * step: moving colliders move smoothly through the substeps instead of jumping a whole frame at
   * its start. Looked up where p sits relative to the surface at the end of the step (moving with
   * the surface first found near it), then moved back.
   */
  ContactPlane find(const float3 &p, const float reach, const float behind) const
  {
    if (velocity.is_empty() || behind <= 0.0f) {
      return this->nearest(p, reach);
    }
    const ContactPlane first = this->nearest(p, reach + max_speed * behind);
    if (first.normal == float3(0.0f) || first.velocity == float3(0.0f)) {
      return first;
    }
    ContactPlane c = this->nearest(p + first.velocity * behind, reach);
    c.point -= c.velocity * behind;
    return c;
  }
};

struct Solver {
  const ParticleSolverSettings &s;
  int n = 0;
  float r_max = 0.0f;
  /* In spatial order for the frame. */
  Array<float3> x, v, acc;
  /* Per particle: away from its acceleration (empty without forces). Lower particles carry the
   * ones above them. */
  Array<float3> up;
  Array<float> r, w;

  /* Per step: predicted positions (two buffers for the passes), collider planes. */
  Array<float3> p, p_next;
  Array<ContactPlane> plane;
  Array<float> approach;
  /* How far each contact (each neighbour list entry, and each particle's collider contact) has
   * pushed in the passes of this step: the friction it can give grows with it, as with a contact
   * force (Coulomb friction), not just with what is left to push in the last pass. */
  Array<float> pushed, collider_pushed;
  /* Speed before the collisions of the step (for the energy limit). */
  Array<float> speed_in;
  /* Touched the collider, or anything, in this step. */
  Array<bool> touched, in_contact;
  Neighbours neighbours;
  const Collider &collider;
  const Collider &surface;
  /* Scratch velocities (viscosity). */
  Array<float3> v_next;
  ParticleSolverStats stats;

  Solver(const ParticleSolverSettings &settings, const Collider &collider, const Collider &surface)
      : s(settings), collider(collider), surface(surface)
  {
  }

  bool needs_neighbours() const
  {
    return s.self_collision || s.viscosity > 0.0f;
  }

  void ensure_neighbours(const Span<float3> pos, const bool force)
  {
    if (!needs_neighbours() || n < 2) {
      return;
    }
    if (!force && !neighbours.built_at.is_empty() &&
        max_moved(pos, neighbours.built_at) < 0.5f * neighbours.skin)
    {
      return;
    }
    find_neighbours(pos, r, r_max, SKIN_RADII * r_max, neighbours);
    stats.grid_builds++;
    stats.neighbour_pairs = neighbours.others.size() / 2;
  }

  /** The collider near each particle, where it is `behind` seconds before the end of the frame. */
  void find_planes(const Span<float3> pos, const float behind)
  {
    if (!collider.exists()) {
      return;
    }
    threading::parallel_for(IndexRange(n), 512, [&](const IndexRange range) {
      for (const int i : range) {
        const float reach = r[i] + std::max(r[i], math::length(pos[i] - x[i]));
        plane[i] = collider.find(pos[i], reach, behind);
      }
    });
  }

  /* False after the first FRICTION_PASSES passes of a step: pushes no longer add friction. */
  bool accumulate = true;

  /** Adds this pass's push to a neighbour contact's total for the step (when tracked). */
  float pushed_k(const int k, const float pen)
  {
    if (pushed.size() != neighbours.others.size()) {
      return pen;
    }
    if (!accumulate) {
      return pushed[k] + pen;
    }
    pushed[k] += pen;
    return pushed[k];
  }

  /**
   * One pass of moving overlapping particles apart, from `cur` into `next`. With friction,
   * each contact also removes (some of) the sideways motion since the start of the step.
   */
  void solve_pass(const Span<float3> cur,
                  MutableSpan<float3> next,
                  const bool friction,
                  const float dt,
                  const float slop = 0.0f)
  {
    const float mu_k = std::max(0.0f, s.friction), mu_s = std::max(mu_k, s.static_friction);
    const float cmu_k = std::max(0.0f, s.collider_friction);
    const bool self = s.self_collision && !neighbours.offsets.is_empty();
    const float inv_diameter = 1.0f / (2.0f * r_max);
    threading::parallel_for(IndexRange(n), GRAIN, [&](const IndexRange range) {
      for (const int i : range) {
        float3 pi = cur[i];
        if (w[i] == 0.0f) {
          /* Inactive: stays put (others bump into it). */
          next[i] = pi;
          continue;
        }
        const float3 up_i = up.is_empty() ? float3(0.0f) : up[i];
        if (self) {
          float3 sum(0.0f);
          int count = 0;
          for (int k = neighbours.offsets[i]; k < neighbours.offsets[i + 1]; k++) {
            const int j = neighbours.others[k];
            const float3 d = pi - cur[j];
            const float rr = r[i] + r[j];
            const float dist2 = math::length_squared(d);
            if (dist2 >= rr * rr) {
              continue;
            }
            const float dist = std::sqrt(dist2);
            /* Particles on the same spot: part them along z, opposite ways. */
            const float3 nrm = dist > 1e-6f * rr ? d / dist :
                                                    float3(0.0f, 0.0f, i < j ? -1.0f : 1.0f);
            const float pen = rr * (1.0f - slop) - dist;
            if (pen <= 0.0f) {
              continue;
            }
            /* This particle's share of the correction: by mass, and heavier when lower. */
            const float height = math::dot(pi - cur[j], up_i) * inv_diameter;
            const float lift = std::exp(std::clamp(STACKING * height, -30.0f, 30.0f));
            const float share = 1.0f / (1.0f + w[j] / (w[i] * lift));
            float3 corr = nrm * (pen * share);
            const float total = pushed_k(k, pen);
            if (friction && mu_k > 0.0f) {
              float3 slide = (pi - x[i]) - (cur[j] - x[j]);
              slide -= nrm * math::dot(slide, nrm);
              const float len = math::length(slide);
              if (len > 0.0f) {
                corr -= (len < mu_s * total ? slide : slide * std::min(mu_k * total / len, 1.0f)) *
                        share;
              }
            }
            sum += corr;
            count++;
          }
          if (count > 0) {
            pi += sum * std::min(1.0f, RELAXATION / float(count));
            in_contact[i] = true;
          }
        }
        /* The collider last, and fully: piles don't push particles into it. */
        const ContactPlane &c = plane[i];
        if (c.normal != float3(0.0f)) {
          const float pen = r[i] * (1.0f - slop) - math::dot(pi - c.point, c.normal);
          if (pen > 0.0f) {
            pi += c.normal * pen;
            touched[i] = true;
            in_contact[i] = true;
            float total = pen;
            if (!collider_pushed.is_empty()) {
              if (accumulate) {
                collider_pushed[i] += pen;
                total = collider_pushed[i];
              }
              else {
                total = collider_pushed[i] + pen;
              }
            }
            if (friction && cmu_k > 0.0f) {
              float3 slide = (pi - x[i]) - c.velocity * dt;
              slide -= c.normal * math::dot(slide, c.normal);
              const float len = math::length(slide);
              if (len > 0.0f) {
                pi -= len < cmu_k * total ? slide : slide * std::min(cmu_k * total / len, 1.0f);
              }
            }
          }
        }
        next[i] = pi;
      }
    });
  }

  /** Overlaps at the start of the frame (new particles, or the collider moved into them) are
   * resolved without giving the particles speed. Only real overlaps: the slight ones of resting
   * contacts are left to the steps, or piles would relax a little every frame. */
  /** Moves the (active) particles onto the surface, when there is one. */
  void project_to_surface(MutableSpan<float3> pos)
  {
    if (!surface.exists()) {
      return;
    }
    threading::parallel_for(IndexRange(n), 512, [&](const IndexRange range) {
      for (const int i : range) {
        if (w[i] != 0.0f) {
          const ContactPlane c = surface.nearest(pos[i], 1e15f);
          if (c.normal != float3(0.0f)) {
            pos[i] = c.point;
          }
        }
      }
    });
  }

  void settle()
  {
    if (!s.self_collision && !collider.exists() && !surface.exists()) {
      return;
    }
    ensure_neighbours(x, true);
    find_planes(x, s.delta_time);
    p = x;
    project_to_surface(p);
    if (s.self_collision || collider.exists()) {
      for (int it = 0; it < s.iterations; it++) {
        solve_pass(p, p_next, true, 0.0f, SETTLE_SLOP);
        std::swap(p, p_next);
      }
    }
    x = p;
  }

  /**
   * Viscosity: each particle takes on some of the average speed of the particles around it (the
   * "XSPH" smoothing). `factor` is the share for this step.
   */
  void apply_viscosity(const float factor)
  {
    if (factor <= 0.0f || neighbours.offsets.size() != n + 1) {
      return;
    }
    v_next.reinitialize(n);
    threading::parallel_for(IndexRange(n), GRAIN, [&](const IndexRange range) {
      for (const int i : range) {
        float3 sum(0.0f);
        float weight = 0.0f;
        if (w[i] != 0.0f) {
          for (int k = neighbours.offsets[i]; k < neighbours.offsets[i + 1]; k++) {
            const int j = neighbours.others[k];
            const float reach = (r[i] + r[j]) * 1.25f;
            const float d = math::distance(x[i], x[j]);
            if (d < reach) {
              const float wt = 1.0f - d / reach;
              sum += (v[j] - v[i]) * wt;
              weight += wt;
            }
          }
        }
        v_next[i] = v[i] + sum * (factor / std::max(weight, 1.0f));
      }
    });
    std::swap(v, v_next);
  }

  /** One step of `dt`, ending `behind` seconds before the end of the frame. */
  void step(const float dt, const float behind)
  {
    const float drag = 1.0f / (1.0f + std::max(0.0f, s.air_drag) * dt);
    threading::parallel_for(IndexRange(n), GRAIN, [&](const IndexRange range) {
      for (const int i : range) {
        touched[i] = false;
        in_contact[i] = false;
        if (w[i] == 0.0f) {
          v[i] = float3(0.0f);
          speed_in[i] = 0.0f;
          p[i] = x[i];
          continue;
        }
        const float3 a = acc.is_empty() ? float3(0.0f) : acc[i];
        v[i] = (v[i] + a * dt) * drag;
        speed_in[i] = math::length(v[i]);
        p[i] = x[i] + v[i] * dt;
      }
    });
    ensure_neighbours(p, false);
    if (collider.exists()) {
      find_planes(p, behind);
      threading::parallel_for(IndexRange(n), GRAIN, [&](const IndexRange range) {
        for (const int i : range) {
          const ContactPlane &c = plane[i];
          approach[i] = c.normal != float3(0.0f) ? math::dot(v[i] - c.velocity, c.normal) : 0.0f;
        }
      });
    }
    pushed.reinitialize(neighbours.others.size());
    pushed.fill(0.0f);
    collider_pushed.reinitialize(n);
    collider_pushed.fill(0.0f);
    for (int it = 0; it < s.iterations; it++) {
      accumulate = it < FRICTION_PASSES;
      solve_pass(p, p_next, accumulate, dt);
      std::swap(p, p_next);
    }
    project_to_surface(p);
    const float inv_dt = 1.0f / dt;
    const float separation_speed = SEPARATION_RADII * r_max / s.delta_time;
    const float rest_speed = REST_RADII * r_max / s.delta_time;
    const float bounce = std::max(0.0f, s.collider_bounce);
    threading::parallel_for(IndexRange(n), GRAIN, [&](const IndexRange range) {
      for (const int i : range) {
        /* Slow contacts don't bounce (a resting particle would jitter). */
        const float min_bounce_speed = acc.is_empty() ? 0.0f : 2.0f * math::length(acc[i]) * dt;
        v[i] = (p[i] - x[i]) * inv_dt;
        /* Deep overlaps (fast impacts) are pushed apart in one go; the speed that would give is
         * capped at the speed the particle came in with (or the collider's it touched). */
        float limit = speed_in[i];
        if (touched[i]) {
          limit = std::max(limit, math::length(plane[i].velocity));
        }
        limit += separation_speed;
        const float sp = math::length(v[i]);
        if (sp > limit) {
          v[i] *= limit / sp;
        }
        else if (sp < rest_speed && in_contact[i]) {
          /* Only resting contacts: a free particle with a gentle force still speeds up. */
          v[i] = float3(0.0f);
        }
        if (bounce > 0.0f && touched[i] && approach[i] < -min_bounce_speed) {
          const ContactPlane &c = plane[i];
          const float now = math::dot(v[i] - c.velocity, c.normal);
          const float target = -bounce * approach[i];
          if (now < target) {
            v[i] += c.normal * (target - now);
          }
        }
        x[i] = p[i];
      }
    });
    if (s.viscosity > 0.0f) {
      apply_viscosity(1.0f - std::pow(1.0f - std::min(s.viscosity, 1.0f), dt / s.delta_time));
    }
    if (s.max_speed > 0.0f) {
      threading::parallel_for(IndexRange(n), GRAIN, [&](const IndexRange range) {
        for (const int i : range) {
          const float sp = math::length(v[i]);
          if (sp > s.max_speed) {
            v[i] *= s.max_speed / sp;
          }
        }
      });
    }
  }
};

}  // namespace

ParticleSolverStats solve_particles(MutableSpan<float3> positions,
                                    MutableSpan<float3> velocities,
                                    const Span<float> radii,
                                    const Span<float3> accelerations,
                                    const Mesh *collider_mesh,
                                    const Span<float3> collider_velocities,
                                    const Mesh *surface_mesh,
                                    const Span<bool> active,
                                    const ParticleSolverSettings &settings)
{
  const int n = int(positions.size());
  if (n == 0 || settings.delta_time <= 0.0f) {
    return {};
  }
  const Collider collider(collider_mesh, collider_velocities);
  const Collider surface(surface_mesh, {});
  Solver sv(settings, collider, surface);
  sv.n = n;
  sv.r_max = threading::parallel_reduce(
      radii.index_range(),
      GRAIN,
      1e-6f,
      [&](const IndexRange range, float m) {
        for (const int i : range) {
          m = std::max(m, radii[i]);
        }
        return m;
      },
      [](const float a, const float b) { return std::max(a, b); });

  /* Spatial order: neighbours close in memory. */
  Array<int> order(n);
  {
    const float inv_cell = 1.0f / (2.0f * sv.r_max * (1.0f + SKIN_RADII));
    Array<uint64_t> key(n);
    threading::parallel_for(IndexRange(n), GRAIN, [&](const IndexRange range) {
      for (const int i : range) {
        key[i] = morton(cell_of(positions[i], inv_cell));
        order[i] = i;
      }
    });
    parallel_sort(order.begin(), order.end(), [&](const int a, const int b) {
      return key[a] != key[b] ? key[a] < key[b] : a < b;
    });
  }
  sv.x.reinitialize(n);
  sv.v.reinitialize(n);
  sv.r.reinitialize(n);
  sv.w.reinitialize(n);
  if (!accelerations.is_empty()) {
    sv.acc.reinitialize(n);
    sv.up.reinitialize(n);
  }
  threading::parallel_for(IndexRange(n), GRAIN, [&](const IndexRange range) {
    for (const int k : range) {
      const int i = order[k];
      sv.x[k] = positions[i];
      sv.v[k] = velocities[i];
      sv.r[k] = std::max(radii[i], 1e-6f);
      /* Mass grows with volume; relative to the largest particle. */
      const float rel = sv.r[k] / sv.r_max;
      sv.w[k] = 1.0f / std::max(rel * rel * rel, 1e-9f);
      if (!active.is_empty() && !active[i]) {
        sv.w[k] = 0.0f; /* Inactive: as heavy as a wall. */
      }
      if (!accelerations.is_empty()) {
        const float3 a = accelerations[i];
        sv.acc[k] = a;
        const float len = math::length(a);
        sv.up[k] = len > 1e-6f ? -a / len : float3(0.0f);
      }
    }
  });
  sv.p.reinitialize(n);
  sv.p_next.reinitialize(n);
  sv.plane = Array<ContactPlane>(n, ContactPlane{float3(0.0f), float3(0.0f), float3(0.0f)});
  sv.approach = Array<float>(n, 0.0f);
  sv.speed_in = Array<float>(n, 0.0f);
  sv.touched = Array<bool>(n, false);
  sv.in_contact = Array<bool>(n, false);
  sv.settle();
  int substeps = std::max(1, settings.substeps);
  {
    /* More steps when particles are fast (by the speed they start the frame with, plus what
     * the forces add over it), or the collider is. Only particles near others or the collider
     * count: one falling
     * freely (say off the edge of the floor) has nothing to pass through, and thin colliders
     * catch fast particles anyway (their search reaches as far as a particle moves in a step). */
    const bool have_lists = sv.neighbours.offsets.size() == n + 1;
    const float fastest = threading::parallel_reduce(
        sv.v.index_range(),
        GRAIN,
        0.0f,
        [&](const IndexRange range, float m) {
          for (const int i : range) {
            const bool near_others = have_lists &&
                                     sv.neighbours.offsets[i + 1] > sv.neighbours.offsets[i];
            const bool near_collider = sv.plane[i].normal != float3(0.0f);
            if (near_others || near_collider) {
              m = std::max(m, math::length_squared(sv.v[i]));
            }
          }
          return m;
        },
        [](const float a, const float b) { return std::max(a, b); });
    const float max_acc = std::sqrt(threading::parallel_reduce(
        sv.acc.index_range(),
        GRAIN,
        0.0f,
        [&](const IndexRange range, float m) {
          for (const int i : range) {
            m = std::max(m, math::length_squared(sv.acc[i]));
          }
          return m;
        },
        [](const float a, const float b) { return std::max(a, b); }));
    const float travel = (std::max(std::sqrt(fastest), collider.max_speed) +
                          max_acc * settings.delta_time) *
                         settings.delta_time;
    const int needed = int(std::ceil(travel / (MAX_STEP_RADII * sv.r_max)));
    substeps = std::clamp(needed, substeps, substeps * MAX_SUBSTEP_FACTOR);
  }
  const float dt = settings.delta_time / float(substeps);
  for (int k = 0; k < substeps; k++) {
    sv.step(dt, settings.delta_time - float(k + 1) * dt);
  }

  threading::parallel_for(IndexRange(n), GRAIN, [&](const IndexRange range) {
    for (const int k : range) {
      if (sv.w[k] == 0.0f) {
        continue; /* Inactive: untouched. */
      }
      positions[order[k]] = sv.x[k];
      velocities[order[k]] = sv.v[k];
    }
  });
  return sv.stats;
}

}  // namespace blender::geometry
