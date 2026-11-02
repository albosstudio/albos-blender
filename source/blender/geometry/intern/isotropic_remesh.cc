/* SPDX-FileCopyrightText: 2026 Albos Studio
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * See `isotropic_remesh.hh` for an overview. The half-edge operations (split, collapse, flip and
 * their validity checks) follow the well known formulation used by OpenMesh and the Polygon Mesh
 * Processing library.
 */

#include "isotropic_remesh.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <utility>

#ifndef ISOREMESH_STANDALONE
#  include "BLI_index_range.hh"
#  include "BLI_task.hh"
#endif

namespace blender::geometry::isotropic_remesh {

#ifdef ISOREMESH_STANDALONE
std::string *debug_validation_error = nullptr;
#endif

namespace {

/* -------------------------------------------------------------------- */
/** \name Small math helpers
 * \{ */

struct V3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
  V3() = default;
  V3(const float x, const float y, const float z) : x(x), y(y), z(z) {}
};

inline V3 operator+(const V3 &a, const V3 &b)
{
  return {a.x + b.x, a.y + b.y, a.z + b.z};
}
inline V3 operator-(const V3 &a, const V3 &b)
{
  return {a.x - b.x, a.y - b.y, a.z - b.z};
}
inline V3 operator-(const V3 &a)
{
  return {-a.x, -a.y, -a.z};
}
inline V3 operator*(const V3 &a, const float s)
{
  return {a.x * s, a.y * s, a.z * s};
}
inline V3 operator*(const float s, const V3 &a)
{
  return {a.x * s, a.y * s, a.z * s};
}
inline V3 &operator+=(V3 &a, const V3 &b)
{
  a.x += b.x;
  a.y += b.y;
  a.z += b.z;
  return a;
}
inline float dot(const V3 &a, const V3 &b)
{
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline V3 cross(const V3 &a, const V3 &b)
{
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length_sq(const V3 &a)
{
  return dot(a, a);
}
inline float length(const V3 &a)
{
  return std::sqrt(dot(a, a));
}
inline V3 normalized(const V3 &a)
{
  const float l = length(a);
  return (l > 1e-30f) ? a * (1.0f / l) : V3();
}

template<typename Fn> void parallel_range(const int n, const Fn &fn)
{
#ifdef ISOREMESH_STANDALONE
  for (int i = 0; i < n; i++) {
    fn(i);
  }
#else
  threading::parallel_for(IndexRange(n), 512, [&](const IndexRange range) {
    for (const int64_t i : range) {
      fn(int(i));
    }
  });
#endif
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Closest point queries on the original surface
 * \{ */

V3 closest_on_segment(const V3 &p, const V3 &a, const V3 &b)
{
  const V3 ab = b - a;
  const float len_sq = length_sq(ab);
  if (len_sq <= 0.0f) {
    return a;
  }
  const float t = std::clamp(dot(p - a, ab) / len_sq, 0.0f, 1.0f);
  return a + ab * t;
}

/* Ericson, "Real-Time Collision Detection", 5.1.5. */
V3 closest_on_triangle(const V3 &p, const V3 &a, const V3 &b, const V3 &c)
{
  const V3 ab = b - a;
  const V3 ac = c - a;
  const V3 ap = p - a;
  const float d1 = dot(ab, ap);
  const float d2 = dot(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) {
    return a;
  }
  const V3 bp = p - b;
  const float d3 = dot(ab, bp);
  const float d4 = dot(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) {
    return b;
  }
  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
    return a + ab * (d1 / (d1 - d3));
  }
  const V3 cp = p - c;
  const float d5 = dot(ab, cp);
  const float d6 = dot(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) {
    return c;
  }
  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
    return a + ac * (d2 / (d2 - d6));
  }
  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
  }
  const float sum = va + vb + vc;
  if (!(sum > 0.0f)) {
    /* Degenerate (zero area) triangle: fall back to its edges. */
    const V3 q0 = closest_on_segment(p, a, b);
    const V3 q1 = closest_on_segment(p, b, c);
    const V3 q2 = closest_on_segment(p, c, a);
    const float e0 = length_sq(p - q0);
    const float e1 = length_sq(p - q1);
    const float e2 = length_sq(p - q2);
    return (e0 <= e1 && e0 <= e2) ? q0 : ((e1 <= e2) ? q1 : q2);
  }
  const float denom = 1.0f / sum;
  return a + ab * (vb * denom) + ac * (vc * denom);
}

/**
 * Bounding volume hierarchy over triangles or line segments, answering "closest point on the
 * set" queries. Segments are stored as triangles with the last corner equal to the second.
 */
class NearestBVH {
  struct Node {
    float lo[3], hi[3];
    /* Leaf: first primitive in #order_ and count > 0. Inner: count == 0, the left child is the
     * next node and #right is the right child. */
    int start = 0, count = 0, right = 0;
  };

  std::vector<V3> corners_; /* 3 per primitive. */
  std::vector<int> order_;
  std::vector<Node> nodes_;
  std::vector<V3> centers_;
  bool segments_ = false;

 public:
  bool empty() const
  {
    return order_.empty();
  }

  /** Corner \a k of primitive \a prim. */
  const V3 &corner(const int prim, const int k) const
  {
    return corners_[size_t(prim) * 3 + k];
  }

  void build(std::vector<V3> corners, const bool segments)
  {
    corners_ = std::move(corners);
    segments_ = segments;
    const int n = int(corners_.size() / 3);
    order_.resize(n);
    std::iota(order_.begin(), order_.end(), 0);
    centers_.resize(n);
    for (int i = 0; i < n; i++) {
      centers_[i] = (corners_[i * 3] + corners_[i * 3 + 1] + corners_[i * 3 + 2]) * (1.0f / 3.0f);
    }
    nodes_.clear();
    nodes_.reserve(size_t(2 * n / 4 + 2));
    if (n > 0) {
      nodes_.emplace_back();
      build_node(0, 0, n);
    }
    centers_.clear();
    centers_.shrink_to_fit();
  }

  /** Returns the closest primitive, or -1 if none is closer than sqrt(r_dist_sq). */
  int nearest(const V3 &p, V3 &r_point, float &r_dist_sq) const
  {
    if (nodes_.empty()) {
      return -1;
    }
    int best = -1;
    int stack[128];
    int stack_size = 0;
    stack[stack_size++] = 0;
    while (stack_size > 0) {
      const int ni = stack[--stack_size];
      const Node &node = nodes_[ni];
      if (box_dist_sq(node, p) >= r_dist_sq) {
        continue;
      }
      if (node.count > 0) {
        for (int i = node.start; i < node.start + node.count; i++) {
          const int prim = order_[i];
          const V3 &a = corners_[prim * 3];
          const V3 &b = corners_[prim * 3 + 1];
          const V3 q = segments_ ? closest_on_segment(p, a, b) :
                                   closest_on_triangle(p, a, b, corners_[prim * 3 + 2]);
          const float d = length_sq(p - q);
          if (d < r_dist_sq) {
            r_dist_sq = d;
            r_point = q;
            best = prim;
          }
        }
        continue;
      }
      const int l = ni + 1;
      const int r = node.right;
      const float dl = box_dist_sq(nodes_[l], p);
      const float dr = box_dist_sq(nodes_[r], p);
      /* Push the far child first so the near one is visited first. */
      if (dl < dr) {
        if (dr < r_dist_sq && stack_size < 128) {
          stack[stack_size++] = r;
        }
        if (dl < r_dist_sq && stack_size < 128) {
          stack[stack_size++] = l;
        }
      }
      else {
        if (dl < r_dist_sq && stack_size < 128) {
          stack[stack_size++] = l;
        }
        if (dr < r_dist_sq && stack_size < 128) {
          stack[stack_size++] = r;
        }
      }
    }
    return best;
  }

 private:
  static float box_dist_sq(const Node &node, const V3 &p)
  {
    const float c[3] = {p.x, p.y, p.z};
    float d = 0.0f;
    for (int k = 0; k < 3; k++) {
      if (c[k] < node.lo[k]) {
        d += (node.lo[k] - c[k]) * (node.lo[k] - c[k]);
      }
      else if (c[k] > node.hi[k]) {
        d += (c[k] - node.hi[k]) * (c[k] - node.hi[k]);
      }
    }
    return d;
  }

  void build_node(const int ni, const int start, const int end)
  {
    float lo[3] = {std::numeric_limits<float>::max(),
                   std::numeric_limits<float>::max(),
                   std::numeric_limits<float>::max()};
    float hi[3] = {-lo[0], -lo[1], -lo[2]};
    float clo[3] = {lo[0], lo[1], lo[2]};
    float chi[3] = {hi[0], hi[1], hi[2]};
    for (int i = start; i < end; i++) {
      const int prim = order_[i];
      for (int c = 0; c < 3; c++) {
        const V3 &v = corners_[prim * 3 + c];
        const float vv[3] = {v.x, v.y, v.z};
        for (int k = 0; k < 3; k++) {
          lo[k] = std::min(lo[k], vv[k]);
          hi[k] = std::max(hi[k], vv[k]);
        }
      }
      const V3 &m = centers_[prim];
      const float mm[3] = {m.x, m.y, m.z};
      for (int k = 0; k < 3; k++) {
        clo[k] = std::min(clo[k], mm[k]);
        chi[k] = std::max(chi[k], mm[k]);
      }
    }
    for (int k = 0; k < 3; k++) {
      nodes_[ni].lo[k] = lo[k];
      nodes_[ni].hi[k] = hi[k];
    }

    int axis = 0;
    float extent = chi[0] - clo[0];
    for (int k = 1; k < 3; k++) {
      if (chi[k] - clo[k] > extent) {
        extent = chi[k] - clo[k];
        axis = k;
      }
    }
    if (end - start <= 4 || !(extent > 0.0f)) {
      nodes_[ni].start = start;
      nodes_[ni].count = end - start;
      return;
    }

    const int mid = (start + end) / 2;
    std::nth_element(order_.begin() + start,
                     order_.begin() + mid,
                     order_.begin() + end,
                     [&](const int a, const int b) {
                       const V3 &ca = centers_[a];
                       const V3 &cb = centers_[b];
                       const float va = (axis == 0) ? ca.x : ((axis == 1) ? ca.y : ca.z);
                       const float vb = (axis == 0) ? cb.x : ((axis == 1) ? cb.y : cb.z);
                       return va < vb;
                     });
    nodes_[ni].count = 0;
    const int left = int(nodes_.size());
    nodes_.emplace_back();
    build_node(left, start, mid);
    const int right = int(nodes_.size());
    nodes_.emplace_back();
    nodes_[ni].right = right;
    build_node(right, mid, end);
  }
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name Half-edge triangle mesh
 *
 * Half-edges come in pairs: edge `e` owns half-edges `2e` and `2e + 1`, so the opposite of `h`
 * is `h ^ 1`. A half-edge stores the vertex it points to; its start is the target of its
 * opposite. Boundary half-edges have no face but are linked into boundary loops, so circulating
 * around any vertex always works. A boundary vertex stores an outgoing boundary half-edge.
 * \{ */

enum : uint8_t {
  FLAG_DELETED = 1 << 0,
  /** Edge: on a boundary or sharp. Vertex: has at least one such edge. */
  FLAG_FEATURE = 1 << 1,
  /** Vertex: corner of the feature network, never moves or disappears. */
  FLAG_LOCKED = 1 << 2,
};

struct HalfedgeMesh {
  std::vector<V3> pos;
  std::vector<int> v_he;
  std::vector<uint8_t> v_flag;

  std::vector<int> he_to, he_next, he_prev, he_face;
  std::vector<uint8_t> e_flag;

  std::vector<int> f_he;
  std::vector<uint8_t> f_flag;

  int verts_num() const
  {
    return int(pos.size());
  }
  int edges_num() const
  {
    return int(e_flag.size());
  }
  int faces_num() const
  {
    return int(f_he.size());
  }

  int add_vertex(const V3 &p)
  {
    pos.push_back(p);
    v_he.push_back(-1);
    v_flag.push_back(0);
    return verts_num() - 1;
  }

  /** Returns the half-edge from \a start to \a end. */
  int new_edge(const int start, const int end)
  {
    const int h = int(he_to.size());
    he_to.push_back(end);
    he_to.push_back(start);
    he_next.push_back(-1);
    he_next.push_back(-1);
    he_prev.push_back(-1);
    he_prev.push_back(-1);
    he_face.push_back(-1);
    he_face.push_back(-1);
    e_flag.push_back(0);
    return h;
  }

  int new_face()
  {
    f_he.push_back(-1);
    f_flag.push_back(0);
    return faces_num() - 1;
  }

  int from(const int h) const
  {
    return he_to[h ^ 1];
  }
  void set_next(const int h, const int next)
  {
    he_next[h] = next;
    he_prev[next] = h;
  }
  bool he_is_boundary(const int h) const
  {
    return he_face[h] < 0;
  }
  bool edge_is_boundary(const int e) const
  {
    return he_face[2 * e] < 0 || he_face[2 * e + 1] < 0;
  }
  bool vert_is_boundary(const int v) const
  {
    const int h = v_he[v];
    return h < 0 || he_face[h] < 0;
  }

  /** Calls \a fn for every half-edge leaving \a v. */
  template<typename Fn> void foreach_outgoing(const int v, const Fn &fn) const
  {
    const int start = v_he[v];
    if (start < 0) {
      return;
    }
    int h = start;
    int guard = 0;
    do {
      fn(h);
      h = he_next[h ^ 1];
    } while (h != start && ++guard < 1000000);
  }

  int valence(const int v) const
  {
    int n = 0;
    foreach_outgoing(v, [&](int /*h*/) { n++; });
    return n;
  }

  int find_halfedge(const int a, const int b) const
  {
    const int start = v_he[a];
    if (start < 0) {
      return -1;
    }
    int h = start;
    int guard = 0;
    do {
      if (he_to[h] == b) {
        return h;
      }
      h = he_next[h ^ 1];
    } while (h != start && ++guard < 1000000);
    return -1;
  }

  /** Make a boundary vertex point at its boundary half-edge. */
  void adjust_outgoing(const int v)
  {
    const int start = v_he[v];
    if (start < 0) {
      return;
    }
    int h = start;
    int guard = 0;
    do {
      if (he_face[h] < 0) {
        v_he[v] = h;
        return;
      }
      h = he_next[h ^ 1];
    } while (h != start && ++guard < 1000000);
  }

  /** Split edge \a e at the new vertex \a v, connecting \a v to the opposite corners.
   * Returns the new edge that holds the other half of \a e. */
  int split(const int e, const int v)
  {
    const int h0 = 2 * e;
    const int o0 = h0 + 1;
    const int v2 = he_to[o0];

    const int e1 = new_edge(v, v2);
    const int t1 = e1 ^ 1;

    const int f0 = he_face[h0];
    const int f3 = he_face[o0];

    v_he[v] = h0;
    he_to[o0] = v;

    if (f0 >= 0) {
      const int h1 = he_next[h0];
      const int h2 = he_next[h1];
      const int v1 = he_to[h1];
      const int e0 = new_edge(v, v1);
      const int t0 = e0 ^ 1;
      const int f1 = new_face();

      f_he[f0] = h0;
      f_he[f1] = h2;
      he_face[h1] = f0;
      he_face[t0] = f0;
      he_face[h0] = f0;
      he_face[h2] = f1;
      he_face[t1] = f1;
      he_face[e0] = f1;
      set_next(h0, h1);
      set_next(h1, t0);
      set_next(t0, h0);
      set_next(e0, h2);
      set_next(h2, t1);
      set_next(t1, e0);
    }
    else {
      set_next(he_prev[h0], t1);
      set_next(t1, h0);
    }

    if (f3 >= 0) {
      const int o1 = he_next[o0];
      const int o2 = he_next[o1];
      const int v3 = he_to[o1];
      const int e2 = new_edge(v, v3);
      const int t2 = e2 ^ 1;
      const int f2 = new_face();

      f_he[f2] = o1;
      f_he[f3] = o0;
      he_face[o1] = f2;
      he_face[t2] = f2;
      he_face[e1] = f2;
      he_face[o2] = f3;
      he_face[o0] = f3;
      he_face[e2] = f3;
      set_next(e1, o1);
      set_next(o1, t2);
      set_next(t2, e1);
      set_next(o0, e2);
      set_next(e2, o2);
      set_next(o2, o0);
    }
    else {
      set_next(e1, he_next[o0]);
      set_next(o0, e1);
      v_he[v] = e1;
    }

    if (v_he[v2] == h0) {
      v_he[v2] = t1;
    }
    return e1 >> 1;
  }

  /** Can half-edge \a h be collapsed (its start merged into its end) without breaking the
   * manifold? */
  bool is_collapse_ok(const int h) const
  {
    const int o = h ^ 1;
    const int v0 = he_to[o];
    const int v1 = he_to[h];
    if (e_flag[h >> 1] & FLAG_DELETED) {
      return false;
    }

    int vl = -1;
    int vr = -1;
    if (he_face[h] >= 0) {
      const int h1 = he_next[h];
      const int h2 = he_next[h1];
      vl = he_to[h1];
      if (he_face[h1 ^ 1] < 0 && he_face[h2 ^ 1] < 0) {
        return false;
      }
    }
    if (he_face[o] >= 0) {
      const int h1 = he_next[o];
      const int h2 = he_next[h1];
      vr = he_to[h1];
      if (he_face[h1 ^ 1] < 0 && he_face[h2 ^ 1] < 0) {
        return false;
      }
    }
    if (vl == vr) {
      return false;
    }
    if (vert_is_boundary(v0) && vert_is_boundary(v1) && he_face[h] >= 0 && he_face[o] >= 0) {
      return false;
    }

    /* The one-rings of v0 and v1 may only share vl and vr. */
    bool ok = true;
    foreach_outgoing(v0, [&](const int g) {
      const int vv = he_to[g];
      if (ok && vv != v1 && vv != vl && vv != vr && find_halfedge(vv, v1) >= 0) {
        ok = false;
      }
    });
    return ok;
  }

  void remove_edge_helper(const int h)
  {
    const int hn = he_next[h];
    const int hp = he_prev[h];
    const int o = h ^ 1;
    const int on = he_next[o];
    const int op = he_prev[o];
    const int fh = he_face[h];
    const int fo = he_face[o];
    const int vh = he_to[h];
    const int vo = he_to[o];

    /* Everything that pointed at the removed vertex now points at the kept one. */
    {
      const int start = v_he[vo];
      int g = start;
      int guard = 0;
      do {
        he_to[g ^ 1] = vh;
        g = he_next[g ^ 1];
      } while (g != start && ++guard < 1000000);
    }

    set_next(hp, hn);
    set_next(op, on);
    if (fh >= 0) {
      f_he[fh] = hn;
    }
    if (fo >= 0) {
      f_he[fo] = on;
    }
    if (v_he[vh] == o) {
      v_he[vh] = hn;
    }
    adjust_outgoing(vh);
    v_he[vo] = -1;
    v_flag[vo] |= FLAG_DELETED;
    e_flag[h >> 1] |= FLAG_DELETED;
  }

  void remove_loop_helper(const int h)
  {
    const int h0 = h;
    const int h1 = he_next[h0];
    const int o0 = h0 ^ 1;
    const int o1 = h1 ^ 1;
    const int v0 = he_to[h0];
    const int v1 = he_to[h1];
    const int fh = he_face[h0];
    const int fo = he_face[o0];

    set_next(h1, he_next[o0]);
    set_next(he_prev[o0], h1);
    he_face[h1] = fo;
    v_he[v0] = h1;
    adjust_outgoing(v0);
    v_he[v1] = o1;
    adjust_outgoing(v1);
    if (fo >= 0 && f_he[fo] == o0) {
      f_he[fo] = h1;
    }
    if (fh >= 0) {
      f_flag[fh] |= FLAG_DELETED;
    }
    e_flag[h0 >> 1] |= FLAG_DELETED;
  }

  /** Merge the start of \a h into its end. Check #is_collapse_ok first. */
  void collapse(const int h)
  {
    const int h1 = he_prev[h];
    const int o0 = h ^ 1;
    const int o1 = he_next[o0];
    remove_edge_helper(h);
    if (he_next[he_next[h1]] == h1) {
      remove_loop_helper(h1);
    }
    if (he_next[he_next[o1]] == o1) {
      remove_loop_helper(o1);
    }
  }

  bool is_flip_ok(const int e) const
  {
    if ((e_flag[e] & FLAG_DELETED) || edge_is_boundary(e)) {
      return false;
    }
    const int v0 = he_to[he_next[2 * e]];
    const int v1 = he_to[he_next[2 * e + 1]];
    if (v0 == v1) {
      return false;
    }
    return find_halfedge(v0, v1) < 0;
  }

  void flip(const int e)
  {
    const int a0 = 2 * e;
    const int b0 = a0 + 1;
    const int a1 = he_next[a0];
    const int a2 = he_next[a1];
    const int b1 = he_next[b0];
    const int b2 = he_next[b1];
    const int va0 = he_to[a0];
    const int va1 = he_to[a1];
    const int vb0 = he_to[b0];
    const int vb1 = he_to[b1];
    const int fa = he_face[a0];
    const int fb = he_face[b0];

    he_to[a0] = va1;
    he_to[b0] = vb1;
    set_next(a0, a2);
    set_next(a2, b1);
    set_next(b1, a0);
    set_next(b0, b2);
    set_next(b2, a1);
    set_next(a1, b0);
    he_face[a1] = fb;
    he_face[b1] = fa;
    f_he[fa] = a0;
    f_he[fb] = b0;
    if (v_he[va0] == b0) {
      v_he[va0] = a1;
    }
    if (v_he[vb0] == a0) {
      v_he[vb0] = b1;
    }
  }

  /** Remove deleted elements and renumber everything that is left. */
  void garbage_collect()
  {
    const int nv = verts_num();
    const int ne = edges_num();
    const int nf = faces_num();
    std::vector<int> vmap(nv, -1), emap(ne, -1), fmap(nf, -1);
    int cv = 0, ce = 0, cf = 0;
    for (int v = 0; v < nv; v++) {
      if (!(v_flag[v] & FLAG_DELETED)) {
        vmap[v] = cv++;
      }
    }
    for (int e = 0; e < ne; e++) {
      if (!(e_flag[e] & FLAG_DELETED)) {
        emap[e] = ce++;
      }
    }
    for (int f = 0; f < nf; f++) {
      if (!(f_flag[f] & FLAG_DELETED)) {
        fmap[f] = cf++;
      }
    }
    if (cv == nv && ce == ne && cf == nf) {
      return;
    }
    auto hmap = [&](const int h) { return (h < 0) ? -1 : 2 * emap[h >> 1] + (h & 1); };

    std::vector<V3> pos2(cv);
    std::vector<int> v_he2(cv);
    std::vector<uint8_t> v_flag2(cv);
    for (int v = 0; v < nv; v++) {
      if (vmap[v] >= 0) {
        pos2[vmap[v]] = pos[v];
        v_he2[vmap[v]] = hmap(v_he[v]);
        v_flag2[vmap[v]] = v_flag[v];
      }
    }
    std::vector<int> to2(2 * size_t(ce)), next2(2 * size_t(ce)), prev2(2 * size_t(ce)),
        face2(2 * size_t(ce));
    std::vector<uint8_t> e_flag2(ce);
    for (int e = 0; e < ne; e++) {
      if (emap[e] < 0) {
        continue;
      }
      e_flag2[emap[e]] = e_flag[e];
      for (int k = 0; k < 2; k++) {
        const int h = 2 * e + k;
        const int nh = 2 * emap[e] + k;
        to2[nh] = vmap[he_to[h]];
        next2[nh] = hmap(he_next[h]);
        prev2[nh] = hmap(he_prev[h]);
        face2[nh] = (he_face[h] >= 0) ? fmap[he_face[h]] : -1;
      }
    }
    std::vector<int> f_he2(cf);
    for (int f = 0; f < nf; f++) {
      if (fmap[f] >= 0) {
        f_he2[fmap[f]] = hmap(f_he[f]);
      }
    }

    pos.swap(pos2);
    v_he.swap(v_he2);
    v_flag.swap(v_flag2);
    he_to.swap(to2);
    he_next.swap(next2);
    he_prev.swap(prev2);
    he_face.swap(face2);
    e_flag.swap(e_flag2);
    f_he.swap(f_he2);
    f_flag.assign(cf, 0);
  }

  V3 face_normal_unnormalized(const int f) const
  {
    const int h = f_he[f];
    const V3 &a = pos[he_to[h]];
    const V3 &b = pos[he_to[he_next[h]]];
    const V3 &c = pos[he_to[he_next[he_next[h]]]];
    return cross(b - a, c - a);
  }

#ifdef ISOREMESH_STANDALONE
  std::string validate() const
  {
    const int ne = edges_num();
    std::vector<int> out_count(verts_num(), 0);
    for (int e = 0; e < ne; e++) {
      if (e_flag[e] & FLAG_DELETED) {
        continue;
      }
      for (int k = 0; k < 2; k++) {
        const int h = 2 * e + k;
        const int n = he_next[h];
        const int p = he_prev[h];
        if (n < 0 || p < 0 || n >= 2 * ne || p >= 2 * ne) {
          return "half-edge " + std::to_string(h) + " has no next/prev";
        }
        if ((e_flag[n >> 1] & FLAG_DELETED) || (e_flag[p >> 1] & FLAG_DELETED)) {
          return "half-edge " + std::to_string(h) + " links to a deleted edge";
        }
        if (he_prev[n] != h || he_next[p] != h) {
          return "next/prev mismatch at half-edge " + std::to_string(h);
        }
        const int v = he_to[h];
        if (v < 0 || v >= verts_num() || (v_flag[v] & FLAG_DELETED)) {
          return "half-edge " + std::to_string(h) + " points at a bad vertex";
        }
        if (from(n) != v) {
          return "half-edge chain broken at " + std::to_string(h);
        }
        if (v == from(h)) {
          return "loop edge at half-edge " + std::to_string(h);
        }
        out_count[from(h)]++;
        const int f = he_face[h];
        if (f >= 0) {
          if (f >= faces_num() || (f_flag[f] & FLAG_DELETED)) {
            return "half-edge " + std::to_string(h) + " has a bad face";
          }
          if (he_face[n] != f || he_next[he_next[n]] != h) {
            return "face " + std::to_string(f) + " is not a triangle";
          }
        }
      }
    }
    for (int v = 0; v < verts_num(); v++) {
      if (v_flag[v] & FLAG_DELETED) {
        continue;
      }
      const int h = v_he[v];
      if (h < 0) {
        return "vertex " + std::to_string(v) + " is isolated";
      }
      if (from(h) != v) {
        return "vertex " + std::to_string(v) + " has a foreign half-edge";
      }
      int count = 0;
      bool has_boundary = false;
      foreach_outgoing(v, [&](const int g) {
        count++;
        has_boundary |= he_face[g] < 0;
      });
      if (count != out_count[v]) {
        return "vertex " + std::to_string(v) + " is not manifold (" + std::to_string(count) +
               " of " + std::to_string(out_count[v]) + " edges reachable)";
      }
      if (has_boundary && he_face[h] >= 0) {
        return "boundary vertex " + std::to_string(v) + " does not store its boundary half-edge";
      }
    }
    for (int f = 0; f < faces_num(); f++) {
      if (f_flag[f] & FLAG_DELETED) {
        continue;
      }
      if (f_he[f] < 0 || he_face[f_he[f]] != f) {
        return "face " + std::to_string(f) + " has a bad half-edge";
      }
    }
    return "";
  }
#endif
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name Remeshing
 * \{ */

inline uint64_t edge_key(int a, int b)
{
  if (a > b) {
    std::swap(a, b);
  }
  return (uint64_t(uint32_t(a)) << 32) | uint64_t(uint32_t(b));
}

class Remesher {
  HalfedgeMesh m_;
  Params params_;
  float long_sq_ = 0.0f;
  float short_sq_ = 0.0f;
  float corner_cos_ = 0.0f;

  NearestBVH surface_;
  NearestBVH features_;

  /* Adaptive edge length: target length per vertex of the mesh being remeshed (the field
   * itself is in sizing_cells_). */
  bool adaptive_ = false;
  std::vector<float> size_;

 public:
  explicit Remesher(const Params &params) : params_(params)
  {
    const float l = params.edge_length;
    long_sq_ = (4.0f / 3.0f * l) * (4.0f / 3.0f * l);
    short_sq_ = (4.0f / 5.0f * l) * (4.0f / 5.0f * l);
    /* Feature lines that turn more than this at a vertex make it a corner. */
    const float corner_angle = params.keep_sharp ? params.sharp_angle : 0.785398f;
    corner_cos_ = std::cos(std::clamp(corner_angle, 0.0f, 3.14159265f));
    adaptive_ = params.adaptivity > 0.0f;
  }

  std::string run(const Input &input, Output &output)
  {
    std::unordered_map<uint64_t, int> edge_of_pair;
    std::string error = build(input, edge_of_pair);
    if (!error.empty()) {
      return error;
    }
    if (m_.faces_num() == 0) {
      return "Mesh has no faces";
    }

    mark_features(input, edge_of_pair);
    build_reference();
    if (!check("build")) {
      return validation_error();
    }

    /* Refuse sizes that would run out of memory or take forever. */
    double triangles = 0.0;
    for (int f = 0; f < m_.faces_num(); f++) {
      const double area = 0.5 * double(length(m_.face_normal_unnormalized(f)));
      double l = params_.edge_length;
      if (adaptive_) {
        const int h = m_.f_he[f];
        const V3 center = (m_.pos[m_.he_to[h]] + m_.pos[m_.he_to[m_.he_next[h]]] +
                           m_.pos[m_.he_to[m_.he_next[m_.he_next[h]]]]) *
                          (1.0f / 3.0f);
        l = sizing_at(center);
      }
      triangles += area / (0.4330127 * l * l);
    }
    if (triangles > double(params_.max_triangles)) {
      return adaptive_ ? "Edge Length is too small or Adaptivity too high for this mesh" :
                         "Edge Length is too small for this mesh";
    }

    for (int it = 0; it < params_.iterations; it++) {
      refresh_sizing();
      split_long_edges();
      if (!check("split")) {
        return validation_error();
      }
      collapse_short_edges();
      if (!check("collapse")) {
        return validation_error();
      }
      m_.garbage_collect();
      if (!check("gc")) {
        return validation_error();
      }
      flip_edges();
      if (!check("flip")) {
        return validation_error();
      }
      tangential_smoothing(5);
    }
    if (params_.iterations > 0) {
      remove_caps();
    }
    m_.garbage_collect();
    if (!check("final")) {
      return validation_error();
    }

    write_output(output);
    return "";
  }

 private:
  /* ----- Validation hooks (standalone tests only). ----- */

  bool check([[maybe_unused]] const char *step)
  {
#ifdef ISOREMESH_STANDALONE
    if (debug_validation_error != nullptr && debug_validation_error->empty()) {
      const std::string err = m_.validate();
      if (!err.empty()) {
        *debug_validation_error = std::string(step) + ": " + err;
        return false;
      }
    }
#endif
    return true;
  }

  std::string validation_error() const
  {
#ifdef ISOREMESH_STANDALONE
    if (debug_validation_error != nullptr) {
      return *debug_validation_error;
    }
#endif
    return "Internal error";
  }

  /* ----- Building the half-edge mesh from triangles. ----- */

  /**
   * Faces that cannot be added without breaking the manifold (a third face on an edge, or a face
   * whose winding disagrees with its neighbor) are added again on separate copies of their
   * vertices, so no geometry is lost. Vertices where several separate fans of faces meet (a
   * "bow tie") are split into one vertex per fan.
   */
  std::string build(const Input &input,
                    std::unordered_map<uint64_t, int> &edge_of_pair)
  {
    const int nv = input.verts_num;
    for (int v = 0; v < nv; v++) {
      const float *p = input.positions[v];
      m_.add_vertex(V3(p[0], p[1], p[2]));
    }
    edge_of_pair.reserve(size_t(input.tris_num) * 2);

    std::vector<int> pending;
    pending.reserve(input.tris_num);
    for (int t = 0; t < input.tris_num; t++) {
      const int *tri = input.tris[t];
      if (tri[0] < 0 || tri[1] < 0 || tri[2] < 0 || tri[0] >= nv || tri[1] >= nv ||
          tri[2] >= nv)
      {
        continue;
      }
      if (tri[0] == tri[1] || tri[1] == tri[2] || tri[2] == tri[0]) {
        continue;
      }
      pending.push_back(t);
    }

    const std::vector<bool> flipped = consistent_orientation(input, pending);

    std::vector<int> deferred;
    for (int layer = 0; layer < 8 && !pending.empty(); layer++) {
      std::unordered_map<int, int> copy_of_vertex;
      for (const int t : pending) {
        int v[3];
        for (int k = 0; k < 3; k++) {
          v[k] = input.tris[t][flipped[t] ? 2 - k : k];
          if (layer > 0) {
            auto it = copy_of_vertex.find(v[k]);
            if (it == copy_of_vertex.end()) {
              it = copy_of_vertex.emplace(v[k], m_.add_vertex(m_.pos[v[k]])).first;
            }
            v[k] = it->second;
          }
        }

        bool conflict = false;
        bool duplicate = false;
        for (int k = 0; k < 3 && !conflict; k++) {
          const int a = v[k];
          const int b = v[(k + 1) % 3];
          const auto it = edge_of_pair.find(edge_key(a, b));
          if (it == edge_of_pair.end()) {
            continue;
          }
          const int e = it->second;
          const int h = (m_.he_to[2 * e] == b) ? 2 * e : 2 * e + 1;
          if (m_.he_face[h] >= 0) {
            conflict = true;
            /* An exact copy of an existing face is simply dropped. */
            for (int side = 0; side < 2; side++) {
              const int g = 2 * e + side;
              if (m_.he_face[g] < 0) {
                continue;
              }
              const int third = m_.he_to[m_.he_next[g]];
              if (third == v[(k + 2) % 3]) {
                duplicate = true;
              }
            }
          }
        }
        if (duplicate) {
          continue;
        }
        if (conflict) {
          deferred.push_back(t);
          continue;
        }

        const int f = m_.new_face();
        int hs[3];
        for (int k = 0; k < 3; k++) {
          const int a = v[k];
          const int b = v[(k + 1) % 3];
          const uint64_t key = edge_key(a, b);
          auto it = edge_of_pair.find(key);
          int h;
          if (it == edge_of_pair.end()) {
            h = m_.new_edge(a, b);
            edge_of_pair.emplace(key, h >> 1);
          }
          else {
            const int e = it->second;
            h = (m_.he_to[2 * e] == b) ? 2 * e : 2 * e + 1;
          }
          m_.he_face[h] = f;
          hs[k] = h;
        }
        for (int k = 0; k < 3; k++) {
          m_.set_next(hs[k], hs[(k + 1) % 3]);
        }
        m_.f_he[f] = hs[0];
      }
      pending.swap(deferred);
      deferred.clear();
    }

    split_nonmanifold_vertices();
    return link_boundaries();
  }

  /**
   * Imported meshes often have some faces wound the wrong way. Walk each connected piece across
   * its manifold edges and decide per triangle whether to reverse it, so neighbors agree. Each
   * piece keeps the winding most of its triangles already had.
   */
  static std::vector<bool> consistent_orientation(const Input &input, const std::vector<int> &tris)
  {
    std::vector<bool> flipped(input.tris_num, false);

    struct Corner {
      uint64_t key;
      int tri;
      int k;
    };
    std::vector<Corner> corners;
    corners.reserve(tris.size() * 3);
    for (const int t : tris) {
      for (int k = 0; k < 3; k++) {
        corners.push_back({edge_key(input.tris[t][k], input.tris[t][(k + 1) % 3]), t, k});
      }
    }
    std::sort(corners.begin(), corners.end(), [](const Corner &a, const Corner &b) {
      return a.key < b.key || (a.key == b.key && a.tri < b.tri);
    });

    /* Neighbor of (tri, k) across that edge, only where exactly two triangles share it. */
    std::vector<int> neighbor(size_t(input.tris_num) * 3, -1);
    for (size_t i = 0; i < corners.size();) {
      size_t j = i;
      while (j < corners.size() && corners[j].key == corners[i].key) {
        j++;
      }
      if (j - i == 2) {
        neighbor[size_t(corners[i].tri) * 3 + corners[i].k] = corners[i + 1].tri * 3 +
                                                               corners[i + 1].k;
        neighbor[size_t(corners[i + 1].tri) * 3 + corners[i + 1].k] = corners[i].tri * 3 +
                                                                       corners[i].k;
      }
      i = j;
    }

    std::vector<char> visited(input.tris_num, 0);
    std::vector<int> stack;
    std::vector<int> component;
    for (const int seed : tris) {
      if (visited[seed]) {
        continue;
      }
      component.clear();
      visited[seed] = 1;
      stack.push_back(seed);
      while (!stack.empty()) {
        const int t = stack.back();
        stack.pop_back();
        component.push_back(t);
        for (int k = 0; k < 3; k++) {
          const int nb = neighbor[size_t(t) * 3 + k];
          if (nb < 0) {
            continue;
          }
          const int u = nb / 3;
          if (visited[u]) {
            continue;
          }
          /* Edge k of t runs a -> b in t's input winding. Consistent neighbors run it b -> a. */
          const int a = input.tris[t][k];
          const int nk = nb % 3;
          const bool same_direction = input.tris[u][nk] == a;
          flipped[u] = same_direction ? !flipped[t] : flipped[t];
          visited[u] = 1;
          stack.push_back(u);
        }
      }
      int reversed = 0;
      for (const int t : component) {
        reversed += flipped[t] ? 1 : 0;
      }
      if (2 * reversed > int(component.size())) {
        for (const int t : component) {
          flipped[t] = !flipped[t];
        }
      }
    }
    return flipped;
  }

  void split_nonmanifold_vertices()
  {
    const int nh = int(m_.he_to.size());
    std::vector<int> parent(nh);
    std::iota(parent.begin(), parent.end(), 0);
    auto find = [&](int x) {
      while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
      }
      return x;
    };
    /* Two face corners at the same vertex belong to the same fan when they share an edge. */
    for (int h = 0; h < nh; h++) {
      if (m_.he_face[h] < 0) {
        continue;
      }
      const int o = m_.he_next[h] ^ 1;
      if (m_.he_face[o] >= 0) {
        const int ra = find(h);
        const int rb = find(o);
        if (ra != rb) {
          parent[ra] = rb;
        }
      }
    }

    const std::vector<int> original_to = m_.he_to;
    std::vector<int> first_root(m_.verts_num(), -1);
    std::unordered_map<int, int> vertex_of_root;
    for (int h = 0; h < nh; h++) {
      if (m_.he_face[h] < 0) {
        continue;
      }
      const int v = original_to[h];
      const int r = find(h);
      if (first_root[v] == -1) {
        first_root[v] = r;
      }
      if (first_root[v] == r) {
        continue;
      }
      auto it = vertex_of_root.find(r);
      if (it == vertex_of_root.end()) {
        it = vertex_of_root.emplace(r, m_.add_vertex(m_.pos[v])).first;
      }
      m_.he_to[h] = it->second;
      m_.he_to[m_.he_next[h] ^ 1] = it->second;
    }
  }

  std::string link_boundaries()
  {
    const int nh = int(m_.he_to.size());
    std::vector<int> boundary_out(m_.verts_num(), -1);
    for (int h = 0; h < nh; h++) {
      if (m_.he_face[h] < 0) {
        const int v = m_.from(h);
        if (boundary_out[v] >= 0) {
          return "Mesh could not be made manifold";
        }
        boundary_out[v] = h;
      }
    }
    for (int h = 0; h < nh; h++) {
      if (m_.he_face[h] < 0) {
        const int next = boundary_out[m_.he_to[h]];
        if (next < 0) {
          return "Mesh could not be made manifold";
        }
        m_.set_next(h, next);
      }
    }
    for (int h = 0; h < nh; h++) {
      const int v = m_.from(h);
      if (m_.v_he[v] < 0) {
        m_.v_he[v] = h;
      }
    }
    for (int v = 0; v < m_.verts_num(); v++) {
      if (boundary_out[v] >= 0) {
        m_.v_he[v] = boundary_out[v];
      }
      if (m_.v_he[v] < 0) {
        /* Unused or loose vertex. */
        m_.v_flag[v] |= FLAG_DELETED;
      }
    }
    m_.garbage_collect();
    return "";
  }

  /* ----- Features and the reference surface. ----- */

  void mark_features(const Input &input, const std::unordered_map<uint64_t, int> &edge_of_pair)
  {
    const float sharp_cos = std::cos(std::clamp(params_.sharp_angle, 0.0f, 3.14159265f));
    const int ne = m_.edges_num();
    std::vector<V3> face_normal(m_.faces_num());
    for (int f = 0; f < m_.faces_num(); f++) {
      face_normal[f] = normalized(m_.face_normal_unnormalized(f));
    }
    for (int e = 0; e < ne; e++) {
      if (m_.edge_is_boundary(e)) {
        m_.e_flag[e] |= FLAG_FEATURE;
      }
      else if (params_.keep_sharp) {
        const V3 &n0 = face_normal[m_.he_face[2 * e]];
        const V3 &n1 = face_normal[m_.he_face[2 * e + 1]];
        if (dot(n0, n1) < sharp_cos) {
          m_.e_flag[e] |= FLAG_FEATURE;
        }
      }
    }
    /* Edges marked sharp. The pair map is keyed by the original vertex indices; vertex
     * renumbering since then does not change edge indices before the first garbage collection,
     * but link_boundaries() may have collected loose vertices, which only renumbers vertices. */
    if (params_.keep_sharp && input.sharp_edges != nullptr) {
      for (int i = 0; i < input.sharp_edges_num; i++) {
        const auto it = edge_of_pair.find(edge_key(input.sharp_edges[i][0],
                                                   input.sharp_edges[i][1]));
        if (it != edge_of_pair.end() && it->second < ne) {
          m_.e_flag[it->second] |= FLAG_FEATURE;
        }
      }
    }
    /* Hard Edges are kept whether or not sharp edges are. */
    if (input.hard_edges != nullptr) {
      for (int i = 0; i < input.hard_edges_num; i++) {
        const auto it = edge_of_pair.find(edge_key(input.hard_edges[i][0],
                                                   input.hard_edges[i][1]));
        if (it != edge_of_pair.end() && it->second < ne) {
          m_.e_flag[it->second] |= FLAG_FEATURE;
        }
      }
    }
    update_vertex_features();
  }

  /** Feature vertices touch a feature edge. Corners (anything but a smooth pass-through of
   * exactly two feature edges) are locked. */
  void update_vertex_features()
  {
    for (int v = 0; v < m_.verts_num(); v++) {
      if (m_.v_flag[v] & FLAG_DELETED) {
        continue;
      }
      int count = 0;
      int nb[2] = {-1, -1};
      m_.foreach_outgoing(v, [&](const int h) {
        if (m_.e_flag[h >> 1] & FLAG_FEATURE) {
          if (count < 2) {
            nb[count] = m_.he_to[h];
          }
          count++;
        }
      });
      uint8_t flag = m_.v_flag[v] & ~(FLAG_FEATURE | FLAG_LOCKED);
      if (count > 0) {
        flag |= FLAG_FEATURE;
      }
      if (count == 1 || count > 2) {
        flag |= FLAG_LOCKED;
      }
      else if (count == 2) {
        const V3 d0 = normalized(m_.pos[nb[0]] - m_.pos[v]);
        const V3 d1 = normalized(m_.pos[nb[1]] - m_.pos[v]);
        /* A straight feature line has d0 == -d1. */
        if (-dot(d0, d1) < corner_cos_) {
          flag |= FLAG_LOCKED;
        }
      }
      m_.v_flag[v] = flag;
    }
  }

  void build_reference()
  {
    std::vector<V3> tri_corners;
    tri_corners.reserve(size_t(m_.faces_num()) * 3);
    for (int f = 0; f < m_.faces_num(); f++) {
      const int h = m_.f_he[f];
      tri_corners.push_back(m_.pos[m_.he_to[h]]);
      tri_corners.push_back(m_.pos[m_.he_to[m_.he_next[h]]]);
      tri_corners.push_back(m_.pos[m_.he_to[m_.he_next[m_.he_next[h]]]]);
    }
    surface_.build(std::move(tri_corners), false);

    std::vector<V3> seg_corners;
    for (int e = 0; e < m_.edges_num(); e++) {
      if (m_.e_flag[e] & FLAG_FEATURE) {
        const V3 &a = m_.pos[m_.he_to[2 * e]];
        const V3 &b = m_.pos[m_.he_to[2 * e + 1]];
        seg_corners.push_back(a);
        seg_corners.push_back(b);
        seg_corners.push_back(b);
      }
    }
    features_.build(std::move(seg_corners), true);

    if (adaptive_) {
      build_sizing();
    }
  }

  /**
   * Adaptive edge length, as a field on a grid of cells half an Edge Length wide.
   *
   * The curvature is measured at the scale of the new triangles, not of the input's own (which
   * may be tiny, or slivers with unreliable normals): around each cell, the turning of the
   * surface across its smooth edges (angle x edge length) is divided by the surface area. For a
   * cylinder that gives 1 / radius, for a sphere 2 / radius. Feature edges are left out, since
   * creases are kept as lines anyway. Areas and edges are spread over every cell they cross, so
   * large input triangles count everywhere they are, not only at their corners.
   *
   * The curvature gives each cell its target length; lengths then grow at most #gradation per
   * unit of distance from cell to cell, so big and small triangles blend.
   */
  struct SizingCell {
    double turning = 0.0;
    double area = 0.0;
    float size = 0.0f;
  };
  std::unordered_map<uint64_t, SizingCell> sizing_cells_;
  float sizing_inv_cell_ = 0.0f;

  static uint64_t sizing_key(const int x, const int y, const int z)
  {
    return (uint64_t(uint32_t(x) & 0x1FFFFFu) << 42) | (uint64_t(uint32_t(y) & 0x1FFFFFu) << 21) |
           uint64_t(uint32_t(z) & 0x1FFFFFu);
  }

  void sizing_cell_of(const V3 &p, int r_xyz[3]) const
  {
    r_xyz[0] = int(std::floor(p.x * sizing_inv_cell_));
    r_xyz[1] = int(std::floor(p.y * sizing_inv_cell_));
    r_xyz[2] = int(std::floor(p.z * sizing_inv_cell_));
  }

  void build_sizing()
  {
    const float l_max = params_.edge_length;
    const float a = std::clamp(params_.adaptivity, 0.0f, 1.0f);
    const float l_min = l_max * 0.05f;
    const float cell = 0.5f * l_max;
    sizing_inv_cell_ = 1.0f / cell;
    /* Spacing of the sample points spread over triangles and edges. */
    const float step = 0.5f * cell;

    auto add = [&](const V3 &q, const double turning, const double area) {
      int c[3];
      sizing_cell_of(q, c);
      SizingCell &sc = sizing_cells_[sizing_key(c[0], c[1], c[2])];
      sc.turning += turning;
      sc.area += area;
    };

    std::vector<V3> face_normal(m_.faces_num());
    std::vector<float> face_area(m_.faces_num());
    for (int f = 0; f < m_.faces_num(); f++) {
      const int h = m_.f_he[f];
      const V3 &p0 = m_.pos[m_.he_to[h]];
      const V3 &p1 = m_.pos[m_.he_to[m_.he_next[h]]];
      const V3 &p2 = m_.pos[m_.he_to[m_.he_next[m_.he_next[h]]]];
      const V3 n = cross(p1 - p0, p2 - p0);
      face_area[f] = 0.5f * length(n);
      face_normal[f] = normalized(n);
      /* Points on a regular barycentric grid, each carrying an equal share of the area. */
      const float longest = std::sqrt(
          std::max({length_sq(p1 - p0), length_sq(p2 - p1), length_sq(p0 - p2)}));
      const int n_div = std::clamp(int(std::ceil(longest / step)), 1, 2048);
      const int count = (n_div + 1) * (n_div + 2) / 2;
      const double share = double(face_area[f]) / count;
      for (int i = 0; i <= n_div; i++) {
        for (int j = 0; j <= n_div - i; j++) {
          const float u = float(i) / n_div;
          const float v = float(j) / n_div;
          add(p0 + (p1 - p0) * u + (p2 - p0) * v, 0.0, share);
        }
      }
    }

    for (int e = 0; e < m_.edges_num(); e++) {
      if ((m_.e_flag[e] & (FLAG_DELETED | FLAG_FEATURE)) || m_.edge_is_boundary(e)) {
        continue;
      }
      const int f0 = m_.he_face[2 * e];
      const int f1 = m_.he_face[2 * e + 1];
      const V3 &pa = m_.pos[m_.he_to[2 * e]];
      const V3 &pb = m_.pos[m_.he_to[2 * e + 1]];
      const float len_sq = length_sq(pa - pb);
      /* Slivers have unreliable normals. */
      if (!(face_area[f0] > 1e-4f * len_sq) || !(face_area[f1] > 1e-4f * len_sq)) {
        continue;
      }
      const float angle = std::acos(
          std::clamp(dot(face_normal[f0], face_normal[f1]), -1.0f, 1.0f));
      if (!(angle > 0.0f)) {
        continue;
      }
      const float len = std::sqrt(len_sq);
      const int n_seg = std::clamp(int(std::ceil(len / step)), 1, 4096);
      const double share = double(angle) * len / n_seg;
      for (int i = 0; i < n_seg; i++) {
        add(pa + (pb - pa) * ((i + 0.5f) / n_seg), share, 0.0);
      }
    }

    /* Target length per cell from the cells around it. */
    std::vector<std::pair<uint64_t, std::array<int, 3>>> keys;
    keys.reserve(sizing_cells_.size());
    for (const auto &item : sizing_cells_) {
      const uint64_t k = item.first;
      /* Unpack the (sign-extended) cell coordinates. */
      auto unpack = [](const uint64_t bits) {
        const int32_t v = int32_t(uint32_t(bits & 0x1FFFFFu) << 11) >> 11;
        return int(v);
      };
      keys.push_back({k, {unpack(k >> 42), unpack(k >> 21), unpack(k)}});
    }
    for (const auto &[k, c] : keys) {
      double turning = 0.0;
      double area = 0.0;
      for (int dz = -1; dz <= 1; dz++) {
        for (int dy = -1; dy <= 1; dy++) {
          for (int dx = -1; dx <= 1; dx++) {
            const auto it = sizing_cells_.find(sizing_key(c[0] + dx, c[1] + dy, c[2] + dz));
            if (it != sizing_cells_.end()) {
              turning += it->second.turning;
              area += it->second.area;
            }
          }
        }
      }
      const float curvature = (area > 0.0) ? float(turning / area) : 0.0f;
      const float l = l_max / (1.0f + 2.0f * a * curvature * l_max);
      sizing_cells_[k].size = std::clamp(l, l_min, l_max);
    }

    /* Limit how fast the length grows from cell to cell. */
    const float gradation = 0.4f;
    for (int pass = 0; pass < 64; pass++) {
      bool changed = false;
      for (const auto &[k, c] : keys) {
        SizingCell &sc = sizing_cells_[k];
        for (int dz = -1; dz <= 1; dz++) {
          for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
              if (dx == 0 && dy == 0 && dz == 0) {
                continue;
              }
              const auto it = sizing_cells_.find(sizing_key(c[0] + dx, c[1] + dy, c[2] + dz));
              if (it == sizing_cells_.end()) {
                continue;
              }
              const float limit = it->second.size +
                                  gradation * cell * std::sqrt(float(dx * dx + dy * dy + dz * dz));
              if (sc.size > limit) {
                sc.size = limit;
                changed = true;
              }
            }
          }
        }
      }
      if (!changed) {
        break;
      }
    }
  }

  /** Target edge length at a point on (or near) the original surface. */
  float sizing_at(const V3 &p) const
  {
    int c[3];
    sizing_cell_of(p, c);
    const auto it = sizing_cells_.find(sizing_key(c[0], c[1], c[2]));
    if (it != sizing_cells_.end()) {
      return it->second.size;
    }
    /* Just outside the surface's cells: the smallest neighbor. */
    float size = params_.edge_length;
    for (int dz = -1; dz <= 1; dz++) {
      for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
          const auto jt = sizing_cells_.find(sizing_key(c[0] + dx, c[1] + dy, c[2] + dz));
          if (jt != sizing_cells_.end()) {
            size = std::min(size, jt->second.size);
          }
        }
      }
    }
    return size;
  }

  /** Look up the target length of every vertex (vertex numbers change between iterations). */
  void refresh_sizing()
  {
    if (!adaptive_) {
      return;
    }
    const int nv = m_.verts_num();
    size_.resize(nv);
    parallel_range(nv, [&](const int v) {
      size_[v] = (m_.v_flag[v] & FLAG_DELETED) ? params_.edge_length : sizing_at(m_.pos[v]);
    });
  }

  /** Target length of the edge between two vertices. */
  float edge_target(const int va, const int vb) const
  {
    if (!adaptive_) {
      return params_.edge_length;
    }
    return 0.5f * (size_[va] + size_[vb]);
  }

  float long_sq(const int va, const int vb) const
  {
    if (!adaptive_) {
      return long_sq_;
    }
    const float l = 4.0f / 3.0f * edge_target(va, vb);
    return l * l;
  }

  float short_sq(const int va, const int vb) const
  {
    if (!adaptive_) {
      return short_sq_;
    }
    const float l = 4.0f / 5.0f * edge_target(va, vb);
    return l * l;
  }

  void project(const int v)
  {
    const uint8_t flag = m_.v_flag[v];
    if (flag & (FLAG_DELETED | FLAG_LOCKED)) {
      return;
    }
    const NearestBVH &target = ((flag & FLAG_FEATURE) && !features_.empty()) ? features_ :
                                                                              surface_;
    V3 q;
    float d = std::numeric_limits<float>::max();
    if (target.nearest(m_.pos[v], q, d) >= 0) {
      m_.pos[v] = q;
    }
  }

  /* ----- The four remeshing steps. ----- */

  void split_long_edges()
  {
    for (int pass = 0; pass < 10; pass++) {
      bool any = false;
      const int ne = m_.edges_num();
      for (int e = 0; e < ne; e++) {
        if (m_.e_flag[e] & FLAG_DELETED) {
          continue;
        }
        const int va = m_.he_to[2 * e];
        const int vb = m_.he_to[2 * e + 1];
        if (length_sq(m_.pos[va] - m_.pos[vb]) <= long_sq(va, vb)) {
          continue;
        }
        const bool feature = (m_.e_flag[e] & FLAG_FEATURE) != 0;
        const int v = m_.add_vertex((m_.pos[va] + m_.pos[vb]) * 0.5f);
        const int e1 = m_.split(e, v);
        if (feature) {
          m_.e_flag[e1] |= FLAG_FEATURE;
          m_.v_flag[v] |= FLAG_FEATURE;
        }
        project(v);
        if (adaptive_) {
          size_.resize(m_.verts_num(), params_.edge_length);
          size_[v] = sizing_at(m_.pos[v]);
        }
        any = true;
      }
      if (!any) {
        break;
      }
    }
  }

  /** Would collapsing \a h fold or squash any of the triangles that survive? */
  bool collapse_keeps_shape(const int h) const
  {
    const int v0 = m_.from(h);
    const int v1 = m_.he_to[h];
    const V3 &p0 = m_.pos[v0];
    const V3 &p1 = m_.pos[v1];
    const float min_area2 = 1e-6f * short_sq_;
    bool ok = true;
    m_.foreach_outgoing(v0, [&](const int g) {
      if (!ok || m_.he_face[g] < 0) {
        return;
      }
      const int a = m_.he_to[g];
      const int b = m_.he_to[m_.he_next[g]];
      if (a == v1 || b == v1) {
        return;
      }
      if (length_sq(p1 - m_.pos[a]) > long_sq(v1, a)) {
        ok = false;
        return;
      }
      const V3 n_old = cross(m_.pos[a] - p0, m_.pos[b] - p0);
      const V3 n_new = cross(m_.pos[a] - p1, m_.pos[b] - p1);
      const float l_new = length(n_new);
      if (l_new < min_area2 || dot(n_old, n_new) < 0.35f * length(n_old) * l_new) {
        ok = false;
      }
    });
    if (ok) {
      /* Also the boundary neighbor, which has no face on this side. */
      m_.foreach_outgoing(v0, [&](const int g) {
        if (ok && m_.he_to[g] != v1 &&
            length_sq(p1 - m_.pos[m_.he_to[g]]) > long_sq(v1, m_.he_to[g]))
        {
          ok = false;
        }
      });
    }
    return ok;
  }

  bool features_allow_collapse(const int h) const
  {
    /* The edges that disappear next to the removed vertex must not be features. */
    if (m_.he_face[h] >= 0 && (m_.e_flag[m_.he_prev[h] >> 1] & FLAG_FEATURE)) {
      return false;
    }
    const int o = h ^ 1;
    if (m_.he_face[o] >= 0 && (m_.e_flag[m_.he_next[o] >> 1] & FLAG_FEATURE)) {
      return false;
    }
    return true;
  }

  void collapse_short_edges()
  {
    const int ne = m_.edges_num();
    for (int e = 0; e < ne; e++) {
      if (m_.e_flag[e] & FLAG_DELETED) {
        continue;
      }
      /* h10 goes v1 -> v0, h01 goes v0 -> v1. Collapsing h01 removes v0. */
      const int h10 = 2 * e;
      const int h01 = 2 * e + 1;
      const int v0 = m_.he_to[h10];
      const int v1 = m_.he_to[h01];
      if (length_sq(m_.pos[v0] - m_.pos[v1]) >= short_sq(v0, v1)) {
        continue;
      }

      const bool b0 = m_.vert_is_boundary(v0);
      const bool b1 = m_.vert_is_boundary(v1);
      const uint8_t fl0 = m_.v_flag[v0];
      const uint8_t fl1 = m_.v_flag[v1];
      const bool l0 = fl0 & FLAG_LOCKED;
      const bool l1 = fl1 & FLAG_LOCKED;
      const bool f0 = fl0 & FLAG_FEATURE;
      const bool f1 = fl1 & FLAG_FEATURE;
      bool col01 = true; /* Remove v0. */
      bool col10 = true; /* Remove v1. */

      if (b0 && b1) {
        if (!m_.edge_is_boundary(e)) {
          continue;
        }
      }
      else if (b0) {
        col01 = false;
      }
      else if (b1) {
        col10 = false;
      }

      if (l0 && l1) {
        continue;
      }
      if (l0) {
        col01 = false;
      }
      if (l1) {
        col10 = false;
      }

      if (f0 && f1) {
        if (!(m_.e_flag[e] & FLAG_FEATURE)) {
          continue;
        }
        col01 = col01 && features_allow_collapse(h01);
        col10 = col10 && features_allow_collapse(h10);
      }
      else if (f0) {
        col01 = false;
      }
      else if (f1) {
        col10 = false;
      }

      col01 = col01 && m_.is_collapse_ok(h01);
      col10 = col10 && m_.is_collapse_ok(h10);

      if (col01 && col10) {
        /* Keep the vertex with more neighbors. */
        if (m_.valence(v0) < m_.valence(v1)) {
          col10 = false;
        }
        else {
          col01 = false;
        }
      }

      if (col10 && collapse_keeps_shape(h10)) {
        m_.collapse(h10);
      }
      else if (col01 && collapse_keeps_shape(h01)) {
        m_.collapse(h01);
      }
    }
  }

  /** Would flipping \a e fold the surface? */
  bool flip_keeps_shape(const int e) const
  {
    const int a0 = 2 * e;
    const int b0 = a0 + 1;
    const V3 &pa = m_.pos[m_.he_to[a0]];
    const V3 &pb = m_.pos[m_.he_to[b0]];
    const V3 &qa = m_.pos[m_.he_to[m_.he_next[a0]]];
    const V3 &qb = m_.pos[m_.he_to[m_.he_next[b0]]];
    /* Before: (pb, pa, qa) and (pa, pb, qb). After: (qb, qa, pb) and (qa, qb, pa). */
    const V3 n0 = normalized(cross(pa - pb, qa - pb));
    const V3 n1 = normalized(cross(pb - pa, qb - pa));
    const V3 m0 = cross(qa - qb, pb - qb);
    const V3 m1 = cross(qb - qa, pa - qa);
    const float l0 = length(m0);
    const float l1 = length(m1);
    const float min_area2 = 1e-6f * short_sq_;
    if (l0 < min_area2 || l1 < min_area2) {
      return false;
    }
    const float dot_new = dot(m0, m1) / (l0 * l1);
    const float dot_old = dot(n0, n1);
    return dot_new > std::max(0.2f, dot_old - 0.4f);
  }

  void flip_edges()
  {
    const int nv = m_.verts_num();
    std::vector<int> valence(nv);
    std::vector<int> optimal(nv);
    for (int v = 0; v < nv; v++) {
      valence[v] = m_.valence(v);
      optimal[v] = m_.vert_is_boundary(v) ? 4 : 6;
    }
    for (int pass = 0; pass < 10; pass++) {
      bool any = false;
      for (int e = 0; e < m_.edges_num(); e++) {
        if (m_.e_flag[e] & (FLAG_DELETED | FLAG_FEATURE)) {
          continue;
        }
        if (m_.edge_is_boundary(e)) {
          continue;
        }
        const int v0 = m_.he_to[2 * e];
        const int v1 = m_.he_to[2 * e + 1];
        const int v2 = m_.he_to[m_.he_next[2 * e]];
        const int v3 = m_.he_to[m_.he_next[2 * e + 1]];

        const int d0 = valence[v0] - optimal[v0];
        const int d1 = valence[v1] - optimal[v1];
        const int d2 = valence[v2] - optimal[v2];
        const int d3 = valence[v3] - optimal[v3];
        const int before = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        const int after = (d0 - 1) * (d0 - 1) + (d1 - 1) * (d1 - 1) + (d2 + 1) * (d2 + 1) +
                          (d3 + 1) * (d3 + 1);
        if (before <= after) {
          continue;
        }
        if (!m_.is_flip_ok(e) || !flip_keeps_shape(e)) {
          continue;
        }
        m_.flip(e);
        valence[v0]--;
        valence[v1]--;
        valence[v2]++;
        valence[v3]++;
        any = true;
      }
      if (!any) {
        break;
      }
    }
  }

  V3 vertex_normal(const int v) const
  {
    V3 n;
    const V3 &p = m_.pos[v];
    m_.foreach_outgoing(v, [&](const int h) {
      if (m_.he_face[h] >= 0) {
        n += cross(m_.pos[m_.he_to[h]] - p, m_.pos[m_.he_to[m_.he_next[h]]] - p);
      }
    });
    return normalized(n);
  }

  void tangential_smoothing(const int sub_iterations)
  {
    const int nv = m_.verts_num();
    std::vector<V3> update(nv);
    const float lambda = std::clamp(params_.smoothing, 0.0f, 1.0f);

    for (int it = 0; it < sub_iterations && lambda > 0.0f; it++) {
      parallel_range(nv, [&](const int v) {
        update[v] = V3();
        const uint8_t flag = m_.v_flag[v];
        if (flag & (FLAG_DELETED | FLAG_LOCKED)) {
          return;
        }
        const V3 &p = m_.pos[v];
        if (flag & FLAG_FEATURE) {
          /* Slide along the feature line toward the middle of the two feature neighbors. */
          V3 u, t;
          float ww = 0.0f;
          int count = 0;
          m_.foreach_outgoing(v, [&](const int h) {
            if (!(m_.e_flag[h >> 1] & FLAG_FEATURE)) {
              return;
            }
            const V3 &q = m_.pos[m_.he_to[h]];
            const float w = length(q - p);
            u += (p + q) * (0.5f * w);
            ww += w;
            const V3 dir = normalized(q - p);
            t += (count == 0) ? dir : -dir;
            count++;
          });
          if (count != 2 || ww <= 0.0f) {
            return;
          }
          t = normalized(t);
          const V3 d = u * (1.0f / ww) - p;
          update[v] = t * dot(d, t);
          return;
        }
        /* Interior: area-weighted center of the surrounding triangles, kept in the tangent
         * plane so the surface does not shrink. */
        V3 u;
        float ww = 0.0f;
        m_.foreach_outgoing(v, [&](const int h) {
          if (m_.he_face[h] < 0) {
            return;
          }
          const V3 &q1 = m_.pos[m_.he_to[h]];
          const V3 &q2 = m_.pos[m_.he_to[m_.he_next[h]]];
          const float area = length(cross(q1 - p, q2 - p));
          u += (p + q1 + q2) * (area / 3.0f);
          ww += area;
        });
        if (ww <= 0.0f) {
          return;
        }
        V3 d = u * (1.0f / ww) - p;
        const V3 n = vertex_normal(v);
        d = d - n * dot(d, n);
        update[v] = d;
      });
      parallel_range(nv, [&](const int v) { m_.pos[v] += update[v] * lambda; });
    }
    parallel_range(nv, [&](const int v) { project(v); });
  }

  /** Flip away needle-like triangles with an angle above 170 degrees. */
  void remove_caps()
  {
    const float min_cos = std::cos(170.0f * 3.14159265f / 180.0f);
    for (int pass = 0; pass < 10; pass++) {
      bool any = false;
      for (int e = 0; e < m_.edges_num(); e++) {
        if ((m_.e_flag[e] & (FLAG_DELETED | FLAG_FEATURE)) || m_.edge_is_boundary(e)) {
          continue;
        }
        const V3 &a = m_.pos[m_.he_to[2 * e]];
        const V3 &c = m_.pos[m_.he_to[2 * e + 1]];
        const V3 &b = m_.pos[m_.he_to[m_.he_next[2 * e]]];
        const V3 &d = m_.pos[m_.he_to[m_.he_next[2 * e + 1]]];
        const float cos_b = dot(normalized(a - b), normalized(c - b));
        const float cos_d = dot(normalized(a - d), normalized(c - d));
        if (std::min(cos_b, cos_d) < min_cos && m_.is_flip_ok(e)) {
          m_.flip(e);
          any = true;
        }
      }
      if (!any) {
        break;
      }
    }
  }

  void write_output(Output &output) const
  {
    const int nv = m_.verts_num();
    const int nf = m_.faces_num();
    output.positions.resize(size_t(nv) * 3);
    for (int v = 0; v < nv; v++) {
      output.positions[size_t(v) * 3 + 0] = m_.pos[v].x;
      output.positions[size_t(v) * 3 + 1] = m_.pos[v].y;
      output.positions[size_t(v) * 3 + 2] = m_.pos[v].z;
    }
    output.tris.resize(size_t(nf) * 3);
    parallel_range(nf, [&](const int f) {
      const int h = m_.f_he[f];
      output.tris[size_t(f) * 3 + 0] = m_.he_to[h];
      output.tris[size_t(f) * 3 + 1] = m_.he_to[m_.he_next[h]];
      output.tris[size_t(f) * 3 + 2] = m_.he_to[m_.he_next[m_.he_next[h]]];
    });
    for (int e = 0; e < m_.edges_num(); e++) {
      if ((m_.e_flag[e] & FLAG_FEATURE) && !m_.edge_is_boundary(e)) {
        output.sharp_edges.push_back(m_.he_to[2 * e]);
        output.sharp_edges.push_back(m_.he_to[2 * e + 1]);
      }
    }
  }
};

/** \} */

}  // namespace

Output remesh(const Input &input, const Params &params)
{
  Output output;
  if (!(params.edge_length > 0.0f) || !std::isfinite(params.edge_length)) {
    output.error = "Edge Length must be greater than zero";
    return output;
  }
  Remesher remesher(params);
  output.error = remesher.run(input, output);
  if (!output.error.empty()) {
    output.positions.clear();
    output.tris.clear();
    output.sharp_edges.clear();
  }
  return output;
}

}  // namespace blender::geometry::isotropic_remesh
