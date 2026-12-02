/* SPDX-FileCopyrightText: 2026 Thomas Albos
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Albos build: the Curl Noise node. Swirling vectors from Perlin noise that never bunch up or
 * spread out (the curl of a noise vector field has no divergence), so particles and smoke pushed
 * by it keep swirling instead of collecting in spots. */

#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"
#include "BLI_noise.hh"

#include "node_function_util.hh"

namespace blender::nodes::node_fn_curl_noise_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.is_function_node();
  b.add_input<decl::Vector>("Vector"_ustr)
      .default_input_type(NODE_DEFAULT_INPUT_POSITION_FIELD)
      .description("Where to sample the noise (the position, when not connected)");
  b.add_input<decl::Float>("W"_ustr)
      .min(-1000.0f)
      .max(1000.0f)
      .description("Moves through the noise: connect Scene Time for swirls that change over "
                   "time");
  b.add_input<decl::Float>("Scale"_ustr)
      .min(-1000.0f)
      .max(1000.0f)
      .default_value(1.0f)
      .description("Scale of the biggest swirls: higher makes them smaller");
  b.add_input<decl::Float>("Detail"_ustr)
      .min(0.0f)
      .max(15.0f)
      .default_value(2.0f)
      .description("Layers of smaller swirls on top of the big ones. More is slower");
  b.add_input<decl::Float>("Roughness"_ustr)
      .min(0.0f)
      .max(1.0f)
      .default_value(0.5f)
      .subtype(PROP_FACTOR)
      .description("How strong each layer of smaller swirls is compared to the one before");
  b.add_input<decl::Float>("Lacunarity"_ustr)
      .min(0.0f)
      .max(1000.0f)
      .default_value(2.0f)
      .description("How much smaller each layer of swirls is than the one before");
  b.add_output<decl::Vector>("Curl"_ustr)
      .description("The swirling direction, about 1 long on average (scale it for the strength)");
}

/* A different noise for each of the three components of the vector field. */
static const float4 OFFSETS[3] = {float4(3.17f, 11.43f, 7.91f, 5.29f),
                                  float4(-8.61f, 4.73f, 13.37f, -2.71f),
                                  float4(12.05f, -6.39f, 1.87f, 9.63f)};

/** Fractal Perlin noise, from -1 to 1 (same octaves as the Noise Texture, without distortion). */
static float fbm(const float4 p, const float detail, const float roughness, const float lacunarity)
{
  float fscale = 1.0f;
  float amp = 1.0f;
  float maxamp = 0.0f;
  float sum = 0.0f;
  const int octaves = int(detail);
  for (int i = 0; i <= octaves; i++) {
    sum += noise::perlin_signed(p * fscale) * amp;
    maxamp += amp;
    amp *= roughness;
    fscale *= lacunarity;
  }
  const float rmd = detail - std::floor(detail);
  if (rmd > 0.0f) {
    const float sum2 = sum + noise::perlin_signed(p * fscale) * amp;
    return math::interpolate(sum / maxamp, sum2 / (maxamp + amp), rmd);
  }
  return sum / maxamp;
}

static float3 curl_noise(const float3 &position,
                         const float w,
                         const float scale,
                         float detail,
                         float roughness,
                         const float lacunarity)
{
  detail = std::clamp(detail, 0.0f, 15.0f);
  roughness = std::max(roughness, 0.0f);
  const float4 p(position * scale, w);
  /* Central differences in noise space. */
  constexpr float e = 1e-3f;
  constexpr float inv_2e = 0.5f / e;
  auto slope = [&](const int component, const int axis) {
    float4 d(0.0f);
    d[axis] = e;
    const float4 q = p + OFFSETS[component];
    return (fbm(q + d, detail, roughness, lacunarity) - fbm(q - d, detail, roughness, lacunarity)) *
           inv_2e;
  };
  /* curl(F) = (dFz/dy - dFy/dz, dFx/dz - dFz/dx, dFy/dx - dFx/dy). */
  return float3(slope(2, 1) - slope(1, 2), slope(0, 2) - slope(2, 0), slope(1, 0) - slope(0, 1));
}

static void node_build_multi_function(NodeMultiFunctionBuilder &builder)
{
  static auto fn = mf::build::SI6_SO<float3, float, float, float, float, float, float3>(
      "Curl Noise",
      [](const float3 &vector,
         const float w,
         const float scale,
         const float detail,
         const float roughness,
         const float lacunarity) {
        return curl_noise(vector, w, scale, detail, roughness, lacunarity);
      });
  builder.set_matching_fn(fn);
}

static void node_register()
{
  static bke::bNodeType ntype;
  fn_node_type_base(&ntype, "FunctionNodeCurlNoise"_ustr);
  ntype.ui_name = "Curl Noise";
  ntype.ui_description =
      "Swirling vectors from noise that never bunch up or spread out: a force that keeps "
      "particles and smoke swirling";
  ntype.nclass = NODE_CLASS_TEXTURE;
  ntype.declare = node_declare;
  ntype.build_multi_function = node_build_multi_function;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_fn_curl_noise_cc
