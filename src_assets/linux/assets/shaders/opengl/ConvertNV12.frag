#version 300 es

#ifdef GL_ES
precision lowp float;
#endif

uniform sampler2D image;

uniform float width_i;

layout(shared) uniform ColorMatrix {
  vec4 color_vec_y;
  vec4 color_vec_u;
  vec4 color_vec_v;
  vec2 range_y;
  vec2 range_uv;
};

in vec2 tex;
layout(location = 0) out float color_y;
layout(location = 1) out vec2 color_uv;

void main()
{
	// Luma: one source sample per output pixel, identical to ConvertY.
	vec3 rgb = texture(image, tex).rgb;
	float y = dot(color_vec_y.xyz, rgb) + color_vec_y.w;

	color_y = y * range_y.x + range_y.y;

	// Chroma: output texel (i, j) covers the source block (2i, 2j)-(2i+1, 2j+1).
	// The block center is exactly 2.0 * tex; the two horizontal taps are the
	// block's pixel centers. One pass writes both planes as multiple render
	// targets, halving gmem resolve traffic on tile-based GPUs.
	vec2 c = 2.0 * tex;
	vec3 rgb_left  = texture(image, vec2(c.x - 0.5 * width_i, c.y)).rgb;
	vec3 rgb_right = texture(image, vec2(c.x + 0.5 * width_i, c.y)).rgb;
	vec3 rgb_uv    = (rgb_left + rgb_right) * 0.5;

	float u = (dot(color_vec_u.xyz, rgb_uv) + color_vec_u.w) * range_uv.x + range_uv.y;
	float v = (dot(color_vec_v.xyz, rgb_uv) + color_vec_v.w) * range_uv.x + range_uv.y;

	color_uv = vec2(u, v);
}
