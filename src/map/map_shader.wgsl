// GPU map renderer.
//
// Map geometry stays in GPU buffers in lon/lat degrees. A small view uniform
// (center, scale, viewport) transforms positions to canvas-local logical
// pixels each frame. Line and place quads are expanded in the vertex shader
// in screen space, so line widths and anti-aliasing feathers stay constant in
// pixels as the view zooms; no geometry is re-uploaded on pan or zoom.

struct ViewUniform {
    // center lon, center lat, logical pixels per degree x/y
    center_scale: vec4<f32>,
    // viewport width and height in logical points, pixels per point
    viewport: vec4<f32>,
}

struct StyleUniform {
    color: vec4<f32>,
    // line width (logical points), point radius, segment offset, unused
    params: vec4<f32>,
}

@group(0) @binding(0) var<uniform> view: ViewUniform;
@group(1) @binding(0) var<uniform> style: StyleUniform;
// Generic storage payload: line segments are (a.xy, b.xy); places are
// (position.xy, min_zoom, rank).
@group(2) @binding(0) var<storage, read> data: array<vec4<f32>>;

fn project(lonlat: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(
        (lonlat.x - view.center_scale.x) * view.center_scale.z + view.viewport.x * 0.5,
        (view.center_scale.y - lonlat.y) * view.center_scale.w + view.viewport.y * 0.5,
    );
}

fn to_ndc(position: vec2<f32>) -> vec4<f32> {
    let ndc = position * vec2<f32>(2.0 / view.viewport.x, -2.0 / view.viewport.y)
        + vec2<f32>(-1.0, 1.0);
    return vec4<f32>(ndc, 0.0, 1.0);
}

fn aa_logical() -> f32 {
    return 0.5 / max(view.viewport.z, 1.0);
}

///////////////////////////////////////////////////////////////////////////////
// Polygon fills: simple transformed triangles.

struct FillIn {
    @location(0) position: vec2<f32>,
}

@vertex
fn fill_vs(input: FillIn) -> @builtin(position) vec4<f32> {
    return to_ndc(project(input.position));
}

@fragment
fn fill_fs() -> @location(0) vec4<f32> {
    return style.color;
}

///////////////////////////////////////////////////////////////////////////////
// Lines: one instanced quad per segment, expanded in screen space.

struct LineOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) across: f32,
    @location(1) color: vec4<f32>,
}

@vertex
fn line_vs(
    @builtin(vertex_index) corner: u32,
    @builtin(instance_index) instance: u32,
) -> LineOut {
    var out: LineOut;
    let segment_index = u32(style.params.z) + instance;
    let segment = data[segment_index];
    let a = project(segment.xy);
    let b = project(segment.zw);
    let delta = b - a;
    let segment_length = length(delta);
    let half_width = max(style.params.x, 0.0) * 0.5;
    let aa = aa_logical();
    let extent = half_width + aa;

    var direction = vec2<f32>(1.0, 0.0);
    if (segment_length > 1e-6) {
        direction = delta / segment_length;
    }
    let normal = vec2<f32>(-direction.y, direction.x);

    // Triangle-strip corners: 0=(a,-n), 1=(b,-n), 2=(a,+n), 3=(b,+n).
    var along = a;
    if (corner == 1u || corner == 3u) {
        along = b;
    }
    var side = -1.0;
    if (corner == 2u || corner == 3u) {
        side = 1.0;
    }
    let position = along + normal * (side * extent);
    out.clip_position = to_ndc(position);
    out.across = side * extent;
    out.color = style.color;
    return out;
}

@fragment
fn line_fs(input: LineOut) -> @location(0) vec4<f32> {
    let half_width = max(style.params.x, 0.0) * 0.5;
    let aa = aa_logical();
    let alpha = clamp((half_width + aa - abs(input.across)) / (2.0 * aa), 0.0, 1.0);
    return vec4<f32>(input.color.rgb, input.color.a * alpha);
}

///////////////////////////////////////////////////////////////////////////////
// Populated places: instanced anti-aliased circles.

struct PointOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) offset: vec2<f32>,
    @location(1) color: vec4<f32>,
}

@vertex
fn point_vs(
    @builtin(vertex_index) corner: u32,
    @builtin(instance_index) instance: u32,
) -> PointOut {
    var out: PointOut;
    let place = data[instance];
    let radius = max(style.params.x, 0.0);
    let aa = aa_logical();
    // Bias the Natural Earth web-map MIN_ZOOM scale so major places appear at
    // the small map-panel zoom levels as well as in a full-screen view.
    let zoom = log2(max(view.center_scale.z * 360.0 / 256.0, 1e-6)) + 1.5;
    let visible = radius > 0.0 && zoom >= place.z;

    var sign = vec2<f32>(-1.0, -1.0);
    if (corner == 1u || corner == 3u) {
        sign.x = 1.0;
    }
    if (corner == 2u || corner == 3u) {
        sign.y = 1.0;
    }
    let extent = radius + aa;
    let offset = sign * extent;
    if (visible) {
        out.clip_position = to_ndc(project(place.xy) + offset);
    } else {
        out.clip_position = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    }
    out.offset = offset;
    out.color = style.color;
    return out;
}

@fragment
fn point_fs(input: PointOut) -> @location(0) vec4<f32> {
    let radius = max(style.params.x, 0.0);
    let aa = aa_logical();
    let alpha = clamp((radius + aa - length(input.offset)) / (2.0 * aa), 0.0, 1.0);
    return vec4<f32>(input.color.rgb, input.color.a * alpha);
}
