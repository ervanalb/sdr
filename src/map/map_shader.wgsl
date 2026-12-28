// GPU orthographic globe map renderer.
//
// Map geometry stays in GPU buffers in lon/lat degrees. A view uniform holds
// the north-up view basis and globe radius; vertex shaders map lon/lat to
// points on the unit sphere, rotate them into the orthographic view, and
// project them around the viewport center. Clip-space z carries the view-space
// z of the sphere point, so the hardware clips the far hemisphere and horizon
// crossings without a depth buffer. Line and place quads are expanded in
// screen space, keeping stroke widths and anti-aliasing feathers constant in
// pixels as the view zooms.

struct ViewUniform {
    // east row, north-tangent row, viewer/center row (xyz used)
    view_x: vec4<f32>,
    view_y: vec4<f32>,
    view_z: vec4<f32>,
    // viewport width, height, pixels per point, globe radius in logical pixels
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
// Per-segment Natural Earth MIN_ZOOM thresholds, parallel to line segments.
@group(2) @binding(1) var<storage, read> line_min_zoom: array<f32>;

fn sphere_point(lonlat: vec2<f32>) -> vec3<f32> {
    let lon = radians(lonlat.x);
    let lat = radians(lonlat.y);
    let cos_lat = cos(lat);
    return vec3<f32>(cos_lat * cos(lon), cos_lat * sin(lon), sin(lat));
}

fn to_view(point: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(view.view_x.xyz, point),
        dot(view.view_y.xyz, point),
        dot(view.view_z.xyz, point),
    );
}

fn radius_px() -> f32 {
    return view.viewport.w;
}

fn project_view(point: vec3<f32>) -> vec2<f32> {
    let radius = radius_px();
    return vec2<f32>(
        point.x * radius + view.viewport.x * 0.5,
        -point.y * radius + view.viewport.y * 0.5,
    );
}

fn scale_px_per_degree() -> f32 {
    return radius_px() * 3.14159265 / 180.0;
}

// depth carries the orthographic view-space z: positive on the near
// hemisphere, negative on the far side. Clip-space z in [0, w] keeps the near
// hemisphere and clips back-facing geometry and horizon crossings.
fn to_clip(local: vec2<f32>, view_z: f32) -> vec4<f32> {
    let ndc = local * vec2<f32>(2.0 / view.viewport.x, -2.0 / view.viewport.y)
        + vec2<f32>(-1.0, 1.0);
    return vec4<f32>(ndc, view_z * 0.5, 1.0);
}

fn aa_logical() -> f32 {
    return 0.5 / max(view.viewport.z, 1.0);
}

///////////////////////////////////////////////////////////////////////////////
// Ocean disk: a fullscreen triangle shaded as the front hemisphere of the
// globe, with an anti-aliased limb.

struct OceanOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) local: vec2<f32>,
}

@vertex
fn ocean_vs(@builtin(vertex_index) vertex_index: u32) -> OceanOut {
    var ndc = vec2<f32>(-1.0, -1.0);
    if (vertex_index == 1u) {
        ndc = vec2<f32>(3.0, -1.0);
    } else if (vertex_index == 2u) {
        ndc = vec2<f32>(-1.0, 3.0);
    }
    var out: OceanOut;
    out.clip_position = vec4<f32>(ndc, 0.5, 1.0);
    out.local = vec2<f32>(
        (ndc.x + 1.0) * 0.5 * view.viewport.x,
        (1.0 - ndc.y) * 0.5 * view.viewport.y,
    );
    return out;
}

@fragment
fn ocean_fs(input: OceanOut) -> @location(0) vec4<f32> {
    let center = view.viewport.xy * 0.5;
    let radius = radius_px();
    let aa = aa_logical();
    let distance_from_center = length(input.local - center);
    let alpha = clamp(
        (radius + aa - distance_from_center) / (2.0 * aa),
        0.0,
        1.0,
    );
    if (alpha <= 0.0) {
        discard;
    }
    let border_width = 1.0;
    let border_inner = radius - border_width;
    let border = clamp(
        (distance_from_center - (border_inner - aa)) / (2.0 * aa),
        0.0,
        1.0,
    );
    let water = vec3<f32>(52.0 / 255.0);
    let color = mix(water, vec3<f32>(1.0), border);
    return vec4<f32>(color, alpha);
}

///////////////////////////////////////////////////////////////////////////////
// Polygon fills: triangles mapped onto the sphere.

struct FillIn {
    @location(0) position: vec2<f32>,
}

@vertex
fn fill_vs(input: FillIn) -> @builtin(position) vec4<f32> {
    let point = to_view(sphere_point(input.position));
    return to_clip(project_view(point), point.z);
}

@fragment
fn fill_fs() -> @location(0) vec4<f32> {
    return style.color;
}

///////////////////////////////////////////////////////////////////////////////
// Lines: one instanced quad per segment, expanded in screen space and clipped
// at the globe horizon by the per-endpoint view depth.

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
    let web_zoom = log2(max(scale_px_per_degree() * 360.0 / 256.0, 1e-6));
    if line_min_zoom[segment_index] > web_zoom {
        out.clip_position = vec4<f32>(2.0, 2.0, 0.5, 1.0);
        out.across = 0.0;
        out.color = vec4<f32>(0.0);
        return out;
    }
    let segment = data[segment_index];
    let endpoint_a = to_view(sphere_point(segment.xy));
    let endpoint_b = to_view(sphere_point(segment.zw));
    let a = project_view(endpoint_a);
    let b = project_view(endpoint_b);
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
    var depth = endpoint_a.z;
    if (corner == 1u || corner == 3u) {
        along = b;
        depth = endpoint_b.z;
    }
    var side = -1.0;
    if (corner == 2u || corner == 3u) {
        side = 1.0;
    }
    let position = along + normal * (side * extent);
    out.clip_position = to_clip(position, depth);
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
// Populated places: instanced anti-aliased circles on the visible hemisphere.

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
    let place_view = to_view(sphere_point(place.xy));
    let radius = max(style.params.x, 0.0);
    let aa = aa_logical();
    let web_zoom = log2(max(scale_px_per_degree() * 360.0 / 256.0, 1e-6));
    // Bias the Natural Earth web-map MIN_ZOOM scale so major places appear at
    // the small map-panel zoom levels as well as in a full-screen view.
    let zoom = web_zoom + 1.5;
    let visible = radius > 0.0 && zoom >= place.z && place_view.z > 0.0;
    // Dots whose text label is not shown at this zoom are slightly darker.
    let labeled = place.z <= web_zoom && place_view.z > 0.02;
    let dot_color = select(vec3<f32>(0.7), style.color.rgb, labeled);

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
        out.clip_position = to_clip(
            project_view(place_view) + offset,
            place_view.z,
        );
        let fade = smoothstep(0.0, 0.08, place_view.z);
        out.color = vec4<f32>(dot_color, style.color.a * fade);
    } else {
        out.clip_position = vec4<f32>(2.0, 2.0, 0.5, 1.0);
        out.color = vec4<f32>(0.0);
    }
    out.offset = offset;
    return out;
}

@fragment
fn point_fs(input: PointOut) -> @location(0) vec4<f32> {
    let radius = max(style.params.x, 0.0);
    let aa = aa_logical();
    let alpha = clamp((radius + aa - length(input.offset)) / (2.0 * aa), 0.0, 1.0);
    return vec4<f32>(input.color.rgb, input.color.a * alpha);
}
