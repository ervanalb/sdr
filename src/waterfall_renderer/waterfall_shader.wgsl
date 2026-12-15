// Waterfall rendering from a plain storage buffer of f32 powers.
//
// Each tile is drawn as one quad. Tiles do not overlap: a new tile begins with
// an exact copy of the previous tile's last spectrum, so the shared boundary
// instant has the same colour on both sides without any filtering across tile
// storage.
//
// Data layout is row-major `[row][frequency bin]`, where a row is one display
// spectrum. The quad's horizontal axis is time (rows) and the vertical axis is
// frequency.

struct ViewportUniforms {
    viewport_size: vec2<f32>,
}

@group(0) @binding(0)
var<uniform> viewport: ViewportUniforms;

@group(0) @binding(1)
var<storage, read> data: array<f32>;

struct Levels {
    state_min: f32,
    state_max: f32,
    display_min: f32,
    display_max: f32,
}

// Adaptive display levels shared by every tile of one clip, written on the
// GPU by the level smoothing pass.
@group(0) @binding(2)
var<storage, read> levels: Levels;

struct VertexInput {
    @location(0) position: vec2<f32>, // egui pixel coordinates
    @location(1) uv: vec2<f32>,       // (time [0,1], frequency [0,1])
    @location(2) dims: vec2<f32>,     // (valid rows, spectrum length)
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) texel: vec2<f32>,
    @location(1) @interpolate(flat) dims: vec2<f32>,
}

@vertex
fn vs_main(vertex: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let ndc = vertex.position * vec2<f32>(2., -2.) / viewport.viewport_size + vec2<f32>(-1., 1.);
    out.clip_position = vec4<f32>(ndc, 0.0, 1.0);
    // Texel x is the row (time), texel y is the frequency bin.
    out.texel = vertex.uv * vec2<f32>(
        max(vertex.dims.x - 1.0, 0.0),
        max(vertex.dims.y - 1.0, 0.0),
    );
    out.dims = vertex.dims;
    return out;
}

fn jet_colormap(t: f32) -> vec3<f32> {
    return clamp(
        vec3<f32>(1.5) - abs(4.0 * vec3<f32>(t) + vec3<f32>(-3., -2., -1.)),
        vec3<f32>(0.),
        vec3<f32>(1.),
    );
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let rows = max(u32(round(in.dims.x)), 1u);
    let width = max(u32(round(in.dims.y)), 1u);

    let x = clamp(in.texel.x, 0.0, f32(rows - 1u));
    let y = clamp(in.texel.y, 0.0, f32(width - 1u));
    let x0 = u32(floor(x));
    let y0 = u32(floor(y));
    let x1 = min(x0 + 1u, rows - 1u);
    let y1 = min(y0 + 1u, width - 1u);
    let fx = x - floor(x);
    let fy = y - floor(y);

    let p00 = data[x0 * width + y0];
    let p01 = data[x0 * width + y1];
    let p10 = data[x1 * width + y0];
    let p11 = data[x1 * width + y1];
    let power = mix(mix(p00, p01, fy), mix(p10, p11, fy), fx);

    let db = 10.0 * log(max(power, 1e-30)) / log(10.0);
    let min_db = levels.display_min;
    let span = max(levels.display_max - min_db, 1e-3);
    let norm = clamp((db - min_db) / span, 0.0, 1.0);
    return vec4<f32>(jet_colormap(norm), 1.0);
}
