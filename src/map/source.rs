//! Natural Earth map data loading, parsing, and geometry packing.
//!
//! The downloaded archives are official Natural Earth 1:10m shapefile zips.
//! Each layer is decoded from its `.shp` (and `.dbf` for populated places)
//! into compact CPU geometry that is uploaded once to GPU buffers:
//! triangulated fill vertices/indices, per-segment line endpoints ordered by
//! layer, and populated-place points with labels.

use super::{MAP_LAYERS, MapLayer};
use flate2::read::DeflateDecoder;
use lyon_tessellation::path::{Path, math::point};
use lyon_tessellation::{BuffersBuilder, FillOptions, FillTessellator, FillVertex, VertexBuffers};
use std::fs;
use std::io::Read;
use std::ops::Range;
use std::path::Path as FsPath;
use std::sync::atomic::{AtomicBool, Ordering};

/// Line layers stored in the shared segment buffer, in draw order.
pub const LINE_COUNTRIES: usize = 0;
pub const LINE_ADMIN1: usize = 1;
pub const LINE_RIVERS: usize = 2;
pub const LINE_LAKES: usize = 3;
pub const LINE_ROADS: usize = 4;
pub const LINE_LAYER_COUNT: usize = 5;

/// A single line segment stored in the GPU storage buffer.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LineSegment {
    pub a: [f32; 2],
    pub b: [f32; 2],
}

/// A populated place stored in the GPU storage buffer.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PlacePoint {
    pub position: [f32; 2],
    pub min_zoom: f32,
    pub rank: f32,
}

/// CPU-side label for a populated place. Dots are rendered on the GPU from
/// [`PlacePoint`]; labels are overlaid by egui for the visible subset.
#[derive(Clone, Debug)]
pub struct PlaceLabel {
    pub name: String,
    pub position: [f32; 2],
    pub min_zoom: f32,
}

/// Fully parsed map geometry ready to upload to the GPU.
pub struct MapGeometry {
    pub fill_vertices: Vec<[f32; 2]>,
    pub fill_indices: Vec<u32>,
    pub country_indices: Range<u32>,
    pub lake_indices: Range<u32>,
    pub lines: Vec<LineSegment>,
    /// Minimum web-map zoom for each line segment, parallel to `lines`.
    pub line_min_zoom: Vec<f32>,
    pub line_ranges: [Range<u32>; LINE_LAYER_COUNT],
    pub places: Vec<PlacePoint>,
    pub labels: Vec<PlaceLabel>,
}

/// Approximate retained heap bytes for the place labels kept on the CPU.
pub fn labels_memory_bytes(labels: &[PlaceLabel]) -> u64 {
    let struct_bytes = std::mem::size_of_val(labels) as u64;
    let string_bytes: u64 = labels
        .iter()
        .map(|label| label.name.capacity() as u64)
        .sum();
    struct_bytes + string_bytes
}

impl MapGeometry {
    /// Whether every layer has at least some geometry.
    pub fn is_empty(&self) -> bool {
        self.fill_indices.is_empty()
            && self.lines.is_empty()
            && self.places.is_empty()
            && self.labels.is_empty()
    }
}

pub fn files_present(dir: &FsPath) -> bool {
    MAP_LAYERS
        .iter()
        .all(|layer| dir.join(layer.archive_name).is_file())
}

pub fn load_map_geometry(dir: &FsPath, cancel: &AtomicBool) -> Result<MapGeometry, String> {
    if !files_present(dir) {
        return Err("map data files are not downloaded".to_string());
    }

    let mut geometry = MapGeometry {
        fill_vertices: Vec::new(),
        fill_indices: Vec::new(),
        country_indices: 0..0,
        lake_indices: 0..0,
        lines: Vec::new(),
        line_min_zoom: Vec::new(),
        line_ranges: std::array::from_fn(|_| 0..0),
        places: Vec::new(),
        labels: Vec::new(),
    };

    let admin0 = MAP_LAYERS[0];
    let admin1 = MAP_LAYERS[1];
    let places = MAP_LAYERS[2];
    let lakes = MAP_LAYERS[3];
    let rivers = MAP_LAYERS[4];
    let roads = MAP_LAYERS[5];

    // Admin 0: land fill plus country border segments.
    let shp = read_layer_shp(dir, &admin0)?;
    check_cancel(cancel)?;
    let mut fill = FillBuilder::new();
    load_polygon_layer(
        &shp,
        Some(&mut fill),
        &mut geometry.lines,
        &mut geometry.line_min_zoom,
        LINE_COUNTRIES,
        cancel,
    )?;
    geometry.country_indices = 0..fill.indices.len() as u32;
    geometry.fill_vertices = fill.vertices;
    geometry.fill_indices = fill.indices;
    drop(shp);

    // Admin 1: state/province borders only.
    let start = geometry.lines.len() as u32;
    geometry.line_ranges[LINE_ADMIN1] = start..start;
    let shp = read_layer_shp(dir, &admin1)?;
    check_cancel(cancel)?;
    load_polygon_layer(
        &shp,
        None,
        &mut geometry.lines,
        &mut geometry.line_min_zoom,
        LINE_ADMIN1,
        cancel,
    )?;
    geometry.line_ranges[LINE_ADMIN1].end = geometry.lines.len() as u32;
    drop(shp);

    // Rivers.
    let start = geometry.lines.len() as u32;
    geometry.line_ranges[LINE_RIVERS] = start..start;
    let shp = read_layer_shp(dir, &rivers)?;
    let dbf_name = rivers
        .dbf_name
        .ok_or_else(|| "rivers layer has no DBF file".to_string())?;
    let dbf = read_archive_entry(dir, rivers.archive_name, dbf_name)?;
    check_cancel(cancel)?;
    let columns = parse_dbf_header(&dbf)?;
    load_polyline_layer_with_zoom(
        &shp,
        &mut geometry.lines,
        &mut geometry.line_min_zoom,
        cancel,
        |index| Some(columns.read_min_zoom_default(&dbf, index, 5.0)),
    )?;
    geometry.line_ranges[LINE_RIVERS].end = geometry.lines.len() as u32;
    drop(shp);
    drop(dbf);

    // Lakes: water fill plus lake outlines.
    let start = geometry.lines.len() as u32;
    geometry.line_ranges[LINE_LAKES] = start..start;
    let shp = read_layer_shp(dir, &lakes)?;
    check_cancel(cancel)?;
    let mut lake_fill = FillBuilder::new();
    load_polygon_layer(
        &shp,
        Some(&mut lake_fill),
        &mut geometry.lines,
        &mut geometry.line_min_zoom,
        LINE_LAKES,
        cancel,
    )?;
    geometry.line_ranges[LINE_LAKES].end = geometry.lines.len() as u32;
    let base = geometry.fill_vertices.len() as u32;
    let lake_index_start = geometry.fill_indices.len() as u32;
    geometry
        .fill_vertices
        .extend_from_slice(&lake_fill.vertices);
    geometry
        .fill_indices
        .extend(lake_fill.indices.iter().map(|index| index + base));
    geometry.lake_indices = lake_index_start..geometry.fill_indices.len() as u32;
    drop(shp);

    // Roads (skip Natural Earth ferry routes, which are not roads).
    let start = geometry.lines.len() as u32;
    geometry.line_ranges[LINE_ROADS] = start..start;
    let shp = read_layer_shp(dir, &roads)?;
    let dbf_name = roads
        .dbf_name
        .ok_or_else(|| "roads layer has no DBF file".to_string())?;
    let dbf = read_archive_entry(dir, roads.archive_name, dbf_name)?;
    check_cancel(cancel)?;
    let columns = parse_dbf_header(&dbf)?;
    load_polyline_layer_with_zoom(
        &shp,
        &mut geometry.lines,
        &mut geometry.line_min_zoom,
        cancel,
        |index| {
            (!columns.is_ferry(&dbf, index))
                .then(|| columns.read_min_zoom_default(&dbf, index, 5.0))
        },
    )?;
    geometry.line_ranges[LINE_ROADS].end = geometry.lines.len() as u32;
    drop(shp);
    drop(dbf);

    // Populated places.
    check_cancel(cancel)?;
    let shp = read_layer_shp(dir, &places)?;
    let dbf_name = places
        .dbf_name
        .ok_or_else(|| "populated places layer has no DBF file".to_string())?;
    let dbf = read_archive_entry(dir, places.archive_name, dbf_name)?;
    check_cancel(cancel)?;
    load_places_layer(
        &shp,
        &dbf,
        &mut geometry.places,
        &mut geometry.labels,
        cancel,
    )?;

    // Admin 0 segments were appended first; their end is the start of Admin 1.
    let admin1_start = geometry.line_ranges[LINE_ADMIN1].start;
    geometry.line_ranges[LINE_COUNTRIES] = 0..admin1_start;

    debug_assert_eq!(geometry.lines.len(), geometry.line_min_zoom.len());
    Ok(geometry)
}

fn check_cancel(cancel: &AtomicBool) -> Result<(), String> {
    if cancel.load(Ordering::Relaxed) {
        Err("cancelled".to_string())
    } else {
        Ok(())
    }
}

fn read_layer_shp(dir: &FsPath, layer: &MapLayer) -> Result<Vec<u8>, String> {
    read_archive_entry(dir, layer.archive_name, layer.shp_name)
}

fn read_archive_entry(
    dir: &FsPath,
    archive_name: &str,
    entry_name: &str,
) -> Result<Vec<u8>, String> {
    let archive = fs::read(dir.join(archive_name))
        .map_err(|error| format!("could not read {}: {error}", archive_name))?;
    zip_extract(&archive, entry_name)
        .map_err(|error| format!("could not extract {entry_name} from {archive_name}: {error}"))
}

///////////////////////////////////////////////////////////////////////////////
// Minimal ZIP reader (stored and deflate entries, standard 32-bit records).

struct ZipEntry {
    method: u16,
    compressed_size: u32,
    local_header_offset: u32,
}

fn zip_extract(data: &[u8], wanted: &str) -> Result<Vec<u8>, String> {
    if data.len() < 22 {
        return Err("archive is too short".to_string());
    }
    let search_start = data.len().saturating_sub(65557);
    let mut eocd = None;
    for offset in (search_start..=data.len() - 22).rev() {
        if u32_at(data, offset) == Some(0x0605_4b50) {
            eocd = Some(offset);
            break;
        }
    }
    let eocd = eocd.ok_or_else(|| "missing ZIP end-of-central-directory record".to_string())?;
    let entry_count = u16_at(data, eocd + 10)
        .ok_or_else(|| "truncated ZIP directory header".to_string())?
        as usize;
    let directory_offset = u32_at(data, eocd + 16)
        .ok_or_else(|| "truncated ZIP directory header".to_string())?
        as usize;

    let mut offset = directory_offset;
    for _ in 0..entry_count {
        if u32_at(data, offset) != Some(0x0201_4b50) {
            return Err("invalid ZIP central-directory entry".to_string());
        }
        let method = u16_at(data, offset + 10)
            .ok_or_else(|| "truncated ZIP central-directory entry".to_string())?;
        let compressed_size = u32_at(data, offset + 20)
            .ok_or_else(|| "truncated ZIP central-directory entry".to_string())?;
        let name_len = u16_at(data, offset + 28)
            .ok_or_else(|| "truncated ZIP central-directory entry".to_string())?
            as usize;
        let extra_len = u16_at(data, offset + 30)
            .ok_or_else(|| "truncated ZIP central-directory entry".to_string())?
            as usize;
        let comment_len = u16_at(data, offset + 32)
            .ok_or_else(|| "truncated ZIP central-directory entry".to_string())?
            as usize;
        let local_header_offset = u32_at(data, offset + 42)
            .ok_or_else(|| "truncated ZIP central-directory entry".to_string())?;
        let name_start = offset + 46;
        let name_end = name_start
            .checked_add(name_len)
            .ok_or_else(|| "ZIP entry name overflow".to_string())?;
        let name = data
            .get(name_start..name_end)
            .ok_or_else(|| "truncated ZIP entry name".to_string())?;
        if name == wanted.as_bytes() {
            return extract_zip_entry(
                data,
                &ZipEntry {
                    method,
                    compressed_size,
                    local_header_offset,
                },
            );
        }
        offset = name_end
            .checked_add(extra_len)
            .and_then(|value| value.checked_add(comment_len))
            .ok_or_else(|| "ZIP central-directory overflow".to_string())?;
    }
    Err(format!("entry {wanted:?} not found in archive"))
}

fn extract_zip_entry(data: &[u8], entry: &ZipEntry) -> Result<Vec<u8>, String> {
    let local = entry.local_header_offset as usize;
    if u32_at(data, local) != Some(0x0403_4b50) {
        return Err("invalid ZIP local file header".to_string());
    }
    let name_len =
        u16_at(data, local + 26).ok_or_else(|| "truncated ZIP local header".to_string())? as usize;
    let extra_len =
        u16_at(data, local + 28).ok_or_else(|| "truncated ZIP local header".to_string())? as usize;
    let data_start = local
        .checked_add(30)
        .and_then(|value| value.checked_add(name_len))
        .and_then(|value| value.checked_add(extra_len))
        .ok_or_else(|| "ZIP local header overflow".to_string())?;
    let data_end = data_start
        .checked_add(entry.compressed_size as usize)
        .ok_or_else(|| "ZIP entry size overflow".to_string())?;
    let compressed = data
        .get(data_start..data_end)
        .ok_or_else(|| "truncated ZIP entry data".to_string())?;
    match entry.method {
        0 => Ok(compressed.to_vec()),
        8 => {
            let mut output = Vec::new();
            let mut decoder = DeflateDecoder::new(compressed);
            decoder
                .read_to_end(&mut output)
                .map_err(|error| format!("deflate error: {error}"))?;
            Ok(output)
        }
        method => Err(format!("unsupported ZIP compression method {method}")),
    }
}

fn u16_at(data: &[u8], offset: usize) -> Option<u16> {
    let bytes = data.get(offset..offset.checked_add(2)?)?;
    Some(u16::from_le_bytes([bytes[0], bytes[1]]))
}

fn u32_at(data: &[u8], offset: usize) -> Option<u32> {
    let bytes = data.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

///////////////////////////////////////////////////////////////////////////////
// Shapefile parsing.

fn each_shp_record(
    data: &[u8],
    mut visit: impl FnMut(usize, i32, &[u8]) -> Result<(), String>,
) -> Result<(), String> {
    if data.len() < 100 {
        return Err("shapefile is shorter than its header".to_string());
    }
    let mut offset = 100usize;
    let mut record_index = 0usize;
    while offset + 8 <= data.len() {
        let content_words = i32::from_be_bytes([
            data[offset + 4],
            data[offset + 5],
            data[offset + 6],
            data[offset + 7],
        ]);
        if content_words < 0 {
            return Err("negative shapefile record length".to_string());
        }
        let content_start = offset + 8;
        let content_len = (content_words as usize)
            .checked_mul(2)
            .ok_or_else(|| "shapefile record length overflow".to_string())?;
        let content_end = content_start
            .checked_add(content_len)
            .ok_or_else(|| "shapefile record overflow".to_string())?;
        if content_end > data.len() {
            return Err("truncated shapefile record".to_string());
        }
        let content = &data[content_start..content_end];
        if content.len() < 4 {
            return Err("shapefile record has no shape type".to_string());
        }
        let shape_type = i32::from_le_bytes([content[0], content[1], content[2], content[3]]);
        visit(record_index, shape_type, content)?;
        record_index += 1;
        offset = content_end;
    }
    Ok(())
}

fn parse_parts(content: &[u8], shape_type: i32) -> Result<Vec<Vec<[f32; 2]>>, String> {
    if shape_type == 0 {
        return Ok(Vec::new());
    }
    if shape_type != 3 && shape_type != 5 {
        return Err(format!("unsupported shapefile shape type {shape_type}"));
    }
    if content.len() < 44 {
        return Err("truncated polyline/polygon record".to_string());
    }
    let num_parts = i32::from_le_bytes([content[36], content[37], content[38], content[39]]);
    let num_points = i32::from_le_bytes([content[40], content[41], content[42], content[43]]);
    if num_parts < 0 || num_points < 0 {
        return Err("negative part or point count in shapefile".to_string());
    }
    let num_parts = num_parts as usize;
    let num_points = num_points as usize;
    let parts_bytes = num_parts
        .checked_mul(4)
        .ok_or_else(|| "shapefile part table overflow".to_string())?;
    let points_start = 44usize
        .checked_add(parts_bytes)
        .ok_or_else(|| "shapefile part table overflow".to_string())?;
    let points_bytes = num_points
        .checked_mul(16)
        .ok_or_else(|| "shapefile point table overflow".to_string())?;
    if content.len() < points_start.saturating_add(points_bytes) {
        return Err("truncated shapefile point coordinates".to_string());
    }

    let mut part_starts = Vec::with_capacity(num_parts);
    for part in 0..num_parts {
        let bytes = &content[44 + part * 4..44 + part * 4 + 4];
        let start = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if start < 0 || start as usize > num_points {
            return Err("invalid shapefile part index".to_string());
        }
        part_starts.push(start as usize);
    }

    let mut parts = Vec::with_capacity(num_parts);
    for part in 0..num_parts {
        let start = part_starts[part];
        let end = if part + 1 < num_parts {
            part_starts[part + 1]
        } else {
            num_points
        };
        if end < start {
            return Err("shapefile part ranges are out of order".to_string());
        }
        let mut points = Vec::with_capacity(end - start);
        for point_index in start..end {
            let base = points_start + point_index * 16;
            let x = f64::from_le_bytes([
                content[base],
                content[base + 1],
                content[base + 2],
                content[base + 3],
                content[base + 4],
                content[base + 5],
                content[base + 6],
                content[base + 7],
            ]);
            let y = f64::from_le_bytes([
                content[base + 8],
                content[base + 9],
                content[base + 10],
                content[base + 11],
                content[base + 12],
                content[base + 13],
                content[base + 14],
                content[base + 15],
            ]);
            if x.is_finite() && y.is_finite() {
                points.push([x as f32, y as f32]);
            }
        }
        parts.push(points);
    }
    Ok(parts)
}

fn clean_points(points: Vec<[f32; 2]>, closed: bool) -> Vec<[f32; 2]> {
    let mut out = Vec::with_capacity(points.len());
    for point in points {
        if let Some(last) = out.last()
            && *last == point
        {
            continue;
        }
        out.push(point);
    }
    if closed && out.len() > 1 && out.first() == out.last() {
        out.pop();
    }
    if closed {
        if out.len() < 3 {
            out.clear();
        }
    } else if out.len() < 2 {
        out.clear();
    }
    out
}

fn append_segments(
    lines: &mut Vec<LineSegment>,
    line_min_zoom: &mut Vec<f32>,
    points: &[[f32; 2]],
    closed: bool,
    min_zoom: f32,
) {
    if points.len() < 2 {
        return;
    }
    for pair in points.windows(2) {
        if pair[0] != pair[1] {
            lines.push(LineSegment {
                a: pair[0],
                b: pair[1],
            });
            line_min_zoom.push(min_zoom);
        }
    }
    if closed && points.len() > 2 {
        let first = points[0];
        let last = points[points.len() - 1];
        if first != last {
            lines.push(LineSegment { a: last, b: first });
            line_min_zoom.push(min_zoom);
        }
    }
}

struct FillBuilder {
    tessellator: FillTessellator,
    options: FillOptions,
    scratch: VertexBuffers<[f32; 2], u32>,
    vertices: Vec<[f32; 2]>,
    indices: Vec<u32>,
}

impl FillBuilder {
    fn new() -> Self {
        Self {
            tessellator: FillTessellator::new(),
            options: FillOptions::even_odd().with_tolerance(0.0005),
            scratch: VertexBuffers::new(),
            vertices: Vec::new(),
            indices: Vec::new(),
        }
    }

    fn add_path(&mut self, path: &Path) -> Result<(), String> {
        self.scratch.vertices.clear();
        self.scratch.indices.clear();
        let mut builder = BuffersBuilder::new(&mut self.scratch, |vertex: FillVertex<'_>| {
            let position = vertex.position();
            [position.x, position.y]
        });
        self.tessellator
            .tessellate_path(path, &self.options, &mut builder)
            .map_err(|error| format!("polygon tessellation failed: {error}"))?;
        let base = self.vertices.len() as u32;
        self.vertices.extend_from_slice(&self.scratch.vertices);
        self.indices
            .extend(self.scratch.indices.iter().map(|index| index + base));
        Ok(())
    }
}

fn load_polygon_layer(
    data: &[u8],
    mut fill: Option<&mut FillBuilder>,
    lines: &mut Vec<LineSegment>,
    line_min_zoom: &mut Vec<f32>,
    _layer: usize,
    cancel: &AtomicBool,
) -> Result<(), String> {
    let mut records = 0usize;
    each_shp_record(data, |_index, shape_type, content| {
        records += 1;
        if records.is_multiple_of(64) {
            check_cancel(cancel)?;
        }
        if shape_type == 0 {
            return Ok(());
        }
        let parts = parse_parts(content, shape_type)?;
        let mut path_builder = Path::builder();
        let mut has_rings = false;
        for raw in parts {
            let ring = clean_points(raw, true);
            if ring.len() < 3 {
                continue;
            }
            append_segments(lines, line_min_zoom, &ring, true, 0.0);
            if fill.is_some() {
                path_builder.begin(point(ring[0][0], ring[0][1]));
                for position in &ring[1..] {
                    path_builder.line_to(point(position[0], position[1]));
                }
                path_builder.end(true);
                has_rings = true;
            }
        }
        if has_rings && let Some(fill) = fill.as_deref_mut() {
            let path = path_builder.build();
            fill.add_path(&path)?;
        }
        Ok(())
    })
}

fn load_polyline_layer_with_zoom(
    data: &[u8],
    lines: &mut Vec<LineSegment>,
    line_min_zoom: &mut Vec<f32>,
    cancel: &AtomicBool,
    record_min_zoom: impl Fn(usize) -> Option<f32>,
) -> Result<(), String> {
    let mut records = 0usize;
    each_shp_record(data, |index, shape_type, content| {
        records += 1;
        if records.is_multiple_of(64) {
            check_cancel(cancel)?;
        }
        let Some(min_zoom) = record_min_zoom(index) else {
            return Ok(());
        };
        if shape_type == 0 {
            return Ok(());
        }
        let parts = parse_parts(content, shape_type)?;
        for raw in parts {
            let line = clean_points(raw, false);
            append_segments(lines, line_min_zoom, &line, false, min_zoom);
        }
        Ok(())
    })
}

///////////////////////////////////////////////////////////////////////////////
// Populated places and DBF parsing.

struct DbfField {
    offset: usize,
    len: usize,
}

struct DbfColumns {
    header_len: usize,
    record_len: usize,
    record_count: usize,
    name: Option<DbfField>,
    min_zoom: Option<DbfField>,
    feature_class: Option<DbfField>,
    feature_type: Option<DbfField>,
}

fn parse_dbf_header(data: &[u8]) -> Result<DbfColumns, String> {
    if data.len() < 32 {
        return Err("DBF file is truncated".to_string());
    }
    let record_count = u32_at(data, 4).ok_or_else(|| "truncated DBF header".to_string())? as usize;
    let header_len = u16_at(data, 8).ok_or_else(|| "truncated DBF header".to_string())? as usize;
    let record_len = u16_at(data, 10).ok_or_else(|| "truncated DBF header".to_string())? as usize;
    if header_len > data.len() || record_len == 0 {
        return Err("invalid DBF header lengths".to_string());
    }
    let mut offset = 32usize;
    let mut field_offset = 1usize;
    let mut name = None;
    let mut min_zoom = None;
    let mut feature_class = None;
    let mut feature_type = None;
    while offset + 32 <= header_len {
        if data[offset] == 0x0d {
            break;
        }
        let raw_name = &data[offset..offset + 11];
        let end = raw_name.iter().position(|&byte| byte == 0).unwrap_or(11);
        let field_name = String::from_utf8_lossy(&raw_name[..end])
            .trim()
            .to_ascii_uppercase();
        let field_len = data[offset + 16] as usize;
        let field = DbfField {
            offset: field_offset,
            len: field_len,
        };
        if field_name == "NAME" || field_name == "NAMEASCII" {
            if field_name == "NAME" || name.is_none() {
                name = Some(field);
            }
        } else if field_name == "MIN_ZOOM" {
            min_zoom = Some(field);
        } else if field_name == "FEATURECLA" {
            feature_class = Some(field);
        } else if field_name == "TYPE" {
            feature_type = Some(field);
        }
        field_offset = field_offset.saturating_add(field_len);
        offset += 32;
    }
    Ok(DbfColumns {
        header_len,
        record_len,
        record_count,
        name,
        min_zoom,
        feature_class,
        feature_type,
    })
}

impl DbfColumns {
    fn read_text(&self, data: &[u8], record: usize, field: &DbfField) -> Option<String> {
        if record >= self.record_count {
            return None;
        }
        let record_start = self
            .header_len
            .checked_add(record.checked_mul(self.record_len)?)?;
        let start = record_start.checked_add(field.offset)?;
        let end = start.checked_add(field.len)?;
        let bytes = data.get(start..end)?;
        let text = String::from_utf8_lossy(bytes);
        let trimmed = text.trim_matches(|c: char| c == '\0' || c.is_whitespace());
        Some(trimmed.to_string())
    }

    fn read_name(&self, data: &[u8], record: usize) -> String {
        self.name
            .as_ref()
            .and_then(|field| self.read_text(data, record, field))
            .unwrap_or_default()
    }

    fn read_min_zoom(&self, data: &[u8], record: usize) -> f32 {
        self.read_min_zoom_default(data, record, 5.0)
    }

    fn read_min_zoom_default(&self, data: &[u8], record: usize, default: f32) -> f32 {
        self.min_zoom
            .as_ref()
            .and_then(|field| self.read_text(data, record, field))
            .and_then(|text| text.parse::<f32>().ok())
            .filter(|value| value.is_finite())
            .unwrap_or(default)
    }

    fn is_ferry(&self, data: &[u8], record: usize) -> bool {
        let contains_ferry = |field: &Option<DbfField>| {
            field
                .as_ref()
                .and_then(|field| self.read_text(data, record, field))
                .is_some_and(|text| text.to_ascii_lowercase().contains("ferry"))
        };
        contains_ferry(&self.feature_class) || contains_ferry(&self.feature_type)
    }
}

fn load_places_layer(
    shp: &[u8],
    dbf: &[u8],
    places: &mut Vec<PlacePoint>,
    labels: &mut Vec<PlaceLabel>,
    cancel: &AtomicBool,
) -> Result<(), String> {
    let columns = parse_dbf_header(dbf)?;
    let mut records = 0usize;
    each_shp_record(shp, |index, shape_type, content| {
        records += 1;
        if records.is_multiple_of(256) {
            check_cancel(cancel)?;
        }
        if shape_type == 0 {
            return Ok(());
        }
        if shape_type != 1 {
            return Err(format!("unsupported point shape type {shape_type}"));
        }
        if content.len() < 20 {
            return Err("truncated point record".to_string());
        }
        let x = f64::from_le_bytes([
            content[4],
            content[5],
            content[6],
            content[7],
            content[8],
            content[9],
            content[10],
            content[11],
        ]);
        let y = f64::from_le_bytes([
            content[12],
            content[13],
            content[14],
            content[15],
            content[16],
            content[17],
            content[18],
            content[19],
        ]);
        if !x.is_finite() || !y.is_finite() {
            return Ok(());
        }
        let name = columns.read_name(dbf, index);
        let min_zoom = columns.read_min_zoom(dbf, index);
        let position = [x as f32, y as f32];
        places.push(PlacePoint {
            position,
            min_zoom,
            rank: 0.0,
        });
        if !name.is_empty() {
            labels.push(PlaceLabel {
                name,
                position,
                min_zoom,
            });
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stored_zip(name: &str, data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(data);
        let directory_offset = out.len() as u32;
        out.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        let directory_size = out.len() as u32 - directory_offset;
        out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&directory_size.to_le_bytes());
        out.extend_from_slice(&directory_offset.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    #[test]
    fn zip_extract_reads_stored_entry_and_reports_missing_entries() {
        let archive = stored_zip("layer.shp", b"shapefile bytes");
        assert_eq!(
            zip_extract(&archive, "layer.shp").unwrap(),
            b"shapefile bytes"
        );
        assert!(zip_extract(&archive, "missing.shp").is_err());
    }

    #[test]
    fn rings_and_polylines_are_cleaned_and_segmented() {
        let square = vec![
            [0.0, 0.0],
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.0, 0.0],
        ];
        let ring = clean_points(square, true);
        assert_eq!(ring.len(), 4);
        assert_eq!(ring[3], [0.0, 1.0]);
        let mut lines = Vec::new();
        let mut line_min_zoom = Vec::new();
        append_segments(&mut lines, &mut line_min_zoom, &ring, true, 0.0);
        assert_eq!(lines.len(), 4);
        assert_eq!(line_min_zoom.len(), 4);
        assert_eq!(lines[3].a, [0.0, 1.0]);
        assert_eq!(lines[3].b, [0.0, 0.0]);

        let open = clean_points(vec![[0.0, 0.0], [0.0, 0.0]], false);
        assert!(open.is_empty());
    }
}
