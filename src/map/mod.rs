//! Map panel data, map-file downloads, and GPU map rendering.
//!
//! Natural Earth 1:10m map archives are downloaded on demand into the same
//! user config directory as application state (`sdr/maps/`). Opening the map
//! panel parses the six downloaded layers on a background thread, uploads
//! compact fill/line/place geometry into GPU buffers once, and frees both the
//! CPU geometry and GPU resources when the panel closes. The panel also draws
//! derived ADS-B aircraft icons, traces, update dots, identifiers, and
//! airborne altitude/vertical-rate labels over the map at the current playhead
//! time, with an aircraft list on the left and a detail panel on the right when
//! an aircraft is selected.

pub mod download;
#[cfg(feature = "ui")]
pub mod panel;
mod renderer;
mod source;
pub mod state;

pub use download::{MapDownloadProgress, MapDownloadState, MapDownloadStatus};
#[cfg(feature = "ui")]
pub use panel::{MapPanel, MapPanelAction};
pub use renderer::{MapGpuData, MapViewParams, render_map_png};
pub use source::{
    LINE_ADMIN1, LINE_COUNTRIES, LINE_LAKES, LINE_LAYER_COUNT, LINE_RIVERS, LINE_ROADS,
    LineSegment, MapGeometry, PlaceLabel, PlacePoint, files_present, labels_memory_bytes,
    load_map_geometry,
};
pub use state::{
    MAX_MAP_SCALE, MIN_MAP_SCALE, MapLoadStatus, MapMemoryStatus, MapState, MapViewState,
};

use std::path::PathBuf;

use crate::preferences::CONFIG_DIR_NAME;

/// Subdirectory under the config directory that holds downloaded map data.
pub const MAP_DIR_NAME: &str = "maps";

/// One Natural Earth 1:10m layer archive.
#[derive(Clone, Copy)]
pub struct MapLayer {
    pub display_name: &'static str,
    pub url: &'static str,
    pub archive_name: &'static str,
    pub shp_name: &'static str,
    pub dbf_name: Option<&'static str>,
}

/// The six Natural Earth layers loaded by the map panel.
pub const MAP_LAYERS: [MapLayer; 6] = [
    MapLayer {
        display_name: "Admin 0 (countries)",
        url: "https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_0_countries.zip",
        archive_name: "ne_10m_admin_0_countries.zip",
        shp_name: "ne_10m_admin_0_countries.shp",
        dbf_name: None,
    },
    MapLayer {
        display_name: "Admin 1 (states/provinces)",
        url: "https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_1_states_provinces.zip",
        archive_name: "ne_10m_admin_1_states_provinces.zip",
        shp_name: "ne_10m_admin_1_states_provinces.shp",
        dbf_name: None,
    },
    MapLayer {
        display_name: "Populated places",
        url: "https://naciscdn.org/naturalearth/10m/cultural/ne_10m_populated_places.zip",
        archive_name: "ne_10m_populated_places.zip",
        shp_name: "ne_10m_populated_places.shp",
        dbf_name: Some("ne_10m_populated_places.dbf"),
    },
    MapLayer {
        display_name: "Lakes",
        url: "https://naciscdn.org/naturalearth/10m/physical/ne_10m_lakes.zip",
        archive_name: "ne_10m_lakes.zip",
        shp_name: "ne_10m_lakes.shp",
        dbf_name: None,
    },
    MapLayer {
        display_name: "Rivers",
        url: "https://naciscdn.org/naturalearth/10m/physical/ne_10m_rivers_lake_centerlines.zip",
        archive_name: "ne_10m_rivers_lake_centerlines.zip",
        shp_name: "ne_10m_rivers_lake_centerlines.shp",
        dbf_name: Some("ne_10m_rivers_lake_centerlines.dbf"),
    },
    MapLayer {
        display_name: "Roads",
        url: "https://naciscdn.org/naturalearth/10m/cultural/ne_10m_roads.zip",
        archive_name: "ne_10m_roads.zip",
        shp_name: "ne_10m_roads.shp",
        dbf_name: Some("ne_10m_roads.dbf"),
    },
];

/// Directory holding downloaded map data, beside `state.json`.
pub fn data_dir() -> Option<PathBuf> {
    dirs::config_dir().map(|dir| dir.join(CONFIG_DIR_NAME).join(MAP_DIR_NAME))
}

/// Standard padded base64 encoding for MCP image content.
pub(crate) fn base64_encode(input: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut output = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        output.push(ALPHABET[((triple >> 18) & 0x3f) as usize] as char);
        output.push(ALPHABET[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            output.push(ALPHABET[((triple >> 6) & 0x3f) as usize] as char);
        } else {
            output.push('=');
        }
        if chunk.len() > 2 {
            output.push(ALPHABET[(triple & 0x3f) as usize] as char);
        } else {
            output.push('=');
        }
    }
    output
}

#[cfg(test)]
mod tests {
    #[test]
    fn base64_encodes_with_padding() {
        assert_eq!(super::base64_encode(b""), "");
        assert_eq!(super::base64_encode(b"f"), "Zg==");
        assert_eq!(super::base64_encode(b"fo"), "Zm8=");
        assert_eq!(super::base64_encode(b"foo"), "Zm9v");
        assert_eq!(super::base64_encode(b"foobar"), "Zm9vYmFy");
    }
}
