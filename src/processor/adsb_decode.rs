//! CPU-side Mode S and ADS-B decoding for detected packets.
//!
//! The GPU pipeline produces candidate 112-bit bitstreams. This module
//! determines the actual Mode S frame length from the downlink format,
//! verifies the 24-bit parity where possible, splits the frame into fields,
//! and decodes common ADS-B extended-squitter payloads into human-readable
//! semantic information.

#[cfg(feature = "ui")]
const DEGREE: &str = crate::ui_glyphs::DEGREE;
#[cfg(not(feature = "ui"))]
const DEGREE: &str = "\u{00B0}";

/// Result of checking a frame's 24-bit parity field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CrcStatus {
    /// The parity is present and matches the frame CRC.
    Valid,
    /// The parity does not match the frame CRC.
    Invalid,
    /// The frame uses address-interrogator parity that cannot be checked
    /// without knowing the interrogator identifier or ICAO address.
    Unverified,
}

impl CrcStatus {
    pub(crate) fn label(self) -> &'static str {
        match self {
            CrcStatus::Valid => "valid",
            CrcStatus::Invalid => "invalid",
            CrcStatus::Unverified => "unverified",
        }
    }
}

/// Coarse semantic category of a Mode S packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MessageKind {
    Identification,
    SurfacePosition,
    AirbornePosition,
    AirborneVelocity,
    AllCallReply,
    TestMessage,
    SurfaceSystemStatus,
    AircraftStatus,
    TargetStateAndStatus,
    OperationalStatus,
    ReservedExtendedSquitter,
    UncheckedCrc,
}

impl MessageKind {
    pub(crate) const ALL: [Self; 12] = [
        Self::Identification,
        Self::SurfacePosition,
        Self::AirbornePosition,
        Self::AirborneVelocity,
        Self::AllCallReply,
        Self::TestMessage,
        Self::SurfaceSystemStatus,
        Self::AircraftStatus,
        Self::TargetStateAndStatus,
        Self::OperationalStatus,
        Self::ReservedExtendedSquitter,
        Self::UncheckedCrc,
    ];

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Identification => "Identification",
            Self::SurfacePosition => "Surface position",
            Self::AirbornePosition => "Airborne position",
            Self::AirborneVelocity => "Airborne velocity",
            Self::AllCallReply => "All-call reply",
            Self::TestMessage => "Test message",
            Self::SurfaceSystemStatus => "Surface system status",
            Self::AircraftStatus => "Aircraft status",
            Self::TargetStateAndStatus => "Target state and status",
            Self::OperationalStatus => "Operational status",
            Self::ReservedExtendedSquitter => "Reserved/unknown",
            Self::UncheckedCrc => "Unchecked CRC",
        }
    }

    pub(crate) fn index(self) -> usize {
        match self {
            Self::Identification => 0,
            Self::SurfacePosition => 1,
            Self::AirbornePosition => 2,
            Self::AirborneVelocity => 3,
            Self::AllCallReply => 4,
            Self::TestMessage => 5,
            Self::SurfaceSystemStatus => 6,
            Self::AircraftStatus => 7,
            Self::TargetStateAndStatus => 8,
            Self::OperationalStatus => 9,
            Self::ReservedExtendedSquitter => 10,
            Self::UncheckedCrc => 11,
        }
    }
}

/// One field (or group of fields) extracted from a packet.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DecodedField {
    /// Short field name such as `DF`, `CA`, or `TC`.
    pub label: &'static str,
    /// Width of the field in bits; zero for derived values.
    pub bits: usize,
    /// Raw value text shown after `=`.
    pub value: String,
    /// Decoded semantic meaning shown after `:`.
    pub meaning: Option<String>,
    pub invalid: bool,
    pub children: Vec<DecodedField>,
}

impl DecodedField {
    pub(crate) fn new(label: &'static str, bits: usize, value: impl Into<String>) -> Self {
        Self {
            label,
            bits,
            value: value.into(),
            meaning: None,
            invalid: false,
            children: Vec::new(),
        }
    }

    fn with_meaning(mut self, meaning: impl Into<String>) -> Self {
        self.meaning = Some(meaning.into());
        self
    }

    fn mark_invalid(mut self) -> Self {
        self.invalid = true;
        self
    }

    fn with_children(mut self, children: Vec<DecodedField>) -> Self {
        self.children = children;
        self
    }
}

/// Which header field supplied the transceiver capability code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CapabilityKind {
    /// DF17 capability (CA).
    AdsbCa,
    /// DF18 capability (CF).
    AdsbCf,
    /// DF11 all-call capability (CA).
    AllCallCa,
}

/// Transceiver capability advertised in a Mode S frame header.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DecodedHeaderCapability {
    pub kind: CapabilityKind,
    pub code: u8,
    pub description: &'static str,
}

/// Compact position reporting fields from a position message.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DecodedCpr {
    pub odd: bool,
    pub lat_cpr: u32,
    pub lon_cpr: u32,
    pub surface: bool,
}

/// Velocity fields decoded from an airborne velocity message.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DecodedVelocity {
    pub ground_speed_kt: Option<f64>,
    pub track_deg: Option<f64>,
    pub heading_deg: Option<f64>,
    pub airspeed_kt: Option<f64>,
    pub airspeed_kind: Option<&'static str>,
    pub vertical_rate_fpm: Option<f64>,
}

/// Operational status fields from a TC 31 message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DecodedOperationalStatus {
    pub subtype: u8,
    pub capability_class: u8,
    pub operational_mode: u8,
    pub adsb_version: u8,
    pub nic_supplement_a: bool,
    pub nac_p: u8,
    pub gva: u8,
    pub sil: u8,
    pub nic_supplement_b: bool,
    pub hrd: bool,
    pub sil_supplement: bool,
}

/// Structured information extracted from an ADS-B message for state updates.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum DecodedPayload {
    Identification {
        callsign: Option<String>,
        emitter_category: &'static str,
    },
    SurfacePosition {
        cpr: DecodedCpr,
        speed_kt: Option<f64>,
        track_deg: Option<f64>,
    },
    AirbornePosition {
        cpr: DecodedCpr,
        altitude_ft: Option<f64>,
        gnss: bool,
    },
    AirborneVelocity(DecodedVelocity),
    OperationalStatus(DecodedOperationalStatus),
}

/// CPU-decoded view of one Mode S frame.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DecodedPacket {
    pub df: u8,
    pub df_name: &'static str,
    pub bit_len: usize,
    pub crc_status: CrcStatus,
    pub parity: u32,
    pub crc_remainder: u32,
    pub icao: Option<u32>,
    pub kind: MessageKind,
    /// Header-level transceiver capability, when the downlink format has one.
    pub header_capability: Option<DecodedHeaderCapability>,
    /// Structured payload for aircraft state derivation.
    pub payload: Option<DecodedPayload>,
    /// Brief human-readable semantic summary.
    pub summary: String,
    /// Bit-level report tree rooted at the complete frame.
    pub report: DecodedField,
}

fn bit(bits: &[u8], index: usize) -> u8 {
    bits.get(index).copied().unwrap_or(0) & 1
}

fn get_bits(bits: &[u8], start: usize, len: usize) -> u32 {
    let mut value = 0u32;
    for index in start..start + len {
        value = (value << 1) | u32::from(bit(bits, index));
    }
    value
}

fn bit_slice(bits: &[u8], start: usize, end: usize) -> &[u8] {
    let end = end.min(bits.len());
    if start < end { &bits[start..end] } else { &[] }
}

fn bits_to_hex(bits: &[u8]) -> String {
    let mut out = String::with_capacity(bits.len().div_ceil(4));
    for chunk in bits.chunks(4) {
        let mut value = 0u8;
        for offset in 0..4 {
            value = (value << 1) | (chunk.get(offset).copied().unwrap_or(0) & 1);
        }
        let digit = match value {
            0..=9 => char::from(b'0' + value),
            10..=15 => char::from(b'A' + value - 10),
            _ => '?',
        };
        out.push(digit);
    }
    out
}

fn hex_bits(bits: &[u8]) -> String {
    format!("0x{}", bits_to_hex(bits))
}

/// Mode S 24-bit CRC remainder. A frame with pure CRC parity yields zero.
pub(crate) fn modes_crc(bits: &[u8]) -> u32 {
    let mut crc = 0u32;
    for &value in bits {
        let top = (crc >> 23) & 1;
        crc = (crc << 1) & 0x00FF_FFFF;
        if (u32::from(value) & 1) ^ top != 0 {
            crc ^= 0x00FF_F409;
        }
    }
    crc
}

/// Whether a downlink format uses the 56-bit short frame length.
pub(crate) fn is_short_df(df: u8) -> bool {
    matches!(df, 0 | 4 | 5 | 11)
}

fn df_name(df: u8) -> &'static str {
    match df {
        0 => "Short air-air surveillance",
        4 => "Surveillance, altitude reply",
        5 => "Surveillance, identity reply",
        11 => "All-call reply",
        16 => "Long air-air surveillance",
        17 => "Extended squitter",
        18 => "Extended squitter, non-transponder",
        19 => "Military extended squitter",
        20 => "Comm-B, altitude reply",
        21 => "Comm-B, identity reply",
        24 => "Comm-D extended length",
        _ => "Unknown",
    }
}

fn parity_label(df: u8) -> &'static str {
    match df {
        11 | 17 | 18 | 19 | 24 => "PI",
        _ => "AP",
    }
}

fn capability_name(ca: u8) -> &'static str {
    match ca {
        0 => "Level 1, no ADS-B",
        1 => "Reserved",
        2 => "Level 2+, on ground",
        3 => "Level 2+, airborne",
        4 => "Level 2+, on ground or airborne",
        5 => "Level 2+, airborne",
        6 => "Level 2+, on ground or airborne",
        _ => "Level 2+",
    }
}

fn type_code_name(tc: u8) -> &'static str {
    match tc {
        1..=4 => "Aircraft identification",
        5 => "Surface position, acc <7.5 m",
        6 => "Surface position, acc <25 m",
        7 => "Surface position, acc <75 m",
        8 => "Surface position, acc <0.1 NM",
        9 => "Airborne position, barometric altitude, acc <7.5 m",
        10 => "Airborne position, barometric altitude, acc <25 m",
        11 => "Airborne position, barometric altitude, acc <75 m",
        12 => "Airborne position, barometric altitude, acc <185 m",
        13 => "Airborne position, barometric altitude, acc <370 m",
        14 => "Airborne position, barometric altitude, acc <926 m",
        15 => "Airborne position, barometric altitude, acc <1852 m",
        16 => "Airborne position, barometric altitude, acc <3704 m",
        17 => "Airborne position, barometric altitude, acc <18520 m",
        18 => "Airborne position, barometric altitude, acc >18520 m",
        19 => "Airborne velocity",
        20 => "Airborne position, GNSS altitude, acc <7.5 m",
        21 => "Airborne position, GNSS altitude, acc <25 m",
        22 => "Airborne position, GNSS altitude, acc <75 m",
        23 => "Test message",
        24 => "Surface system status",
        28 => "Aircraft status",
        29 => "Target state and status",
        31 => "Operational status",
        _ => "Reserved/unknown",
    }
}

fn cf_name(cf: u8) -> &'static str {
    match cf {
        0 => "ADS-B ES/NT with ICAO address",
        1 => "ADS-B ES/NT with other address",
        2 => "TIS-B fine format",
        3 => "TIS-B coarse format",
        4 => "TIS-B management",
        5 => "TIS-B relay of ADS-B",
        6 => "ADS-B rebroadcast",
        _ => "Reserved",
    }
}

fn emitter_category_name(tc: u8, category: u32) -> &'static str {
    match (tc, category) {
        (4, 0) => "No category",
        (4, 1) => "Light (< 15500 lbs)",
        (4, 2) => "Small (15500 to 75000 lbs)",
        (4, 3) => "Large (75000 to 300000 lbs)",
        (4, 4) => "High vortex large",
        (4, 5) => "Heavy (> 300000 lbs)",
        (4, 6) => "High performance (> 5g and > 400 kt)",
        (4, 7) => "Rotorcraft",
        (3, 0) => "No category",
        (3, 1) => "Glider/sailplane",
        (3, 2) => "Lighter-than-air",
        (3, 3) => "Parachutist/skydiver",
        (3, 4) => "Ultralight/hang-glider/paraglider",
        (3, 5) => "Reserved",
        (3, 6) => "Unmanned aerial vehicle",
        (3, 7) => "Space/transatmospheric vehicle",
        (2, 0) => "No category",
        (2, 1) => "Surface emergency vehicle",
        (2, 2) => "Surface service vehicle",
        (2, 3) => "Fixed ground or tethered obstruction",
        (2, 4) => "Cluster obstacle",
        (2, 5) => "Line obstacle",
        (2, 6 | 7) => "Reserved",
        _ => "No category",
    }
}

fn surveillance_status_name(status: u32) -> &'static str {
    match status {
        0 => "no condition",
        1 => "permanent alert",
        2 => "temporary alert",
        3 => "SPI condition",
        _ => "",
    }
}

fn flight_status_name(fs: u32) -> &'static str {
    match fs {
        0 => "airborne, no alert",
        1 => "on ground, no alert",
        2 => "airborne, alert",
        3 => "on ground, alert",
        4 => "airborne, SPI",
        5 => "on ground, SPI",
        _ => "reserved",
    }
}

fn velocity_subtype_name(subtype: u32) -> &'static str {
    match subtype {
        1 => "Ground speed, subsonic",
        2 => "Ground speed, supersonic",
        3 => "Airspeed, subsonic",
        4 => "Airspeed, supersonic",
        _ => "Reserved",
    }
}

fn decode_callsign(me: &[u8]) -> String {
    let mut callsign = String::with_capacity(8);
    for index in 0..8 {
        let code = get_bits(me, 8 + index * 6, 6) as u8;
        let character = match code {
            1..=26 => char::from(b'A' + code - 1),
            32 => ' ',
            48..=57 => char::from(b'0' + code - 48),
            _ => ' ',
        };
        callsign.push(character);
    }
    callsign.trim_end().to_string()
}

fn decode_altitude_code(alt_code: u32) -> String {
    if alt_code & 0x10 != 0 {
        let n = ((alt_code & 0x0FE0) >> 1) | (alt_code & 0x000F);
        format!("{} ft", n as i32 * 25 - 1000)
    } else {
        format!("Gillham code 0x{alt_code:03X}")
    }
}

fn decode_altitude_feet(alt_code: u32) -> Option<f64> {
    if alt_code & 0x10 == 0 {
        return None;
    }
    let n = ((alt_code & 0x0FE0) >> 1) | (alt_code & 0x000F);
    Some(n as f64 * 25.0 - 1000.0)
}

fn movement_speed_kt(code: u32) -> Option<f64> {
    match code {
        0 => None,
        1 => Some(0.0),
        2..=8 => Some(0.125 * (code - 1) as f64),
        9..=12 => Some(1.0 + 0.25 * (code - 9) as f64),
        13..=38 => Some(2.0 + 0.5 * (code - 13) as f64),
        39..=93 => Some(15.0 + (code - 39) as f64),
        94..=108 => Some(70.0 + 2.0 * (code - 94) as f64),
        109..=123 => Some(100.0 + 5.0 * (code - 109) as f64),
        124 => Some(175.0),
        _ => None,
    }
}

fn decode_vertical_rate_fpm(me: &[u8]) -> Option<f64> {
    let raw = get_bits(me, 37, 9);
    if raw == 0 {
        return None;
    }
    let magnitude = (raw as i64 - 1) * 64;
    let signed = if bit(me, 36) != 0 {
        -magnitude
    } else {
        magnitude
    };
    Some(signed as f64)
}

fn decode_velocity_payload(me: &[u8]) -> DecodedVelocity {
    let subtype = get_bits(me, 5, 3);
    let vertical_rate_fpm = decode_vertical_rate_fpm(me);
    match subtype {
        1 | 2 => {
            let scale = if subtype == 2 { 4.0 } else { 1.0 };
            let ew_sign = bit(me, 13);
            let ew_raw = get_bits(me, 14, 10);
            let ns_sign = bit(me, 24);
            let ns_raw = get_bits(me, 25, 10);
            let ew = (ew_raw > 0)
                .then(|| (ew_raw as f64 - 1.0) * scale * if ew_sign != 0 { -1.0 } else { 1.0 });
            let ns = (ns_raw > 0)
                .then(|| (ns_raw as f64 - 1.0) * scale * if ns_sign != 0 { -1.0 } else { 1.0 });
            let (ground_speed_kt, track_deg) = match (ew, ns) {
                (Some(ew), Some(ns)) => (
                    Some((ew * ew + ns * ns).sqrt()),
                    Some(ew.atan2(ns).to_degrees().rem_euclid(360.0)),
                ),
                _ => (None, None),
            };
            DecodedVelocity {
                ground_speed_kt,
                track_deg,
                heading_deg: None,
                airspeed_kt: None,
                airspeed_kind: None,
                vertical_rate_fpm,
            }
        }
        3 | 4 => {
            let supersonic = subtype == 4;
            let heading_valid = bit(me, 13) != 0;
            let heading_raw = get_bits(me, 14, 10);
            let airspeed_type_bit = bit(me, 24);
            let airspeed_kind = Some(if airspeed_type_bit != 0 { "TAS" } else { "IAS" });
            let airspeed_raw = get_bits(me, 25, 10);
            let heading_deg = heading_valid.then(|| f64::from(heading_raw) * 360.0 / 1024.0);
            let airspeed_kt = (airspeed_raw > 0)
                .then_some((airspeed_raw as f64 - 1.0) * if supersonic { 4.0 } else { 1.0 });
            DecodedVelocity {
                ground_speed_kt: None,
                track_deg: None,
                heading_deg,
                airspeed_kt,
                airspeed_kind,
                vertical_rate_fpm,
            }
        }
        _ => DecodedVelocity {
            ground_speed_kt: None,
            track_deg: None,
            heading_deg: None,
            airspeed_kt: None,
            airspeed_kind: None,
            vertical_rate_fpm: None,
        },
    }
}

fn decode_operational_status(me: &[u8]) -> DecodedOperationalStatus {
    DecodedOperationalStatus {
        subtype: get_bits(me, 5, 3) as u8,
        capability_class: get_bits(me, 8, 3) as u8,
        operational_mode: get_bits(me, 11, 3) as u8,
        adsb_version: get_bits(me, 14, 2) as u8,
        nic_supplement_a: bit(me, 16) != 0,
        nac_p: get_bits(me, 17, 4) as u8,
        gva: get_bits(me, 21, 2) as u8,
        sil: get_bits(me, 23, 2) as u8,
        nic_supplement_b: bit(me, 25) != 0,
        hrd: bit(me, 26) != 0,
        sil_supplement: bit(me, 27) != 0,
    }
}

fn parity_field(
    label: &'static str,
    parity: u32,
    status: CrcStatus,
    remainder: u32,
) -> DecodedField {
    let meaning = match status {
        CrcStatus::Invalid => format!("{} (remainder 0x{remainder:06X})", status.label()),
        status => status.label().to_string(),
    };
    let field = DecodedField::new(label, 24, format!("0x{parity:06X}")).with_meaning(meaning);
    if status == CrcStatus::Invalid {
        field.mark_invalid()
    } else {
        field
    }
}

fn cpr_format_field(odd: bool) -> DecodedField {
    DecodedField::new("F", 1, u8::from(odd).to_string()).with_meaning(if odd {
        "odd"
    } else {
        "even"
    })
}

fn sign_field(
    label: &'static str,
    sign: u8,
    negative_meaning: &'static str,
    positive_meaning: &'static str,
) -> DecodedField {
    DecodedField::new(label, 1, sign.to_string()).with_meaning(if sign != 0 {
        negative_meaning
    } else {
        positive_meaning
    })
}

fn velocity_component_field(label: &'static str, raw: u32, value: Option<f64>) -> DecodedField {
    match value {
        Some(value) => {
            DecodedField::new(label, 10, raw.to_string()).with_meaning(format!("{value:+.0} kt"))
        }
        None => DecodedField::new(label, 10, raw.to_string())
            .with_meaning("unavailable")
            .mark_invalid(),
    }
}

fn push_velocity_trailing_fields(fields: &mut Vec<DecodedField>, me: &[u8], vertical_rate: &str) {
    let vr_source = bit(me, 35);
    let vr_sign = bit(me, 36);
    let vr_raw = get_bits(me, 37, 9);
    fields.push(
        DecodedField::new("VrSrc", 1, vr_source.to_string()).with_meaning(if vr_source != 0 {
            "GNSS"
        } else {
            "barometric"
        }),
    );
    fields.push(sign_field("S-Vr", vr_sign, "down", "up"));
    fields.push(if vr_raw > 0 {
        DecodedField::new("Vr", 9, vr_raw.to_string()).with_meaning(vertical_rate.to_string())
    } else {
        DecodedField::new("Vr", 9, vr_raw.to_string())
            .with_meaning("unavailable")
            .mark_invalid()
    });
    fields.push(DecodedField::new(
        "Resv",
        2,
        get_bits(me, 46, 2).to_string(),
    ));

    let diff_sign = bit(me, 48);
    let diff_raw = get_bits(me, 49, 7);
    fields.push(sign_field("S-Dif", diff_sign, "negative", "positive"));
    fields.push(if diff_raw > 0 {
        let magnitude = (diff_raw as i32 - 1) * 25;
        let signed = if diff_sign != 0 {
            -magnitude
        } else {
            magnitude
        };
        DecodedField::new("Dif", 7, diff_raw.to_string()).with_meaning(format!("{signed:+} ft"))
    } else {
        DecodedField::new("Dif", 7, diff_raw.to_string())
            .with_meaning("unavailable")
            .mark_invalid()
    });
}

fn decode_velocity_subtype(me: &[u8], fields: &mut Vec<DecodedField>) -> String {
    let subtype = get_bits(me, 5, 3);
    let intent_change = bit(me, 8);
    let ifr_capability = bit(me, 9);
    let nac_v = get_bits(me, 10, 3);
    fields.push(
        DecodedField::new("ST", 3, subtype.to_string())
            .with_meaning(velocity_subtype_name(subtype)),
    );
    fields.push(
        DecodedField::new("IC", 1, intent_change.to_string()).with_meaning(if intent_change != 0 {
            "intent change"
        } else {
            "no intent change"
        }),
    );
    fields.push(
        DecodedField::new("IFR", 1, ifr_capability.to_string()).with_meaning(
            if ifr_capability != 0 {
                "IFR capable"
            } else {
                "not IFR capable"
            },
        ),
    );
    fields.push(DecodedField::new("NACv", 3, nac_v.to_string()));

    let vertical_rate = {
        let vertical_rate_raw = get_bits(me, 37, 9);
        if vertical_rate_raw > 0 {
            let magnitude = (vertical_rate_raw as i32 - 1) * 64;
            let signed = if bit(me, 36) != 0 {
                -magnitude
            } else {
                magnitude
            };
            format!("{signed:+} ft/min")
        } else {
            "unavailable".to_string()
        }
    };

    match subtype {
        1 | 2 => {
            let supersonic = subtype == 2;
            let scale = if supersonic { 4.0 } else { 1.0 };
            let ew_sign = bit(me, 13);
            let ew_raw = get_bits(me, 14, 10);
            let ns_sign = bit(me, 24);
            let ns_raw = get_bits(me, 25, 10);
            let ew = (ew_raw > 0)
                .then(|| (ew_raw as f64 - 1.0) * scale * if ew_sign != 0 { -1.0 } else { 1.0 });
            let ns = (ns_raw > 0)
                .then(|| (ns_raw as f64 - 1.0) * scale * if ns_sign != 0 { -1.0 } else { 1.0 });
            fields.push(sign_field("S-EW", ew_sign, "west", "east"));
            fields.push(velocity_component_field("EW-VEL", ew_raw, ew));
            fields.push(sign_field("S-NS", ns_sign, "south", "north"));
            fields.push(velocity_component_field("NS-VEL", ns_raw, ns));
            push_velocity_trailing_fields(fields, me, &vertical_rate);
            if let (Some(ew), Some(ns)) = (ew, ns) {
                let speed = (ew * ew + ns * ns).sqrt();
                let track = ew.atan2(ns).to_degrees().rem_euclid(360.0);
                format!(
                    "Airborne velocity, {speed:.1} kt, track {track:.1}{DEGREE}, vertical {vertical_rate}"
                )
            } else {
                format!("Airborne velocity, speed unavailable, vertical {vertical_rate}")
            }
        }
        3 | 4 => {
            let supersonic = subtype == 4;
            let heading_valid = bit(me, 13) != 0;
            let heading_raw = get_bits(me, 14, 10);
            let airspeed_type_bit = bit(me, 24);
            let airspeed_type = if airspeed_type_bit != 0 { "TAS" } else { "IAS" };
            let airspeed_raw = get_bits(me, 25, 10);
            let heading = heading_valid.then(|| f64::from(heading_raw) * 360.0 / 1024.0);
            let airspeed = (airspeed_raw > 0)
                .then_some((airspeed_raw as f64 - 1.0) * if supersonic { 4.0 } else { 1.0 });
            fields.push(
                DecodedField::new("SH", 1, bit(me, 13).to_string()).with_meaning(
                    if heading_valid {
                        "heading valid"
                    } else {
                        "heading invalid"
                    },
                ),
            );
            fields.push(match heading {
                Some(value) => DecodedField::new("HDG", 10, heading_raw.to_string())
                    .with_meaning(format!("{value:.1}{DEGREE}")),
                None => DecodedField::new("HDG", 10, heading_raw.to_string())
                    .with_meaning("unavailable")
                    .mark_invalid(),
            });
            fields.push(
                DecodedField::new("AS-T", 1, airspeed_type_bit.to_string())
                    .with_meaning(airspeed_type),
            );
            fields.push(match airspeed {
                Some(value) => DecodedField::new("AS", 10, airspeed_raw.to_string())
                    .with_meaning(format!("{value:.1} kt")),
                None => DecodedField::new("AS", 10, airspeed_raw.to_string())
                    .with_meaning(format!("{airspeed_type} unavailable"))
                    .mark_invalid(),
            });
            push_velocity_trailing_fields(fields, me, &vertical_rate);
            format!(
                "Airborne velocity, airspeed {}, heading {}, vertical {vertical_rate}",
                airspeed.map_or_else(
                    || "unavailable".to_string(),
                    |value| format!("{value:.1} kt ({airspeed_type})"),
                ),
                heading.map_or_else(
                    || "unavailable".to_string(),
                    |value| format!("{value:.1}{DEGREE}"),
                )
            )
        }
        _ => {
            fields.push(
                DecodedField::new("Payload", 43, hex_bits(bit_slice(me, 13, 56)))
                    .with_meaning("reserved subtype")
                    .mark_invalid(),
            );
            format!("Airborne velocity, reserved subtype {subtype}")
        }
    }
}

fn decode_me(
    me: &[u8],
) -> (
    Vec<DecodedField>,
    String,
    MessageKind,
    Option<DecodedPayload>,
) {
    let tc = get_bits(me, 0, 5) as u8;
    let mut fields =
        vec![DecodedField::new("TC", 5, tc.to_string()).with_meaning(type_code_name(tc))];
    match tc {
        1..=4 => {
            let category = get_bits(me, 5, 3);
            let callsign = decode_callsign(me);
            fields.push(
                DecodedField::new("CA", 3, category.to_string())
                    .with_meaning(emitter_category_name(tc, category)),
            );
            fields.push(
                DecodedField::new("Callsign", 48, hex_bits(bit_slice(me, 8, 56))).with_meaning(
                    if callsign.is_empty() {
                        "(empty)".to_string()
                    } else {
                        callsign.clone()
                    },
                ),
            );
            let payload = DecodedPayload::Identification {
                callsign: (!callsign.is_empty()).then(|| callsign.clone()),
                emitter_category: emitter_category_name(tc, category),
            };
            let summary = if callsign.is_empty() {
                format!("Aircraft identification (TC {tc})")
            } else {
                format!("Aircraft identification, {callsign}")
            };
            (fields, summary, MessageKind::Identification, Some(payload))
        }
        5..=8 => {
            let movement = get_bits(me, 5, 7);
            let track_status = bit(me, 12);
            let track_raw = get_bits(me, 13, 7);
            let time_sync = bit(me, 20);
            let odd = bit(me, 21) != 0;
            let lat_cpr = get_bits(me, 22, 17);
            let lon_cpr = get_bits(me, 39, 17);
            fields.push(if movement == 0 {
                DecodedField::new("MOV", 7, movement.to_string())
                    .with_meaning("unavailable")
                    .mark_invalid()
            } else {
                DecodedField::new("MOV", 7, movement.to_string())
            });
            fields.push(
                DecodedField::new("S", 1, track_status.to_string()).with_meaning(
                    if track_status != 0 {
                        "track valid"
                    } else {
                        "track invalid"
                    },
                ),
            );
            fields.push(if track_status != 0 {
                DecodedField::new("TRK", 7, track_raw.to_string()).with_meaning(format!(
                    "{:.1}{DEGREE}",
                    f64::from(track_raw) * 360.0 / 128.0
                ))
            } else {
                DecodedField::new("TRK", 7, track_raw.to_string())
                    .with_meaning("unavailable")
                    .mark_invalid()
            });
            fields.push(DecodedField::new("T", 1, time_sync.to_string()).with_meaning("UTC sync"));
            fields.push(cpr_format_field(odd));
            fields.push(DecodedField::new("LAT-CPR", 17, lat_cpr.to_string()));
            fields.push(DecodedField::new("LON-CPR", 17, lon_cpr.to_string()));
            let payload = DecodedPayload::SurfacePosition {
                cpr: DecodedCpr {
                    odd,
                    lat_cpr,
                    lon_cpr,
                    surface: true,
                },
                speed_kt: movement_speed_kt(movement),
                track_deg: (track_status != 0).then(|| f64::from(track_raw) * 360.0 / 128.0),
            };
            (
                fields,
                format!(
                    "Surface position, CPR {}, movement code {movement}",
                    if odd { "odd" } else { "even" }
                ),
                MessageKind::SurfacePosition,
                Some(payload),
            )
        }
        9..=18 | 20..=22 => {
            let status = get_bits(me, 5, 2);
            let nic_supplement = bit(me, 7);
            let altitude_code = get_bits(me, 8, 12);
            let time_sync = bit(me, 20);
            let odd = bit(me, 21) != 0;
            let lat_cpr = get_bits(me, 22, 17);
            let lon_cpr = get_bits(me, 39, 17);
            let altitude = if tc <= 18 {
                decode_altitude_code(altitude_code)
            } else {
                format!("GNSS {}", decode_altitude_code(altitude_code))
            };
            fields.push(
                DecodedField::new("SS", 2, status.to_string())
                    .with_meaning(surveillance_status_name(status)),
            );
            fields.push(DecodedField::new("NICb", 1, nic_supplement.to_string()));
            fields.push(
                DecodedField::new("ALT", 12, format!("0x{altitude_code:03X}"))
                    .with_meaning(altitude.clone()),
            );
            fields.push(DecodedField::new("T", 1, time_sync.to_string()).with_meaning("UTC sync"));
            fields.push(cpr_format_field(odd));
            fields.push(DecodedField::new("LAT-CPR", 17, lat_cpr.to_string()));
            fields.push(DecodedField::new("LON-CPR", 17, lon_cpr.to_string()));
            let payload = DecodedPayload::AirbornePosition {
                cpr: DecodedCpr {
                    odd,
                    lat_cpr,
                    lon_cpr,
                    surface: false,
                },
                altitude_ft: decode_altitude_feet(altitude_code),
                gnss: tc >= 20,
            };
            (
                fields,
                format!(
                    "Airborne position, {altitude}, CPR {}",
                    if odd { "odd" } else { "even" }
                ),
                MessageKind::AirbornePosition,
                Some(payload),
            )
        }
        19 => {
            let velocity = decode_velocity_payload(me);
            let summary = decode_velocity_subtype(me, &mut fields);
            (
                fields,
                summary,
                MessageKind::AirborneVelocity,
                Some(DecodedPayload::AirborneVelocity(velocity)),
            )
        }
        23..=31 => {
            let subtype = get_bits(me, 5, 3);
            fields.push(DecodedField::new("ST", 3, subtype.to_string()));
            fields.push(DecodedField::new(
                "Payload",
                48,
                hex_bits(bit_slice(me, 8, 56)),
            ));
            let kind = match tc {
                23 => MessageKind::TestMessage,
                24 => MessageKind::SurfaceSystemStatus,
                28 => MessageKind::AircraftStatus,
                29 => MessageKind::TargetStateAndStatus,
                31 => MessageKind::OperationalStatus,
                _ => MessageKind::ReservedExtendedSquitter,
            };
            let payload = (tc == 31)
                .then(|| DecodedPayload::OperationalStatus(decode_operational_status(me)));
            (
                fields,
                format!("{}, subtype {subtype}", type_code_name(tc)),
                kind,
                payload,
            )
        }
        _ => {
            fields.push(DecodedField::new(
                "Payload",
                51,
                hex_bits(bit_slice(me, 5, 56)),
            ));
            (
                fields,
                format!("Type code {tc}"),
                MessageKind::ReservedExtendedSquitter,
                None,
            )
        }
    }
}

/// Decode one candidate 112-bit Mode S bitstream.
pub(crate) fn decode_adsb(bits: &[u8]) -> DecodedPacket {
    let df = get_bits(bits, 0, 5) as u8;
    let bit_len = if is_short_df(df) { 56 } else { 112 };
    let frame = if bits.len() >= bit_len {
        &bits[..bit_len]
    } else {
        bits
    };
    let parity_start = bit_len.saturating_sub(24);
    let parity = get_bits(frame, parity_start, 24);
    let remainder = modes_crc(frame);
    let crc_status = match df {
        17 | 18 => {
            if remainder == 0 {
                CrcStatus::Valid
            } else {
                CrcStatus::Invalid
            }
        }
        11 => {
            if remainder == 0 || remainder <= 0x7F {
                CrcStatus::Valid
            } else {
                CrcStatus::Invalid
            }
        }
        _ => CrcStatus::Unverified,
    };

    let mut children = vec![DecodedField::new("DF", 5, df.to_string()).with_meaning(df_name(df))];
    let mut icao = None;
    let mut header_capability = None;
    let mut payload = None;
    let (summary, kind) = match df {
        17 | 18 => {
            let ca_or_cf = get_bits(bits, 5, 3) as u8;
            let description = if df == 17 {
                children.push(
                    DecodedField::new("CA", 3, ca_or_cf.to_string())
                        .with_meaning(capability_name(ca_or_cf)),
                );
                capability_name(ca_or_cf)
            } else {
                children.push(
                    DecodedField::new("CF", 3, ca_or_cf.to_string())
                        .with_meaning(cf_name(ca_or_cf)),
                );
                cf_name(ca_or_cf)
            };
            header_capability = Some(DecodedHeaderCapability {
                kind: if df == 17 {
                    CapabilityKind::AdsbCa
                } else {
                    CapabilityKind::AdsbCf
                },
                code: ca_or_cf,
                description,
            });
            let address = get_bits(bits, 8, 24);
            children.push(DecodedField::new("AA", 24, format!("0x{address:06X}")));
            if df == 17 || matches!(ca_or_cf, 0 | 6) {
                icao = Some(address);
            }
            let me_bits = bit_slice(frame, 32, 88);
            let (me_fields, summary, kind, me_payload) = decode_me(me_bits);
            payload = me_payload;
            children.push(DecodedField::new("ME", 56, hex_bits(me_bits)).with_children(me_fields));
            children.push(parity_field("PI", parity, crc_status, remainder));
            (summary, kind)
        }
        11 => {
            if bit_len >= 32 {
                let ca = get_bits(bits, 5, 3) as u8;
                let address = get_bits(bits, 8, 24);
                icao = Some(address);
                header_capability = Some(DecodedHeaderCapability {
                    kind: CapabilityKind::AllCallCa,
                    code: ca,
                    description: capability_name(ca),
                });
                children.push(
                    DecodedField::new("CA", 3, ca.to_string()).with_meaning(capability_name(ca)),
                );
                children.push(DecodedField::new("AA", 24, format!("0x{address:06X}")));
            }
            children.push(parity_field("PI", parity, crc_status, remainder));
            ("All-call reply".to_string(), MessageKind::AllCallReply)
        }
        4 | 5 | 20 | 21 => {
            let fs = get_bits(bits, 5, 3);
            let dr = get_bits(bits, 8, 5);
            let um = get_bits(bits, 13, 6);
            let ac_or_id = get_bits(bits, 19, 13);
            children.push(
                DecodedField::new("FS", 3, fs.to_string()).with_meaning(flight_status_name(fs)),
            );
            children.push(DecodedField::new("DR", 5, dr.to_string()));
            children.push(DecodedField::new("UM", 6, um.to_string()));
            if df == 4 || df == 20 {
                children.push(
                    DecodedField::new("AC", 13, format!("0x{ac_or_id:04X}"))
                        .with_meaning(decode_altitude_code(ac_or_id)),
                );
            } else {
                children.push(DecodedField::new("ID", 13, format!("0x{ac_or_id:04X}")));
            }
            if df == 20 || df == 21 {
                children.push(DecodedField::new(
                    "MB",
                    56,
                    hex_bits(bit_slice(frame, 32, 88)),
                ));
            }
            children.push(parity_field("AP", parity, crc_status, remainder));
            (
                format!("{}, unverified address parity", df_name(df)),
                MessageKind::UncheckedCrc,
            )
        }
        0 | 16 => {
            let vs = bit(bits, 5);
            let cc = bit(bits, 6);
            let sl = get_bits(bits, 7, 3);
            let ri = get_bits(bits, 10, 4);
            let spare = get_bits(bits, 14, 5);
            let ac = get_bits(bits, 19, 13);
            children.push(
                DecodedField::new("VS", 1, vs.to_string()).with_meaning(if vs != 0 {
                    "on ground"
                } else {
                    "airborne"
                }),
            );
            children.push(DecodedField::new("CC", 1, cc.to_string()));
            children.push(DecodedField::new("SL", 3, sl.to_string()));
            children.push(DecodedField::new("RI", 4, ri.to_string()));
            children.push(DecodedField::new("Reserved", 5, spare.to_string()));
            children.push(
                DecodedField::new("AC", 13, format!("0x{ac:04X}"))
                    .with_meaning(decode_altitude_code(ac)),
            );
            if df == 16 {
                children.push(DecodedField::new(
                    "MV",
                    56,
                    hex_bits(bit_slice(frame, 32, 88)),
                ));
            }
            children.push(parity_field("AP", parity, crc_status, remainder));
            (df_name(df).to_string(), MessageKind::UncheckedCrc)
        }
        _ => {
            children.push(parity_field(
                parity_label(df),
                parity,
                crc_status,
                remainder,
            ));
            (df_name(df).to_string(), MessageKind::UncheckedCrc)
        }
    };

    let report = DecodedField::new("Report", frame.len(), hex_bits(frame)).with_children(children);
    DecodedPacket {
        df,
        df_name: df_name(df),
        bit_len,
        crc_status,
        parity,
        crc_remainder: remainder,
        icao,
        kind,
        header_capability,
        payload,
        summary,
        report,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits_from_hex(hex: &str) -> Vec<u8> {
        let mut bits = Vec::with_capacity(hex.len() * 4);
        for character in hex.chars() {
            let value = character.to_digit(16).expect("hex digit") as u8;
            for shift in (0..4).rev() {
                bits.push((value >> shift) & 1);
            }
        }
        bits
    }

    fn find_field<'a>(field: &'a DecodedField, label: &str) -> Option<&'a DecodedField> {
        if field.label == label {
            return Some(field);
        }
        field
            .children
            .iter()
            .find_map(|child| find_field(child, label))
    }

    fn field<'a>(decoded: &'a DecodedPacket, label: &str) -> Option<&'a DecodedField> {
        find_field(&decoded.report, label)
    }

    fn value<'a>(decoded: &'a DecodedPacket, label: &str) -> Option<&'a str> {
        field(decoded, label).map(|field| field.value.as_str())
    }

    fn meaning<'a>(decoded: &'a DecodedPacket, label: &str) -> Option<&'a str> {
        field(decoded, label).and_then(|field| field.meaning.as_deref())
    }

    fn all_fields_valid(field: &DecodedField) -> bool {
        !field.invalid && field.children.iter().all(all_fields_valid)
    }

    #[test]
    fn decodes_known_airborne_position_message() {
        let bits = bits_from_hex("8D40621D58C382D690C8AC2863A7");
        let decoded = decode_adsb(&bits);
        assert_eq!(decoded.df, 17);
        assert_eq!(decoded.bit_len, 112);
        assert_eq!(decoded.crc_status, CrcStatus::Valid);
        assert_eq!(decoded.icao, Some(0x40621D));
        assert_eq!(decoded.kind, MessageKind::AirbornePosition);
        assert_eq!(decoded.report.label, "Report");
        assert_eq!(decoded.report.bits, 112);
        assert_eq!(value(&decoded, "DF"), Some("17"));
        assert_eq!(meaning(&decoded, "DF"), Some("Extended squitter"));
        assert_eq!(value(&decoded, "CA"), Some("5"));
        assert_eq!(meaning(&decoded, "CA"), Some("Level 2+, airborne"));
        assert_eq!(value(&decoded, "AA"), Some("0x40621D"));
        assert_eq!(value(&decoded, "ME"), Some("0x58C382D690C8AC"));
        assert_eq!(value(&decoded, "TC"), Some("11"));
        assert_eq!(
            meaning(&decoded, "TC"),
            Some("Airborne position, barometric altitude, acc <75 m")
        );
        assert_eq!(meaning(&decoded, "ALT"), Some("38000 ft"));
        assert_eq!(value(&decoded, "PI"), Some("0x2863A7"));
        assert_eq!(meaning(&decoded, "PI"), Some("valid"));
        assert!(decoded.summary.contains("38000 ft"));
    }

    #[test]
    fn decodes_known_identification_message() {
        let bits = bits_from_hex("8D4840D6202CC371C32CE0576098");
        let decoded = decode_adsb(&bits);
        assert_eq!(decoded.df, 17);
        assert_eq!(decoded.crc_status, CrcStatus::Valid);
        assert_eq!(decoded.icao, Some(0x4840D6));
        assert_eq!(decoded.kind, MessageKind::Identification);
        assert_eq!(value(&decoded, "TC"), Some("4"));
        assert_eq!(meaning(&decoded, "TC"), Some("Aircraft identification"));
        assert_eq!(meaning(&decoded, "Callsign"), Some("KLM1023"));
        assert_eq!(decoded.summary, "Aircraft identification, KLM1023");
        assert!(all_fields_valid(&decoded.report));
    }

    #[test]
    fn decodes_known_velocity_messages() {
        let bits = bits_from_hex("8D485020994409940838175B284F");
        let decoded = decode_adsb(&bits);
        assert_eq!(decoded.crc_status, CrcStatus::Valid);
        assert_eq!(decoded.kind, MessageKind::AirborneVelocity);
        assert_eq!(value(&decoded, "ST"), Some("1"));
        assert_eq!(meaning(&decoded, "ST"), Some("Ground speed, subsonic"));
        assert!(field(&decoded, "Ground speed").is_none());
        assert!(field(&decoded, "Track").is_none());
        assert!(decoded.summary.contains("Airborne velocity"));
        assert!(decoded.summary.contains(DEGREE));

        let bits = bits_from_hex("8DA05F219B06B6AF189400CBC33F");
        let decoded = decode_adsb(&bits);
        assert_eq!(decoded.crc_status, CrcStatus::Valid);
        assert_eq!(decoded.kind, MessageKind::AirborneVelocity);
        assert_eq!(value(&decoded, "ST"), Some("3"));
        assert_eq!(meaning(&decoded, "ST"), Some("Airspeed, subsonic"));
        assert!(field(&decoded, "AS").is_some());
        assert!(field(&decoded, "HDG").is_some());
    }

    #[test]
    fn detects_crc_errors() {
        let mut bits = bits_from_hex("8D40621D58C382D690C8AC2863A7");
        bits[20] ^= 1;
        let decoded = decode_adsb(&bits);
        assert_eq!(decoded.crc_status, CrcStatus::Invalid);
        let crc = field(&decoded, "PI").unwrap();
        assert!(crc.invalid);
        assert!(crc.meaning.as_deref().unwrap().starts_with("invalid"));
    }

    #[test]
    fn decodes_short_df11_frame() {
        let mut bits = vec![0u8; 56];
        for (index, bit) in [0u8, 1, 0, 1, 1].into_iter().enumerate() {
            bits[index] = bit;
        }
        for (index, bit) in [1u8, 0, 1].into_iter().enumerate() {
            bits[5 + index] = bit;
        }
        let address = 0x00AB_C123u32;
        for bit_index in 0..24 {
            bits[8 + bit_index] = ((address >> (23 - bit_index)) & 1) as u8;
        }
        let parity = modes_crc(&bits[..32]);
        for bit_index in 0..24 {
            bits[32 + bit_index] = ((parity >> (23 - bit_index)) & 1) as u8;
        }
        let decoded = decode_adsb(&bits);
        assert_eq!(decoded.df, 11);
        assert_eq!(decoded.bit_len, 56);
        assert_eq!(decoded.crc_status, CrcStatus::Valid);
        assert_eq!(decoded.icao, Some(address));
        assert_eq!(decoded.report.bits, 56);
        assert_eq!(value(&decoded, "AA"), Some("0xABC123"));
        assert_eq!(decoded.kind, MessageKind::AllCallReply);
    }
}
