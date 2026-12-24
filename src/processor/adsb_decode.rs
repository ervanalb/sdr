//! CPU-side Mode S and ADS-B decoding for detected packets.
//!
//! The GPU pipeline produces candidate 112-bit bitstreams. This module
//! determines the actual Mode S frame length from the downlink format,
//! verifies the 24-bit parity where possible, splits the frame into fields,
//! and decodes common ADS-B extended-squitter payloads into human-readable
//! semantic information.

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
    Other,
}

impl MessageKind {
    pub(crate) const ALL: [Self; 5] = [
        Self::Identification,
        Self::SurfacePosition,
        Self::AirbornePosition,
        Self::AirborneVelocity,
        Self::Other,
    ];

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Identification => "Identification",
            Self::SurfacePosition => "Surface position",
            Self::AirbornePosition => "Airborne position",
            Self::AirborneVelocity => "Airborne velocity",
            Self::Other => "Other",
        }
    }

    pub(crate) fn index(self) -> usize {
        match self {
            Self::Identification => 0,
            Self::SurfacePosition => 1,
            Self::AirbornePosition => 2,
            Self::AirborneVelocity => 3,
            Self::Other => 4,
        }
    }
}

/// One named field extracted from a packet.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DecodedField {
    pub label: &'static str,
    pub value: String,
    pub invalid: bool,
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
    /// Brief human-readable semantic summary.
    pub summary: String,
    pub fields: Vec<DecodedField>,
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

fn type_code_name(tc: u8) -> &'static str {
    match tc {
        1..=4 => "Aircraft identification",
        5..=8 => "Surface position",
        9..=18 => "Airborne position (barometric)",
        19 => "Airborne velocity",
        20..=22 => "Airborne position (GNSS)",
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

fn push_field(fields: &mut Vec<DecodedField>, label: &'static str, value: impl Into<String>) {
    fields.push(DecodedField {
        label,
        value: value.into(),
        invalid: false,
    });
}

fn push_invalid_field(
    fields: &mut Vec<DecodedField>,
    label: &'static str,
    value: impl Into<String>,
) {
    fields.push(DecodedField {
        label,
        value: value.into(),
        invalid: true,
    });
}

fn decode_extended_squitter(
    bits: &[u8],
    df: u8,
    fields: &mut Vec<DecodedField>,
) -> (String, MessageKind) {
    let ca_or_cf = get_bits(bits, 5, 3) as u8;
    if df == 17 {
        push_field(fields, "Capability (CA)", ca_or_cf.to_string());
        let icao = get_bits(bits, 8, 24);
        push_field(fields, "ICAO address", format!("{icao:06X}"));
    } else {
        push_field(
            fields,
            "Control field (CF)",
            format!("{ca_or_cf} ({})", cf_name(ca_or_cf)),
        );
        let address = get_bits(bits, 8, 24);
        push_field(fields, "Address (AA)", format!("{address:06X}"));
    }

    let me = &bits[32..88.min(bits.len())];
    push_field(fields, "ME payload", bits_to_hex(me));
    let tc = get_bits(me, 0, 5) as u8;
    push_field(
        fields,
        "Type code",
        format!("{tc} ({})", type_code_name(tc)),
    );

    match tc {
        1..=4 => {
            let category = get_bits(me, 5, 3);
            let callsign = decode_callsign(me);
            push_field(fields, "Emitter category", category.to_string());
            push_field(fields, "Callsign", callsign.clone());
            let summary = if callsign.is_empty() {
                format!("Aircraft identification (TC {tc})")
            } else {
                format!("Aircraft identification, {callsign}")
            };
            (summary, MessageKind::Identification)
        }
        5..=8 => {
            let movement = get_bits(me, 5, 7);
            let track_valid = bit(me, 12) != 0;
            let track_raw = get_bits(me, 13, 7);
            let time_sync = bit(me, 20);
            let odd = bit(me, 21) != 0;
            let lat_cpr = get_bits(me, 22, 17);
            let lon_cpr = get_bits(me, 39, 17);
            if movement == 0 {
                push_invalid_field(fields, "Movement code", "unavailable");
            } else {
                push_field(fields, "Movement code", movement.to_string());
            }
            if track_valid {
                push_field(
                    fields,
                    "Ground track",
                    format!("{:.1} deg", f64::from(track_raw) * 360.0 / 128.0),
                );
            } else {
                push_invalid_field(fields, "Ground track", "unavailable");
            }
            push_field(fields, "CPR format", if odd { "odd" } else { "even" });
            push_field(fields, "CPR latitude", lat_cpr.to_string());
            push_field(fields, "CPR longitude", lon_cpr.to_string());
            push_field(fields, "UTC sync", time_sync.to_string());
            (
                format!(
                    "Surface position, CPR {}, movement code {movement}",
                    if odd { "odd" } else { "even" }
                ),
                MessageKind::SurfacePosition,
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
            push_field(fields, "Surveillance status", status.to_string());
            push_field(fields, "NIC supplement B", nic_supplement.to_string());
            if tc <= 18 {
                push_field(fields, "Barometric altitude", altitude.clone());
            } else {
                push_field(fields, "GNSS altitude", altitude.clone());
            }
            push_field(fields, "CPR format", if odd { "odd" } else { "even" });
            push_field(fields, "CPR latitude", lat_cpr.to_string());
            push_field(fields, "CPR longitude", lon_cpr.to_string());
            push_field(fields, "UTC sync", time_sync.to_string());
            (
                format!(
                    "Airborne position, {altitude}, CPR {}",
                    if odd { "odd" } else { "even" }
                ),
                MessageKind::AirbornePosition,
            )
        }
        19 => (decode_velocity(me, fields), MessageKind::AirborneVelocity),
        23..=31 => {
            let subtype = get_bits(me, 5, 3);
            push_field(fields, "Subtype", subtype.to_string());
            (
                format!("{}, subtype {subtype}", type_code_name(tc)),
                MessageKind::Other,
            )
        }
        _ => (format!("Type code {tc}"), MessageKind::Other),
    }
}

fn decode_velocity(me: &[u8], fields: &mut Vec<DecodedField>) -> String {
    let subtype = get_bits(me, 5, 3);
    let intent_change = bit(me, 8);
    let ifr_capability = bit(me, 9);
    let nac_v = get_bits(me, 10, 3);
    push_field(fields, "Subtype", subtype.to_string());
    push_field(fields, "Intent change", intent_change.to_string());
    push_field(fields, "IFR capability", ifr_capability.to_string());
    push_field(fields, "NACv", nac_v.to_string());

    let vertical_rate_source = if bit(me, 35) != 0 {
        "GNSS"
    } else {
        "barometric"
    };
    let vertical_rate_raw = get_bits(me, 37, 9);
    let vertical_rate = if vertical_rate_raw > 0 {
        let magnitude = (vertical_rate_raw as i32 - 1) * 64;
        let signed = if bit(me, 36) != 0 {
            -magnitude
        } else {
            magnitude
        };
        let text = format!("{signed:+} ft/min ({vertical_rate_source})");
        push_field(fields, "Vertical rate", text.clone());
        text
    } else {
        push_invalid_field(fields, "Vertical rate", "unavailable");
        "unavailable".to_string()
    };

    let difference_raw = get_bits(me, 49, 7);
    if difference_raw > 0 {
        let magnitude = (difference_raw as i32 - 1) * 25;
        let signed = if bit(me, 48) != 0 {
            -magnitude
        } else {
            magnitude
        };
        push_field(fields, "GNSS-baro difference", format!("{signed:+} ft"));
    }

    match subtype {
        1 | 2 => {
            let supersonic = subtype == 2;
            let ew_raw = get_bits(me, 14, 10);
            let ns_raw = get_bits(me, 25, 10);
            let scale = if supersonic { 4.0 } else { 1.0 };
            let ew = if ew_raw > 0 {
                (ew_raw as f64 - 1.0) * scale * if bit(me, 13) != 0 { -1.0 } else { 1.0 }
            } else {
                f64::NAN
            };
            let ns = if ns_raw > 0 {
                (ns_raw as f64 - 1.0) * scale * if bit(me, 24) != 0 { -1.0 } else { 1.0 }
            } else {
                f64::NAN
            };
            if ew.is_finite() && ns.is_finite() {
                let speed = (ew * ew + ns * ns).sqrt();
                let track = ew.atan2(ns).to_degrees().rem_euclid(360.0);
                push_field(fields, "Ground speed", format!("{speed:.1} kt"));
                push_field(fields, "Track", format!("{track:.1} deg"));
                format!(
                    "Airborne velocity, {speed:.1} kt, track {track:.1} deg, vertical {vertical_rate}"
                )
            } else {
                push_invalid_field(fields, "Ground speed", "unavailable");
                format!("Airborne velocity, speed unavailable, vertical {vertical_rate}")
            }
        }
        3 | 4 => {
            let supersonic = subtype == 4;
            let heading_valid = bit(me, 13) != 0;
            let heading_raw = get_bits(me, 14, 10);
            let airspeed_type = if bit(me, 24) != 0 { "TAS" } else { "IAS" };
            let airspeed_raw = get_bits(me, 25, 10);
            let heading = if heading_valid {
                Some(f64::from(heading_raw) * 360.0 / 1024.0)
            } else {
                None
            };
            let airspeed = if airspeed_raw > 0 {
                Some((airspeed_raw as f64 - 1.0) * if supersonic { 4.0 } else { 1.0 })
            } else {
                None
            };
            if let Some(value) = heading {
                push_field(fields, "Heading", format!("{value:.1} deg"));
            } else {
                push_invalid_field(fields, "Heading", "unavailable");
            }
            if let Some(value) = airspeed {
                push_field(
                    fields,
                    "Airspeed",
                    format!("{value:.1} kt ({airspeed_type})"),
                );
            } else {
                push_invalid_field(fields, "Airspeed", format!("{airspeed_type} unavailable"));
            }
            format!(
                "Airborne velocity, airspeed {}, heading {}, vertical {vertical_rate}",
                airspeed.map_or_else(
                    || "unavailable".to_string(),
                    |value| format!("{value:.1} kt ({airspeed_type})"),
                ),
                heading.map_or_else(
                    || "unavailable".to_string(),
                    |value| format!("{value:.1} deg")
                )
            )
        }
        _ => {
            push_invalid_field(fields, "Velocity payload", "reserved subtype");
            format!("Airborne velocity, reserved subtype {subtype}")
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

    let mut fields = Vec::new();
    push_field(
        &mut fields,
        "Downlink format",
        format!("{df} ({})", df_name(df)),
    );
    push_field(
        &mut fields,
        "Length",
        format!(
            "{bit_len} bits ({})",
            if bit_len == 56 { "short" } else { "long" }
        ),
    );
    fields.push(DecodedField {
        label: "Parity/CRC",
        value: format!(
            "0x{parity:06X} (remainder 0x{remainder:06X}, {})",
            crc_status.label()
        ),
        invalid: crc_status == CrcStatus::Invalid,
    });

    let mut icao = None;
    let (summary, kind) = match df {
        17 | 18 => {
            if df == 17 || matches!(get_bits(bits, 5, 3), 0 | 6) {
                icao = Some(get_bits(bits, 8, 24));
            }
            decode_extended_squitter(bits, df, &mut fields)
        }
        11 => {
            if bit_len >= 32 {
                let address = get_bits(bits, 8, 24);
                icao = Some(address);
                push_field(
                    &mut fields,
                    "Capability (CA)",
                    get_bits(bits, 5, 3).to_string(),
                );
                push_field(&mut fields, "ICAO address", format!("{address:06X}"));
            }
            ("All-call reply".to_string(), MessageKind::Other)
        }
        4 | 5 | 20 | 21 => {
            let fs = get_bits(bits, 5, 3);
            let dr = get_bits(bits, 8, 5);
            let um = get_bits(bits, 13, 6);
            let ac_or_id = get_bits(bits, 19, 13);
            push_field(&mut fields, "Flight status (FS)", fs.to_string());
            push_field(&mut fields, "Downlink request (DR)", dr.to_string());
            push_field(&mut fields, "Utility message (UM)", um.to_string());
            if df == 4 || df == 20 {
                push_field(
                    &mut fields,
                    "Altitude code (AC)",
                    format!("0x{ac_or_id:04X}"),
                );
            } else {
                push_field(
                    &mut fields,
                    "Identity code (ID)",
                    format!("0x{ac_or_id:04X}"),
                );
            }
            if df == 20 || df == 21 {
                let mb_end = 88.min(bits.len());
                if bits.len() >= 32 && mb_end > 32 {
                    push_field(
                        &mut fields,
                        "Comm-B payload",
                        bits_to_hex(&bits[32..mb_end]),
                    );
                }
            }
            (
                format!("{}, unverified address parity", df_name(df)),
                MessageKind::Other,
            )
        }
        _ => (df_name(df).to_string(), MessageKind::Other),
    };

    DecodedPacket {
        df,
        df_name: df_name(df),
        bit_len,
        crc_status,
        parity,
        crc_remainder: remainder,
        icao,
        kind,
        summary,
        fields,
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

    fn field<'a>(decoded: &'a DecodedPacket, label: &str) -> Option<&'a str> {
        decoded
            .fields
            .iter()
            .find(|field| field.label == label)
            .map(|field| field.value.as_str())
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
        assert_eq!(
            field(&decoded, "Type code"),
            Some("11 (Airborne position (barometric))")
        );
        assert_eq!(field(&decoded, "Barometric altitude"), Some("38000 ft"));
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
        assert_eq!(field(&decoded, "Callsign"), Some("KLM1023"));
        assert_eq!(decoded.summary, "Aircraft identification, KLM1023");
        assert!(decoded.fields.iter().all(|field| !field.invalid));
    }

    #[test]
    fn decodes_known_velocity_messages() {
        let bits = bits_from_hex("8D485020994409940838175B284F");
        let decoded = decode_adsb(&bits);
        assert_eq!(decoded.crc_status, CrcStatus::Valid);
        assert_eq!(decoded.kind, MessageKind::AirborneVelocity);
        assert_eq!(field(&decoded, "Subtype"), Some("1"));
        assert!(field(&decoded, "Ground speed").is_some());
        assert!(field(&decoded, "Track").is_some());
        assert!(decoded.summary.contains("Airborne velocity"));

        let bits = bits_from_hex("8DA05F219B06B6AF189400CBC33F");
        let decoded = decode_adsb(&bits);
        assert_eq!(decoded.crc_status, CrcStatus::Valid);
        assert_eq!(decoded.kind, MessageKind::AirborneVelocity);
        assert_eq!(field(&decoded, "Subtype"), Some("3"));
        assert!(field(&decoded, "Airspeed").is_some());
        assert!(field(&decoded, "Heading").is_some());
    }

    #[test]
    fn detects_crc_errors() {
        let mut bits = bits_from_hex("8D40621D58C382D690C8AC2863A7");
        bits[20] ^= 1;
        let decoded = decode_adsb(&bits);
        assert_eq!(decoded.crc_status, CrcStatus::Invalid);
        let crc = decoded
            .fields
            .iter()
            .find(|field| field.label == "Parity/CRC")
            .unwrap();
        assert!(crc.invalid);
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
        assert_eq!(field(&decoded, "ICAO address"), Some("ABC123"));
    }
}
