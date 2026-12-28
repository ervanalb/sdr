//! Aircraft state derived from decoded ADS-B messages.
//!
//! An [`AircraftState`] maps ICAO addresses to [`Aircraft`] parameter sets.
//! Changing parameters (position, altitude, speed, heading, vertical rate, and
//! ground status) keep a sorted history of `(timestamp, value, packet)` updates
//! that is subject to live recording retention; persistent parameters (flight
//! ID, emitter category, transceiver capabilities, and the raw CPR cache) keep
//! the latest timestamped value and are never expired. The last-message record
//! is likewise retained. CPR latitude/longitude is retained only as the
//! persistent decode cache that produces the changing [`Aircraft::position`]
//! history, which is the source of truth for location.

use crate::document::{ClipId, ProcessorId};
use crate::processor::adsb_decode::{
    CapabilityKind, CrcStatus, DecodedCpr, DecodedOperationalStatus, DecodedPacket, DecodedPayload,
};
use std::collections::{BTreeMap, BTreeSet};

/// Aircraft identity: the 24-bit ICAO address.
pub type AircraftId = u32;

/// Reference to the ADS-B packet that caused a parameter update.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PacketReference {
    pub processor_id: ProcessorId,
    pub clip_id: ClipId,
    pub packet_id: usize,
}

/// The most recent decoded message for an aircraft.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LastMessage {
    /// Document time of the message, in seconds.
    pub time: f64,
    pub packet: PacketReference,
}

/// One entry in a changing parameter's history.
#[derive(Clone, Debug, PartialEq)]
pub struct ParameterSample<T> {
    /// Document time of the update, in seconds.
    pub time: f64,
    pub value: T,
    /// Packet that caused this update, when known.
    pub packet: Option<PacketReference>,
}

/// Timestamped history of a changing parameter, sorted by time.
#[derive(Clone, Debug, PartialEq)]
pub struct ParameterHistory<T> {
    pub samples: Vec<ParameterSample<T>>,
}

impl<T> Default for ParameterHistory<T> {
    fn default() -> Self {
        Self {
            samples: Vec::new(),
        }
    }
}

impl<T> ParameterHistory<T> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    pub fn push(&mut self, time: f64, value: T, packet: Option<PacketReference>) {
        if !time.is_finite() {
            return;
        }
        let sample = ParameterSample {
            time,
            value,
            packet,
        };
        match self.samples.last_mut() {
            Some(last) if time == last.time => *last = sample,
            Some(last) if time > last.time => self.samples.push(sample),
            _ => {
                let index = self.samples.partition_point(|entry| entry.time <= time);
                if index > 0 && self.samples[index - 1].time == time {
                    self.samples[index - 1] = sample;
                } else {
                    self.samples.insert(index, sample);
                }
            }
        }
    }

    /// Sample in effect at `time`: the latest sample at or before `time`, or
    /// the earliest sample when `time` precedes the history.
    pub fn sample_at(&self, time: f64) -> Option<&ParameterSample<T>> {
        if self.samples.is_empty() {
            return None;
        }
        let index = self.samples.partition_point(|sample| sample.time <= time);
        if index == 0 {
            Some(&self.samples[0])
        } else {
            Some(&self.samples[index - 1])
        }
    }

    /// Value in effect at `time`: the latest sample at or before `time`, or
    /// the earliest sample when `time` precedes the history.
    pub fn value_at(&self, time: f64) -> Option<&T> {
        self.sample_at(time).map(|sample| &sample.value)
    }

    fn retain(&mut self, mut keep: impl FnMut(&ParameterSample<T>) -> bool) {
        self.samples.retain(|sample| keep(sample));
    }
}

/// A persistent parameter: latest value plus update timestamp and provenance.
#[derive(Clone, Debug, PartialEq)]
pub struct PersistentParameter<T> {
    pub value: T,
    pub time: f64,
    pub packet: Option<PacketReference>,
}

impl<T> PersistentParameter<T> {
    pub fn new(value: T, time: f64, packet: Option<PacketReference>) -> Self {
        Self {
            value,
            time,
            packet,
        }
    }
}

/// Geodetic position in degrees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeoPosition {
    pub latitude: f64,
    pub longitude: f64,
}

/// Whether an altitude value came from barometric or GNSS encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AltitudeSource {
    Barometric,
    Gnss,
}

/// Altitude value in feet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Altitude {
    pub feet: f64,
    pub source: AltitudeSource,
}

/// Decoded ADS-B operational status (TC 31).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OperationalStatus {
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

/// Persistent ADS-B transceiver capabilities.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AdsbCapabilities {
    /// DF17/DF11 capability code (`CA`).
    pub ca: Option<u8>,
    pub ca_description: Option<String>,
    /// DF18 capability code (`CF`).
    pub cf: Option<u8>,
    pub cf_description: Option<String>,
    pub adsb_version: Option<u8>,
    pub operational_status: Option<OperationalStatus>,
}

/// One raw CPR frame in the persistent decode cache.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CprFrame {
    pub lat_cpr: u32,
    pub lon_cpr: u32,
    pub time: f64,
    pub surface: bool,
}

/// Persistent CPR cache holding the latest even and odd frames.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CprCache {
    pub even: Option<CprFrame>,
    pub odd: Option<CprFrame>,
}

/// Parameters and histories derived from one aircraft's ADS-B messages.
#[derive(Clone, Debug, PartialEq)]
pub struct Aircraft {
    pub id: AircraftId,
    /// Most recent decoded message time and provenance; never expired.
    pub last_message: Option<LastMessage>,
    /// Persistent ICAO flight identification.
    pub flight_id: Option<PersistentParameter<String>>,
    /// Persistent emitter category description.
    pub emitter_category: Option<PersistentParameter<String>>,
    /// Persistent transceiver capability description.
    pub transceiver_capabilities: Option<PersistentParameter<AdsbCapabilities>>,
    /// Persistent CPR state used to derive `position`.
    pub cpr: Option<PersistentParameter<CprCache>>,
    /// Changing actual position; the source of truth for location.
    pub position: ParameterHistory<GeoPosition>,
    /// Changing altitude in feet.
    pub altitude: ParameterHistory<Altitude>,
    /// Changing ground speed in knots.
    pub ground_speed: ParameterHistory<f64>,
    /// Changing ground track in degrees clockwise from north.
    pub track: ParameterHistory<f64>,
    /// Changing heading in degrees clockwise from north.
    pub heading: ParameterHistory<f64>,
    /// Changing airspeed in knots.
    pub airspeed: ParameterHistory<f64>,
    /// Changing vertical rate in feet per minute.
    pub vertical_rate: ParameterHistory<f64>,
    /// Whether the aircraft is on the ground.
    pub on_ground: ParameterHistory<bool>,
}

impl Aircraft {
    pub fn new(id: AircraftId) -> Self {
        Self {
            id,
            last_message: None,
            flight_id: None,
            emitter_category: None,
            transceiver_capabilities: None,
            cpr: None,
            position: ParameterHistory::new(),
            altitude: ParameterHistory::new(),
            ground_speed: ParameterHistory::new(),
            track: ParameterHistory::new(),
            heading: ParameterHistory::new(),
            airspeed: ParameterHistory::new(),
            vertical_rate: ParameterHistory::new(),
            on_ground: ParameterHistory::new(),
        }
    }

    /// Whether the aircraft holds no parameter data at all.
    pub fn is_empty(&self) -> bool {
        self.last_message.is_none()
            && self.flight_id.is_none()
            && self.emitter_category.is_none()
            && self.transceiver_capabilities.is_none()
            && self.cpr.is_none()
            && self.position.is_empty()
            && self.altitude.is_empty()
            && self.ground_speed.is_empty()
            && self.track.is_empty()
            && self.heading.is_empty()
            && self.airspeed.is_empty()
            && self.vertical_rate.is_empty()
            && self.on_ground.is_empty()
    }

    pub fn flight_id_value(&self) -> Option<&str> {
        self.flight_id.as_ref().map(|entry| entry.value.as_str())
    }

    pub fn capabilities(&self) -> Option<&AdsbCapabilities> {
        self.transceiver_capabilities
            .as_ref()
            .map(|entry| &entry.value)
    }

    /// Display identifier: the callsign when known, otherwise the ICAO
    /// address as `ICAO:` plus six hexadecimal digits.
    pub fn identifier(&self) -> String {
        match self
            .flight_id_value()
            .map(str::trim)
            .filter(|name| !name.is_empty())
        {
            Some(name) => name.to_string(),
            None => format!("ICAO:{:06X}", self.id),
        }
    }

    /// Most recent message at or before `time`. Falls back to the latest
    /// parameter sample when the latest message is after `time`.
    pub fn last_message_at(&self, time: f64) -> Option<LastMessage> {
        if let Some(message) = self.last_message
            && message.time <= time
        {
            return Some(message);
        }
        self.latest_data_message(Some(time))
    }

    /// Earliest known message at or after `time`.
    pub fn first_message_at_or_after(&self, time: f64) -> Option<LastMessage> {
        let mut best = None;
        if let Some(message) = self.last_message
            && message.time >= time
        {
            best = Some(message);
        }
        collect_history_earliest(&self.position, time, &mut best);
        collect_history_earliest(&self.altitude, time, &mut best);
        collect_history_earliest(&self.ground_speed, time, &mut best);
        collect_history_earliest(&self.track, time, &mut best);
        collect_history_earliest(&self.heading, time, &mut best);
        collect_history_earliest(&self.airspeed, time, &mut best);
        collect_history_earliest(&self.vertical_rate, time, &mut best);
        collect_history_earliest(&self.on_ground, time, &mut best);
        collect_persistent_earliest(&self.flight_id, time, &mut best);
        collect_persistent_earliest(&self.emitter_category, time, &mut best);
        collect_persistent_earliest(&self.transceiver_capabilities, time, &mut best);
        collect_persistent_earliest(&self.cpr, time, &mut best);
        best
    }

    /// Every time at which a changing parameter was updated, with the message
    /// that caused the update. Duplicate updates from one message are merged.
    pub fn changing_updates(&self) -> Vec<(f64, Option<PacketReference>)> {
        let mut updates = Vec::new();
        fn collect<T>(
            history: &ParameterHistory<T>,
            updates: &mut Vec<(f64, Option<PacketReference>)>,
        ) {
            updates.extend(
                history
                    .samples
                    .iter()
                    .map(|sample| (sample.time, sample.packet)),
            );
        }
        collect(&self.position, &mut updates);
        collect(&self.altitude, &mut updates);
        collect(&self.ground_speed, &mut updates);
        collect(&self.track, &mut updates);
        collect(&self.heading, &mut updates);
        collect(&self.airspeed, &mut updates);
        collect(&self.vertical_rate, &mut updates);
        collect(&self.on_ground, &mut updates);
        updates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        updates.dedup();
        updates
    }

    /// Latest parameter value/message timestamp at or before `limit`, when
    /// given.
    fn latest_data_message(&self, limit: Option<f64>) -> Option<LastMessage> {
        let mut best = None;
        collect_history_latest(&self.position, limit, &mut best);
        collect_history_latest(&self.altitude, limit, &mut best);
        collect_history_latest(&self.ground_speed, limit, &mut best);
        collect_history_latest(&self.track, limit, &mut best);
        collect_history_latest(&self.heading, limit, &mut best);
        collect_history_latest(&self.airspeed, limit, &mut best);
        collect_history_latest(&self.vertical_rate, limit, &mut best);
        collect_history_latest(&self.on_ground, limit, &mut best);
        collect_persistent_latest(&self.flight_id, limit, &mut best);
        collect_persistent_latest(&self.emitter_category, limit, &mut best);
        collect_persistent_latest(&self.transceiver_capabilities, limit, &mut best);
        collect_persistent_latest(&self.cpr, limit, &mut best);
        best
    }

    pub fn altitude_at(&self, time: f64) -> Option<Altitude> {
        self.altitude.value_at(time).copied()
    }

    pub fn ground_speed_at(&self, time: f64) -> Option<f64> {
        self.ground_speed.value_at(time).copied()
    }

    pub fn track_at(&self, time: f64) -> Option<f64> {
        self.track.value_at(time).copied()
    }

    pub fn heading_at(&self, time: f64) -> Option<f64> {
        self.heading
            .value_at(time)
            .copied()
            .or_else(|| self.track.value_at(time).copied())
    }

    pub fn airspeed_at(&self, time: f64) -> Option<f64> {
        self.airspeed.value_at(time).copied()
    }

    pub fn vertical_rate_at(&self, time: f64) -> Option<f64> {
        self.vertical_rate.value_at(time).copied()
    }

    pub fn on_ground_at(&self, time: f64) -> Option<bool> {
        self.on_ground.value_at(time).copied()
    }

    /// Seconds that `time` lies outside the first-to-last position sample
    /// span. Returns `Some(0.0)` inside the span and `None` when no position
    /// samples exist.
    pub fn position_extrapolation_seconds(&self, time: f64) -> Option<f64> {
        let first = self.position.samples.first()?;
        let last = self.position.samples.last()?;
        if time < first.time {
            Some(first.time - time)
        } else if time > last.time {
            Some(time - last.time)
        } else {
            Some(0.0)
        }
    }

    /// Position at `time`. Samples inside the recorded span are linearly
    /// interpolated; times before or after the span are extrapolated along the
    /// nearest heading/track and speed data.
    pub fn position_at(&self, time: f64) -> Option<GeoPosition> {
        let first = self.position.samples.first()?;
        if time < first.time {
            return Some(self.extrapolate_position(first, time));
        }
        let last = self.position.samples.last()?;
        if time > last.time {
            return Some(self.extrapolate_position(last, time));
        }
        let index = self
            .position
            .samples
            .partition_point(|sample| sample.time <= time);
        if index == 0 {
            return Some(first.value);
        }
        let before = &self.position.samples[index - 1];
        if time == before.time || index >= self.position.samples.len() {
            return Some(before.value);
        }
        let after = &self.position.samples[index];
        let span = after.time - before.time;
        if span <= 0.0 || !span.is_finite() {
            return Some(before.value);
        }
        let fraction = ((time - before.time) / span).clamp(0.0, 1.0);
        Some(interpolate_position(before.value, after.value, fraction))
    }

    fn velocity_for_extrapolation(&self, time: f64) -> Option<(f64, f64)> {
        let ground_speed = self.ground_speed_at(time);
        let track = self.track_at(time);
        let airspeed = self.airspeed_at(time);
        let heading = self.heading_at(time);
        if let (Some(speed), Some(direction)) = (ground_speed, self.track_at(time)) {
            return Some((speed, direction));
        }
        if let (Some(speed), Some(direction)) = (airspeed, self.heading_at(time)) {
            return Some((speed, direction));
        }
        if let (Some(speed), Some(direction)) = (ground_speed, heading) {
            return Some((speed, direction));
        }
        if let (Some(speed), Some(direction)) = (airspeed, track) {
            return Some((speed, direction));
        }
        None
    }

    fn extrapolate_position(
        &self,
        anchor: &ParameterSample<GeoPosition>,
        time: f64,
    ) -> GeoPosition {
        let Some((speed_kt, direction_deg)) = self.velocity_for_extrapolation(time) else {
            return anchor.value;
        };
        if !speed_kt.is_finite() || !direction_deg.is_finite() {
            return anchor.value;
        }
        let delta_hours = (time - anchor.time) / 3600.0;
        let direction = direction_deg.to_radians();
        let north_nm = speed_kt * delta_hours * direction.cos();
        let east_nm = speed_kt * delta_hours * direction.sin();
        let latitude = (anchor.value.latitude + north_nm / 60.0).clamp(-90.0, 90.0);
        let cos_latitude = anchor.value.latitude.to_radians().cos().abs().max(1e-6);
        let longitude = normalize_lon(anchor.value.longitude + east_nm / (60.0 * cos_latitude));
        GeoPosition {
            latitude,
            longitude,
        }
    }

    fn update_cpr(&mut self, cpr: DecodedCpr, time: f64, packet: PacketReference) {
        let reference = self.position.samples.last().map(|sample| sample.value);
        let decoded = {
            let entry = self.cpr.get_or_insert_with(|| {
                PersistentParameter::new(CprCache::default(), time, Some(packet))
            });
            let frame = CprFrame {
                lat_cpr: cpr.lat_cpr,
                lon_cpr: cpr.lon_cpr,
                time,
                surface: cpr.surface,
            };
            if cpr.odd {
                entry.value.odd = Some(frame);
            } else {
                entry.value.even = Some(frame);
            }
            entry.time = time;
            entry.packet = Some(packet);
            decode_cpr(&entry.value, cpr.odd, cpr.surface, reference)
        };
        if let Some(position) = decoded {
            self.position.push(time, position, Some(packet));
        }
    }

    fn expire(&mut self, retain_time: f64, active_clips: Option<&BTreeSet<ClipId>>) {
        expire_history(&mut self.position, retain_time, active_clips);
        expire_history(&mut self.altitude, retain_time, active_clips);
        expire_history(&mut self.ground_speed, retain_time, active_clips);
        expire_history(&mut self.track, retain_time, active_clips);
        expire_history(&mut self.heading, retain_time, active_clips);
        expire_history(&mut self.airspeed, retain_time, active_clips);
        expire_history(&mut self.vertical_rate, retain_time, active_clips);
        expire_history(&mut self.on_ground, retain_time, active_clips);
        // Persistent parameters and the last-message record never expire.
    }

    fn remove_source(&mut self, source_removed: impl Fn(&PacketReference) -> bool) {
        remove_history_source(&mut self.position, &source_removed);
        remove_history_source(&mut self.altitude, &source_removed);
        remove_history_source(&mut self.ground_speed, &source_removed);
        remove_history_source(&mut self.track, &source_removed);
        remove_history_source(&mut self.heading, &source_removed);
        remove_history_source(&mut self.airspeed, &source_removed);
        remove_history_source(&mut self.vertical_rate, &source_removed);
        remove_history_source(&mut self.on_ground, &source_removed);
        remove_persistent_source(&mut self.flight_id, &source_removed);
        remove_persistent_source(&mut self.emitter_category, &source_removed);
        remove_persistent_source(&mut self.transceiver_capabilities, &source_removed);
        remove_persistent_source(&mut self.cpr, &source_removed);
        if self
            .last_message
            .is_some_and(|message| source_removed(&message.packet))
        {
            self.last_message = self.latest_data_message(None);
        }
    }
}

/// All aircraft derived from ADS-B packets.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AircraftState {
    pub aircraft: BTreeMap<AircraftId, Aircraft>,
}

impl AircraftState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.aircraft.is_empty()
    }

    pub fn len(&self) -> usize {
        self.aircraft.len()
    }

    pub fn get(&self, id: AircraftId) -> Option<&Aircraft> {
        self.aircraft.get(&id)
    }

    pub fn clear(&mut self) {
        self.aircraft.clear();
    }

    /// Apply one decoded packet from a processor output.
    pub(crate) fn ingest_packet(
        &mut self,
        processor_id: ProcessorId,
        clip_id: ClipId,
        packet_id: usize,
        time: f64,
        decoded: &DecodedPacket,
    ) {
        if !time.is_finite() || decoded.crc_status == CrcStatus::Invalid {
            return;
        }
        let Some(id) = decoded.icao else {
            return;
        };
        let packet = PacketReference {
            processor_id,
            clip_id,
            packet_id,
        };
        let aircraft = self.aircraft.entry(id).or_insert_with(|| Aircraft::new(id));
        aircraft.last_message = Some(LastMessage { time, packet });

        if let Some(header) = &decoded.header_capability {
            let entry = aircraft.transceiver_capabilities.get_or_insert_with(|| {
                PersistentParameter::new(AdsbCapabilities::default(), time, Some(packet))
            });
            match header.kind {
                CapabilityKind::AdsbCa | CapabilityKind::AllCallCa => {
                    entry.value.ca = Some(header.code);
                    entry.value.ca_description = Some(header.description.to_string());
                }
                CapabilityKind::AdsbCf => {
                    entry.value.cf = Some(header.code);
                    entry.value.cf_description = Some(header.description.to_string());
                }
            }
            entry.time = time;
            entry.packet = Some(packet);
        }

        match decoded.payload.as_ref() {
            None => {}
            Some(DecodedPayload::Identification {
                callsign,
                emitter_category,
            }) => {
                if let Some(callsign) = callsign
                    && !callsign.trim().is_empty()
                {
                    aircraft.flight_id = Some(PersistentParameter::new(
                        callsign.trim().to_string(),
                        time,
                        Some(packet),
                    ));
                }
                if !emitter_category.is_empty() {
                    aircraft.emitter_category = Some(PersistentParameter::new(
                        (*emitter_category).to_string(),
                        time,
                        Some(packet),
                    ));
                }
            }
            Some(DecodedPayload::SurfacePosition {
                cpr,
                speed_kt,
                track_deg,
            }) => {
                aircraft.on_ground.push(time, true, Some(packet));
                if let Some(speed) = speed_kt {
                    aircraft.ground_speed.push(time, *speed, Some(packet));
                }
                if let Some(track) = track_deg {
                    aircraft.track.push(time, *track, Some(packet));
                }
                aircraft.update_cpr(*cpr, time, packet);
            }
            Some(DecodedPayload::AirbornePosition {
                cpr,
                altitude_ft,
                gnss,
            }) => {
                aircraft.on_ground.push(time, false, Some(packet));
                if let Some(feet) = altitude_ft {
                    aircraft.altitude.push(
                        time,
                        Altitude {
                            feet: *feet,
                            source: if *gnss {
                                AltitudeSource::Gnss
                            } else {
                                AltitudeSource::Barometric
                            },
                        },
                        Some(packet),
                    );
                }
                aircraft.update_cpr(*cpr, time, packet);
            }
            Some(DecodedPayload::AirborneVelocity(velocity)) => {
                if let Some(speed) = velocity.ground_speed_kt {
                    aircraft.ground_speed.push(time, speed, Some(packet));
                }
                if let Some(track) = velocity.track_deg {
                    aircraft.track.push(time, track, Some(packet));
                }
                if let Some(heading) = velocity.heading_deg {
                    aircraft.heading.push(time, heading, Some(packet));
                }
                if let Some(speed) = velocity.airspeed_kt {
                    aircraft.airspeed.push(time, speed, Some(packet));
                }
                if let Some(rate) = velocity.vertical_rate_fpm {
                    aircraft.vertical_rate.push(time, rate, Some(packet));
                }
            }
            Some(DecodedPayload::OperationalStatus(status)) => {
                let entry = aircraft.transceiver_capabilities.get_or_insert_with(|| {
                    PersistentParameter::new(AdsbCapabilities::default(), time, Some(packet))
                });
                merge_operational_status(&mut entry.value, *status);
                entry.time = time;
                entry.packet = Some(packet);
            }
        }

        if aircraft.is_empty() {
            self.aircraft.remove(&id);
        }
    }

    /// Clear updates derived from one clip, such as when that clip's processor
    /// work is invalidated or re-run.
    pub fn remove_clip(&mut self, clip_id: ClipId) {
        for aircraft in self.aircraft.values_mut() {
            aircraft.remove_source(|packet| packet.clip_id == clip_id);
        }
        self.aircraft.retain(|_, aircraft| !aircraft.is_empty());
    }

    /// Clear updates derived from one processor, such as when it is removed
    /// or re-run.
    pub fn remove_processor(&mut self, processor_id: ProcessorId) {
        for aircraft in self.aircraft.values_mut() {
            aircraft.remove_source(|packet| packet.processor_id == processor_id);
        }
        self.aircraft.retain(|_, aircraft| !aircraft.is_empty());
    }

    /// Expire changing-parameter data older than `retain_time`; persistent
    /// parameters and last-message records stay.
    pub fn expire(&mut self, retain_time: f64) {
        for aircraft in self.aircraft.values_mut() {
            aircraft.expire(retain_time, None);
        }
        self.aircraft.retain(|_, aircraft| !aircraft.is_empty());
    }

    /// Expire data older than `retain_time` from active recording clips only,
    /// leaving non-recording clip data untouched like processor histories.
    pub fn expire_recording_clips(&mut self, retain_time: f64, active_clips: &BTreeSet<ClipId>) {
        for aircraft in self.aircraft.values_mut() {
            aircraft.expire(retain_time, Some(active_clips));
        }
        self.aircraft.retain(|_, aircraft| !aircraft.is_empty());
    }
}

fn merge_operational_status(capabilities: &mut AdsbCapabilities, status: DecodedOperationalStatus) {
    capabilities.adsb_version = Some(status.adsb_version);
    capabilities.operational_status = Some(OperationalStatus {
        subtype: status.subtype,
        capability_class: status.capability_class,
        operational_mode: status.operational_mode,
        adsb_version: status.adsb_version,
        nic_supplement_a: status.nic_supplement_a,
        nac_p: status.nac_p,
        gva: status.gva,
        sil: status.sil,
        nic_supplement_b: status.nic_supplement_b,
        hrd: status.hrd,
        sil_supplement: status.sil_supplement,
    });
}

fn sample_expired(
    packet: &Option<PacketReference>,
    time: f64,
    retain_time: f64,
    active_clips: Option<&BTreeSet<ClipId>>,
) -> bool {
    if time >= retain_time {
        return false;
    }
    match active_clips {
        None => true,
        Some(active) => packet
            .as_ref()
            .is_none_or(|packet| active.contains(&packet.clip_id)),
    }
}

fn expire_history<T>(
    history: &mut ParameterHistory<T>,
    retain_time: f64,
    active_clips: Option<&BTreeSet<ClipId>>,
) {
    history
        .retain(|sample| !sample_expired(&sample.packet, sample.time, retain_time, active_clips));
}

fn remove_history_source<T>(
    history: &mut ParameterHistory<T>,
    source_removed: &impl Fn(&PacketReference) -> bool,
) {
    history.retain(|sample| {
        sample
            .packet
            .as_ref()
            .is_none_or(|packet| !source_removed(packet))
    });
}

fn consider_latest(
    best: &mut Option<LastMessage>,
    time: f64,
    packet: Option<PacketReference>,
    limit: Option<f64>,
) {
    let Some(packet) = packet else {
        return;
    };
    if limit.is_some_and(|limit| time > limit) {
        return;
    }
    if best.is_none_or(|current| time > current.time) {
        *best = Some(LastMessage { time, packet });
    }
}

fn collect_history_latest<T>(
    history: &ParameterHistory<T>,
    limit: Option<f64>,
    best: &mut Option<LastMessage>,
) {
    for sample in &history.samples {
        consider_latest(best, sample.time, sample.packet, limit);
    }
}

fn collect_persistent_latest<T>(
    slot: &Option<PersistentParameter<T>>,
    limit: Option<f64>,
    best: &mut Option<LastMessage>,
) {
    if let Some(entry) = slot {
        consider_latest(best, entry.time, entry.packet, limit);
    }
}

fn consider_earliest(
    best: &mut Option<LastMessage>,
    time: f64,
    packet: Option<PacketReference>,
    limit: f64,
) {
    let Some(packet) = packet else {
        return;
    };
    if time < limit {
        return;
    }
    if best.is_none_or(|current| time < current.time) {
        *best = Some(LastMessage { time, packet });
    }
}

fn collect_history_earliest<T>(
    history: &ParameterHistory<T>,
    limit: f64,
    best: &mut Option<LastMessage>,
) {
    for sample in &history.samples {
        consider_earliest(best, sample.time, sample.packet, limit);
    }
}

fn collect_persistent_earliest<T>(
    slot: &Option<PersistentParameter<T>>,
    limit: f64,
    best: &mut Option<LastMessage>,
) {
    if let Some(entry) = slot {
        consider_earliest(best, entry.time, entry.packet, limit);
    }
}

fn remove_persistent_source<T>(
    slot: &mut Option<PersistentParameter<T>>,
    source_removed: &impl Fn(&PacketReference) -> bool,
) {
    if slot
        .as_ref()
        .is_some_and(|entry| entry.packet.as_ref().is_some_and(source_removed))
    {
        *slot = None;
    }
}

fn interpolate_position(a: GeoPosition, b: GeoPosition, fraction: f64) -> GeoPosition {
    let mut delta_lon = b.longitude - a.longitude;
    if delta_lon > 180.0 {
        delta_lon -= 360.0;
    } else if delta_lon < -180.0 {
        delta_lon += 360.0;
    }
    GeoPosition {
        latitude: a.latitude + (b.latitude - a.latitude) * fraction,
        longitude: normalize_lon(a.longitude + delta_lon * fraction),
    }
}

fn normalize_lon(lon: f64) -> f64 {
    (lon + 180.0).rem_euclid(360.0) - 180.0
}

fn cpr_nl(latitude: f64) -> f64 {
    let latitude = latitude.abs();
    if latitude >= 87.0 {
        return 1.0;
    }
    let lat_rad = latitude.to_radians();
    let nz = 15.0;
    let a = 1.0 - (std::f64::consts::PI / (2.0 * nz)).cos();
    let b = lat_rad.cos().powi(2);
    (2.0 * std::f64::consts::PI / (1.0 - a / b).acos()).floor()
}

fn nearest_surface_latitude(candidate: f64, reference_latitude: f64) -> Option<f64> {
    let mut best: Option<f64> = None;
    for latitude in [candidate, candidate - 90.0] {
        if !(-90.0..=90.0).contains(&latitude) {
            continue;
        }
        match best {
            None => best = Some(latitude),
            Some(current)
                if (latitude - reference_latitude).abs() < (current - reference_latitude).abs() =>
            {
                best = Some(latitude);
            }
            Some(_) => {}
        }
    }
    best
}

fn nearest_surface_longitude(candidate: f64, reference_longitude: f64) -> f64 {
    let mut best = normalize_lon(candidate);
    let mut best_distance = angular_distance_deg(best, reference_longitude);
    for turn in [-2.0, -1.0, 1.0, 2.0] {
        let longitude = normalize_lon(candidate + turn * 90.0);
        let distance = angular_distance_deg(longitude, reference_longitude);
        if distance < best_distance {
            best = longitude;
            best_distance = distance;
        }
    }
    best
}

fn angular_distance_deg(a: f64, b: f64) -> f64 {
    let mut delta = (a - b).rem_euclid(360.0);
    if delta > 180.0 {
        delta -= 360.0;
    }
    delta.abs()
}

fn decode_cpr(
    cache: &CprCache,
    latest_odd: bool,
    surface: bool,
    reference: Option<GeoPosition>,
) -> Option<GeoPosition> {
    let even = cache.even?;
    let odd = cache.odd?;
    if even.surface != surface || odd.surface != surface {
        return None;
    }
    let max_age = if surface { 25.0 } else { 10.0 };
    if (even.time - odd.time).abs() > max_age {
        return None;
    }
    let range = if surface { 90.0 } else { 360.0 };
    let lat_even = even.lat_cpr as f64 / 131_072.0;
    let lat_odd = odd.lat_cpr as f64 / 131_072.0;
    let lon_even = even.lon_cpr as f64 / 131_072.0;
    let lon_odd = odd.lon_cpr as f64 / 131_072.0;
    let j = (59.0 * lat_even - 60.0 * lat_odd + 0.5).floor();
    let dlat_even = range / 60.0;
    let dlat_odd = range / 59.0;
    let mut latitude = if latest_odd {
        dlat_odd * (j.rem_euclid(59.0) + lat_odd)
    } else {
        dlat_even * (j.rem_euclid(60.0) + lat_even)
    };
    if !surface {
        if latitude >= 270.0 {
            latitude -= 360.0;
        }
        if !(-90.0..=90.0).contains(&latitude) {
            return None;
        }
    }
    let nl = cpr_nl(latitude);
    let m = (lon_even * (nl - 1.0) - lon_odd * nl + 0.5).floor();
    let (ni, raw_lon) = if latest_odd {
        ((nl - 1.0).max(1.0), lon_odd)
    } else {
        (nl.max(1.0), lon_even)
    };
    let longitude = (range / ni) * (m.rem_euclid(ni) + raw_lon);
    if surface {
        let reference = reference?;
        let latitude = nearest_surface_latitude(latitude, reference.latitude)?;
        let longitude = nearest_surface_longitude(longitude, reference.longitude);
        Some(GeoPosition {
            latitude,
            longitude,
        })
    } else {
        Some(GeoPosition {
            latitude,
            longitude: normalize_lon(longitude),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::processor::adsb_decode::decode_adsb;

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

    fn packet(processor_id: ProcessorId, clip_id: ClipId, packet_id: usize) -> PacketReference {
        PacketReference {
            processor_id,
            clip_id,
            packet_id,
        }
    }

    #[test]
    fn parameter_history_clamps_and_inserts_in_time_order() {
        let mut history = ParameterHistory::new();
        history.push(5.0, 3, None);
        history.push(1.0, 1, None);
        history.push(3.0, 2, None);
        assert_eq!(
            history.samples.iter().map(|s| s.value).collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
        assert_eq!(history.value_at(0.0), Some(&1));
        assert_eq!(history.value_at(3.0), Some(&2));
        assert_eq!(history.value_at(4.0), Some(&2));
        assert_eq!(history.value_at(10.0), Some(&3));
    }

    #[test]
    fn cpr_pair_decodes_known_airborne_position() {
        let even = decode_adsb(&bits_from_hex("8D40621D58C382D690C8AC2863A7"));
        let odd = decode_adsb(&bits_from_hex("8D40621D58C386435CC412692AD6"));
        assert_eq!(even.crc_status, CrcStatus::Valid);
        assert_eq!(odd.crc_status, CrcStatus::Valid);
        let mut state = AircraftState::new();
        // The newer frame's CPR flag selects the reference; make the even
        // frame the newer one to match the standard worked example.
        state.ingest_packet(1, 1, 1, 10.0, &odd);
        state.ingest_packet(1, 1, 2, 10.5, &even);
        let aircraft = state.get(0x40621D).expect("aircraft created");
        let position = aircraft.position_at(10.5).expect("decoded position");
        assert!((position.latitude - 52.2572).abs() < 0.001, "{position:?}");
        assert!((position.longitude - 3.91937).abs() < 0.001, "{position:?}");
        let altitude = aircraft.altitude_at(10.0).expect("altitude");
        assert_eq!(altitude.feet, 38000.0);
        assert_eq!(altitude.source, AltitudeSource::Barometric);
        assert!(aircraft.cpr.as_ref().unwrap().value.even.is_some());
        assert!(aircraft.cpr.as_ref().unwrap().value.odd.is_some());
    }

    #[test]
    fn ingestion_updates_identification_velocity_and_capabilities() {
        let ident = decode_adsb(&bits_from_hex("8D4840D6202CC371C32CE0576098"));
        let velocity = decode_adsb(&bits_from_hex("8D485020994409940838175B284F"));
        let mut state = AircraftState::new();
        state.ingest_packet(7, 1, 11, 1.0, &ident);
        state.ingest_packet(7, 1, 12, 2.0, &velocity);
        let ident_aircraft = state.get(0x4840D6).expect("identification aircraft");
        assert_eq!(ident_aircraft.flight_id_value(), Some("KLM1023"));
        assert!(ident_aircraft.emitter_category.is_some());
        let velocity_aircraft = state.get(0x485020).expect("velocity aircraft");
        assert!(velocity_aircraft.ground_speed_at(2.0).is_some());
        assert!(velocity_aircraft.track_at(2.0).is_some());
        assert!(velocity_aircraft.vertical_rate_at(2.0).is_some());
        let capabilities = ident_aircraft.capabilities().expect("capabilities");
        assert_eq!(capabilities.ca, Some(5));
        assert!(capabilities.ca_description.is_some());
    }

    #[test]
    fn expiry_removes_old_changes_but_keeps_persistent_values() {
        let ident = decode_adsb(&bits_from_hex("8D4840D6202CC371C32CE0576098"));
        let even = decode_adsb(&bits_from_hex("8D40621D58C382D690C8AC2863A7"));
        let odd = decode_adsb(&bits_from_hex("8D40621D58C386435CC412692AD6"));
        let mut state = AircraftState::new();
        state.ingest_packet(1, 10, 1, 1.0, &ident);
        state.ingest_packet(2, 10, 2, 1.0, &odd);
        state.ingest_packet(2, 10, 3, 1.5, &even);
        state.ingest_packet(1, 20, 4, 1.0, &ident);

        let active = BTreeSet::from([10]);
        state.expire_recording_clips(4.0, &active);
        assert_eq!(state.len(), 2);
        let identified = state.get(0x4840D6).unwrap();
        // The latest identifier came from the non-recording clip and stays.
        assert_eq!(identified.flight_id_value(), Some("KLM1023"));
        assert_eq!(identified.identifier(), "KLM1023");
        assert!(identified.transceiver_capabilities.is_some());
        assert_eq!(
            identified.last_message.map(|message| message.time),
            Some(1.0)
        );

        let positioned = state.get(0x40621D).unwrap();
        assert!(positioned.position.is_empty());
        assert!(positioned.altitude.is_empty());
        assert!(positioned.on_ground.is_empty());
        assert!(positioned.position_at(1.5).is_none());
        assert!(positioned.cpr.is_some());
        assert_eq!(positioned.identifier(), "ICAO:40621D");
        assert_eq!(
            positioned.last_message.map(|message| message.time),
            Some(1.5)
        );

        // Persistent data remains even when every active clip expires.
        let active = BTreeSet::from([20]);
        state.expire_recording_clips(4.0, &active);
        assert_eq!(state.len(), 2);
        assert_eq!(
            state.get(0x4840D6).unwrap().flight_id_value(),
            Some("KLM1023")
        );
        assert!(state.get(0x40621D).unwrap().cpr.is_some());
    }

    #[test]
    fn removing_source_deletes_aircraft_without_remaining_data() {
        let ident = decode_adsb(&bits_from_hex("8D4840D6202CC371C32CE0576098"));
        let mut state = AircraftState::new();
        state.ingest_packet(3, 5, 1, 1.0, &ident);
        state.remove_clip(5);
        assert!(state.is_empty());

        state.ingest_packet(3, 5, 2, 1.0, &ident);
        state.remove_processor(3);
        assert!(state.is_empty());
    }

    #[test]
    fn position_interpolates_and_extrapolates_with_speed_and_direction() {
        let mut aircraft = Aircraft::new(0xABCDEF);
        aircraft.position.push(
            100.0,
            GeoPosition {
                latitude: 0.0,
                longitude: 0.0,
            },
            Some(packet(1, 1, 1)),
        );
        aircraft.position.push(
            200.0,
            GeoPosition {
                latitude: 1.0,
                longitude: 0.0,
            },
            Some(packet(1, 1, 2)),
        );
        aircraft
            .ground_speed
            .push(100.0, 60.0, Some(packet(1, 1, 1)));
        aircraft.track.push(100.0, 0.0, Some(packet(1, 1, 1)));

        let middle = aircraft.position_at(150.0).unwrap();
        assert!((middle.latitude - 0.5).abs() < 1e-9);

        // 60 kt for one hour is 60 nautical miles, or one degree of latitude.
        // The last position sample is at t=200, so extrapolate from there.
        let after = aircraft.position_at(3800.0).unwrap();
        assert!((after.latitude - 2.0).abs() < 1e-6, "{after:?}");
        assert!(after.longitude.abs() < 1e-6, "{after:?}");

        let before = aircraft.position_at(100.0 - 3600.0).unwrap();
        assert!((before.latitude - (-1.0)).abs() < 1e-6, "{before:?}");

        aircraft
            .ground_speed
            .push(100.0, 0.0, Some(packet(1, 1, 3)));
        let stopped = aircraft.position_at(3800.0).unwrap();
        assert!((stopped.latitude - 1.0).abs() < 1e-6, "{stopped:?}");
    }
}
