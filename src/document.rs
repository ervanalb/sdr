//! Document model, clip IQ storage, and the `.sdr` file format.
//!
//! Clip IQ samples live exclusively in wgpu storage buffers wrapped by
//! [`Chunk`]. A chunk is uploaded once when it is recorded or loaded from a
//! file and downloaded once when the document is saved; all processing reads
//! the GPU buffers directly. [`Document`] is the runtime document shared with
//! analysis workers, while `StoredDocument` is its serializable on-disk
//! mirror.

use crate::{
    batch::IqFormat,
    chunked_deque::ChunkedDeque,
    hardware::{RawIqSamples, StreamId},
    id_factory::{ClipNameAllocator, IdFactory},
    processor::{ProcessorParameters, SpecificProcessorParameters},
    spectrogram_config::{
        MIN_FFT_SIZE, SpectrogramSettingError, SpectrogramTargets, resolve_fft_size,
        resolve_for_device, validate_spectrogram_settings,
    },
};
use bincode::Options as _;
use chrono::{DateTime, Utc};
use num_complex::Complex;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    rc::{Rc, Weak},
    sync::Arc,
};
use wgpu::{Buffer, BufferUsages, Device, Queue};

pub type ClipId = usize;
pub type RecordingId = usize;
/// Document-scoped processor identifier. Allocated as `max + 1` and never
/// reused.
pub type ProcessorId = usize;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClipDescriptor {
    pub name: String,
    pub frequency: f64,
    pub sample_rate: f64,
    pub reference_time: f64,
    pub chunk_size: usize,
    /// Baked spectrogram FFT size: the smallest power of two at the target bin
    /// width when the clip was created.
    pub fft_size: usize,
    /// Baked number of STFT spectra averaged into one display row.
    pub averaging_count: usize,
}

impl ClipDescriptor {
    pub fn time(&self, index: f64) -> f64 {
        self.reference_time + index * self.chunk_size as f64 / self.sample_rate
    }

    pub fn index(&self, time: f64) -> f64 {
        (time - self.reference_time) * self.sample_rate / self.chunk_size as f64
    }

    pub fn freq_min(&self) -> f64 {
        self.frequency - 0.5 * self.sample_rate
    }

    pub fn freq_max(&self) -> f64 {
        self.frequency + 0.5 * self.sample_rate
    }
}

#[derive(Clone, Debug)]
pub struct Clip {
    pub descriptor: ClipDescriptor,
    pub chunks: ChunkedDeque<Chunk>,
}

impl Clip {
    /// Payload bytes of the clip's retained IQ samples.
    pub fn storage_bytes(&self) -> u64 {
        self.chunks.iter().map(Chunk::storage_bytes).sum()
    }
}

struct GpuChunk {
    buffer: Buffer,
    format: IqFormat,
    len: usize,
    device: Device,
    queue: Queue,
}

/// One GPU-resident IQ chunk.
///
/// Clip samples live in wgpu storage buffers for the lifetime of the
/// document. The buffer's layout is the native complex sample format named by
/// [`Chunk::format`], padded to a multiple of four bytes; [`Chunk::len`] is
/// the exact complex sample count. Uploads happen once when a chunk is
/// recorded or loaded, and the only host readback is when a document is saved.
#[derive(Clone)]
pub struct Chunk(Arc<GpuChunk>);

impl std::fmt::Debug for Chunk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Chunk({:?}, {} samples)", self.0.format, self.0.len)
    }
}

impl Chunk {
    /// Upload host IQ samples once into a GPU storage buffer.
    pub fn upload(device: &Device, queue: &Queue, samples: &RawIqSamples) -> Self {
        let format = IqFormat::of(samples);
        let bytes = IqFormat::bytes_of(samples);
        let padded = bytes.len().max(4).next_multiple_of(4);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Clip IQ chunk"),
            size: padded as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        let mut padded_bytes = vec![0u8; padded];
        padded_bytes[..bytes.len()].copy_from_slice(bytes);
        {
            let mut view = buffer
                .slice(..)
                .get_mapped_range_mut()
                .expect("newly created chunk buffer is mapped");
            view.copy_from_slice(&padded_bytes);
        }
        buffer.unmap();
        Chunk(Arc::new(GpuChunk {
            buffer,
            format,
            len: samples.len(),
            device: device.clone(),
            queue: queue.clone(),
        }))
    }

    /// Wrap an existing GPU buffer as a chunk.
    ///
    /// The buffer must already contain `len` complex samples in `format` and
    /// be padded to a multiple of four bytes. It must have been created on the
    /// same device as `device`.
    pub fn from_gpu_buffer(
        device: &Device,
        queue: &Queue,
        buffer: Buffer,
        format: IqFormat,
        len: usize,
    ) -> Self {
        debug_assert!(
            buffer.size() >= (len * format.bytes_per_sample()).max(4).next_multiple_of(4) as u64
        );
        Chunk(Arc::new(GpuChunk {
            buffer,
            format,
            len,
            device: device.clone(),
            queue: queue.clone(),
        }))
    }

    /// Storage format of this chunk.
    pub fn format(&self) -> IqFormat {
        self.0.format
    }

    /// Number of complex samples in this chunk.
    pub fn len(&self) -> usize {
        self.0.len
    }

    pub fn is_empty(&self) -> bool {
        self.0.len == 0
    }

    /// Normalization full-scale for this chunk's storage format.
    pub fn full_scale(&self) -> f64 {
        f64::from(self.0.format.full_scale())
    }

    /// The chunk's GPU storage buffer.
    pub fn buffer(&self) -> &Buffer {
        &self.0.buffer
    }

    /// Download the chunk's samples to host memory.
    ///
    /// Used when saving a document to a file and by host-side tests. Normal
    /// processing reads the buffer directly on the GPU.
    pub fn read_samples(&self) -> Result<RawIqSamples, String> {
        let bytes = self.read_bytes()?;
        let len = self.0.len;
        match self.0.format {
            IqFormat::Cs8 => {
                let mut samples = vec![Complex::new(0i8, 0i8); len];
                bytemuck::cast_slice_mut::<Complex<i8>, u8>(&mut samples)
                    .copy_from_slice(&bytes[..len * 2]);
                Ok(RawIqSamples::CS8(samples.into_boxed_slice()))
            }
            IqFormat::F32 => {
                let mut samples = vec![Complex::new(0.0f32, 0.0f32); len];
                bytemuck::cast_slice_mut::<Complex<f32>, u8>(&mut samples)
                    .copy_from_slice(&bytes[..len * 8]);
                Ok(RawIqSamples::CF32(samples.into_boxed_slice()))
            }
            IqFormat::Cs16 { .. } => {
                let mut samples = vec![Complex::new(0i16, 0i16); len];
                bytemuck::cast_slice_mut::<Complex<i16>, u8>(&mut samples)
                    .copy_from_slice(&bytes[..len * 4]);
                Ok(RawIqSamples::cs16(
                    samples.into_boxed_slice(),
                    self.0.format.full_scale(),
                ))
            }
        }
    }

    fn read_bytes(&self) -> Result<Vec<u8>, String> {
        let byte_len = self.0.len * self.0.format.bytes_per_sample();
        if byte_len == 0 {
            return Ok(Vec::new());
        }
        let padded = byte_len.next_multiple_of(4);
        if padded as u64 > self.0.buffer.size() {
            return Err(format!(
                "chunk buffer is {} bytes but {} samples need {padded} bytes",
                self.0.buffer.size(),
                self.0.len
            ));
        }
        let staging = self.0.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Chunk readback"),
            size: padded as u64,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .0
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Chunk readback"),
            });
        encoder.copy_buffer_to_buffer(&self.0.buffer, 0, &staging, 0, padded as u64);
        self.0.queue.submit([encoder.finish()]);

        let slice = staging.slice(0..padded as u64);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.0
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| error.to_string())?;
        match receiver.recv() {
            Ok(Ok(())) => {
                let data = {
                    let view = slice
                        .get_mapped_range()
                        .map_err(|error| error.to_string())?;
                    view[..byte_len].to_vec()
                };
                staging.unmap();
                Ok(data)
            }
            Ok(Err(error)) => Err(error.to_string()),
            Err(error) => Err(error.to_string()),
        }
    }

    /// Identity of the shared sample allocation, used to deduplicate
    /// copy-on-write snapshots.
    pub(crate) fn allocation_id(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }

    /// Payload bytes of this chunk's IQ samples.
    pub(crate) fn storage_bytes(&self) -> u64 {
        self.0.len as u64 * self.0.format.bytes_per_sample() as u64
    }
}

impl PartialEq for Chunk {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// The runtime document containing clips whose IQ chunks live in GPU memory.
// TODO: Remove Clone and pass around Arc<Document>
#[derive(Clone, Debug, Default)]
pub struct Document {
    pub clips: BTreeMap<ClipId, Arc<Clip>>,
    pub processors: BTreeMap<ProcessorId, ProcessorParameters>,
}

/// One serialized IQ chunk in a saved document.
#[derive(Clone, Debug)]
struct StoredChunk(Arc<RawIqSamples>);

impl serde::Serialize for StoredChunk {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        self.0.as_ref().serialize(serializer)
    }
}

impl<'de> serde::Deserialize<'de> for StoredChunk {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        Ok(StoredChunk(Arc::new(RawIqSamples::deserialize(
            deserializer,
        )?)))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct StoredClip {
    descriptor: ClipDescriptor,
    chunks: ChunkedDeque<StoredChunk>,
}

/// Serializable mirror of [`Document`] used for the on-disk format.
#[derive(Clone, Debug, Default)]
struct StoredDocument {
    clips: BTreeMap<ClipId, StoredClip>,
    processors: BTreeMap<ProcessorId, ProcessorParameters>,
}

impl serde::Serialize for StoredDocument {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeStruct;
        let mut state = serializer.serialize_struct("Document", 2)?;
        state.serialize_field("clips", &self.clips)?;
        state.serialize_field("processors", &self.processors)?;
        state.end()
    }
}

impl<'de> serde::Deserialize<'de> for StoredDocument {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct DocumentHelper {
            clips: BTreeMap<ClipId, StoredClip>,
            processors: BTreeMap<ProcessorId, ProcessorParameters>,
        }

        let helper = DocumentHelper::deserialize(deserializer)?;
        Ok(StoredDocument {
            clips: helper.clips,
            processors: helper.processors,
        })
    }
}

impl Document {
    pub fn new() -> Self {
        Document {
            clips: BTreeMap::new(),
            processors: BTreeMap::new(),
        }
    }

    /// Find the earliest time in the document (earliest clip start)
    pub fn earliest_time(&self) -> Option<f64> {
        self.clips
            .values()
            .map(|clip| clip.descriptor.time(clip.chunks.start_index() as f64))
            .min_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
    }

    /// Find the latest time in the document (latest clip end)
    pub fn latest_time(&self) -> Option<f64> {
        self.clips
            .values()
            .map(|clip| clip.descriptor.time(clip.chunks.end_index() as f64))
            .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
    }

    /// Whether both documents contain the same clip IDs pointing at the same
    /// copy-on-write clip data. A clip descriptor or chunk mutation through
    /// `Arc::make_mut` changes the pointer, so an unchanged snapshot has
    /// identical arcs.
    pub fn clips_are_identical(&self, other: &Document) -> bool {
        self.clips.len() == other.clips.len()
            && self.clips.iter().zip(other.clips.iter()).all(
                |((self_id, self_clip), (other_id, other_clip))| {
                    self_id == other_id && Arc::ptr_eq(self_clip, other_clip)
                },
            )
    }

    /// Like [`clips_are_identical`](Self::clips_are_identical), but ignores
    /// chunk storage for clips in `active_clips`.
    ///
    /// The signal-processing runtime owns live chunk appends and trims for
    /// recording clips and forwards them to the document separately, so a
    /// live capture must not look like an authored document edit.
    pub(crate) fn clips_are_identical_ignoring_active(
        &self,
        other: &Document,
        active_clips: &BTreeSet<ClipId>,
    ) -> bool {
        if self.clips.len() != other.clips.len() {
            return false;
        }
        self.clips.iter().zip(other.clips.iter()).all(
            |((self_id, self_clip), (other_id, other_clip))| {
                if self_id != other_id {
                    return false;
                }
                if active_clips.contains(self_id) {
                    self_clip.descriptor == other_clip.descriptor
                } else {
                    Arc::ptr_eq(self_clip, other_clip)
                }
            },
        )
    }

    /// Remove processors bound to clips that are no longer in the document.
    /// Returns whether any processor was removed.
    pub fn remove_processors_for_missing_clips(&mut self) -> bool {
        let clips = &self.clips;
        let before = self.processors.len();
        self.processors.retain(|_, processor| {
            processor
                .associated_clip
                .map_or(true, |clip_id| clips.contains_key(&clip_id))
        });
        self.processors.len() != before
    }

    pub fn removed_clips<'a>(
        &'a self,
        new: &'a Document,
    ) -> impl Iterator<Item = (ClipId, &'a Arc<Clip>)> {
        self.clips.iter().filter_map(|(clip_id, clip)| {
            (!new.clips.contains_key(clip_id)).then_some((*clip_id, clip))
        })
    }

    pub fn added_clips<'a>(
        &'a self,
        new: &'a Document,
    ) -> impl Iterator<Item = (ClipId, &'a Arc<Clip>)> {
        new.clips.iter().filter_map(|(clip_id, clip)| {
            (!self.clips.contains_key(clip_id)).then_some((*clip_id, clip))
        })
    }

    pub fn modified_clips<'a>(
        &'a self,
        new: &'a Document,
    ) -> impl Iterator<Item = (ClipId, &'a Arc<Clip>, &'a Arc<Clip>)> {
        self.clips.iter().filter_map(|(clip_id, old_clip)| {
            new.clips.get(clip_id).and_then(|new_clip| {
                (!Arc::ptr_eq(old_clip, new_clip)).then_some((*clip_id, old_clip, new_clip))
            })
        })
    }
}

/// Magic number for the SDR file format: "SDR\0".
const MAGIC: [u8; 4] = [0x53, 0x44, 0x52, 0x00];
/// Version 2 payloads are postcard-encoded.
const VERSION_V2: u8 = 0x02;
/// Version 1 payloads are bincode-encoded behind a magic that includes the
/// version byte.
///
/// Three incompatible schemas were written under this magic before the
/// postcard v2 format replaced it; [`ActiveDocument::load_legacy_v1`] probes
/// all of them.
const V1_MAGIC: [u8; 5] = [0x53, 0x44, 0x52, 0x00, 0x01];

/// Fixed v2 header: magic, version, flags, reserved, payload length (u64 LE).
const HEADER_LEN: u64 = 16;
const IO_BUFFER_SIZE: usize = 1024 * 1024;

/// Largest clip or processor id accepted when loading a document.
///
/// Ids are container keys, so a corrupt or hand-edited file can name any
/// `usize`. The loader derives the next id as `max + 1` and must not allocate
/// or iterate up to an attacker-chosen value; 2^24 (about 16.8 million) is far
/// above any plausible document and keeps the derived counter well inside
/// `usize`. Larger ids are rejected with [`LoadError::IdTooLarge`].
pub const MAX_LOADED_ID: usize = 1 << 24;

/// Largest loaded `averaging_count` the spectrum averager can represent.
///
/// `SpectrumAverager::new` takes the group size as a `u32` and rejects larger
/// values; the spectrogram pipeline creates it when a clip stream starts. The
/// device-aware check in [`ActiveDocument::validate_for_device`] is the primary
/// guard, but a loader without a device must still never accept a value that
/// would panic on the first processed batch.
pub const MAX_LOADED_AVERAGING_COUNT: usize = u32::MAX as usize;

fn v2_header(payload_len: u64) -> [u8; HEADER_LEN as usize] {
    let mut header = [0u8; HEADER_LEN as usize];
    header[..4].copy_from_slice(&MAGIC);
    header[4] = VERSION_V2;
    header[5] = 0; // flags
    // header[6..8] is the reserved u16, already zero.
    header[8..16].copy_from_slice(&payload_len.to_le_bytes());
    header
}

/// Errors raised while opening a document.
#[derive(Debug)]
pub enum LoadError {
    Io(std::io::Error),
    HeaderTooShort {
        len: usize,
    },
    InvalidMagic([u8; 4]),
    UnsupportedVersion(u8),
    InvalidHeaderFlags(u8),
    InvalidReservedHeader(u16),
    PayloadBeyondEof {
        declared: u64,
        available: u64,
    },
    TrailingFileBytes {
        declared: u64,
        actual: u64,
    },
    TrailingPayloadBytes(u64),
    Postcard(postcard::Error),
    MalformedLegacy(bincode::Error),
    TrailingLegacyBytes {
        consumed: u64,
        actual: u64,
    },
    /// A clip descriptor carries a value the runtime cannot use.
    InvalidClipDescriptor {
        clip_id: ClipId,
        field: &'static str,
        reason: &'static str,
    },
    /// A loaded processor carries a value the runtime cannot use.
    InvalidProcessorParameters {
        processor_id: ProcessorId,
        field: &'static str,
        reason: &'static str,
    },
    /// A loaded clip's baked spectrogram settings do not fit this device.
    InvalidClipSpectrogramSettings {
        clip_id: ClipId,
        field: &'static str,
        error: SpectrogramSettingError,
    },
    /// A clip or processor id is larger than [`MAX_LOADED_ID`].
    IdTooLarge {
        kind: &'static str,
        id: usize,
        limit: usize,
    },
    /// The next-id counter for `kind` overflowed `usize`.
    IdOverflow {
        kind: &'static str,
    },
    /// The document contains IQ sample chunks and no GPU device was supplied
    /// to upload them into.
    GpuUnavailable,
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoadError::Io(error) => write!(f, "I/O error: {error}"),
            LoadError::HeaderTooShort { len } => {
                write!(f, "file header is truncated ({len} of 16 bytes)")
            }
            LoadError::InvalidMagic(magic) => {
                write!(f, "invalid file magic {magic:?}; expected {MAGIC:?}")
            }
            LoadError::UnsupportedVersion(version) => write!(
                f,
                "unsupported document version {version}; this build reads version {VERSION_V2} \
                 and legacy version 1"
            ),
            LoadError::InvalidHeaderFlags(flags) => {
                write!(f, "invalid document header flags {flags:#x}")
            }
            LoadError::InvalidReservedHeader(reserved) => {
                write!(f, "invalid non-zero reserved header field {reserved:#x}")
            }
            LoadError::PayloadBeyondEof {
                declared,
                available,
            } => write!(
                f,
                "declared payload length {declared} exceeds the {available} bytes available"
            ),
            LoadError::TrailingFileBytes { declared, actual } => write!(
                f,
                "file has {actual} payload bytes but the header declares {declared}"
            ),
            LoadError::TrailingPayloadBytes(bytes) => {
                write!(f, "payload has {bytes} trailing bytes")
            }
            LoadError::Postcard(error) => write!(f, "invalid postcard document payload: {error}"),
            LoadError::MalformedLegacy(error) => {
                write!(f, "malformed legacy bincode document: {error}")
            }
            LoadError::TrailingLegacyBytes { consumed, actual } => write!(
                f,
                "legacy document has {actual} bytes but only {consumed} were consumed"
            ),
            LoadError::InvalidClipDescriptor {
                clip_id,
                field,
                reason,
            } => write!(
                f,
                "clip {clip_id} has an invalid descriptor: {field} {reason}"
            ),
            LoadError::InvalidProcessorParameters {
                processor_id,
                field,
                reason,
            } => write!(
                f,
                "processor {processor_id} has an invalid parameter: {field} {reason}"
            ),
            LoadError::InvalidClipSpectrogramSettings {
                clip_id,
                field,
                error,
            } => write!(
                f,
                "clip {clip_id} has {field} that cannot be rendered on this device: {error}"
            ),
            LoadError::IdTooLarge { kind, id, limit } => {
                write!(f, "{kind} id {id} exceeds the loader limit of {limit}")
            }
            LoadError::IdOverflow { kind } => {
                write!(f, "could not compute the next {kind} id (counter overflow)")
            }
            LoadError::GpuUnavailable => {
                write!(
                    f,
                    "document contains IQ samples but no GPU device is available to upload them"
                )
            }
        }
    }
}

impl std::error::Error for LoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            LoadError::Io(error) => Some(error),
            LoadError::Postcard(error) => Some(error),
            LoadError::MalformedLegacy(error) => Some(error.as_ref()),
            _ => None,
        }
    }
}

impl From<std::io::Error> for LoadError {
    fn from(error: std::io::Error) -> Self {
        LoadError::Io(error)
    }
}

/// Errors raised while saving a document.
#[derive(Debug)]
pub enum SaveError {
    Io(std::io::Error),
    Postcard(postcard::Error),
    Gpu(String),
}

impl std::fmt::Display for SaveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SaveError::Io(error) => write!(f, "I/O error: {error}"),
            SaveError::Postcard(error) => write!(f, "could not encode postcard payload: {error}"),
            SaveError::Gpu(message) => write!(f, "GPU readback error: {message}"),
        }
    }
}

impl std::error::Error for SaveError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            SaveError::Io(error) => Some(error),
            SaveError::Postcard(error) => Some(error),
            SaveError::Gpu(_) => None,
        }
    }
}

impl From<std::io::Error> for SaveError {
    fn from(error: std::io::Error) -> Self {
        SaveError::Io(error)
    }
}

/// Legacy version 1 schema, decoded with bincode and never written.
mod legacy_v1 {
    use super::*;

    #[derive(Deserialize)]
    pub struct SavedDocument {
        pub magic: [u8; 5],
        pub document: Document,
    }

    #[derive(Deserialize)]
    pub struct Document {
        pub clips: BTreeMap<ClipId, Clip>,
    }

    #[derive(Deserialize)]
    pub struct Clip {
        pub descriptor: ClipDescriptor,
        pub chunks: ChunkedDeque<StoredChunk>,
    }

    #[derive(Deserialize)]
    pub struct ClipDescriptor {
        pub name: String,
        pub frequency: f64,
        pub sample_rate: f64,
        pub reference_time: f64,
        pub chunk_size: usize,
    }

    impl SavedDocument {
        /// Convert a v1 document to the current stored schema. Clips get the
        /// spectrogram settings the v1 renderer would have derived from their
        /// chunk size and sample rate; processors start empty.
        pub fn into_document(self) -> crate::document::StoredDocument {
            // Version 1 documents predate configurable targets: the old
            // renderer always targeted a 500 Hz bin width.
            const LEGACY_V1_TARGET_BIN_WIDTH: f64 = 500.0;
            let clips = self
                .document
                .clips
                .into_iter()
                .map(|(clip_id, clip)| {
                    let fft_size =
                        resolve_fft_size(clip.descriptor.sample_rate, LEGACY_V1_TARGET_BIN_WIDTH);
                    let hop = fft_size as f64 / 2.0;
                    let averaging_count =
                        ((clip.descriptor.chunk_size as f64 / hop).round() as usize).max(1);
                    let descriptor = crate::document::ClipDescriptor {
                        name: clip.descriptor.name,
                        frequency: clip.descriptor.frequency,
                        sample_rate: clip.descriptor.sample_rate,
                        reference_time: clip.descriptor.reference_time,
                        chunk_size: clip.descriptor.chunk_size,
                        fft_size,
                        averaging_count,
                    };
                    (
                        clip_id,
                        crate::document::StoredClip {
                            descriptor,
                            chunks: clip.chunks,
                        },
                    )
                })
                .collect();
            crate::document::StoredDocument {
                clips,
                processors: BTreeMap::new(),
            }
        }
    }
}

/// Intermediate version 1 schemas written after `07ace63` and before the
/// postcard v2 format landed in `1a20ef8`.
///
/// Both layouts kept the same magic and version byte but baked `fft_size` and
/// `averaging_count` into the descriptor. The later layout also serialized the
/// document-scoped processor map. They are decoded only, never written.
mod legacy_intermediate {
    use super::*;

    /// Layout written by `07ace63`: a seven-field descriptor and no processors.
    #[derive(Deserialize)]
    pub struct BakedSavedDocument {
        pub magic: [u8; 5],
        pub document: BakedDocument,
    }

    #[derive(Deserialize)]
    pub struct BakedDocument {
        pub clips: BTreeMap<ClipId, Clip>,
    }

    /// Layout written by `73226a8`: a seven-field descriptor and a processor
    /// map.
    #[derive(Deserialize)]
    pub struct ProcessorsSavedDocument {
        pub magic: [u8; 5],
        pub document: ProcessorsDocument,
    }

    #[derive(Deserialize)]
    pub struct ProcessorsDocument {
        pub clips: BTreeMap<ClipId, Clip>,
        pub processors: BTreeMap<ProcessorId, LegacyProcessorParameters>,
    }

    /// Processor parameters before optional `start_time` was added.
    #[derive(Deserialize)]
    pub struct LegacyProcessorParameters {
        pub name: String,
        pub enabled: bool,
        pub specific_parameters: SpecificProcessorParameters,
        pub associated_clip: Option<ClipId>,
    }

    impl LegacyProcessorParameters {
        fn into_current(self) -> ProcessorParameters {
            ProcessorParameters {
                name: self.name,
                enabled: self.enabled,
                specific_parameters: self.specific_parameters,
                associated_clip: self.associated_clip,
                start_time: None,
                end_time: None,
            }
        }
    }

    #[derive(Deserialize)]
    pub struct Clip {
        pub descriptor: ClipDescriptor,
        pub chunks: ChunkedDeque<StoredChunk>,
    }

    #[derive(Deserialize)]
    pub struct ClipDescriptor {
        pub name: String,
        pub frequency: f64,
        pub sample_rate: f64,
        pub reference_time: f64,
        pub chunk_size: usize,
        pub fft_size: usize,
        pub averaging_count: usize,
    }

    impl BakedDocument {
        pub fn into_document(self) -> crate::document::StoredDocument {
            ProcessorsDocument {
                clips: self.clips,
                processors: BTreeMap::new(),
            }
            .into_document()
        }
    }

    impl ProcessorsDocument {
        /// Convert to the current schema. Unlike the oldest v1 layout, these
        /// builds baked the spectrogram settings into the descriptor, so they
        /// are preserved as-is; `ActiveDocument::from_stored` validates them.
        pub fn into_document(self) -> crate::document::StoredDocument {
            let clips = self
                .clips
                .into_iter()
                .map(|(clip_id, clip)| {
                    let descriptor = crate::document::ClipDescriptor {
                        name: clip.descriptor.name,
                        frequency: clip.descriptor.frequency,
                        sample_rate: clip.descriptor.sample_rate,
                        reference_time: clip.descriptor.reference_time,
                        chunk_size: clip.descriptor.chunk_size,
                        fft_size: clip.descriptor.fft_size,
                        averaging_count: clip.descriptor.averaging_count,
                    };
                    (
                        clip_id,
                        crate::document::StoredClip {
                            descriptor,
                            chunks: clip.chunks,
                        },
                    )
                })
                .collect();
            crate::document::StoredDocument {
                clips,
                processors: self
                    .processors
                    .into_iter()
                    .map(|(processor_id, processor)| (processor_id, processor.into_current()))
                    .collect(),
            }
        }
    }
}

/// Writes bytes while counting them, so the v2 payload length can be patched
/// into the header after streaming the payload.
struct CountingWriter<W> {
    inner: W,
    bytes_written: u64,
}

impl<W> CountingWriter<W> {
    fn new(inner: W) -> Self {
        CountingWriter {
            inner,
            bytes_written: 0,
        }
    }
}

impl<W: std::io::Write> std::io::Write for CountingWriter<W> {
    fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
        let written = self.inner.write(buffer)?;
        self.bytes_written += written as u64;
        Ok(written)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

fn write_v2(document: &StoredDocument, path: &Path) -> Result<(), SaveError> {
    let file = std::fs::File::create(path).map_err(SaveError::Io)?;
    let mut writer = BufWriter::with_capacity(IO_BUFFER_SIZE, file);
    writer.write_all(&[0u8; HEADER_LEN as usize])?;

    let counting =
        postcard::to_io(document, CountingWriter::new(&mut writer)).map_err(SaveError::Postcard)?;
    let payload_len = counting.bytes_written;

    writer.flush()?;
    writer.seek(SeekFrom::Start(0))?;
    writer.write_all(&v2_header(payload_len))?;
    writer.flush()?;
    // Force the payload and patched header to stable storage before the
    // caller renames the temporary file over the target.
    writer.get_ref().sync_all()?;
    Ok(())
}

fn temporary_save_path(path: &Path) -> PathBuf {
    let file_name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "document.sdr".to_string());
    path.with_file_name(format!(".{file_name}.{}.tmp", std::process::id()))
}

/// Fsync the directory containing `path` so a rename into it is durable across
/// a power loss. Unix allows opening and syncing a directory; other platforms
/// run their own durability strategy.
#[cfg(unix)]
fn sync_parent_directory(path: &Path) -> std::io::Result<()> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::File::open(parent)?.sync_all()
}

#[cfg(not(unix))]
fn sync_parent_directory(_path: &Path) -> std::io::Result<()> {
    Ok(())
}

/// Reject decoded descriptor values the runtime cannot use. The format has no
/// per-field validation and no checksum, so the load boundary is the only guard
/// against corrupted or hand-edited files. A zero or non-finite sample rate, for
/// example, would make `ClipDescriptor::time` produce NaN and panic the analysis
/// sort during playback.
fn validate_clip_descriptor(clip_id: ClipId, descriptor: &ClipDescriptor) -> Result<(), LoadError> {
    let invalid = |field, reason| LoadError::InvalidClipDescriptor {
        clip_id,
        field,
        reason,
    };
    if !descriptor.sample_rate.is_finite() {
        return Err(invalid("sample_rate", "must be finite"));
    }
    if descriptor.sample_rate <= 0.0 {
        return Err(invalid("sample_rate", "must be greater than zero"));
    }
    if !descriptor.frequency.is_finite() {
        return Err(invalid("frequency", "must be finite"));
    }
    if !descriptor.reference_time.is_finite() {
        return Err(invalid("reference_time", "must be finite"));
    }
    if descriptor.chunk_size == 0 {
        return Err(invalid("chunk_size", "must be greater than zero"));
    }
    // `ClipDescriptor::time`/`index` multiply by the chunk period
    // `chunk_size / sample_rate`. A finite, positive rate can still make that
    // ratio infinite (for example `sample_rate = 1e-308`), which turns the
    // clip start time into `0.0 * inf = NaN` and panics the analysis sort.
    let chunk_period = descriptor.chunk_size as f64 / descriptor.sample_rate;
    if !chunk_period.is_finite() {
        return Err(invalid(
            "sample_rate",
            "must produce a finite chunk period (chunk_size / sample_rate)",
        ));
    }
    if descriptor.fft_size < MIN_FFT_SIZE || !descriptor.fft_size.is_power_of_two() {
        return Err(invalid(
            "fft_size",
            "must be a power of two at least MIN_FFT_SIZE",
        ));
    }
    if descriptor.averaging_count < 1 {
        return Err(invalid("averaging_count", "must be at least 1"));
    }
    if descriptor.averaging_count > MAX_LOADED_AVERAGING_COUNT {
        return Err(invalid(
            "averaging_count",
            "must not exceed the spectrum averager's u32 group size",
        ));
    }
    Ok(())
}

/// Derive the next id from the largest loaded id, rejecting ids above the
/// documented loader limit and any counter overflow.
fn next_loaded_id(kind: &'static str, max_id: usize) -> Result<usize, LoadError> {
    if max_id >= MAX_LOADED_ID {
        return Err(LoadError::IdTooLarge {
            kind,
            id: max_id,
            limit: MAX_LOADED_ID,
        });
    }
    max_id.checked_add(1).ok_or(LoadError::IdOverflow { kind })
}

/// One captured hardware chunk that has been uploaded once to GPU storage.
#[derive(Clone, Debug)]
pub struct GpuReceiveChunk {
    pub stream_id: StreamId,
    pub time: DateTime<Utc>,
    pub chunk: Chunk,
}

impl GpuReceiveChunk {
    /// Upload host samples once and pair them with their stream metadata.
    pub fn upload(
        device: &Device,
        queue: &Queue,
        stream_id: StreamId,
        time: DateTime<Utc>,
        samples: &RawIqSamples,
    ) -> Self {
        GpuReceiveChunk {
            stream_id,
            time,
            chunk: Chunk::upload(device, queue, samples),
        }
    }
}

/// One recording clip's newly captured chunks, produced by the signal
/// processing runtime and applied to the document-owned copy.
#[derive(Clone, Debug)]
pub(crate) struct RecordingClipUpdate {
    pub stream_id: StreamId,
    pub clip_id: ClipId,
    pub descriptor: ClipDescriptor,
    pub chunks: Vec<Chunk>,
}

/// Shared clip-id and clip-name allocators for runtime-created clips.
#[derive(Clone, Debug)]
pub(crate) struct DocumentAllocators {
    pub clip_ids: IdFactory,
    pub clip_names: ClipNameAllocator,
}

/// Why [`ActiveDocument::update_recording`] rejected a hardware result batch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RecordingUpdateError {
    /// The recording is no longer present in this document, for example
    /// because playback state outlived a document replacement.
    UnknownRecording(RecordingId),
    /// A newly seen stream could not be given a clip.
    ClipCreationFailed(String),
}

/// The active document with runtime state
#[derive(Debug)]
pub struct ActiveDocument {
    pub document: Document,
    pub active_clips: BTreeSet<ClipId>,
    pub spectrogram_targets: SpectrogramTargets,
    clip_id_factory: IdFactory,
    next_processor_id: ProcessorId,
    recording_id_factory: IdFactory,
    recordings: BTreeMap<RecordingId, RecordingInfo>,
    clip_name_counter: ClipNameAllocator,
}

#[derive(Debug)]
struct RecordingInfo {
    canary: Weak<RecordingId>,
    wall_clock_start_time: DateTime<Utc>,
    document_start_time: f64,
    stream_to_clip: BTreeMap<StreamId, ClipId>,
}

impl ActiveDocument {
    pub fn new() -> ActiveDocument {
        ActiveDocument {
            document: Document::new(),
            spectrogram_targets: SpectrogramTargets::default(),
            clip_id_factory: IdFactory::default(),
            next_processor_id: 1,
            recording_id_factory: IdFactory::default(),
            recordings: BTreeMap::new(),
            active_clips: BTreeSet::new(),
            clip_name_counter: ClipNameAllocator::default(),
        }
    }

    /// Reconstruct the runtime state from a loaded stored document.
    ///
    /// Every clip descriptor and processor bound is validated first so a
    /// corrupt document fails with a typed [`LoadError`] instead of reaching
    /// analysis or graphics. Each unique stored chunk is uploaded to the GPU
    /// once; without a GPU device only documents with no chunks can load.
    fn from_stored(
        stored: StoredDocument,
        gpu: Option<(&Device, &Queue)>,
    ) -> Result<ActiveDocument, LoadError> {
        for (clip_id, clip) in &stored.clips {
            validate_clip_descriptor(*clip_id, &clip.descriptor)?;
        }
        for (processor_id, processor) in &stored.processors {
            for (field, value) in [
                ("start_time", processor.start_time),
                ("end_time", processor.end_time),
            ] {
                if let Some(value) = value
                    && !value.is_finite()
                {
                    return Err(LoadError::InvalidProcessorParameters {
                        processor_id: *processor_id,
                        field,
                        reason: "must be finite",
                    });
                }
            }
        }

        // Set the allocator high-water mark directly from `max + 1` rather than
        // iterating every id below it. An absent maximum is treated as 0, so a
        // document with no clips still starts at id 1, matching the old
        // reconstruction loop.
        let max_clip_id = stored.clips.keys().next_back().copied().unwrap_or(0);
        let clip_id_factory = IdFactory::starting_at(next_loaded_id("clip", max_clip_id)?);

        // Find the highest clip number from clip names and set counter
        let max_clip_number = stored
            .clips
            .values()
            .filter_map(|clip| {
                clip.descriptor
                    .name
                    .strip_prefix("Clip ")
                    .and_then(|s| s.parse::<usize>().ok())
            })
            .max()
            .unwrap_or(0);
        let clip_name_counter =
            ClipNameAllocator::starting_at(max_clip_number.checked_add(1).ok_or(
                LoadError::IdOverflow {
                    kind: "clip name counter",
                },
            )?);

        // Processor IDs are never reused; continue one past the largest ID in
        // the loaded document.
        let max_processor_id = stored.processors.keys().next_back().copied().unwrap_or(0);
        let next_processor_id = next_loaded_id("processor", max_processor_id)?;

        if gpu.is_none() && stored.clips.values().any(|clip| !clip.chunks.is_empty()) {
            return Err(LoadError::GpuUnavailable);
        }

        let mut clips = BTreeMap::new();
        match gpu {
            Some((device, queue)) => {
                let mut uploaded: HashMap<usize, Chunk> = HashMap::new();
                for (clip_id, clip) in stored.clips {
                    let start_index = clip.chunks.start_index();
                    let mut chunks = ChunkedDeque::starting_at(start_index);
                    for stored_chunk in clip.chunks.iter() {
                        let key = Arc::as_ptr(&stored_chunk.0) as usize;
                        let chunk = match uploaded.get(&key) {
                            Some(existing) => existing.clone(),
                            None => {
                                let chunk = Chunk::upload(device, queue, stored_chunk.0.as_ref());
                                uploaded.insert(key, chunk.clone());
                                chunk
                            }
                        };
                        chunks.push_back(chunk);
                    }
                    clips.insert(
                        clip_id,
                        Arc::new(Clip {
                            descriptor: clip.descriptor,
                            chunks,
                        }),
                    );
                }
            }
            None => {
                for (clip_id, clip) in stored.clips {
                    let chunks = ChunkedDeque::starting_at(clip.chunks.start_index());
                    clips.insert(
                        clip_id,
                        Arc::new(Clip {
                            descriptor: clip.descriptor,
                            chunks,
                        }),
                    );
                }
            }
        }

        Ok(ActiveDocument {
            document: Document {
                clips,
                processors: stored.processors,
            },
            active_clips: BTreeSet::new(),
            spectrogram_targets: SpectrogramTargets::default(),
            clip_id_factory,
            next_processor_id,
            recording_id_factory: IdFactory::default(),
            recordings: BTreeMap::new(),
            clip_name_counter,
        })
    }

    /// Validate every loaded clip's baked spectrogram settings against the
    /// device storage-buffer limit that the spectrogram pipeline allocates
    /// under.
    ///
    /// The static descriptor validation only checks format rules; this is the
    /// boundary that keeps a crafted `fft_size`/`averaging_count` from reaching
    /// the worker pipeline and panicking there.
    pub fn validate_for_device(
        &self,
        max_storage_buffer_binding_size: u64,
    ) -> Result<(), LoadError> {
        for (clip_id, clip) in &self.document.clips {
            let descriptor = &clip.descriptor;
            // Attribute a failure to `fft_size` when the FFT tile alone cannot
            // fit; otherwise the working buffers sized by the averaging count
            // are responsible.
            let field = if validate_spectrogram_settings(
                descriptor.fft_size,
                1,
                max_storage_buffer_binding_size,
            )
            .is_err()
            {
                "fft_size"
            } else {
                "averaging_count"
            };
            validate_spectrogram_settings(
                descriptor.fft_size,
                descriptor.averaging_count,
                max_storage_buffer_binding_size,
            )
            .map_err(|error| LoadError::InvalidClipSpectrogramSettings {
                clip_id: *clip_id,
                field,
                error,
            })?;
        }
        Ok(())
    }

    /// Add an enabled processor with default parameters and no explicit title.
    pub fn add_processor(
        &mut self,
        specific_parameters: SpecificProcessorParameters,
    ) -> ProcessorId {
        self.add_processor_at(specific_parameters, None)
    }

    /// Add an enabled processor with an optional document start time and no
    /// explicit title.
    pub fn add_processor_at(
        &mut self,
        specific_parameters: SpecificProcessorParameters,
        start_time: Option<f64>,
    ) -> ProcessorId {
        self.add_processor_at_named(specific_parameters, start_time, None)
    }

    /// Add an enabled processor with an optional document start time and
    /// optional explicit title. An absent or empty title is generated from the
    /// parameters for display.
    pub fn add_processor_at_named(
        &mut self,
        specific_parameters: SpecificProcessorParameters,
        start_time: Option<f64>,
        name: Option<String>,
    ) -> ProcessorId {
        let processor_id = self.next_processor_id;
        self.next_processor_id += 1;
        self.document.processors.insert(
            processor_id,
            ProcessorParameters {
                name: name.unwrap_or_default(),
                enabled: true,
                specific_parameters,
                associated_clip: None,
                start_time,
                end_time: None,
            },
        );
        processor_id
    }

    /// Remove a processor from the document, if it exists.
    pub fn remove_processor(&mut self, processor_id: ProcessorId) -> Option<ProcessorParameters> {
        self.document.processors.remove(&processor_id)
    }

    /// Insert a clip that already owns its descriptor and chunk data, assigning
    /// the next document-scoped clip ID. Used by paste to duplicate clips
    /// without re-recording their chunks.
    pub fn insert_clip(&mut self, clip: Arc<Clip>) -> ClipId {
        let clip_id = self.clip_id_factory.create();
        self.document.clips.insert(clip_id, clip);
        clip_id
    }

    /// Allocate the next default clip name (`Clip N`). Returns `None` when the
    /// name counter has overflowed.
    pub fn allocate_clip_name(&mut self) -> Option<String> {
        self.clip_name_counter.allocate()
    }

    /// Shared allocators for runtime-created clips.
    pub(crate) fn allocators(&self) -> DocumentAllocators {
        DocumentAllocators {
            clip_ids: self.clip_id_factory.clone(),
            clip_names: self.clip_name_counter.clone(),
        }
    }

    /// Start metadata for an active recording: wall-clock start, document
    /// start time, and the stream-to-clip mapping created so far.
    pub(crate) fn recording_start_info(
        &self,
        recording_id: RecordingId,
    ) -> Option<(DateTime<Utc>, f64, BTreeMap<StreamId, ClipId>)> {
        self.recordings.get(&recording_id).map(|info| {
            (
                info.wall_clock_start_time,
                info.document_start_time,
                info.stream_to_clip.clone(),
            )
        })
    }

    /// Apply a batch of already-created recording clips/chunks produced by the
    /// signal-processing runtime.
    ///
    /// Returns whether a new clip was created. An unknown recording id means
    /// the batch belongs to a stopped or replaced session.
    pub(crate) fn apply_recorded_chunks(
        &mut self,
        recording_id: RecordingId,
        updates: Vec<RecordingClipUpdate>,
    ) -> Result<bool, RecordingUpdateError> {
        let Some(recording) = self.recordings.get_mut(&recording_id) else {
            return Err(RecordingUpdateError::UnknownRecording(recording_id));
        };
        let mut created = false;
        for update in updates {
            recording
                .stream_to_clip
                .entry(update.stream_id)
                .or_insert(update.clip_id);
            let clip_id = *recording
                .stream_to_clip
                .get(&update.stream_id)
                .expect("just inserted");
            if let Some(clip) = self.document.clips.get_mut(&clip_id) {
                let chunks = &mut Arc::make_mut(clip).chunks;
                for chunk in update.chunks {
                    chunks.push_back(chunk);
                }
            } else {
                created = true;
                let mut chunks = ChunkedDeque::new();
                for chunk in update.chunks {
                    chunks.push_back(chunk);
                }
                self.document.clips.insert(
                    clip_id,
                    Arc::new(Clip {
                        descriptor: update.descriptor,
                        chunks,
                    }),
                );
            }
        }
        Ok(created)
    }

    /// Trim an active recording clip from the front to `new_start_index`.
    /// Returns whether any chunk was removed.
    pub(crate) fn trim_recorded_clip(&mut self, clip_id: ClipId, new_start_index: isize) -> bool {
        let Some(clip) = self.document.clips.get_mut(&clip_id) else {
            return false;
        };
        let clip = Arc::make_mut(clip);
        if new_start_index <= clip.chunks.start_index() {
            return false;
        }
        clip.chunks.remove_front(new_start_index);
        true
    }

    /// Save the document in the version 2 postcard format.
    ///
    /// Each unique GPU-resident chunk is downloaded once into the serialized
    /// payload. Writing is atomic and durable. The payload streams to a
    /// temporary file beside the target, the header length is patched, the
    /// file is flushed and `sync_all`ed, the temporary file is renamed into
    /// place, and the parent directory is synced. If this returns `Ok(())` and
    /// the machine later loses power, `path` holds either the old complete
    /// document or the new complete document, never an empty or truncated one.
    pub fn save_to_file(&self, path: &Path) -> Result<(), SaveError> {
        let stored = self.to_stored()?;
        let temporary_path = temporary_save_path(path);
        let result = write_v2(&stored, &temporary_path).and_then(|()| {
            std::fs::rename(&temporary_path, path).map_err(SaveError::Io)?;
            sync_parent_directory(path).map_err(SaveError::Io)
        });
        if result.is_err() {
            let _ = std::fs::remove_file(&temporary_path);
        }
        result
    }

    fn to_stored(&self) -> Result<StoredDocument, SaveError> {
        let mut downloaded: HashMap<usize, Arc<RawIqSamples>> = HashMap::new();
        let mut clips = BTreeMap::new();
        for (clip_id, clip) in &self.document.clips {
            let mut chunks = ChunkedDeque::starting_at(clip.chunks.start_index());
            for chunk in clip.chunks.iter() {
                let key = chunk.allocation_id();
                let stored = match downloaded.get(&key) {
                    Some(existing) => existing.clone(),
                    None => {
                        let samples = chunk.read_samples().map_err(SaveError::Gpu)?;
                        let samples = Arc::new(samples);
                        downloaded.insert(key, samples.clone());
                        samples
                    }
                };
                chunks.push_back(StoredChunk(stored));
            }
            clips.insert(
                *clip_id,
                StoredClip {
                    descriptor: clip.descriptor.clone(),
                    chunks,
                },
            );
        }
        Ok(StoredDocument {
            clips,
            processors: self.document.processors.clone(),
        })
    }

    /// Load a document from a version 2 or legacy version 1 file, uploading
    /// each stored chunk once to `device`.
    pub fn load_from_file(
        path: &Path,
        device: &Device,
        queue: &Queue,
    ) -> Result<ActiveDocument, LoadError> {
        let stored = Self::load_stored(path)?;
        Self::from_stored(stored, Some((device, queue)))
    }

    /// Load a document that has no IQ sample chunks without requiring a GPU
    /// device. Returns [`LoadError::GpuUnavailable`] if the file contains
    /// chunks.
    pub fn load_from_file_without_gpu(path: &Path) -> Result<ActiveDocument, LoadError> {
        let stored = Self::load_stored(path)?;
        Self::from_stored(stored, None)
    }

    fn load_stored(path: &Path) -> Result<StoredDocument, LoadError> {
        let mut file = std::fs::File::open(path).map_err(LoadError::Io)?;
        let file_len = file.metadata().map_err(LoadError::Io)?.len();

        let mut header = [0u8; HEADER_LEN as usize];
        let mut read = 0;
        while read < header.len() {
            match file.read(&mut header[read..]) {
                Ok(0) => break,
                Ok(count) => read += count,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(LoadError::Io(error)),
            }
        }

        // Legacy v1 files start with "SDR\0" + version 1 inside a bincode
        // payload. The v2 header uses version 0x02 in the same position.
        if read >= V1_MAGIC.len() && header[..V1_MAGIC.len()] == V1_MAGIC {
            return Self::load_legacy_v1(file, file_len);
        }
        if read < header.len() {
            return Err(LoadError::HeaderTooShort { len: read });
        }
        Self::load_v2(file, file_len, header)
    }

    fn load_v2(
        mut file: std::fs::File,
        file_len: u64,
        header: [u8; HEADER_LEN as usize],
    ) -> Result<StoredDocument, LoadError> {
        if header[..4] != MAGIC {
            let mut magic = [0u8; 4];
            magic.copy_from_slice(&header[..4]);
            return Err(LoadError::InvalidMagic(magic));
        }
        if header[4] != VERSION_V2 {
            return Err(LoadError::UnsupportedVersion(header[4]));
        }
        if header[5] != 0 {
            return Err(LoadError::InvalidHeaderFlags(header[5]));
        }
        let reserved = u16::from_le_bytes([header[6], header[7]]);
        if reserved != 0 {
            return Err(LoadError::InvalidReservedHeader(reserved));
        }
        let declared = u64::from_le_bytes(header[8..16].try_into().unwrap());
        let available = file_len.saturating_sub(HEADER_LEN);
        if declared > available {
            return Err(LoadError::PayloadBeyondEof {
                declared,
                available,
            });
        }
        if declared < available {
            return Err(LoadError::TrailingFileBytes {
                declared,
                actual: available,
            });
        }

        file.seek(SeekFrom::Start(HEADER_LEN))
            .map_err(LoadError::Io)?;
        let mut reader = BufReader::with_capacity(IO_BUFFER_SIZE, file).take(declared);
        let mut scratch = vec![0u8; IO_BUFFER_SIZE];
        let (document, _) = postcard::from_io::<StoredDocument, _>((&mut reader, &mut scratch))
            .map_err(LoadError::Postcard)?;
        if reader.limit() != 0 {
            return Err(LoadError::TrailingPayloadBytes(reader.limit()));
        }
        Ok(document)
    }

    /// Decode a legacy bincode value from the start of `file`.
    ///
    /// The byte limit prevents a corrupt length field from driving a huge
    /// allocation; trailing bytes are allowed so the caller can compare the
    /// stream position against the file length.
    fn decode_legacy<T: serde::de::DeserializeOwned>(
        file: &mut std::fs::File,
        file_len: u64,
    ) -> Result<(T, u64), LoadError> {
        file.seek(SeekFrom::Start(0)).map_err(LoadError::Io)?;
        let options = bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .allow_trailing_bytes()
            .with_limit(file_len);
        let value = options
            .deserialize_from(&mut *file)
            .map_err(LoadError::MalformedLegacy)?;
        let consumed = file.stream_position().map_err(LoadError::Io)?;
        Ok((value, consumed))
    }

    fn validate_legacy_magic(magic: [u8; 5]) -> Result<(), LoadError> {
        if magic != V1_MAGIC {
            let mut bytes = [0u8; 4];
            bytes.copy_from_slice(&magic[..4]);
            return Err(LoadError::InvalidMagic(bytes));
        }
        Ok(())
    }

    fn load_legacy_v1(mut file: std::fs::File, file_len: u64) -> Result<StoredDocument, LoadError> {
        // Three incompatible bincode layouts were written under the same magic
        // and version byte. Try the newest first, since it is the only one with
        // a processor map; every probe must consume the whole file so that a
        // payload is never decoded under the wrong schema.
        let mut trailing = None;

        // `73226a8`..`1a20ef8`: seven-field descriptor plus processors.
        match Self::decode_legacy::<legacy_intermediate::ProcessorsSavedDocument>(
            &mut file, file_len,
        ) {
            Ok((saved, consumed)) if consumed == file_len => {
                Self::validate_legacy_magic(saved.magic)?;
                return Ok(saved.document.into_document());
            }
            Ok((saved, consumed)) => {
                Self::validate_legacy_magic(saved.magic)?;
                trailing = Some((consumed, file_len));
            }
            Err(_) => {}
        }

        // `07ace63`..`73226a8`: seven-field descriptor, no processors.
        match Self::decode_legacy::<legacy_intermediate::BakedSavedDocument>(&mut file, file_len) {
            Ok((saved, consumed)) if consumed == file_len => {
                Self::validate_legacy_magic(saved.magic)?;
                return Ok(saved.document.into_document());
            }
            Ok((saved, consumed)) => {
                Self::validate_legacy_magic(saved.magic)?;
                trailing.get_or_insert((consumed, file_len));
            }
            Err(_) => {}
        }

        // The oldest layout (five-field descriptor, no processors).
        match Self::decode_legacy::<legacy_v1::SavedDocument>(&mut file, file_len) {
            Ok((saved, consumed)) if consumed == file_len => {
                Self::validate_legacy_magic(saved.magic)?;
                Ok(saved.into_document())
            }
            Ok((saved, consumed)) => {
                Self::validate_legacy_magic(saved.magic)?;
                let (consumed, actual) = trailing.unwrap_or((consumed, file_len));
                Err(LoadError::TrailingLegacyBytes { consumed, actual })
            }
            Err(error) => match trailing {
                Some((consumed, actual)) => {
                    Err(LoadError::TrailingLegacyBytes { consumed, actual })
                }
                None => Err(error),
            },
        }
    }

    pub fn update(&mut self) {
        self.active_clips.clear();

        // Remove dead recordings and collect active clip IDs
        self.recordings.retain(|_, recording_info| {
            if recording_info.canary.upgrade().is_some() {
                // Recording is still alive--
                // mark its clips as active
                for &clip_id in recording_info.stream_to_clip.values() {
                    self.active_clips.insert(clip_id);
                }
                true
            } else {
                // Recording has been dropped
                false
            }
        });
    }

    pub fn record(
        &mut self,
        wall_clock_start_time: DateTime<Utc>,
        document_start_time: f64,
    ) -> Rc<RecordingId> {
        let recording_id = self.recording_id_factory.create();
        let recording_id_rc = Rc::new(recording_id);

        self.recordings.insert(
            recording_id,
            RecordingInfo {
                canary: Rc::downgrade(&recording_id_rc),
                wall_clock_start_time,
                document_start_time,
                stream_to_clip: BTreeMap::new(),
            },
        );

        recording_id_rc
    }

    /// Whether `recording_id` still exists in this document. A
    /// `playback_state` that outlives a document replacement can name an id
    /// that is no longer present.
    pub fn is_recording_known(&self, recording_id: RecordingId) -> bool {
        self.recordings.contains_key(&recording_id)
    }

    /// Clip IDs created by one recording. Call this before dropping the
    /// recording's playstate reference; stopping removes the bookkeeping.
    pub fn recording_clip_ids(&self, recording_id: RecordingId) -> Vec<ClipId> {
        self.recordings
            .get(&recording_id)
            .map(|info| info.stream_to_clip.values().copied().collect())
            .unwrap_or_default()
    }

    /// Feed hardware results to an active recording.
    ///
    /// An unknown recording id returns [`RecordingUpdateError::UnknownRecording`];
    /// the caller may be holding playback state that no longer matches this
    /// document.
    ///
    /// A new clip resolves the spectrogram targets at its stream's sample rate
    /// and clamps them to `max_storage_buffer_binding_size` before the clip is
    /// inserted. If even the minimum FFT tile cannot fit the device, or the
    /// clip name counter is exhausted, the clip is not created and
    /// [`RecordingUpdateError::ClipCreationFailed`] describes why.
    pub fn update_recording(
        &mut self,
        recording_id: &Rc<RecordingId>,
        active_streams: &[(StreamId, Arc<crate::hardware::ReceiveStreamDescriptor>)],
        chunks: Vec<GpuReceiveChunk>,
        max_storage_buffer_binding_size: u64,
    ) -> Result<(), RecordingUpdateError> {
        let Some(recording) = self.recordings.get_mut(&**recording_id) else {
            log::warn!(
                "dropping hardware results for unknown recording {recording_id} (document changed?)"
            );
            return Err(RecordingUpdateError::UnknownRecording(**recording_id));
        };

        // Remove streams from stream_to_clip mapping that are no longer active
        recording.stream_to_clip.retain(|stream_id, _| {
            active_streams
                .iter()
                .any(|(active_stream_id, _)| active_stream_id == stream_id)
        });

        // Group chunks by stream_id
        for chunk in chunks {
            // Get or create clip for this stream
            let clip_id = match recording.stream_to_clip.get(&chunk.stream_id).copied() {
                Some(clip_id) => clip_id,
                None => {
                    // Find the descriptor for this stream_id
                    let descriptor = active_streams
                        .iter()
                        .find(|(id, _)| *id == chunk.stream_id)
                        .expect("Chunk received for stream without descriptor")
                        .1
                        .as_ref();

                    let (fft_size, averaging_count) = match resolve_for_device(
                        &self.spectrogram_targets,
                        descriptor.sample_rate,
                        max_storage_buffer_binding_size,
                    ) {
                        Ok(settings) => settings,
                        Err(error) => {
                            return Err(RecordingUpdateError::ClipCreationFailed(format!(
                                "cannot create a clip for a {} Hz stream: {error}",
                                descriptor.sample_rate
                            )));
                        }
                    };

                    // Calculate clip start time: document start + elapsed wall-clock time
                    let elapsed_seconds = chunk
                        .time
                        .signed_duration_since(recording.wall_clock_start_time)
                        .as_seconds_f64();
                    let clip_start_time = recording.document_start_time + elapsed_seconds;

                    let clip_id = self.clip_id_factory.create();
                    // A loaded document can name a clip `usize::MAX - 1`, which
                    // leaves the counter at `usize::MAX`. Refuse to create a
                    // clip when the counter cannot advance instead of
                    // panicking in debug or wrapping to duplicate names in
                    // release.
                    let clip_name = match self.clip_name_counter.allocate() {
                        Some(name) => name,
                        None => {
                            return Err(RecordingUpdateError::ClipCreationFailed(
                                "clip name counter is exhausted; cannot allocate another clip name"
                                    .to_string(),
                            ));
                        }
                    };
                    self.document.clips.insert(
                        clip_id,
                        Arc::new(Clip {
                            descriptor: ClipDescriptor {
                                name: clip_name,
                                frequency: descriptor.frequency,
                                sample_rate: descriptor.sample_rate,
                                reference_time: clip_start_time,
                                chunk_size: descriptor.chunk_size,
                                fft_size,
                                averaging_count,
                            },
                            chunks: ChunkedDeque::new(),
                        }),
                    );
                    recording.stream_to_clip.insert(chunk.stream_id, clip_id);
                    clip_id
                }
            };

            let clip = self.document.clips.get_mut(&clip_id).unwrap();
            Arc::make_mut(clip).chunks.push_back(chunk.chunk);
        }

        Ok(())
    }

    /// Validate and apply explicit settings to every selected clip that still
    /// exists. All clips are validated before any is mutated, so a
    /// device-limit violation leaves the whole selection unchanged. Returns
    /// whether at least one clip actually changed.
    fn apply_selected_spectrogram_settings(
        &mut self,
        selection: &BTreeSet<ClipId>,
        max_storage_buffer_binding_size: u64,
        mut settings_for: impl FnMut(&ClipDescriptor) -> Result<(usize, usize), SpectrogramSettingError>,
    ) -> Result<bool, SpectrogramSettingError> {
        let mut updates = Vec::with_capacity(selection.len());
        for clip_id in selection {
            let Some(clip) = self.document.clips.get(clip_id) else {
                continue;
            };
            let (fft_size, averaging_count) = settings_for(&clip.descriptor)?;
            validate_spectrogram_settings(
                fft_size,
                averaging_count,
                max_storage_buffer_binding_size,
            )?;
            updates.push((*clip_id, fft_size, averaging_count));
        }

        let mut changed = false;
        for (clip_id, fft_size, averaging_count) in updates {
            let clip = self.document.clips.get_mut(&clip_id).unwrap();
            let descriptor = &mut Arc::make_mut(clip).descriptor;
            if descriptor.fft_size != fft_size || descriptor.averaging_count != averaging_count {
                descriptor.fft_size = fft_size;
                descriptor.averaging_count = averaging_count;
                changed = true;
            }
        }
        Ok(changed)
    }

    /// Set the FFT size for every selected clip, keeping each clip's
    /// averaging count. Returns whether any clip changed.
    pub fn set_selected_fft_size(
        &mut self,
        selection: &BTreeSet<ClipId>,
        fft_size: usize,
        max_storage_buffer_binding_size: u64,
    ) -> Result<bool, SpectrogramSettingError> {
        self.apply_selected_spectrogram_settings(
            selection,
            max_storage_buffer_binding_size,
            |descriptor| Ok((fft_size, descriptor.averaging_count)),
        )
    }

    /// Set the averaging count for every selected clip, keeping each clip's
    /// FFT size. Returns whether any clip changed.
    pub fn set_selected_averaging_count(
        &mut self,
        selection: &BTreeSet<ClipId>,
        averaging_count: usize,
        max_storage_buffer_binding_size: u64,
    ) -> Result<bool, SpectrogramSettingError> {
        self.apply_selected_spectrogram_settings(
            selection,
            max_storage_buffer_binding_size,
            |descriptor| Ok((descriptor.fft_size, averaging_count)),
        )
    }

    /// Re-resolve both settings from `spectrogram_targets` at each selected
    /// clip's sample rate and apply them. This is the editor's
    /// reset-to-default action. Returns whether any clip changed, so the
    /// caller can bump the generation exactly once.
    pub fn reset_selected_spectrogram_settings(
        &mut self,
        selection: &BTreeSet<ClipId>,
        max_storage_buffer_binding_size: u64,
    ) -> Result<bool, SpectrogramSettingError> {
        let targets = self.spectrogram_targets;
        // Resolve through the same device-clamped path as clip creation so a
        // target that only fits after clamping restores the defaults a newly
        // recorded clip actually gets.
        self.apply_selected_spectrogram_settings(
            selection,
            max_storage_buffer_binding_size,
            |descriptor| {
                resolve_for_device(
                    &targets,
                    descriptor.sample_rate,
                    max_storage_buffer_binding_size,
                )
            },
        )
    }

    /// Drop data older than `retain_time` from clips that are currently
    /// recording. Returns whether any clip, processor, or retained chunk
    /// actually changed; callers use this to invalidate edit history only when
    /// the document really moved.
    pub fn expire(&mut self, retain_time: f64) -> bool {
        let mut changed = false;
        // Remove chunks that are older than retain_time
        let before_clips = self.document.clips.len();
        self.document.clips.retain(|clip_id, clip| {
            // Only clips that are currently recording are part of the
            // continuous stream window; converted or finished clips keep all
            // retained chunks.
            if !self.active_clips.contains(clip_id) {
                return true;
            }
            // Calculate elapsed time from clip start to retain_time
            if retain_time > clip.descriptor.reference_time {
                // Convert retain_time to retain_index
                // (the index into clip.chunks where retain_time sits)
                // by shifting & scaling by the chunk rate
                let retain_index = clip.descriptor.index(retain_time);
                let retain_index = retain_index.clamp(
                    clip.chunks.start_index() as f64,
                    clip.chunks.end_index() as f64,
                );
                let retain_index = retain_index as isize;
                if retain_index > clip.chunks.start_index() {
                    changed = true;
                    Arc::make_mut(clip).chunks.remove_front(retain_index);
                }

                // Retain empty clips that are part of an active recording
                !clip.chunks.is_empty() || self.active_clips.contains(clip_id)
            } else {
                true
            }
        });
        if self.document.clips.len() != before_clips {
            changed = true;
        }
        if self.document.remove_processors_for_missing_clips() {
            changed = true;
        }
        changed
    }

    /// Remove every clip and every processor bound to a specific clip, keeping
    /// processors that apply to all clips. Returns whether anything was
    /// removed. The caller is responsible for bumping the document generation.
    pub fn clear_clips_and_specific_processors(&mut self) -> bool {
        let had_clips = !self.document.clips.is_empty();
        self.document.clips.clear();
        self.active_clips.clear();
        let removed_processors = self.document.remove_processors_for_missing_clips();
        had_clips || removed_processors
    }

    /// Remove clips that are not active, returning whether any were removed.
    /// The caller is responsible for bumping the document generation, since
    /// the revision lives on the core.
    pub fn delete_selection(&mut self, selection: &mut BTreeSet<ClipId>) -> bool {
        let before = self.document.clips.len();
        // Remove clips that are not active
        selection.retain(|clip_id| {
            if self.active_clips.contains(clip_id) {
                // Skip active clips, keep them in selection
                true
            } else {
                // Delete non-active clips
                self.document.clips.remove(clip_id);
                false
            }
        });
        let removed_clips = self.document.clips.len() != before;
        self.document.remove_processors_for_missing_clips();
        removed_clips
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::ReceiveStreamDescriptor;

    struct TestHardwareResult {
        active_streams: Vec<(StreamId, Arc<ReceiveStreamDescriptor>)>,
        chunks: Vec<(StreamId, DateTime<Utc>, RawIqSamples)>,
    }

    impl TestHardwareResult {
        fn upload(
            self,
            device: &Device,
            queue: &Queue,
        ) -> (
            Vec<(StreamId, Arc<ReceiveStreamDescriptor>)>,
            Vec<GpuReceiveChunk>,
        ) {
            let chunks = self
                .chunks
                .into_iter()
                .map(|(stream_id, time, samples)| {
                    GpuReceiveChunk::upload(device, queue, stream_id, time, &samples)
                })
                .collect();
            (self.active_streams, chunks)
        }
    }

    fn hardware_result(
        stream_id: StreamId,
        sample_rate: f64,
        time: DateTime<Utc>,
    ) -> TestHardwareResult {
        let descriptor = Arc::new(ReceiveStreamDescriptor {
            device_id: "test".to_string(),
            stream_index: 0,
            frequency: 100e6,
            sample_rate,
            start_time: time,
            chunk_size: 128,
        });
        TestHardwareResult {
            active_streams: vec![(stream_id, descriptor)],
            chunks: vec![(
                stream_id,
                time,
                RawIqSamples::CF32(
                    vec![num_complex::Complex::new(0.0, 0.0); 128].into_boxed_slice(),
                ),
            )],
        }
    }

    fn record_one_clip(
        document: &mut ActiveDocument,
        device: &Device,
        queue: &Queue,
        sample_rate: f64,
        max_storage_buffer_binding_size: u64,
    ) -> Result<(), RecordingUpdateError> {
        let now = Utc::now();
        let recording = document.record(now, 0.0);
        let (active_streams, chunks) = hardware_result(1, sample_rate, now).upload(device, queue);
        document.update_recording(
            &recording,
            &active_streams,
            chunks,
            max_storage_buffer_binding_size,
        )
    }

    fn only_clip(document: &ActiveDocument) -> &ClipDescriptor {
        &document.document.clips.values().next().unwrap().descriptor
    }

    #[test]
    fn clip_creation_clamps_an_oversized_fft_target() {
        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping document recording test");
            return;
        };
        let mut document = ActiveDocument::new();
        document.spectrogram_targets = SpectrogramTargets {
            target_bin_width: 100.0,
            averaging_count: 8,
        };
        let limit = 128 * 1024 * 1024;
        record_one_clip(&mut document, &device, &queue, 20e6, limit).unwrap();

        let descriptor = only_clip(&document);
        assert_eq!(descriptor.fft_size, 131_072);
        assert_eq!(descriptor.averaging_count, 8);
        assert!(
            validate_spectrogram_settings(descriptor.fft_size, descriptor.averaging_count, limit,)
                .is_ok()
        );
    }

    #[test]
    fn clip_creation_clamps_an_oversized_averaging_count() {
        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping document recording test");
            return;
        };
        let mut document = ActiveDocument::new();
        document.spectrogram_targets = SpectrogramTargets {
            target_bin_width: 500.0,
            averaging_count: 8000,
        };
        let limit = 128 * 1024 * 1024;
        record_one_clip(&mut document, &device, &queue, 2.4e6, limit).unwrap();

        let descriptor = only_clip(&document);
        assert_eq!(descriptor.fft_size, 8192);
        assert_eq!(descriptor.averaging_count, 2048);
        assert!(descriptor.averaging_count < 8000);
        assert!(
            validate_spectrogram_settings(descriptor.fft_size, descriptor.averaging_count, limit,)
                .is_ok()
        );
    }

    #[test]
    fn clip_creation_preserves_normal_targets() {
        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping document recording test");
            return;
        };
        let mut document = ActiveDocument::new();
        let limit = 128 * 1024 * 1024;
        record_one_clip(&mut document, &device, &queue, 2.4e6, limit).unwrap();

        let descriptor = only_clip(&document);
        assert_eq!(descriptor.fft_size, 2048);
        assert_eq!(descriptor.averaging_count, 8);
    }

    #[test]
    fn clip_creation_rejects_a_device_that_cannot_fit_a_tile() {
        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping document recording test");
            return;
        };
        let mut document = ActiveDocument::new();
        let now = Utc::now();
        let recording = document.record(now, 0.0);
        let (active_streams, chunks) = hardware_result(1, 2.4e6, now).upload(&device, &queue);
        let error = document
            .update_recording(&recording, &active_streams, chunks, 1023)
            .unwrap_err();

        match error {
            RecordingUpdateError::ClipCreationFailed(message) => {
                assert!(
                    message.contains("cannot create a clip"),
                    "unexpected failure reason: {message}"
                );
            }
            other => panic!("expected ClipCreationFailed, got {other:?}"),
        }
        assert!(document.document.clips.is_empty());
    }

    fn descriptor(sample_rate: f64, fft_size: usize, averaging_count: usize) -> ClipDescriptor {
        ClipDescriptor {
            name: format!("Clip {fft_size}"),
            frequency: 100e6,
            sample_rate,
            reference_time: 0.0,
            chunk_size: 128,
            fft_size,
            averaging_count,
        }
    }

    fn document_with_clips(descriptors: &[ClipDescriptor]) -> ActiveDocument {
        let mut document = ActiveDocument::new();
        for (clip_id, descriptor) in descriptors.iter().enumerate() {
            document.document.clips.insert(
                clip_id,
                Arc::new(Clip {
                    descriptor: descriptor.clone(),
                    chunks: ChunkedDeque::new(),
                }),
            );
        }
        document
    }

    fn document_from_descriptors(descriptors: &[ClipDescriptor]) -> Document {
        let mut document = Document::new();
        for (clip_id, descriptor) in descriptors.iter().enumerate() {
            document.clips.insert(
                clip_id,
                Arc::new(Clip {
                    descriptor: descriptor.clone(),
                    chunks: ChunkedDeque::new(),
                }),
            );
        }
        document
    }

    fn stored_from_descriptors(descriptors: &[ClipDescriptor]) -> StoredDocument {
        let mut document = StoredDocument::default();
        for (clip_id, descriptor) in descriptors.iter().enumerate() {
            document.clips.insert(
                clip_id,
                StoredClip {
                    descriptor: descriptor.clone(),
                    chunks: ChunkedDeque::new(),
                },
            );
        }
        document
    }

    #[test]
    fn loader_rejects_a_tiny_sample_rate_with_an_infinite_chunk_period() {
        let mut tiny_rate = descriptor(1e-308, 4, 1);
        tiny_rate.chunk_size = 128;
        let error = ActiveDocument::from_stored(
            stored_from_descriptors(&[tiny_rate, { descriptor(2.4e6, 8192, 8) }]),
            None,
        )
        .unwrap_err();
        assert!(matches!(
            error,
            LoadError::InvalidClipDescriptor {
                clip_id: 0,
                field: "sample_rate",
                ..
            }
        ));
    }

    #[test]
    fn loader_rejects_a_large_chunk_size_over_a_tiny_sample_rate() {
        let mut huge_chunk = descriptor(1e-308, 4, 1);
        huge_chunk.chunk_size = usize::MAX;
        let error =
            ActiveDocument::from_stored(stored_from_descriptors(&[huge_chunk]), None).unwrap_err();
        assert!(matches!(
            error,
            LoadError::InvalidClipDescriptor {
                field: "sample_rate",
                ..
            }
        ));
    }

    #[test]
    fn loader_rejects_an_averaging_count_above_the_spectrum_averager_limit() {
        let error = ActiveDocument::from_stored(
            stored_from_descriptors(&[descriptor(2.4e6, 4, MAX_LOADED_AVERAGING_COUNT + 1)]),
            None,
        )
        .unwrap_err();
        assert!(matches!(
            error,
            LoadError::InvalidClipDescriptor {
                field: "averaging_count",
                ..
            }
        ));
    }

    #[test]
    fn device_validation_rejects_an_out_of_range_fft_size() {
        let mut document = document_with_clips(&[descriptor(2.4e6, 1024, 8)]);
        // A 1024-bin tile is 256 * 1024 * 4 = 1 MiB, above the 128 KiB limit.
        let error = document.validate_for_device(131_072).unwrap_err();
        assert!(matches!(
            error,
            LoadError::InvalidClipSpectrogramSettings {
                field: "fft_size",
                ..
            }
        ));

        // The same clip fits a device with the default 128 MiB limit.
        document.document.clips.clear();
        document.document.clips.insert(
            0,
            Arc::new(Clip {
                descriptor: descriptor(2.4e6, 1024, 8),
                chunks: ChunkedDeque::new(),
            }),
        );
        assert!(document.validate_for_device(128 * 1024 * 1024).is_ok());
    }

    #[test]
    fn device_validation_rejects_an_oversized_averaging_count() {
        let document = document_with_clips(&[descriptor(2.4e6, 4, 1_000_000)]);
        let error = document.validate_for_device(131_072).unwrap_err();
        assert!(matches!(
            error,
            LoadError::InvalidClipSpectrogramSettings {
                field: "averaging_count",
                ..
            }
        ));
    }

    #[test]
    fn legacy_v1_conversion_rejects_a_tiny_sample_rate() {
        // The v1 conversion shares `from_document` validation, so a converted
        // descriptor with the same degenerate rate must fail the same way.
        let legacy = legacy_v1::SavedDocument {
            magic: V1_MAGIC,
            document: legacy_v1::Document {
                clips: BTreeMap::from([(
                    0,
                    legacy_v1::Clip {
                        descriptor: legacy_v1::ClipDescriptor {
                            name: "Clip 0".into(),
                            frequency: 100e6,
                            sample_rate: 1e-308,
                            reference_time: 0.0,
                            chunk_size: 128,
                        },
                        chunks: ChunkedDeque::new(),
                    },
                )]),
            },
        };
        let error = ActiveDocument::from_stored(legacy.into_document(), None).unwrap_err();
        assert!(matches!(
            error,
            LoadError::InvalidClipDescriptor {
                field: "sample_rate",
                ..
            }
        ));
    }

    #[test]
    fn recording_refuses_to_overflow_the_clip_name_counter() {
        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping document recording test");
            return;
        };
        let mut loaded_descriptor = descriptor(2.4e6, 8192, 8);
        loaded_descriptor.name = format!("Clip {}", usize::MAX - 1);
        let mut loaded = StoredDocument::default();
        loaded.clips.insert(
            0,
            StoredClip {
                descriptor: loaded_descriptor,
                chunks: ChunkedDeque::new(),
            },
        );

        // Loading `Clip usize::MAX - 1` advances the counter to `usize::MAX`,
        // so the next name cannot be allocated.
        let mut document = ActiveDocument::from_stored(loaded, None).unwrap();
        assert!(
            document.allocators().clip_names.allocate().is_none(),
            "an exhausted allocator must refuse to allocate"
        );

        let now = Utc::now();
        let recording = document.record(now, 0.0);
        let (active_streams, chunks) = hardware_result(1, 2.4e6, now).upload(&device, &queue);
        let result =
            document.update_recording(&recording, &active_streams, chunks, 128 * 1024 * 1024);
        match result {
            Err(RecordingUpdateError::ClipCreationFailed(message)) => {
                assert!(
                    message.contains("clip name counter"),
                    "unexpected failure reason: {message}"
                );
            }
            other => panic!("expected ClipCreationFailed, got {other:?}"),
        }
        // No clip was created and the existing name is untouched, so no
        // duplicate can appear.
        assert_eq!(document.document.clips.len(), 1);
        assert_eq!(
            document.document.clips.get(&0).unwrap().descriptor.name,
            format!("Clip {}", usize::MAX - 1)
        );
    }

    fn settings(document: &ActiveDocument, clip_id: ClipId) -> (usize, usize) {
        let descriptor = &document.document.clips[&clip_id].descriptor;
        (descriptor.fft_size, descriptor.averaging_count)
    }

    #[test]
    fn explicit_settings_apply_only_to_selected_clips() {
        let mut document = document_with_clips(&[
            descriptor(2.4e6, 8192, 8),
            descriptor(2.4e6, 8192, 8),
            descriptor(48_000.0, 128, 8),
        ]);
        let selection = BTreeSet::from([0, 2]);

        document
            .set_selected_fft_size(&selection, 256, u64::MAX)
            .unwrap();
        assert_eq!(settings(&document, 0), (256, 8));
        assert_eq!(settings(&document, 1), (8192, 8));
        assert_eq!(settings(&document, 2), (256, 8));

        document
            .set_selected_averaging_count(&selection, 3, u64::MAX)
            .unwrap();
        assert_eq!(settings(&document, 0), (256, 3));
        assert_eq!(settings(&document, 1), (8192, 8));
        assert_eq!(settings(&document, 2), (256, 3));
    }

    #[test]
    fn reset_resolves_defaults_at_each_clips_sample_rate() {
        let mut document = document_with_clips(&[
            descriptor(2.4e6, 4, 1),
            descriptor(48_000.0, 4, 1),
            descriptor(20e6, 4, 1),
        ]);
        document.spectrogram_targets = SpectrogramTargets {
            target_bin_width: 500.0,
            averaging_count: 4,
        };

        assert!(
            document
                .reset_selected_spectrogram_settings(&BTreeSet::from([0, 1, 2]), u64::MAX)
                .unwrap()
        );

        assert_eq!(settings(&document, 0), (8192, 4));
        assert_eq!(settings(&document, 1), (128, 4));
        assert_eq!(settings(&document, 2), (65536, 4));

        // Re-resolving the same targets changes nothing.
        assert!(
            !document
                .reset_selected_spectrogram_settings(&BTreeSet::from([0, 1, 2]), u64::MAX)
                .unwrap()
        );
    }

    #[test]
    fn reset_clamps_targets_to_the_device_like_clip_creation() {
        let mut document = document_with_clips(&[descriptor(20e6, 4, 1)]);
        let targets = SpectrogramTargets {
            target_bin_width: 100.0,
            averaging_count: 8,
        };
        document.spectrogram_targets = targets;
        let limit = 128 * 1024 * 1024;
        let selection = BTreeSet::from([0]);

        // 100 Hz at 20 MSPS resolves to a 262144-bin FFT whose tile exceeds
        // the binding limit, so creation clamps it to 131072 bins.
        let expected = resolve_for_device(&targets, 20e6, limit).unwrap();
        assert_eq!(expected, (131_072, 8));

        assert!(
            document
                .reset_selected_spectrogram_settings(&selection, limit)
                .unwrap()
        );
        assert_eq!(settings(&document, 0), expected);
        assert!(validate_spectrogram_settings(expected.0, expected.1, limit).is_ok());
    }

    #[test]
    fn reset_reports_an_unresolvable_device_and_leaves_clips_unchanged() {
        let mut document =
            document_with_clips(&[descriptor(20e6, 4, 1), descriptor(2.4e6, 8192, 8)]);
        document.spectrogram_targets = SpectrogramTargets {
            target_bin_width: 100.0,
            averaging_count: 8,
        };
        let selection = BTreeSet::from([0, 1]);

        // A 1023-byte limit cannot fit even the minimum waterfall tile.
        let error = document
            .reset_selected_spectrogram_settings(&selection, 1023)
            .unwrap_err();
        assert!(matches!(
            error,
            SpectrogramSettingError::DeviceLimit {
                resource: "waterfall tile",
                ..
            }
        ));

        // Validation happens before mutation, so neither clip changed.
        assert_eq!(settings(&document, 0), (4, 1));
        assert_eq!(settings(&document, 1), (8192, 8));
    }

    #[test]
    fn settings_actions_report_whether_a_clip_changed() {
        let mut document = document_with_clips(&[descriptor(2.4e6, 8192, 8)]);
        let selection = BTreeSet::from([0]);

        // Current values report no change.
        assert!(
            !document
                .set_selected_fft_size(&selection, 8192, u64::MAX)
                .unwrap()
        );
        assert!(
            !document
                .set_selected_averaging_count(&selection, 8, u64::MAX)
                .unwrap()
        );

        assert!(
            document
                .set_selected_fft_size(&selection, 4096, u64::MAX)
                .unwrap()
        );
        assert!(
            !document
                .set_selected_fft_size(&selection, 4096, u64::MAX)
                .unwrap()
        );
        assert!(
            document
                .set_selected_averaging_count(&selection, 4, u64::MAX)
                .unwrap()
        );

        // The default targets for 2.4 MSPS are 2048 bins and 8 spectra.
        assert!(
            document
                .reset_selected_spectrogram_settings(&selection, u64::MAX)
                .unwrap()
        );
        assert_eq!(settings(&document, 0), (2048, 8));
        assert!(
            !document
                .reset_selected_spectrogram_settings(&selection, u64::MAX)
                .unwrap()
        );

        // An empty selection never changes anything.
        assert!(
            !document
                .reset_selected_spectrogram_settings(&BTreeSet::new(), u64::MAX)
                .unwrap()
        );
    }

    #[test]
    fn clips_are_identical_tracks_shared_arcs_and_mutations() {
        let document = document_from_descriptors(&[descriptor(2.4e6, 8192, 8)]);
        let snapshot = document.clone();
        assert!(document.clips_are_identical(&snapshot));

        // Copy-on-write mutation changes the clip Arc, so the snapshot and the
        // live document are detected as different without comparing chunks.
        let mut renamed = document.clone();
        Arc::make_mut(renamed.clips.get_mut(&0).unwrap())
            .descriptor
            .name = "Renamed".into();
        assert!(!document.clips_are_identical(&renamed));

        let mut extended = document.clone();
        extended.clips.insert(
            1,
            Arc::new(Clip {
                descriptor: descriptor(2.4e6, 8192, 8),
                chunks: ChunkedDeque::new(),
            }),
        );
        assert!(!document.clips_are_identical(&extended));
    }

    #[test]
    fn invalid_settings_leave_all_selected_clips_unchanged() {
        let mut document =
            document_with_clips(&[descriptor(2.4e6, 8192, 8), descriptor(2.4e6, 8192, 8)]);
        let selection = BTreeSet::from([0, 1]);

        assert!(matches!(
            document.set_selected_fft_size(&selection, 6, u64::MAX),
            Err(SpectrogramSettingError::FftSizeNotPowerOfTwo(6))
        ));
        assert_eq!(settings(&document, 0), (8192, 8));
        assert_eq!(settings(&document, 1), (8192, 8));

        assert!(matches!(
            document.set_selected_averaging_count(&selection, 0, u64::MAX),
            Err(SpectrogramSettingError::AveragingCountTooSmall(0))
        ));
        assert_eq!(settings(&document, 0), (8192, 8));
        assert_eq!(settings(&document, 1), (8192, 8));
    }

    #[test]
    fn device_limit_violations_are_atomic_and_preserve_previous_values() {
        // The first clip's 4-bin tile fits; the second clip's 1024-bin tile
        // (1048576 bytes) does not.
        let mut document =
            document_with_clips(&[descriptor(2.4e6, 4, 8), descriptor(2.4e6, 1024, 8)]);
        let selection = BTreeSet::from([0, 1]);

        assert!(matches!(
            document.set_selected_averaging_count(&selection, 2, 131_072),
            Err(SpectrogramSettingError::DeviceLimit {
                resource: "waterfall tile",
                ..
            })
        ));
        assert_eq!(settings(&document, 0), (4, 8));
        assert_eq!(settings(&document, 1), (1024, 8));
    }
}
