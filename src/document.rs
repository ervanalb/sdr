//! Document metadata, clip IQ chunk storage, and the `.sdr` file format.
//!
//! Clip IQ samples live exclusively in wgpu storage buffers wrapped by
//! [`Chunk`]. Chunks are immutable and stored in a document-keyed repository;
//! [`Document`] holds inline clip metadata whose chunk lists reference chunks
//! by [`ChunkId`]. A chunk is uploaded once when recorded or loaded and
//! downloaded once when the document is saved; all processing reads GPU
//! buffers directly. [`StoredDocument`] is the separate serializable on-disk
//! schema: it stores metadata and raw chunk payloads, never runtime versions
//! or document identity.

use crate::{
    batch::IqFormat,
    chunked_deque::ChunkedDeque,
    hardware::{RawIqSamples, StreamId},
    processor::{ProcessorEntry, ProcessorParameters},
    spectrogram_config::{MIN_FFT_SIZE, SpectrogramSettingError, validate_spectrogram_settings},
};
use chrono::{DateTime, Utc};
use num_complex::Complex;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::Arc,
};
use wgpu::{Buffer, BufferUsages, Device, Queue};

pub type ClipId = usize;
pub type RecordingId = usize;
/// Document-scoped processor identifier. Allocated monotonically and never
/// reused.
pub type ProcessorId = usize;
/// Identifier of an immutable chunk in a document's chunk repository.
pub type ChunkId = usize;
/// Identifier of one document instance. Not serialized; replacing or opening
/// a document allocates a fresh identifier.
pub type DocumentId = u64;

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

/// Independent version counters for one inline clip entry.
///
/// Versions are runtime-only: they are not serialized and start at zero after
/// loading. Each field bumps only for edits that invalidate work derived from
/// that aspect of the clip.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClipVersions {
    /// Name, move, and other metadata edits that do not change sample
    /// interpretation (optimistic UI/MCP preconditions).
    pub metadata: u64,
    /// Sample-content changes (append, trim, replacement).
    pub content: u64,
    /// Descriptor edits that change how retained samples map to processing
    /// time: frequency, sample rate, reference time, chunk size.
    pub processing_descriptor: u64,
    /// Descriptor edits that change the spectrogram transform: sample rate,
    /// chunk size, FFT size, averaging count.
    pub spectrogram_descriptor: u64,
}

/// Mutable inline clip metadata stored in a [`Document`].
///
/// Sample payloads are not stored here. `chunks` holds immutable repository
/// keys, so cloning a document or undo snapshot copies only IDs and metadata.
#[derive(Clone, Debug)]
pub struct Clip {
    pub descriptor: ClipDescriptor,
    pub chunks: ChunkedDeque<ChunkId>,
    pub versions: ClipVersions,
}

impl Clip {
    pub fn new(descriptor: ClipDescriptor) -> Self {
        Clip {
            descriptor,
            chunks: ChunkedDeque::new(),
            versions: ClipVersions::default(),
        }
    }

    pub fn start_index(&self) -> isize {
        self.chunks.start_index()
    }

    pub fn end_index(&self) -> isize {
        self.chunks.end_index()
    }

    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Apply a descriptor replacement, bumping only the version fields whose
    /// semantics changed.
    pub fn update_descriptor(&mut self, descriptor: ClipDescriptor) -> bool {
        if self.descriptor == descriptor {
            return false;
        }
        let old = &self.descriptor;
        if old.name != descriptor.name
            || old.frequency != descriptor.frequency
            || old.sample_rate != descriptor.sample_rate
            || old.reference_time != descriptor.reference_time
            || old.chunk_size != descriptor.chunk_size
            || old.fft_size != descriptor.fft_size
            || old.averaging_count != descriptor.averaging_count
        {
            self.versions.metadata = self.versions.metadata.wrapping_add(1);
        }
        if old.frequency != descriptor.frequency
            || old.sample_rate != descriptor.sample_rate
            || old.reference_time != descriptor.reference_time
            || old.chunk_size != descriptor.chunk_size
        {
            self.versions.processing_descriptor =
                self.versions.processing_descriptor.wrapping_add(1);
        }
        if old.sample_rate != descriptor.sample_rate
            || old.chunk_size != descriptor.chunk_size
            || old.fft_size != descriptor.fft_size
            || old.averaging_count != descriptor.averaging_count
        {
            self.versions.spectrogram_descriptor =
                self.versions.spectrogram_descriptor.wrapping_add(1);
        }
        self.descriptor = descriptor;
        true
    }

    pub fn push_chunk(&mut self, chunk_id: ChunkId) {
        self.chunks.push_back(chunk_id);
        self.versions.content = self.versions.content.wrapping_add(1);
    }

    pub fn remove_front_chunks(&mut self, new_start_index: isize) -> bool {
        if new_start_index <= self.chunks.start_index() {
            return false;
        }
        self.chunks.remove_front(new_start_index);
        self.versions.content = self.versions.content.wrapping_add(1);
        true
    }

    /// Replace the value at an existing logical index, bumping the content
    /// version only when it changes.
    pub fn set_chunk(&mut self, index: isize, chunk_id: ChunkId) -> bool {
        if self.chunks.get(index).copied() == Some(chunk_id) {
            return false;
        }
        if self.chunks.set(index, chunk_id).is_some() {
            self.versions.content = self.versions.content.wrapping_add(1);
            true
        } else {
            false
        }
    }
}

/// Resolved clip input copied out of shared state for GPU work or editing.
///
/// This is a transient owned snapshot of metadata plus immutable chunk
/// handles; it is never stored in a document.
#[derive(Clone, Debug)]
pub struct ClipData {
    pub descriptor: ClipDescriptor,
    pub chunks: ChunkedDeque<Chunk>,
}

impl ClipData {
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

    pub fn format(&self) -> IqFormat {
        self.0.format
    }

    pub fn len(&self) -> usize {
        self.0.len
    }

    pub fn is_empty(&self) -> bool {
        self.0.len == 0
    }

    pub fn full_scale(&self) -> f64 {
        f64::from(self.0.format.full_scale())
    }

    pub fn buffer(&self) -> &Buffer {
        &self.0.buffer
    }

    /// Download the chunk's samples to host memory.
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
        let _ = self.0.device.poll(wgpu::PollType::wait_indefinitely());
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

    pub(crate) fn allocation_id(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }

    pub(crate) fn storage_bytes(&self) -> u64 {
        self.0.len as u64 * self.0.format.bytes_per_sample() as u64
    }
}

impl PartialEq for Chunk {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// Immutable chunk repository keyed by the full document hierarchy.
///
/// Chunks are unique immutable objects identified by `(DocumentId, ChunkId)`.
/// Old chunks remain while referenced by the live document or undo/redo
/// snapshots; cleanup removes unreferenced entries and returns the handles so
/// GPU resources are dropped after releasing the state lock.
#[derive(Debug, Default)]
pub struct ChunkRepository {
    documents: HashMap<DocumentId, HashMap<ChunkId, Chunk>>,
}

impl ChunkRepository {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, document_id: DocumentId, chunk_id: ChunkId, chunk: Chunk) {
        self.documents
            .entry(document_id)
            .or_default()
            .insert(chunk_id, chunk);
    }

    pub fn chunk_count(&self, document_id: DocumentId) -> usize {
        self.documents
            .get(&document_id)
            .map_or(0, |chunks| chunks.len())
    }

    pub fn get(&self, document_id: DocumentId, chunk_id: ChunkId) -> Option<&Chunk> {
        self.documents
            .get(&document_id)
            .and_then(|chunks| chunks.get(&chunk_id))
    }

    pub fn get_cloned(&self, document_id: DocumentId, chunk_id: ChunkId) -> Option<Chunk> {
        self.get(document_id, chunk_id).cloned()
    }

    pub fn contains_document(&self, document_id: DocumentId) -> bool {
        self.documents.contains_key(&document_id)
    }

    /// Remove every chunk belonging to a replaced document, returning handles
    /// to drop after the state lock is released.
    pub fn remove_document(&mut self, document_id: DocumentId) -> Vec<Chunk> {
        self.documents
            .remove(&document_id)
            .map(|chunks| chunks.into_values().collect())
            .unwrap_or_default()
    }

    /// Remove chunks not present in `referenced`, returning removed handles.
    pub fn retain_referenced(
        &mut self,
        document_id: DocumentId,
        referenced: &HashSet<ChunkId>,
    ) -> Vec<Chunk> {
        let Some(chunks) = self.documents.get_mut(&document_id) else {
            return Vec::new();
        };
        let mut removed = Vec::new();
        chunks.retain(|chunk_id, chunk| {
            if referenced.contains(chunk_id) {
                true
            } else {
                removed.push(chunk.clone());
                false
            }
        });
        removed
    }
}

/// Inline document contents: clip metadata and processor parameters keyed by
/// never-reused IDs. Chunk payloads live in [`ChunkRepository`].
#[derive(Clone, Debug, Default)]
pub struct Document {
    pub clips: HashMap<ClipId, Clip>,
    pub processors: HashMap<ProcessorId, ProcessorEntry>,
}

impl Document {
    pub fn new() -> Self {
        Document::default()
    }

    pub fn earliest_time(&self) -> Option<f64> {
        self.clips
            .values()
            .map(|clip| clip.descriptor.time(clip.chunks.start_index() as f64))
            .min_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
    }

    pub fn latest_time(&self) -> Option<f64> {
        self.clips
            .values()
            .map(|clip| clip.descriptor.time(clip.chunks.end_index() as f64))
            .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
    }

    /// Remove processors bound to clips no longer in the document.
    pub fn remove_processors_for_missing_clips(&mut self) -> Vec<ProcessorId> {
        let clips = &self.clips;
        let removed: Vec<ProcessorId> = self
            .processors
            .iter()
            .filter_map(|(id, entry)| {
                entry
                    .associated_clip
                    .is_some_and(|clip_id| !clips.contains_key(&clip_id))
                    .then_some(*id)
            })
            .collect();
        for id in &removed {
            self.processors.remove(id);
        }
        removed
    }

    pub fn processor(&self, id: ProcessorId) -> Option<&ProcessorEntry> {
        self.processors.get(&id)
    }
}

/// One serialized IQ chunk in a saved document.
#[derive(Clone, Debug)]
pub struct StoredChunk(Arc<RawIqSamples>);

impl StoredChunk {
    pub fn new(samples: Arc<RawIqSamples>) -> Self {
        StoredChunk(samples)
    }

    pub fn samples(&self) -> &RawIqSamples {
        self.0.as_ref()
    }

    pub(crate) fn allocation_id(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }
}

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

/// Serialized clip metadata and raw chunk payloads. Runtime versions and
/// document IDs are deliberately absent.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StoredClip {
    pub descriptor: ClipDescriptor,
    pub chunks: ChunkedDeque<StoredChunk>,
}

/// Serializable schema separate from runtime [`Document`].
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct StoredDocument {
    pub clips: BTreeMap<ClipId, StoredClip>,
    pub processors: BTreeMap<ProcessorId, ProcessorParameters>,
}

impl StoredDocument {
    /// Build a stored snapshot by downloading each unique live chunk once.
    pub fn from_parts(
        document: &Document,
        get_chunk: impl Fn(ChunkId) -> Option<Chunk>,
        processors: BTreeMap<ProcessorId, ProcessorParameters>,
    ) -> Result<StoredDocument, SaveError> {
        let mut downloaded: HashMap<usize, Arc<RawIqSamples>> = HashMap::new();
        let mut clips = BTreeMap::new();
        for (clip_id, clip) in &document.clips {
            let mut chunks = ChunkedDeque::starting_at(clip.chunks.start_index());
            for chunk_id in clip.chunks.iter() {
                let chunk = get_chunk(*chunk_id).ok_or_else(|| {
                    SaveError::Gpu(format!(
                        "chunk {chunk_id} referenced by clip {clip_id} is missing"
                    ))
                })?;
                let key = chunk.allocation_id();
                let stored = match downloaded.get(&key) {
                    Some(existing) => Arc::clone(existing),
                    None => {
                        let samples = Arc::new(chunk.read_samples().map_err(SaveError::Gpu)?);
                        downloaded.insert(key, Arc::clone(&samples));
                        samples
                    }
                };
                chunks.push_back(StoredChunk::new(stored));
            }
            clips.insert(
                *clip_id,
                StoredClip {
                    descriptor: clip.descriptor.clone(),
                    chunks,
                },
            );
        }
        Ok(StoredDocument { clips, processors })
    }
}

/// Magic number for the SDR file format: "SDR\0".
const MAGIC: [u8; 4] = [0x53, 0x44, 0x52, 0x00];
/// Version 3 payloads are postcard-encoded.
const VERSION_V3: u8 = 0x03;
/// Fixed v3 header: magic, version, flags, reserved, payload length (u64 LE).
const HEADER_LEN: usize = 16;
const IO_BUFFER_SIZE: usize = 1024 * 1024;

/// Largest loaded clip or processor id accepted when validating a document.
pub const MAX_LOADED_ID: usize = 1 << 24;
/// Largest loaded `averaging_count` the spectrum averager can represent.
pub const MAX_LOADED_AVERAGING_COUNT: usize = u32::MAX as usize;

fn v3_header(payload_len: u64) -> [u8; HEADER_LEN] {
    let mut header = [0u8; HEADER_LEN];
    header[..4].copy_from_slice(&MAGIC);
    header[4] = VERSION_V3;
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
    InvalidClipDescriptor {
        clip_id: ClipId,
        field: &'static str,
        reason: &'static str,
    },
    InvalidProcessorParameters {
        processor_id: ProcessorId,
        field: &'static str,
        reason: &'static str,
    },
    InvalidClipSpectrogramSettings {
        clip_id: ClipId,
        field: &'static str,
        error: SpectrogramSettingError,
    },
    IdTooLarge {
        kind: &'static str,
        id: usize,
        limit: usize,
    },
    IdOverflow {
        kind: &'static str,
    },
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
                "unsupported document version {version}; this build reads version {VERSION_V3}"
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

/// Write a stored document in the version 3 postcard format atomically.
pub fn write_stored_document(stored: &StoredDocument, path: &Path) -> Result<(), SaveError> {
    let temporary_path = temporary_save_path(path);
    let result = write_v3(stored, &temporary_path).and_then(|()| {
        std::fs::rename(&temporary_path, path).map_err(SaveError::Io)?;
        sync_parent_directory(path).map_err(SaveError::Io)
    });
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary_path);
    }
    result
}

fn write_v3(document: &StoredDocument, path: &Path) -> Result<(), SaveError> {
    let file = std::fs::File::create(path).map_err(SaveError::Io)?;
    let mut writer = BufWriter::with_capacity(IO_BUFFER_SIZE, file);
    writer.write_all(&[0u8; HEADER_LEN])?;

    let counting =
        postcard::to_io(document, CountingWriter::new(&mut writer)).map_err(SaveError::Postcard)?;
    let payload_len = counting.bytes_written;

    writer.flush()?;
    writer.seek(SeekFrom::Start(0))?;
    writer.write_all(&v3_header(payload_len))?;
    writer.flush()?;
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

/// Read and decode a version 3 stored document from disk.
pub fn read_stored_document(path: &Path) -> Result<StoredDocument, LoadError> {
    let mut file = std::fs::File::open(path).map_err(LoadError::Io)?;
    let file_len = file.metadata().map_err(LoadError::Io)?.len();
    let mut header = [0u8; HEADER_LEN];
    let mut read = 0;
    while read < header.len() {
        match file.read(&mut header[read..]) {
            Ok(0) => break,
            Ok(count) => read += count,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(LoadError::Io(error)),
        }
    }
    if read < header.len() {
        return Err(LoadError::HeaderTooShort { len: read });
    }
    if header[..4] != MAGIC {
        let mut magic = [0u8; 4];
        magic.copy_from_slice(&header[..4]);
        return Err(LoadError::InvalidMagic(magic));
    }
    if header[4] != VERSION_V3 {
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
    let available = file_len.saturating_sub(HEADER_LEN as u64);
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
    file.seek(SeekFrom::Start(HEADER_LEN as u64))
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

/// Validate decoded descriptor values.
pub fn validate_clip_descriptor(
    clip_id: ClipId,
    descriptor: &ClipDescriptor,
) -> Result<(), LoadError> {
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

/// Validate every loaded clip's baked spectrogram settings against the
/// device storage-buffer limit.
pub fn validate_stored_for_device(
    stored: &StoredDocument,
    max_storage_buffer_binding_size: u64,
) -> Result<(), LoadError> {
    for (clip_id, clip) in &stored.clips {
        let descriptor = &clip.descriptor;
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

/// One captured hardware chunk uploaded once to GPU storage.
#[derive(Clone, Debug)]
pub struct GpuReceiveChunk {
    pub stream_id: StreamId,
    pub time: DateTime<Utc>,
    pub chunk: Chunk,
}

impl GpuReceiveChunk {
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

/// Why a recording update failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RecordingUpdateError {
    UnknownRecording(RecordingId),
    ClipCreationFailed(String),
}

/// Resolve a metadata clip into a transient GPU handle snapshot for a caller
/// that already holds the repository view.
pub fn resolve_clip(
    clip: &Clip,
    mut get_chunk: impl FnMut(ChunkId) -> Option<Chunk>,
) -> Option<ClipData> {
    let mut chunks = ChunkedDeque::starting_at(clip.chunks.start_index());
    for chunk_id in clip.chunks.iter() {
        chunks.push_back(get_chunk(*chunk_id)?);
    }
    Some(ClipData {
        descriptor: clip.descriptor.clone(),
        chunks,
    })
}
