//! Shared per-clip GPU processing chain.
//!
//! Every processor channel attached to the same clip and processing device
//! shares one front-end STFT and one batch submission. Each clip chain owns
//! the shared STFT output, its overlap state, and a registry of participating
//! channels. Channels keep their own post-STFT stages and staging buffers.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use num_complex::Complex;

use crate::Result;
use crate::batch::IqFormat;
use crate::document::ClipId;
use crate::fm_perf::{self, Counter, Field};
use crate::processor::BatchInput;
use crate::slice::TypedBufferSlice;
use crate::stages::Stft;

use super::adsb::{AdsbChannelState, AdsbEncoded, RawPacket};
use super::demod::{ChannelEncoded, ChannelResult, ChannelState};

/// Identifies one channel registered in a clip chain.
pub(crate) type ChannelId = u64;

/// Element type of one staging readback.
#[derive(Clone, Copy)]
pub(crate) enum ReadbackKind {
    Iq,
    F32,
    U32,
}

/// One staging buffer readback request.
#[derive(Clone)]
pub(crate) struct ReadbackSpec {
    pub(crate) buffer: wgpu::Buffer,
    pub(crate) bytes: u64,
    pub(crate) kind: ReadbackKind,
}

/// A mapped staging buffer copied into its native element type.
pub(crate) enum ReadbackData {
    Iq(Vec<Complex<f32>>),
    F32(Vec<f32>),
    U32(Vec<u32>),
}

impl ReadbackData {
    pub(crate) fn empty(kind: ReadbackKind) -> Self {
        match kind {
            ReadbackKind::Iq => Self::Iq(Vec::new()),
            ReadbackKind::F32 => Self::F32(Vec::new()),
            ReadbackKind::U32 => Self::U32(Vec::new()),
        }
    }

    pub(crate) fn empty_iq() -> Self {
        Self::Iq(Vec::new())
    }

    pub(crate) fn empty_f32() -> Self {
        Self::F32(Vec::new())
    }

    pub(crate) fn empty_u32() -> Self {
        Self::U32(Vec::new())
    }

    pub(crate) fn into_iq(self) -> Vec<Complex<f32>> {
        match self {
            Self::Iq(data) => data,
            _ => Vec::new(),
        }
    }

    pub(crate) fn into_f32(self) -> Vec<f32> {
        match self {
            Self::F32(data) => data,
            _ => Vec::new(),
        }
    }

    pub(crate) fn into_u32(self) -> Vec<u32> {
        match self {
            Self::U32(data) => data,
            _ => Vec::new(),
        }
    }
}

/// Map every buffer, wait once for the submission that produced them, then
/// copy each result into its typed element view.
pub(crate) fn read_back_many(device: &wgpu::Device, specs: &[ReadbackSpec]) -> Vec<ReadbackData> {
    if specs.is_empty() {
        return Vec::new();
    }
    // One channel per batch rather than per buffer: a 5-channel batch maps 15
    // staging buffers, and per-buffer channels meant 15 allocations per batch.
    let (sender, receiver) = std::sync::mpsc::channel();
    for (index, spec) in specs.iter().enumerate() {
        let sender = sender.clone();
        let map_start = fm_perf::span();
        spec.buffer
            .slice(0..spec.bytes)
            .map_async(wgpu::MapMode::Read, move |result| {
                sender.send((index, result)).ok();
            });
        fm_perf::add(Field::ReadbackMapAsync, map_start);
    }
    drop(sender);

    let poll_start = fm_perf::span();
    let poll_result = device.poll(wgpu::PollType::wait_indefinitely());
    fm_perf::add(Field::ReadbackPollFirst, poll_start);
    if let Err(ref error) = poll_result {
        log::error!("processor readback poll failed: {error}");
        return specs
            .iter()
            .map(|spec| ReadbackData::empty(spec.kind))
            .collect();
    }

    let mut mapped: Vec<Option<std::result::Result<(), wgpu::BufferAsyncError>>> =
        (0..specs.len()).map(|_| None).collect();
    for _ in 0..specs.len() {
        match receiver.recv() {
            Ok((index, result)) => mapped[index] = Some(result),
            Err(error) => {
                log::error!("processor readback callback dropped: {error}");
                break;
            }
        }
    }

    let mut results = Vec::with_capacity(specs.len());
    for (index, spec) in specs.iter().enumerate() {
        let copy_start = fm_perf::span();
        let data = match mapped[index].take() {
            Some(Ok(())) => {
                let slice = spec.buffer.slice(0..spec.bytes);
                let view = slice
                    .get_mapped_range()
                    .expect("processor readback mapped range unavailable");
                // wgpu maps staging ranges at `COPY_BUFFER_ALIGNMENT`, and
                // every staged element is written whole, so the byte range
                // is a valid typed view of the element type.
                let data = match spec.kind {
                    ReadbackKind::Iq => {
                        ReadbackData::Iq(bytemuck::cast_slice::<u8, Complex<f32>>(&view).to_vec())
                    }
                    ReadbackKind::F32 => {
                        ReadbackData::F32(bytemuck::cast_slice::<u8, f32>(&view).to_vec())
                    }
                    ReadbackKind::U32 => {
                        ReadbackData::U32(bytemuck::cast_slice::<u8, u32>(&view).to_vec())
                    }
                };
                drop(view);
                spec.buffer.unmap();
                fm_perf::bump(Counter::Readbacks);
                fm_perf::add_to(Counter::ReadbackBytes, spec.bytes);
                data
            }
            Some(Err(error)) => {
                log::error!("processor readback map failed: {error}");
                ReadbackData::empty(spec.kind)
            }
            None => ReadbackData::empty(spec.kind),
        };
        fm_perf::add(Field::ReadbackCopy, copy_start);
        results.push(data);
    }
    results
}

/// A complex STFT selected by the input sample format.
pub(crate) enum StftKind {
    I8(Stft<i8>),
    I16(Stft<i16>),
    F32(Stft<f32>),
}

impl StftKind {
    pub(crate) fn new(device: &wgpu::Device, chunk_size: usize, format: IqFormat) -> Result<Self> {
        Ok(match format {
            IqFormat::Cs8 => StftKind::I8(Stft::<i8>::new(device, chunk_size)?),
            IqFormat::Cs16 { .. } => {
                StftKind::I16(Stft::<i16>::new(device, chunk_size, format.full_scale())?)
            }
            IqFormat::F32 => StftKind::F32(Stft::<f32>::new(device, chunk_size)?),
        })
    }

    pub(crate) fn scratch_size(&self, chunks: u64) -> u64 {
        match self {
            StftKind::I8(stft) => stft.scratch_size(chunks),
            StftKind::I16(stft) => stft.scratch_size(chunks),
            StftKind::F32(stft) => stft.scratch_size(chunks),
        }
    }

    pub(crate) fn reset_state(&mut self, encoder: &mut wgpu::CommandEncoder) {
        match self {
            StftKind::I8(stft) => stft.reset_state(encoder),
            StftKind::I16(stft) => stft.reset_state(encoder),
            StftKind::F32(stft) => stft.reset_state(encoder),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &mut self,
        device: &wgpu::Device,
        chunk_size: u64,
        input: &wgpu::Buffer,
        chunks: u64,
        output: &wgpu::Buffer,
        scratch: wgpu::BufferSlice<'_>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let frames = 2 * chunks;
        let output_bytes = frames * chunk_size * 8;
        match self {
            StftKind::I8(stft) => stft.encode(
                device,
                TypedBufferSlice::new(
                    input.slice(0..chunks * stft.chunk_bytes()),
                    [chunks, chunk_size, 1],
                )?,
                TypedBufferSlice::new(output.slice(0..output_bytes), [frames, chunk_size, 1])?,
                scratch,
                encoder,
            ),
            StftKind::I16(stft) => stft.encode(
                device,
                TypedBufferSlice::new(
                    input.slice(0..chunks * stft.chunk_bytes()),
                    [chunks, chunk_size, 1],
                )?,
                TypedBufferSlice::new(output.slice(0..output_bytes), [frames, chunk_size, 1])?,
                scratch,
                encoder,
            ),
            StftKind::F32(stft) => stft.encode(
                device,
                TypedBufferSlice::new(
                    input.slice(0..chunks * stft.chunk_bytes()),
                    [chunks, chunk_size, 1],
                )?,
                TypedBufferSlice::new(output.slice(0..output_bytes), [frames, chunk_size, 1])?,
                scratch,
                encoder,
            ),
        }
    }
}

/// One externally uploaded batch waiting to be encoded through the shared
/// front-end STFT and the participating channels.
struct PendingBatch {
    input: wgpu::Buffer,
    format: IqFormat,
    chunks: usize,
    start_time: f64,
    reset_front_end: bool,
    participants: Vec<ChannelId>,
}

/// A registered channel in a shared chain.
enum ChainChannel {
    Demod(ChannelState),
    Adsb(AdsbChannelState),
}

/// What encoding one channel produced for the pending batch.
enum ChannelOutcome {
    None,
    Handled,
    DemodEncoded(ChannelEncoded),
    AdsbEncoded(AdsbEncoded),
}

fn storage_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(4),
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    })
}

/// A clip's shared GPU chain: one front-end STFT and its overlap state,
/// shared by every processor channel attached to the clip, plus the channels'
/// own post-STFT state.
///
/// Input samples are uploaded once by the clip's processor stream into its
/// batch input buffer; this chain binds slices of that buffer directly, so it
/// never owns or uploads a second copy of the clip samples.
pub(crate) struct ClipChain {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pub(crate) fft_size: usize,
    format: Option<IqFormat>,
    stft: Option<StftKind>,
    stft_output: wgpu::Buffer,
    stft_scratch: wgpu::Buffer,
    allocated_chunks: usize,
    channels: BTreeMap<ChannelId, ChainChannel>,
    next_channel_id: ChannelId,
    pending: Option<PendingBatch>,
    /// Diagnostics: batch submissions and shared STFT passes since creation.
    pub(crate) submissions: u64,
    pub(crate) stft_passes: u64,
}

impl ClipChain {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, fft_size: usize) -> ClipChain {
        ClipChain {
            device: device.clone(),
            queue: queue.clone(),
            fft_size,
            format: None,
            stft: None,
            stft_output: storage_buffer(device, "Processor shared STFT output", 4),
            stft_scratch: storage_buffer(device, "Processor shared STFT scratch", 4),
            allocated_chunks: 0,
            channels: BTreeMap::new(),
            next_channel_id: 0,
            pending: None,
            submissions: 0,
            stft_passes: 0,
        }
    }

    fn next_id(&mut self) -> ChannelId {
        let id = self.next_channel_id;
        self.next_channel_id += 1;
        id
    }

    pub(crate) fn register_demod(&mut self, mut channel: ChannelState) -> ChannelId {
        channel.reserve(&self.device, self.allocated_chunks.max(1));
        let id = self.next_id();
        self.channels.insert(id, ChainChannel::Demod(channel));
        id
    }

    pub(crate) fn register_adsb(&mut self, mut channel: AdsbChannelState) -> ChannelId {
        channel.reserve(&self.device, self.allocated_chunks.max(1));
        let id = self.next_id();
        self.channels.insert(id, ChainChannel::Adsb(channel));
        id
    }

    fn unregister(&mut self, id: ChannelId) {
        self.channels.remove(&id);
        if let Some(pending) = &mut self.pending {
            pending
                .participants
                .retain(|participant| *participant != id);
        }
    }

    fn is_empty(&self) -> bool {
        self.channels.is_empty()
    }

    /// Register `channel_id` as a participant in the shared batch.
    pub(crate) fn begin_batch(&mut self, channel_id: ChannelId, batch: &BatchInput<'_>) {
        if !self.channels.contains_key(&channel_id) {
            return;
        }
        let format = batch.format;
        match self.format {
            Some(existing) if existing != format => {
                log::error!("processor chain received a different IQ sample format");
                return;
            }
            None => self.format = Some(format),
            _ => {}
        }
        let chunks = usize::try_from(batch.samples / self.fft_size as u64).unwrap_or(usize::MAX);
        if chunks > u32::MAX as usize / 2 {
            log::error!("processor chain batch has too many FFT frames: {chunks}");
            return;
        }
        match &mut self.pending {
            Some(pending) => {
                if pending.reset_front_end != batch.reset_front_end
                    || pending.start_time != batch.start_time
                    || pending.chunks != chunks
                {
                    log::error!("processor chain received mismatched participants for one batch");
                }
                if !pending.participants.contains(&channel_id) {
                    pending.participants.push(channel_id);
                }
            }
            None => {
                self.pending = Some(PendingBatch {
                    input: batch.buffer.clone(),
                    format,
                    chunks,
                    start_time: batch.start_time,
                    reset_front_end: batch.reset_front_end,
                    participants: vec![channel_id],
                });
            }
        }
    }

    fn ensure_capacity(&mut self, chunks: usize) {
        let chunks = chunks.max(1);
        if chunks <= self.allocated_chunks {
            return;
        }
        self.allocated_chunks = chunks;
        let output_size = 2u64
            .saturating_mul(chunks as u64)
            .saturating_mul(self.fft_size as u64)
            .saturating_mul(8);
        let scratch_size = self
            .stft
            .as_ref()
            .map_or(output_size, |stft| stft.scratch_size(chunks as u64));
        self.stft_output =
            storage_buffer(&self.device, "Processor shared STFT output", output_size);
        self.stft_scratch =
            storage_buffer(&self.device, "Processor shared STFT scratch", scratch_size);
    }

    /// Submit the pending batch through the shared STFT and every
    /// participating channel, then wait for and distribute the readbacks.
    pub(crate) fn flush_batch(&mut self) {
        let Some(pending) = self.pending.take() else {
            return;
        };
        if pending.chunks == 0 || pending.participants.is_empty() {
            return;
        }
        if self.stft.is_none() {
            match StftKind::new(&self.device, self.fft_size, pending.format) {
                Ok(stft) => self.stft = Some(stft),
                Err(error) => {
                    log::error!("Could not create shared STFT for clip: {error}");
                    for channel_id in &pending.participants {
                        if let Some(ChainChannel::Demod(channel)) =
                            self.channels.get_mut(channel_id)
                        {
                            channel.push_empty_result(pending.start_time);
                        }
                    }
                    return;
                }
            }
        }
        self.ensure_capacity(pending.chunks);
        for channel_id in &pending.participants {
            if let Some(channel) = self.channels.get_mut(channel_id) {
                match channel {
                    ChainChannel::Demod(channel) => channel.reserve(&self.device, pending.chunks),
                    ChainChannel::Adsb(channel) => channel.reserve(&self.device, pending.chunks),
                }
            }
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Processor composite GPU chain"),
            });
        let chunks_u64 = pending.chunks as u64;
        let frames = 2 * chunks_u64;
        let mut stft = self.stft.take().expect("created above");
        if pending.reset_front_end {
            stft.reset_state(&mut encoder);
        }
        let scratch_bytes = stft.scratch_size(chunks_u64);
        let encode_start = fm_perf::span();
        let stft_result = stft.encode(
            &self.device,
            self.fft_size as u64,
            &pending.input,
            chunks_u64,
            &self.stft_output,
            self.stft_scratch.slice(0..scratch_bytes),
            &mut encoder,
        );
        fm_perf::add(Field::EncodeStft, encode_start);
        self.stft = Some(stft);
        self.stft_passes += 1;
        fm_perf::bump(Counter::SharedStftPasses);
        if let Err(error) = stft_result {
            log::error!("shared STFT encode failed: {error}");
            for channel_id in &pending.participants {
                if let Some(ChainChannel::Demod(channel)) = self.channels.get_mut(channel_id) {
                    channel.push_empty_result(pending.start_time);
                }
            }
            return;
        }

        let mut outcomes: Vec<(ChannelId, ChannelOutcome, Vec<ReadbackSpec>)> =
            Vec::with_capacity(pending.participants.len());
        for channel_id in &pending.participants {
            let Some(channel) = self.channels.get_mut(channel_id) else {
                continue;
            };
            match channel {
                ChainChannel::Demod(channel) => match channel.encode(
                    &self.device,
                    &self.stft_output,
                    self.fft_size as u64,
                    frames,
                    &mut encoder,
                ) {
                    Ok(Some(encoded)) => {
                        let specs = channel.readback_specs(&encoded);
                        outcomes.push((*channel_id, ChannelOutcome::DemodEncoded(encoded), specs));
                    }
                    Ok(None) => outcomes.push((*channel_id, ChannelOutcome::None, Vec::new())),
                    Err(error) => {
                        log::error!("demod channel encode failed: {error}");
                        channel.push_empty_result(pending.start_time);
                        outcomes.push((*channel_id, ChannelOutcome::Handled, Vec::new()));
                    }
                },
                ChainChannel::Adsb(channel) => match channel.encode(
                    &self.device,
                    pending.reset_front_end,
                    pending.start_time,
                    &self.stft_output,
                    self.fft_size as u64,
                    frames,
                    &mut encoder,
                ) {
                    Ok(Some(encoded)) => {
                        let specs = channel.readback_specs(&encoded);
                        outcomes.push((*channel_id, ChannelOutcome::AdsbEncoded(encoded), specs));
                    }
                    Ok(None) => outcomes.push((*channel_id, ChannelOutcome::None, Vec::new())),
                    Err(error) => {
                        log::error!("ADSB channel encode failed: {error}");
                        outcomes.push((*channel_id, ChannelOutcome::Handled, Vec::new()));
                    }
                },
            }
        }

        let submit_start = fm_perf::span();
        self.queue.submit([encoder.finish()]);
        fm_perf::add(Field::Submit, submit_start);
        self.submissions += 1;
        fm_perf::bump(Counter::Submissions);
        fm_perf::bump(Counter::Batches);
        fm_perf::add_to(Counter::FftChunks, chunks_u64);
        fm_perf::add_to(
            Counter::InputBytes,
            chunks_u64 * self.fft_size as u64 * pending.format.bytes_per_sample() as u64,
        );
        fm_perf::max_of(Counter::MaxFftChunksPerSubmission, chunks_u64);

        let all_specs: Vec<ReadbackSpec> = outcomes
            .iter()
            .flat_map(|(_, _, specs)| specs.iter().cloned())
            .collect();
        let mut data: VecDeque<ReadbackData> = read_back_many(&self.device, &all_specs).into();

        for (channel_id, outcome, _specs) in outcomes {
            match outcome {
                ChannelOutcome::None | ChannelOutcome::Handled => {}
                ChannelOutcome::DemodEncoded(encoded) => {
                    if let Some(ChainChannel::Demod(channel)) = self.channels.get_mut(&channel_id) {
                        channel.finish_readback(pending.start_time, &encoded, &mut data);
                    }
                }
                ChannelOutcome::AdsbEncoded(encoded) => {
                    if let Some(ChainChannel::Adsb(channel)) = self.channels.get_mut(&channel_id) {
                        channel.finish_readback(&encoded, &mut data);
                    }
                }
            }
        }
    }

    pub(crate) fn take_demod_results(&mut self, channel_id: ChannelId) -> Vec<ChannelResult> {
        match self.channels.get_mut(&channel_id) {
            Some(ChainChannel::Demod(channel)) => channel.take_results(),
            _ => Vec::new(),
        }
    }

    pub(crate) fn take_adsb_results(&mut self, channel_id: ChannelId) -> Vec<RawPacket> {
        match self.channels.get_mut(&channel_id) {
            Some(ChainChannel::Adsb(channel)) => channel.take_results(),
            _ => Vec::new(),
        }
    }
}

type ChainKey = (crate::processor::ProcessorGroup, ClipId);

/// Clip chains are shared by every processor instance attached to the same
/// clip and device. The analysis worker creates one processor instance per
/// user processor, so the registry is what composes them into a single chain.
pub(crate) fn clip_chains() -> &'static Mutex<HashMap<ChainKey, Weak<Mutex<ClipChain>>>> {
    static CHAINS: OnceLock<Mutex<HashMap<ChainKey, Weak<Mutex<ClipChain>>>>> = OnceLock::new();
    CHAINS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Look up or create the shared clip chain for `(group, clip_id)`.
pub(crate) fn clip_chain(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    group: crate::processor::ProcessorGroup,
    clip_id: ClipId,
    fft_size: usize,
) -> Option<Arc<Mutex<ClipChain>>> {
    let key = (group, clip_id);
    let mut chains = clip_chains().lock().unwrap();
    if let Some(chain) = chains.get(&key).and_then(Weak::upgrade) {
        if chain.lock().unwrap().fft_size != fft_size {
            log::error!("processors for clip {clip_id} require different shared STFT sizes");
            return None;
        }
        return Some(chain);
    }
    chains.remove(&key);
    let chain = Arc::new(Mutex::new(ClipChain::new(device, queue, fft_size)));
    chains.insert(key, Arc::downgrade(&chain));
    Some(chain)
}

/// Remove one channel from its shared chain, dropping the chain when empty.
pub(crate) fn unregister_channel(
    group: crate::processor::ProcessorGroup,
    clip_id: ClipId,
    channel_id: ChannelId,
) {
    let key = (group, clip_id);
    let mut chains = clip_chains().lock().unwrap();
    let Some(chain) = chains.get(&key).and_then(Weak::upgrade) else {
        chains.remove(&key);
        return;
    };
    let empty = {
        // A drop must not panic even if an earlier panic poisoned the lock.
        let mut chain = match chain.lock() {
            Ok(chain) => chain,
            Err(poisoned) => poisoned.into_inner(),
        };
        chain.unregister(channel_id);
        chain.is_empty()
    };
    if empty {
        chains.remove(&key);
    }
}
