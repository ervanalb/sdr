//! Temporary instrumentation for the FM GPU chain (ticket 0003).
//!
//! Event counters (submissions, readbacks, bytes) are always recorded; they
//! are a few relaxed atomics per chunk and keep `--perf-off` runs honest about
//! cadence. Timed fields are disabled unless `SDR_FM_PERF` is set in the
//! environment (or a caller invokes [`set_enabled`] before the first timed
//! section). When timings are disabled, every timed entry point is a
//! predictable branch and the DSP path is unchanged.
//!
//! This module exists to measure the investigation benchmark in
//! `src/bin/fm_bench.rs`; it is `#[doc(hidden)]` and is expected to be removed
//! when the follow-up implementation tickets land.

use std::{
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
    time::{Duration, Instant},
};

/// A timed region of the FM chain.
#[derive(Clone, Copy, Debug)]
#[repr(usize)]
pub enum Field {
    ProcessorNew = 0,
    ProcessChunk,
    Flush,
    WriteBuffer,
    StftCreate,
    EncodeStft,
    EncodeIstft,
    EncodeRowPower,
    EncodeDemod,
    EncodeGain,
    EncodeRealStft,
    EncodeRealIstft,
    EncodeResampler,
    CopyToStaging,
    Submit,
    ReadbackMapAsync,
    ReadbackPollFirst,
    ReadbackPollOther,
    ReadbackCopy,
    Parse,
    ChannelSend,
    DrainRaw,
    HistoryUpdate,
}

const FIELD_COUNT: usize = Field::HistoryUpdate as usize + 1;

/// All timed fields, in enum order.
pub const ALL_FIELDS: [Field; FIELD_COUNT] = [
    Field::ProcessorNew,
    Field::ProcessChunk,
    Field::Flush,
    Field::WriteBuffer,
    Field::StftCreate,
    Field::EncodeStft,
    Field::EncodeIstft,
    Field::EncodeRowPower,
    Field::EncodeDemod,
    Field::EncodeGain,
    Field::EncodeRealStft,
    Field::EncodeRealIstft,
    Field::EncodeResampler,
    Field::CopyToStaging,
    Field::Submit,
    Field::ReadbackMapAsync,
    Field::ReadbackPollFirst,
    Field::ReadbackPollOther,
    Field::ReadbackCopy,
    Field::Parse,
    Field::ChannelSend,
    Field::DrainRaw,
    Field::HistoryUpdate,
];

const FIELD_NAMES: [&str; FIELD_COUNT] = [
    "processor_new",
    "process_chunk",
    "flush",
    "write_buffer",
    "stft_create",
    "encode_stft",
    "encode_istft",
    "encode_row_power",
    "encode_demod",
    "encode_gain",
    "encode_real_stft",
    "encode_real_istft",
    "encode_resampler",
    "copy_to_staging",
    "submit",
    "readback_map_async",
    "readback_poll_first",
    "readback_poll_other",
    "readback_copy",
    "parse",
    "channel_send",
    "drain_raw",
    "history_update",
];

/// A counted event or byte total.
#[derive(Clone, Copy, Debug)]
#[repr(usize)]
pub enum Counter {
    Submissions = 0,
    Batches,
    Flushes,
    PendingChunks,
    FftChunks,
    Readbacks,
    PushChunks,
    StartTransmissions,
    InputBytes,
    ReadbackBytes,
    MaxFftChunksPerSubmission,
    SharedStftPasses,
}

const COUNTER_COUNT: usize = Counter::SharedStftPasses as usize + 1;

/// All counters, in enum order.
pub const ALL_COUNTERS: [Counter; COUNTER_COUNT] = [
    Counter::Submissions,
    Counter::Batches,
    Counter::Flushes,
    Counter::PendingChunks,
    Counter::FftChunks,
    Counter::Readbacks,
    Counter::PushChunks,
    Counter::StartTransmissions,
    Counter::InputBytes,
    Counter::ReadbackBytes,
    Counter::MaxFftChunksPerSubmission,
    Counter::SharedStftPasses,
];

const COUNTER_NAMES: [&str; COUNTER_COUNT] = [
    "submissions",
    "batches",
    "flushes",
    "pending_chunks",
    "fft_chunks",
    "readbacks",
    "push_chunks",
    "start_transmissions",
    "input_bytes",
    "readback_bytes",
    "max_fft_chunks_per_submission",
    "shared_stft_passes",
];

static NANOS: [AtomicU64; FIELD_COUNT] = [const { AtomicU64::new(0) }; FIELD_COUNT];
static COUNTS: [AtomicU64; COUNTER_COUNT] = [const { AtomicU64::new(0) }; COUNTER_COUNT];

static ENABLED: AtomicBool = AtomicBool::new(false);
static INITIALIZED: AtomicBool = AtomicBool::new(false);

/// Whether the instrumentation is active.
pub fn enabled() -> bool {
    if !INITIALIZED.load(Ordering::Acquire) {
        let on = std::env::var_os("SDR_FM_PERF").is_some();
        ENABLED.store(on, Ordering::Relaxed);
        INITIALIZED.store(true, Ordering::Release);
    }
    ENABLED.load(Ordering::Relaxed)
}

/// Force instrumentation on or off. Must be called before timing begins.
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
    INITIALIZED.store(true, Ordering::Release);
}

/// Start a timed region. Returns `None` when instrumentation is disabled.
pub fn span() -> Option<Instant> {
    if enabled() {
        Some(Instant::now())
    } else {
        None
    }
}

/// Add an elapsed duration to `field`.
pub fn add(field: Field, start: Option<Instant>) {
    if let Some(start) = start {
        NANOS[field as usize].fetch_add(
            start.elapsed().as_nanos().min(u64::MAX as u128) as u64,
            Ordering::Relaxed,
        );
    }
}

/// RAII timer that records into `field` when dropped.
pub struct Guard {
    field: Field,
    start: Option<Instant>,
}

impl Guard {
    pub fn new(field: Field) -> Self {
        Guard {
            field,
            start: span(),
        }
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        add(self.field, self.start);
    }
}

/// Record one event of `counter`. Counters are cheap and always recorded so a
/// `--perf-off` run still reports real submission/readback cadence.
pub fn bump(counter: Counter) {
    COUNTS[counter as usize].fetch_add(1, Ordering::Relaxed);
}

/// Add `amount` to `counter`.
pub fn add_to(counter: Counter, amount: u64) {
    COUNTS[counter as usize].fetch_add(amount, Ordering::Relaxed);
}

/// Raise `counter` to `amount` if it is larger.
pub fn max_of(counter: Counter, amount: u64) {
    COUNTS[counter as usize].fetch_max(amount, Ordering::Relaxed);
}

/// Totals accumulated since the last [`reset`].
#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    pub nanos: [u64; FIELD_COUNT],
    pub counts: [u64; COUNTER_COUNT],
}

impl Snapshot {
    pub fn field_ms(&self, field: Field) -> f64 {
        self.nanos[field as usize] as f64 / 1e6
    }

    pub fn counter(&self, counter: Counter) -> u64 {
        self.counts[counter as usize]
    }
}

/// Read the current totals.
pub fn snapshot() -> Snapshot {
    let mut result = Snapshot::default();
    for (index, slot) in NANOS.iter().enumerate() {
        result.nanos[index] = slot.load(Ordering::Relaxed);
    }
    for (index, slot) in COUNTS.iter().enumerate() {
        result.counts[index] = slot.load(Ordering::Relaxed);
    }
    result
}

/// Zero the totals.
pub fn reset() {
    for slot in &NANOS {
        slot.store(0, Ordering::Relaxed);
    }
    for slot in &COUNTS {
        slot.store(0, Ordering::Relaxed);
    }
}

/// Human-readable name for a timed field.
pub fn field_name(field: Field) -> &'static str {
    FIELD_NAMES[field as usize]
}

/// Human-readable name for a counter.
pub fn counter_name(counter: Counter) -> &'static str {
    COUNTER_NAMES[counter as usize]
}

/// Number of timed fields.
pub const fn field_count() -> usize {
    FIELD_COUNT
}

/// Number of counters.
pub const fn counter_count() -> usize {
    COUNTER_COUNT
}

/// Convenience wrapper for call sites that only have a `Duration`.
pub fn add_duration(field: Field, duration: Duration) {
    if enabled() {
        NANOS[field as usize].fetch_add(
            duration.as_nanos().min(u64::MAX as u128) as u64,
            Ordering::Relaxed,
        );
    }
}
