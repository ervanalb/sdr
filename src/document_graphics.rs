use crate::{
    document::{ClipDescriptor, ClipId, Document},
    hardware::RawIqSamples,
    spectrogram_config::{
        COMPLEX_F32_BYTES, ClipMemory, F32_BYTES, QUANTILE_VALUES_PER_GROUP, SEGMENT_HEIGHT,
        TILE_POWER_BYTES, batch_grouping, clip_memory, steady_bytes_per_second, tile_bytes,
    },
    spectrogram_levels::{SpectrogramLevels, SpectrogramLevelsPipeline},
    ui::Viewport,
    waterfall_renderer::{WaterfallDrawInfo, WaterfallRenderer},
};
use egui::Rect;
#[cfg(test)]
use std::cell::Cell;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use wgpu::{Buffer, BufferUsages, Device, Queue};
use wgpu_sdr::{
    RowQuantiles, Spectrogram, SpectrogramPipelines, SpectrumAverager, TypedBufferSlice,
};

const MIN_QUANTILE: f32 = 0.1;
const MAX_QUANTILE: f32 = 0.999;
const MIN_MAX_TIME_CONSTANT: f64 = 1.;
const DB_FLOOR: f32 = -140.0;
const DB_CEILING: f32 = 0.0;
/// Maximum number of GPU batches processed for one clip in one UI frame.
const MAX_BATCHES_PER_FRAME: usize = 64;

/// Target span of audio encoded per GUI frame during a spectrogram rebuild.
///
/// This mirrors the processor's default 15 ms batch target (`0004`/`0024`):
/// one unit of rebuild work is 15 ms of audio, rounded down to whole retained
/// source chunks at the clip's sample rate and chunk size. A fixed chunk count
/// is not equivalent to 15 ms at every sample rate, which is what made the
/// old `MAX_CHUNKS_PER_FRAME = 64` budget feel chunky. See
/// [`chunks_for_target_ms`] and [`REBUILD_FRAME_BUDGET`].
pub const REBUILD_BUDGET_MS: f64 = 15.0;

/// Upper bound on the number of source chunks in one 15 ms-of-audio unit.
///
/// The unit is normally three chunks for the app's 5 ms capture chunks, but a
/// valid document may have chunks far shorter than 15 ms (ticket 0122): a
/// 2.4 MSPS document with one-sample chunks would otherwise put 36 000 chunks
/// in one unit. This restores the old `MAX_CHUNKS_PER_FRAME = 64` bound for
/// pathological chunk sizes while leaving the production 5 ms path unchanged.
const MAX_REBUILD_UNIT_CHUNKS: usize = 64;

/// Hard cap on 15 ms-of-audio units submitted by one phase in one GUI frame.
///
/// The wall-clock budget alone cannot bound GPU work (`0108`/`0118`): a fast
/// CPU can queue an arbitrary number of compute submissions in 15 ms, and the
/// in-order queue executes all of them before the window presents. Between
/// units the rebuild phase waits for the device (`gpu_caught_up`), and this
/// cap bounds the submitted span even when every unit completes immediately.
/// Four units per frame is 60 ms of audio per 15 ms tick: 3.6x realtime at
/// 60 fps, so the cap does not slow a healthy GPU below realtime.
const MAX_UNITS_PER_FRAME: usize = 4;

/// Hard cap on `ClipGraphics` allocations started per GUI frame.
///
/// Each allocation creates buffers plus three compute pipelines, so a large
/// multi-select settings edit is spread across frames (ticket 0119) in
/// addition to the deadline check.
const MAX_REBUILD_STARTS_PER_FRAME: usize = 4;

/// Wall-clock work budget for one GUI frame's rebuild effort.
///
/// Rounds of 15 ms-of-audio units repeat until this budget is spent, the
/// per-frame unit cap is reached, or the device has not caught up. The first
/// unit always runs, so an in-flight rebuild makes progress every frame even
/// on a device slower than the target. Pending rebuilds are visited
/// round-robin, so a device that only fits one unit per frame still advances
/// every in-flight rebuild within a bounded number of frames. The device wait
/// is bounded by the remaining budget, so `process` never blocks past the
/// frame budget.
pub const REBUILD_FRAME_BUDGET: Duration = Duration::from_millis(15);

/// Fraction of the frame budget the rebuild phase may use while live clips
/// are waiting for growth rows (ticket 0120).
///
/// Rebuilds get three quarters so a settings change still beats realtime;
/// growth gets the remaining quarter *plus* one guaranteed unit per frame, so
/// a recording clip's waterfall never freezes for the length of a rebuild.
const REBUILD_BUDGET_SHARE_NUM: u32 = 3;
const REBUILD_BUDGET_SHARE_DEN: u32 = 4;

/// Number of times spectrogram work has been requested. The GUI increments
/// this every frame; the core tick must never do so. Tests use it to prove
/// headless idling performs no spectrogram computation.
pub static SPECTROGRAM_PROCESS_CALLS: AtomicU64 = AtomicU64::new(0);

/// Whether a clip's descriptor change invalidates its rendered tiles. A
/// spectrogram setting change must rebuild from the retained chunks so no tile
/// encoded with the old FFT size or averaging count survives.
fn descriptor_requires_rebuild(previous: &ClipDescriptor, current: &ClipDescriptor) -> bool {
    previous.sample_rate != current.sample_rate
        || previous.chunk_size != current.chunk_size
        || previous.fft_size != current.fft_size
        || previous.averaging_count != current.averaging_count
}

/// Whether two descriptors lay out a rebuild identically. Name and frequency
/// are display-only and can be copied onto an in-flight rebuild; anything that
/// affects row timing, chunk feeding, or the encoded tile shape must re-anchor
/// it.
fn rebuild_layout_matches(previous: &ClipDescriptor, current: &ClipDescriptor) -> bool {
    previous.sample_rate == current.sample_rate
        && previous.chunk_size == current.chunk_size
        && previous.reference_time == current.reference_time
        && previous.fft_size == current.fft_size
        && previous.averaging_count == current.averaging_count
}

/// Number of retained chunks a frame may encode, bounded by the remaining work
/// and the per-frame budget. Pure so the scheduling decision is testable
/// without a GPU.
fn chunks_this_frame(processed: isize, target: isize, budget: usize) -> usize {
    let remaining = target.saturating_sub(processed).max(0) as usize;
    remaining.min(budget)
}

/// Retained source chunks whose audio span is closest to, and no longer than,
/// `target_ms` at the clip's sample rate and chunk size.
///
/// This is the spectrogram analogue of the processor's 15 ms batch target: one
/// unit is 15 ms of audio rather than a fixed number of chunks, so the work per
/// frame scales with sample rate and chunk size exactly as processor batches
/// do. Rounding is downward so a unit never exceeds the target; a chunk whose
/// own period is longer than the target still forms one unit so progress is
/// always possible. The unit is capped at [`MAX_REBUILD_UNIT_CHUNKS`] so a
/// document with tiny chunks cannot schedule an unbounded round 0 (ticket
/// 0122). Normal 5 ms capture chunks still produce three chunks per unit.
fn chunks_for_target_ms(sample_rate: f64, chunk_size: usize, target_ms: f64) -> usize {
    if chunk_size == 0
        || !sample_rate.is_finite()
        || sample_rate <= 0.0
        || !target_ms.is_finite()
        || target_ms <= 0.0
    {
        return 1;
    }
    let chunks = (target_ms / 1_000.0 * sample_rate / chunk_size as f64).floor();
    (chunks as usize).clamp(1, MAX_REBUILD_UNIT_CHUNKS)
}

/// Deadline for the rebuild phase of a frame.
///
/// When live clips also need growth rows, rebuilds yield the last quarter of
/// the frame (ticket 0120). The growth phase still uses the full frame
/// deadline, so a pending rebuild cannot consume the whole tick.
fn rebuild_phase_deadline(start: Instant, frame_budget: Duration, growth_pending: bool) -> Instant {
    if growth_pending {
        start + frame_budget * REBUILD_BUDGET_SHARE_NUM / REBUILD_BUDGET_SHARE_DEN
    } else {
        start + frame_budget
    }
}

/// Wait for one unit's own submission to finish, but never past `deadline`.
///
/// This is what makes the frame budget GPU-observable (ticket 0118): after
/// each 15 ms-of-audio unit the rebuild phase waits for the device before
/// submitting the next one, so a fast CPU cannot queue an unbounded backlog
/// that the in-order queue executes ahead of the render pass. A timeout is a
/// normal slower-than-realtime outcome, not an error: the caller stops
/// submitting and resumes on the next frame. The wait is always bounded by
/// the remaining frame budget; production never waits indefinitely.
///
/// The wait targets the unit's own [`wgpu::SubmissionIndex`] (ticket 0123).
/// The queue is shared with the analysis worker and eframe, so waiting for
/// "whatever is newest" would include work other threads submitted after this
/// unit. In-order execution still means earlier submissions complete first;
/// the targeted wait only stops the wait from extending to later, unrelated
/// work. `None` means the unit submitted nothing new, so there is nothing to
/// wait for.
fn gpu_caught_up(
    device: &Device,
    deadline: Instant,
    submission_index: Option<wgpu::SubmissionIndex>,
) -> bool {
    let Some(submission_index) = submission_index else {
        return true;
    };
    let timeout = deadline.saturating_duration_since(Instant::now());
    if timeout.is_zero() {
        return false;
    }
    match device.poll(wgpu::PollType::Wait {
        submission_index: Some(submission_index),
        timeout: Some(timeout),
    }) {
        Ok(_) => true,
        Err(error) => {
            log::debug!("spectrogram frame device wait ended early: {error}");
            false
        }
    }
}

/// Display-row index corresponding to `start_index`, so a rebuilt clip keeps
/// its original time range even after older chunks have expired.
fn initial_row(descriptor: &ClipDescriptor, start_index: isize) -> u64 {
    if start_index <= 0 {
        return 0;
    }
    let hop = descriptor.fft_size.max(1) as f64 / 2.0;
    let row_period = descriptor.averaging_count.max(1) as f64 * hop / descriptor.sample_rate;
    if !(row_period > 0.0) {
        return 0;
    }
    let elapsed = descriptor.time(start_index as f64) - descriptor.reference_time;
    (elapsed / row_period).floor().max(0.0) as u64
}

/// Per-clip rebuild progress: retained source chunks encoded versus total.
///
/// A rebuild regenerates a clip's graphics *in place*: the previous tile set is
/// released when the rebuild starts and the replacement grows in
/// [`DocumentGraphics::clips`] as rows are encoded. There is only ever one
/// tile set, so the peak allocation never includes a duplicate spectrogram.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RebuildProgress {
    pub clip_id: ClipId,
    pub processed: u64,
    pub total: u64,
}

impl RebuildProgress {
    /// Whole-number completion percentage. An empty rebuild is complete.
    pub fn percent(&self) -> u8 {
        if self.total == 0 {
            100
        } else {
            ((self.processed.min(self.total) * 100) / self.total) as u8
        }
    }
}

/// Overall progress across every in-flight rebuild, weighted by chunk count so
/// a multi-clip selection reports a meaningful percentage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RebuildSummary {
    pub clips: usize,
    pub processed: u64,
    pub total: u64,
}

impl RebuildSummary {
    pub fn is_active(&self) -> bool {
        self.clips > 0
    }

    /// Whole-number completion percentage. Zero work reports 100.
    pub fn percent(&self) -> u8 {
        if self.total == 0 {
            100
        } else {
            ((self.processed.min(self.total) * 100) / self.total) as u8
        }
    }
}

/// A rebuild or new-clip graphics allocation waiting for frame budget.
///
/// Starting a rebuild allocates buffers and three compute pipelines, so a
/// multi-clip settings change is spread across frames instead of blocking one
/// tick (ticket 0119). The old tiles stay visible until the job starts.
#[derive(Clone, Debug)]
struct PendingStart {
    descriptor: ClipDescriptor,
    start_index: isize,
    /// Added clip (allocate graphics) versus in-place rebuild of an existing
    /// clip (release the old tiles, then allocate).
    new_clip: bool,
}

pub struct DocumentGraphics {
    pub clips: BTreeMap<ClipId, ClipGraphics>,
    /// Clips whose graphics is being regenerated in place. The partial graphics
    /// already lives in `clips`, so the old tile set is released when the
    /// rebuild starts and there is never a second copy.
    pending: BTreeSet<ClipId>,
    /// Rebuilds/new clips whose graphics allocation has not started yet,
    /// because earlier starts used this frame's budget. Keyed by clip for
    /// deterministic order and cheap supersession when settings change again.
    deferred_starts: BTreeMap<ClipId, PendingStart>,
    /// Round-robin position for live-growth clips, so one long clip cannot
    /// consume every unit when the growth phase is capped (ticket 0120).
    growth_cursor: usize,
    /// Round-robin position for in-flight rebuilds, so a device that times
    /// out after one unit advances every pending clip in turn instead of only
    /// the lowest id (ticket 0126).
    pending_cursor: usize,
    /// Device pipelines shared by every clip and reused across rebuilds
    /// (ticket 0125).
    pipelines: Arc<PipelineCache>,
    pub prev_document: Document,
    pub selected: BTreeSet<ClipId>,
    pub hovered: BTreeSet<ClipId>,
    pub draw_order: Vec<ClipId>,
    /// Number of clip graphics rebuilt from scratch by `process`. Expiry and
    /// normal clip growth must not increment it; tests assert that.
    pub rebuilds: u64,
    /// Last GPU/compute error reported while encoding a spectrogram. The
    /// previous valid tiles stay visible when set.
    pub last_error: Option<String>,
}

impl DocumentGraphics {
    pub fn new() -> Self {
        DocumentGraphics {
            clips: BTreeMap::new(),
            pending: BTreeSet::new(),
            deferred_starts: BTreeMap::new(),
            growth_cursor: 0,
            pending_cursor: 0,
            pipelines: Arc::new(PipelineCache::default()),
            prev_document: Document::new(),
            selected: BTreeSet::new(),
            hovered: BTreeSet::new(),
            draw_order: Vec::new(),
            rebuilds: 0,
            last_error: None,
        }
    }

    pub fn process(
        &mut self,
        device: &Device,
        queue: &Queue,
        document: &Document,
        active_clips: &BTreeSet<ClipId>,
    ) {
        self.process_with_budget(device, queue, document, active_clips, REBUILD_FRAME_BUDGET);
    }

    /// [`process`] with an explicit wall-clock work budget.
    ///
    /// Production passes [`REBUILD_FRAME_BUDGET`]. Tests pass
    /// [`Duration::ZERO`] to make a frame encode exactly one 15 ms-of-audio
    /// unit of rebuild work (and, while a rebuild is pending, one unit of
    /// growth), keeping the scheduling assertions deterministic.
    fn process_with_budget(
        &mut self,
        device: &Device,
        queue: &Queue,
        document: &Document,
        _active_clips: &BTreeSet<ClipId>,
        frame_budget: Duration,
    ) {
        SPECTROGRAM_PROCESS_CALLS.fetch_add(1, Ordering::Relaxed);
        let start = Instant::now();
        let deadline = start + frame_budget;

        // Remove clip graphics and any in-flight rebuild for deleted clips.
        for (clip_id, _prev_clip) in self.prev_document.removed_clips(document) {
            self.clips.remove(&clip_id);
            self.pending.remove(&clip_id);
            self.deferred_starts.remove(&clip_id);
            self.draw_order.retain(|&i| i != clip_id);
            self.hovered.remove(&clip_id);
        }

        // A meaningful settings change releases the old tiles and starts a
        // fresh graphics that regenerates in place. A trivial change updates
        // the descriptor only.
        //
        // The modified list is collected first because starting a rebuild takes
        // `&mut self` while the iterator borrows `prev_document`.
        let changed: Vec<(ClipId, bool, ClipDescriptor, isize)> = self
            .prev_document
            .modified_clips(document)
            .map(|(clip_id, prev_clip, new_clip)| {
                (
                    clip_id,
                    descriptor_requires_rebuild(&prev_clip.descriptor, &new_clip.descriptor)
                        || !new_clip.chunks.is_continuation_of(&prev_clip.chunks),
                    new_clip.descriptor.clone(),
                    new_clip.chunks.start_index(),
                )
            })
            .collect();
        for (clip_id, needs_rebuild, descriptor, start_index) in changed {
            if needs_rebuild {
                // Defer the allocation: the setup pass below starts as many
                // jobs as fit the frame budget (ticket 0119). A newer change
                // for the same clip supersedes the queued job.
                let new_clip = !self.clips.contains_key(&clip_id);
                self.deferred_starts.insert(
                    clip_id,
                    PendingStart {
                        descriptor,
                        start_index,
                        new_clip,
                    },
                );
            } else if let Some(job) = self.deferred_starts.get_mut(&clip_id) {
                // Display-only change to a clip whose setup is still queued.
                job.descriptor = descriptor;
            } else if !self.pending.contains(&clip_id) {
                // Display-only change to the published graphics. An in-flight
                // rebuild must keep its layout until the restart check in
                // `encode_rebuilds` has compared it against the clip.
                if let Some(clip_graphics) = self.clips.get_mut(&clip_id) {
                    clip_graphics.descriptor = descriptor;
                }
            }
        }

        // New clips are allocated by the deferred setup pass as well, so a
        // burst of added clips cannot block one tick. Their rows appear as the
        // bounded work below encodes them.
        for (clip_id, new_clip) in self.prev_document.added_clips(document) {
            self.deferred_starts.insert(
                clip_id,
                PendingStart {
                    descriptor: new_clip.descriptor.clone(),
                    start_index: new_clip.chunks.start_index(),
                    new_clip: true,
                },
            );
        }

        self.prev_document = document.clone();

        // Rebuilds get first claim on the frame budget so a settings change
        // cannot starve behind a live recording's appended chunks. When live
        // clips are waiting for growth rows, the rebuild phase yields the tail
        // of the frame to them (ticket 0120).
        let growth_pending = self.growth_pending(document);
        let rebuild_deadline = rebuild_phase_deadline(start, frame_budget, growth_pending);
        self.start_deferred(device, document, rebuild_deadline);
        self.encode_rebuilds(device, queue, document, rebuild_deadline);
        self.encode_growth(device, queue, document, deadline, growth_pending);
    }

    /// Whether any published clip has retained chunks not yet encoded.
    ///
    /// Used to decide whether the rebuild phase must yield part of the frame
    /// to live growth. Clips whose setup is still queued are counted as
    /// pending growth only after they start.
    fn growth_pending(&self, document: &Document) -> bool {
        self.clips.iter().any(|(clip_id, graphics)| {
            !self.pending.contains(clip_id)
                && !self.deferred_starts.contains_key(clip_id)
                && document
                    .clips
                    .get(clip_id)
                    .is_some_and(|clip| graphics.end_index < clip.chunks.end_index())
        })
    }

    /// Start queued rebuilds and new clips until the frame budget is spent.
    ///
    /// One setup always starts so progress advances every frame; subsequent
    /// setups stop at the deadline or the per-frame start cap. Each setup
    /// allocates a `ClipGraphics` (buffers plus three compute pipelines), so
    /// this is the part of a multi-clip settings change that must not run
    /// unbudgeted (ticket 0119).
    fn start_deferred(&mut self, device: &Device, document: &Document, deadline: Instant) {
        let mut started = 0usize;
        loop {
            if started > 0
                && (Instant::now() >= deadline || started >= MAX_REBUILD_STARTS_PER_FRAME)
            {
                break;
            }
            let Some(clip_id) = self.deferred_starts.keys().next().copied() else {
                break;
            };
            let job = self
                .deferred_starts
                .remove(&clip_id)
                .expect("key taken from the same map");
            if !document.clips.contains_key(&clip_id) {
                // Deleted while queued; the deletion pass normally removes
                // these, but never allocate graphics for a missing clip.
                continue;
            }
            if job.new_clip {
                self.clips.insert(
                    clip_id,
                    ClipGraphics::new(
                        device,
                        Arc::clone(&self.pipelines),
                        job.descriptor,
                        job.start_index,
                    ),
                );
                self.draw_order.push(clip_id);
            } else {
                self.rebuilds += 1;
                self.start_rebuild(device, clip_id, job.descriptor, job.start_index);
            }
            started += 1;
        }
    }

    /// Replace a clip's graphics with a fresh one and mark it for in-place
    /// regeneration.
    ///
    /// The old graphics is removed *before* the replacement is allocated, so
    /// the previous tile set is released first and the rebuild never holds two
    /// complete copies. The renderer sees the replacement immediately: blank
    /// at first, then progressively filled as rows are encoded.
    fn start_rebuild(
        &mut self,
        device: &Device,
        clip_id: ClipId,
        descriptor: ClipDescriptor,
        start_index: isize,
    ) {
        self.clips.remove(&clip_id);
        self.clips.insert(
            clip_id,
            ClipGraphics::new(device, Arc::clone(&self.pipelines), descriptor, start_index),
        );
        self.pending.insert(clip_id);
    }

    /// Advance in-flight rebuilds by 15 ms-of-audio units until the frame
    /// budget is spent.
    ///
    /// The first unit always runs so every frame makes progress even on a
    /// device slower than the target. Before that unit, pending clips are
    /// rotated by [`Self::pending_cursor`] (ticket 0126): a device that times
    /// out after one unit gives each pending rebuild its turn across frames
    /// instead of advancing only the lowest id. After the first unit, a unit
    /// is submitted only while the deadline has not passed, the per-frame
    /// unit cap has not been reached, and the device has caught up with the
    /// previously submitted work. Waiting for the device between units is what
    /// bounds the frame's GPU work (ticket 0118); the wait itself is bounded
    /// by the deadline.
    fn encode_rebuilds(
        &mut self,
        device: &Device,
        queue: &Queue,
        document: &Document,
        deadline: Instant,
    ) {
        if self.pending.is_empty() {
            return;
        }
        let mut units_submitted = 0usize;
        let mut stop = false;
        loop {
            let pending_ids: Vec<ClipId> = self.pending.iter().copied().collect();
            if pending_ids.is_empty() {
                break;
            }
            let pending_count = pending_ids.len();
            // Start each round after the clip that advanced last, so a device
            // that only fits one unit per frame still visits every pending
            // rebuild (ticket 0126).
            let first = self.pending_cursor % pending_count;

            let mut worked = false;
            let mut completed = Vec::new();
            let mut abandoned = Vec::new();
            for offset in 0..pending_count {
                let clip_id = pending_ids[(first + offset) % pending_count];
                // The first unit always runs so the round-robin clip advances
                // at least once per frame. Later units respect the deadline
                // and the GPU-observable cap (tickets 0118, 0119).
                if units_submitted > 0
                    && (Instant::now() >= deadline || units_submitted >= MAX_UNITS_PER_FRAME)
                {
                    stop = true;
                    break;
                }
                if self.deferred_starts.contains_key(&clip_id) {
                    // A newer settings change is queued; the old tiles stay
                    // until its setup starts (the deferred marker is removed
                    // first, so no double allocation).
                    continue;
                }
                let Some(clip) = document.clips.get(&clip_id) else {
                    abandoned.push(clip_id);
                    continue;
                };
                if !self.clips.contains_key(&clip_id) {
                    abandoned.push(clip_id);
                    continue;
                }

                // Expiry, a content replacement, or a descriptor change while
                // the job was queued makes the captured layout/start stale.
                // Restart from the current clip rather than encoding expired
                // chunks (which no longer exist in the deque).
                let restart = {
                    let graphics = self.clips.get(&clip_id).expect("checked above");
                    !rebuild_layout_matches(&graphics.descriptor, &clip.descriptor)
                        || graphics.start_index != clip.chunks.start_index()
                        || graphics.end_index > clip.chunks.end_index()
                };
                if restart {
                    self.clips.remove(&clip_id);
                    self.clips.insert(
                        clip_id,
                        ClipGraphics::new(
                            device,
                            Arc::clone(&self.pipelines),
                            clip.descriptor.clone(),
                            clip.chunks.start_index(),
                        ),
                    );
                }

                // One unit is 15 ms of audio, rounded down to whole retained
                // chunks and capped for pathological chunk sizes.
                let unit = chunks_for_target_ms(
                    clip.descriptor.sample_rate,
                    clip.descriptor.chunk_size,
                    REBUILD_BUDGET_MS,
                );
                let target_end = clip.chunks.end_index();
                let graphics = self.clips.get_mut(&clip_id).expect("checked above");
                // The layout matches the clip (restarted above if it did not),
                // so display-only fields are safe to copy.
                graphics.descriptor = clip.descriptor.clone();

                let mut take = chunks_this_frame(graphics.end_index, target_end, unit);
                let mut processed_any = false;
                let mut failed = false;
                let mut submission = None;
                while take > 0 {
                    let index = graphics.end_index;
                    let Some(chunk) = clip.chunks.get(index) else {
                        break;
                    };
                    if let Some(index) = graphics.process(device, queue, chunk.as_ref()) {
                        submission = Some(index);
                    }
                    processed_any = true;
                    take -= 1;
                    if let Some(error) = graphics.error.take() {
                        self.last_error = Some(error);
                        failed = true;
                        break;
                    }
                }
                if processed_any {
                    worked = true;
                    units_submitted += 1;
                    // The next frame starts with the next pending clip.
                    self.pending_cursor = (first + offset + 1) % pending_count;
                    // Do not queue another unit until this one has executed.
                    if !gpu_caught_up(device, deadline, submission) {
                        stop = true;
                        break;
                    }
                }

                if failed {
                    // The partial tiles stay visible and the job stops so it
                    // does not retry every frame.
                    abandoned.push(clip_id);
                } else if graphics.end_index >= target_end {
                    completed.push(clip_id);
                }
            }

            for clip_id in completed {
                self.pending.remove(&clip_id);
            }
            for clip_id in abandoned {
                self.pending.remove(&clip_id);
            }
            if stop || !worked {
                break;
            }
        }
    }

    /// Encode live growth and newly added clips with whatever remains of the
    /// frame budget, in 15 ms-of-audio units.
    ///
    /// When a rebuild is in flight, one growth unit is guaranteed per frame so
    /// a recording clip's waterfall never freezes for the length of the
    /// rebuild, and the rebuild phase gives up the tail of the frame (ticket
    /// 0120). Growth clips are visited round-robin so the per-frame unit cap
    /// cannot starve clips later in the map.
    fn encode_growth(
        &mut self,
        device: &Device,
        queue: &Queue,
        document: &Document,
        deadline: Instant,
        guarantee_unit: bool,
    ) {
        if !self.growth_pending(document) {
            return;
        }
        let growth: Vec<ClipId> = self
            .clips
            .keys()
            .copied()
            .filter(|clip_id| {
                !self.pending.contains(clip_id) && !self.deferred_starts.contains_key(clip_id)
            })
            .collect();
        if growth.is_empty() {
            return;
        }

        let mut index = self.growth_cursor % growth.len();
        let mut units_submitted = 0usize;
        loop {
            // Only the guaranteed first unit may ignore an already-spent
            // deadline; everything after it is normal bounded work.
            let guaranteed = guarantee_unit && units_submitted == 0;
            if !guaranteed && Instant::now() >= deadline {
                break;
            }
            if units_submitted >= MAX_UNITS_PER_FRAME {
                break;
            }

            let mut processed_any = false;
            let mut submission = None;
            for _ in 0..growth.len() {
                let clip_id = growth[index];
                index = (index + 1) % growth.len();
                let Some(clip) = document.clips.get(&clip_id) else {
                    continue;
                };
                let Some(graphics) = self.clips.get_mut(&clip_id) else {
                    continue;
                };
                let unit = chunks_for_target_ms(
                    clip.descriptor.sample_rate,
                    clip.descriptor.chunk_size,
                    REBUILD_BUDGET_MS,
                );
                let target_end = clip.chunks.end_index();
                let mut take = chunks_this_frame(graphics.end_index, target_end, unit);
                if take == 0 {
                    continue;
                }
                let mut failed = false;
                while take > 0 {
                    let chunk_index = graphics.end_index;
                    let Some(chunk) = clip.chunks.get(chunk_index) else {
                        break;
                    };
                    if let Some(index) = graphics.process(device, queue, chunk.as_ref()) {
                        submission = Some(index);
                    }
                    take -= 1;
                    if let Some(error) = graphics.error.take() {
                        self.last_error = Some(error);
                        failed = true;
                        break;
                    }
                }
                if failed {
                    continue;
                }
                processed_any = true;
                units_submitted += 1;
                break;
            }
            if !processed_any {
                break;
            }
            // Wait for this unit's own submission; later, unrelated work
            // submitted to the shared queue must not extend the wait.
            if !gpu_caught_up(device, deadline, submission) {
                break;
            }
        }
        self.growth_cursor = index;
    }

    /// Per-clip progress for every rebuild currently in flight.
    pub fn rebuild_progress(&self) -> Vec<RebuildProgress> {
        self.pending
            .iter()
            .filter_map(|clip_id| {
                let clip = self.prev_document.clips.get(clip_id)?;
                // The partial graphics lives in `clips`; the marker only says
                // that it is still being regenerated.
                let graphics = self.clips.get(clip_id)?;
                let start = graphics.start_index;
                let end = clip.chunks.end_index();
                let total = end.saturating_sub(start).max(0) as u64;
                let processed = graphics
                    .end_index
                    .saturating_sub(start)
                    .clamp(0, total as isize) as u64;
                Some(RebuildProgress {
                    clip_id: *clip_id,
                    processed,
                    total,
                })
            })
            .collect()
    }

    /// Chunk-weighted overall progress across every in-flight rebuild.
    pub fn rebuild_summary(&self) -> RebuildSummary {
        let progress = self.rebuild_progress();
        let mut summary = RebuildSummary {
            clips: progress.len(),
            ..Default::default()
        };
        for clip in progress {
            summary.processed = summary.processed.saturating_add(clip.processed);
            summary.total = summary.total.saturating_add(clip.total);
        }
        summary
    }

    pub fn bring_to_top(&mut self, clip_id: ClipId) {
        if let Some(pos) = self.draw_order.iter().position(|id| *id == clip_id) {
            // Remove the clip from its current position
            self.draw_order.remove(pos);
            // Add it to the end of list (visually, on top)
            self.draw_order.push(clip_id);
        }
    }

    // Call this after calling .expire() on the document, and before `process`
    // on the same frame. It updates the tracking so the advanced chunk start
    // index is not mistaken for a discontinuity, which would rebuild every
    // retained tile.
    pub fn process_expiry(&mut self, document: &Document, _retain_time: f64) {
        // Nothing has changed since the last published document, so any start
        // index updates were already forwarded and there are no tiles to drop.
        if self.prev_document.clips_are_identical(document) {
            return;
        }
        // Remove clip graphics and pending rebuilds for deleted clips.
        for (clip_id, _prev_clip) in self.prev_document.removed_clips(document) {
            self.clips.remove(&clip_id);
            self.pending.remove(&clip_id);
            self.deferred_starts.remove(&clip_id);
            self.draw_order.retain(|&i| i != clip_id);
            self.hovered.remove(&clip_id);
        }

        // Drop tiles that are entirely before the clip's new start time.
        for (clip_id, clip) in self.clips.iter_mut() {
            let Some(new_clip) = document.clips.get(clip_id) else {
                continue;
            };
            let new_start_index = new_clip.chunks.start_index();
            let new_start_time = clip.descriptor.time(new_start_index as f64);
            while let Some(segment) = clip.segments.front() {
                let end_time = clip.row_time(segment.first_row + segment.valid_rows as u64);
                if end_time <= new_start_time {
                    let removed = clip.segments.pop_front().unwrap();
                    clip.next_row = clip
                        .next_row
                        .max(removed.first_row + removed.valid_rows as u64);
                } else {
                    break;
                }
            }
            clip.start_index = new_start_index;
            clip.end_index = clip.end_index.max(new_start_index);
        }

        // Sync the previous document for the clips that already had graphics,
        // but leave clips added since the last `process` (for example a
        // recording that started on this tick) out of it so `process` still
        // creates their graphics instead of silently skipping them.
        let mut synced = document.clone();
        for (clip_id, _) in self.prev_document.added_clips(document) {
            synced.clips.remove(&clip_id);
        }
        self.prev_document = synced;
    }

    /// Memory counted for every clip's spectrogram, plus the current
    /// steady-state retained-row rate.
    ///
    /// Iterating the clip map and summing precomputed sizes is allocation-free.
    pub fn document_memory_usage(&self) -> (ClipMemory, u64) {
        let mut memory = ClipMemory::default();
        let mut bytes_per_second = 0u64;
        for clip in self.clips.values() {
            memory = memory.saturating_add(clip.memory_usage());
            bytes_per_second = bytes_per_second.saturating_add(clip.steady_bytes_per_second());
        }
        // An in-flight rebuild regenerates the clip's graphics in place, so it
        // owns no separate tile set. Counting `clips` is the actual allocation:
        // the old tiles are released when the rebuild starts and the partial
        // replacement is counted as it grows.
        (memory, bytes_per_second)
    }

    /// Memory counted for the current selection, plus its steady-state rate.
    pub fn selection_memory_usage(&self) -> (ClipMemory, u64) {
        let mut memory = ClipMemory::default();
        let mut bytes_per_second = 0u64;
        for clip_id in &self.selected {
            if let Some(clip) = self.clips.get(clip_id) {
                memory = memory.saturating_add(clip.memory_usage());
                bytes_per_second = bytes_per_second.saturating_add(clip.steady_bytes_per_second());
            }
        }
        (memory, bytes_per_second)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum SampleFormat {
    I8,
    F32,
}

impl SampleFormat {
    fn bytes_per_sample(self) -> usize {
        match self {
            SampleFormat::I8 => 2,
            SampleFormat::F32 => 8,
        }
    }
}

/// Device pipelines shared by every clip rendered with the same parameters.
///
/// Building a processor compiles its shader. A clip that changes spectrogram
/// settings would otherwise recompile every pipeline on the GUI tick, and
/// changing the settings back would compile them again (ticket 0125). The
/// cache is per device and keyed by the parameters baked into each shader;
/// per-clip buffers (waterfall segments, overlap state, level state) stay in
/// [`ClipGraphics`], so sharing pipelines never shares stream state.
#[derive(Debug, Default)]
struct PipelineCache {
    averagers: RefCell<HashMap<usize, SpectrumAverager>>,
    quantiles: RefCell<Option<RowQuantiles>>,
    levels: RefCell<HashMap<u32, Arc<SpectrogramLevelsPipeline>>>,
    spectrograms_i8: RefCell<HashMap<usize, Arc<SpectrogramPipelines<i8>>>>,
    spectrograms_f32: RefCell<HashMap<usize, Arc<SpectrogramPipelines<f32>>>>,
    /// Number of pipeline objects actually built. Tests use it to prove that a
    /// repeated settings change reuses the cache instead of recompiling.
    #[cfg(test)]
    built: Cell<usize>,
}

impl PipelineCache {
    fn averager(&self, device: &Device, group_size: usize) -> SpectrumAverager {
        let mut averagers = self.averagers.borrow_mut();
        if let Some(averager) = averagers.get(&group_size) {
            return averager.clone();
        }
        #[cfg(test)]
        self.built.set(self.built.get() + 1);
        let averager =
            SpectrumAverager::new(device, group_size).expect("Could not create spectrum averager");
        averagers.insert(group_size, averager.clone());
        averager
    }

    fn quantiles(&self, device: &Device) -> RowQuantiles {
        let mut quantiles = self.quantiles.borrow_mut();
        if let Some(quantiles) = quantiles.as_ref() {
            return quantiles.clone();
        }
        #[cfg(test)]
        self.built.set(self.built.get() + 1);
        let created = RowQuantiles::new(device, MIN_QUANTILE, MAX_QUANTILE, DB_FLOOR, DB_CEILING)
            .expect("Could not create row quantiles processor");
        *quantiles = Some(created.clone());
        created
    }

    fn levels(&self, device: &Device, alpha: f32) -> Arc<SpectrogramLevelsPipeline> {
        let key = alpha.to_bits();
        let mut levels = self.levels.borrow_mut();
        if let Some(pipeline) = levels.get(&key) {
            return Arc::clone(pipeline);
        }
        #[cfg(test)]
        self.built.set(self.built.get() + 1);
        let pipeline = Arc::new(SpectrogramLevelsPipeline::new(
            device, alpha, DB_FLOOR, DB_CEILING,
        ));
        levels.insert(key, Arc::clone(&pipeline));
        pipeline
    }

    fn spectrogram_i8(&self, device: &Device, chunk_size: usize) -> Arc<SpectrogramPipelines<i8>> {
        let mut pipelines = self.spectrograms_i8.borrow_mut();
        if let Some(shared) = pipelines.get(&chunk_size) {
            return Arc::clone(shared);
        }
        #[cfg(test)]
        self.built.set(self.built.get() + 1);
        let shared = Arc::new(
            Spectrogram::<i8>::pipelines(device, chunk_size)
                .expect("Could not create i8 spectrogram pipelines"),
        );
        pipelines.insert(chunk_size, Arc::clone(&shared));
        shared
    }

    fn spectrogram_f32(
        &self,
        device: &Device,
        chunk_size: usize,
    ) -> Arc<SpectrogramPipelines<f32>> {
        let mut pipelines = self.spectrograms_f32.borrow_mut();
        if let Some(shared) = pipelines.get(&chunk_size) {
            return Arc::clone(shared);
        }
        #[cfg(test)]
        self.built.set(self.built.get() + 1);
        let shared = Arc::new(
            Spectrogram::<f32>::pipelines(device, chunk_size)
                .expect("Could not create f32 spectrogram pipelines"),
        );
        pipelines.insert(chunk_size, Arc::clone(&shared));
        shared
    }
}

enum SpectrogramKind {
    I8(Spectrogram<i8>),
    F32(Spectrogram<f32>),
}

impl SpectrogramKind {
    fn new(
        device: &Device,
        pipelines: &PipelineCache,
        chunk_size: usize,
        format: SampleFormat,
    ) -> wgpu_sdr::Result<SpectrogramKind> {
        Ok(match format {
            SampleFormat::I8 => SpectrogramKind::I8(Spectrogram::<i8>::with_pipelines(
                device,
                chunk_size,
                &pipelines.spectrogram_i8(device, chunk_size),
            )?),
            SampleFormat::F32 => SpectrogramKind::F32(Spectrogram::<f32>::with_pipelines(
                device,
                chunk_size,
                &pipelines.spectrogram_f32(device, chunk_size),
            )?),
        })
    }

    fn scratch_size(&self, chunks: u64) -> u64 {
        match self {
            SpectrogramKind::I8(processor) => processor.scratch_size(chunks),
            SpectrogramKind::F32(processor) => processor.scratch_size(chunks),
        }
    }

    /// Bytes owned by the processor's window, twiddle, and overlap buffers.
    fn internal_buffer_bytes(&self) -> u64 {
        match self {
            SpectrogramKind::I8(processor) => processor.internal_buffer_bytes(),
            SpectrogramKind::F32(processor) => processor.internal_buffer_bytes(),
        }
    }

    fn encode(
        &mut self,
        device: &Device,
        chunk_size: u64,
        input: &Buffer,
        chunks: u64,
        output: &Buffer,
        scratch: [wgpu::BufferSlice<'_>; 2],
        encoder: &mut wgpu::CommandEncoder,
    ) -> wgpu_sdr::Result<()> {
        let frames = 2 * chunks;
        let output_bytes = frames * chunk_size * F32_BYTES;
        match self {
            SpectrogramKind::I8(processor) => processor.encode(
                device,
                TypedBufferSlice::new(
                    input.slice(0..chunks * processor.chunk_bytes()),
                    [chunks, chunk_size, 1],
                )?,
                TypedBufferSlice::new(output.slice(0..output_bytes), [frames, chunk_size, 1])?,
                scratch,
                encoder,
            ),
            SpectrogramKind::F32(processor) => processor.encode(
                device,
                TypedBufferSlice::new(
                    input.slice(0..chunks * processor.chunk_bytes()),
                    [chunks, chunk_size, 1],
                )?,
                TypedBufferSlice::new(output.slice(0..output_bytes), [frames, chunk_size, 1])?,
                scratch,
                encoder,
            ),
        }
    }
}

pub struct ClipGraphics {
    pub descriptor: ClipDescriptor,
    pub start_index: isize,
    pub end_index: isize,
    fft_size: usize,
    batch_fft_chunks: usize,
    spectra_per_batch: usize,
    groups_per_batch: usize,
    row_period: f64,
    spectrogram: Option<SpectrogramKind>,
    format: Option<SampleFormat>,
    input_buffer: Buffer,
    spectrum_output: Buffer,
    scratch: [Buffer; 2],
    averaged: Buffer,
    quantiles_output: Buffer,
    /// Device pipelines shared with every other clip at the same parameters.
    pipelines: Arc<PipelineCache>,
    averager: SpectrumAverager,
    quantiles: RowQuantiles,
    levels: SpectrogramLevels,
    raw: Vec<u8>,
    segments: VecDeque<Segment>,
    next_row: u64,
    /// First compute error seen by this graphics. The owner drains it to
    /// surface the failure; the already-published tiles remain valid.
    error: Option<String>,
}

#[derive(Clone)]
struct Segment {
    buffer: Buffer,
    first_row: u64,
    valid_rows: u32,
}

impl Segment {
    fn new(device: &Device, first_row: u64, fft_size: usize) -> Segment {
        Segment {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Waterfall Segment Buffer"),
                size: tile_bytes(fft_size),
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            first_row,
            valid_rows: 0,
        }
    }
}

fn storage_buffer(device: &Device, label: &str, size: u64) -> Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(4),
        usage: BufferUsages::STORAGE,
        mapped_at_creation: false,
    })
}

impl ClipGraphics {
    fn new(
        device: &Device,
        pipelines: Arc<PipelineCache>,
        descriptor: ClipDescriptor,
        start_index: isize,
    ) -> ClipGraphics {
        let fft_size = descriptor.fft_size;
        assert!(
            tile_bytes(fft_size) <= device.limits().max_storage_buffer_binding_size,
            "waterfall tile ({} bytes for FFT size {}) exceeds the device's \
             max storage buffer binding size ({} bytes)",
            tile_bytes(fft_size),
            fft_size,
            device.limits().max_storage_buffer_binding_size,
        );

        // One display row every `averaging_count` STFT spectra.
        let hop = fft_size as f64 / 2.0;
        let frames_per_row = descriptor.averaging_count.max(1);
        let (batch_fft_chunks, spectra_per_batch, groups_per_batch) =
            batch_grouping(frames_per_row);
        debug_assert_eq!(spectra_per_batch % frames_per_row, 0);
        debug_assert!(groups_per_batch >= 1);

        let row_period = frames_per_row as f64 * hop / descriptor.sample_rate;
        let next_row = initial_row(&descriptor, start_index);
        let min_max_alpha = (row_period / (MIN_MAX_TIME_CONSTANT + row_period)) as f32;

        let input_size = batch_fft_chunks as u64 * fft_size as u64 * COMPLEX_F32_BYTES;
        let spectrum_size = spectra_per_batch as u64 * fft_size as u64 * F32_BYTES;
        let scratch_size = spectra_per_batch as u64 * fft_size as u64 * COMPLEX_F32_BYTES;
        let averaged_size = groups_per_batch as u64 * fft_size as u64 * F32_BYTES;
        let quantiles_size = groups_per_batch as u64 * QUANTILE_VALUES_PER_GROUP * F32_BYTES;

        let input_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Waterfall Input Buffer"),
            size: input_size.max(4),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let averager = pipelines.averager(device, frames_per_row);
        let quantiles = pipelines.quantiles(device);
        let levels =
            SpectrogramLevels::with_pipeline(device, &pipelines.levels(device, min_max_alpha));

        ClipGraphics {
            descriptor,
            start_index,
            end_index: start_index,
            fft_size,
            batch_fft_chunks,
            spectra_per_batch,
            groups_per_batch,
            row_period,
            spectrogram: None,
            format: None,
            input_buffer,
            spectrum_output: storage_buffer(device, "Waterfall Spectrum Buffer", spectrum_size),
            scratch: std::array::from_fn(|index| {
                storage_buffer(device, &format!("Waterfall Scratch {index}"), scratch_size)
            }),
            averaged: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Waterfall Averaged Buffer"),
                size: averaged_size.max(4),
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            quantiles_output: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Waterfall Quantiles Buffer"),
                size: quantiles_size.max(4),
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            pipelines,
            averager,
            quantiles,
            levels,
            raw: Vec::new(),
            segments: VecDeque::new(),
            next_row,
            error: None,
        }
    }

    fn row_time(&self, row: u64) -> f64 {
        self.descriptor.reference_time + row as f64 * self.row_period
    }

    /// Number of waterfall tile buffers currently allocated. Dropped tiles
    /// are removed during expiry, so this follows retained data.
    pub fn allocated_segments(&self) -> u64 {
        self.segments.len() as u64
    }

    /// Counted GPU memory for this clip. See [`ClipMemory`] for the basis and
    /// exclusions.
    fn memory_usage(&self) -> ClipMemory {
        clip_memory(
            self.fft_size,
            self.descriptor.averaging_count,
            self.segments.len() as u64,
            self.spectrogram
                .as_ref()
                .map_or(0, SpectrogramKind::internal_buffer_bytes),
        )
    }

    /// Steady-state retained-row bytes added per second at the clip's sample
    /// rate.
    fn steady_bytes_per_second(&self) -> u64 {
        steady_bytes_per_second(self.descriptor.sample_rate, self.descriptor.averaging_count)
    }

    /// Encode one retained chunk and return the last submission it queued.
    ///
    /// The owner waits on this index to observe the unit's own device work;
    /// `None` means the call queued nothing (for example an error, or raw
    /// samples still accumulating for a batch).
    fn process(
        &mut self,
        device: &Device,
        queue: &Queue,
        data: &RawIqSamples,
    ) -> Option<wgpu::SubmissionIndex> {
        self.end_index += 1;
        let (bytes, format) = match data {
            RawIqSamples::CS8(samples) => (bytemuck::cast_slice(samples), SampleFormat::I8),
            RawIqSamples::CF32(samples) => (bytemuck::cast_slice(samples), SampleFormat::F32),
        };
        match self.format {
            Some(existing) if existing != format => {
                let message = "waterfall clip received a different IQ sample format".to_string();
                log::error!("{message}");
                self.error.get_or_insert(message);
                return None;
            }
            None => {
                self.format = Some(format);
                match SpectrogramKind::new(device, &self.pipelines, self.fft_size, format) {
                    Ok(spectrogram) => self.spectrogram = Some(spectrogram),
                    Err(error) => {
                        let message = format!("could not create waterfall spectrogram: {error}");
                        log::error!("{message}");
                        self.error.get_or_insert(message);
                        return None;
                    }
                }
            }
            _ => {}
        }

        self.raw.extend_from_slice(bytes);
        let frame_bytes = self.fft_size * format.bytes_per_sample();
        let batch_bytes = self.batch_fft_chunks * frame_bytes;

        // Take the buffer out so the assembled batch can be written to the
        // GPU directly; `process_batch` borrows all of `self`.
        let raw = std::mem::take(&mut self.raw);
        let mut offset = 0;
        let mut batches = 0;
        let mut submission = None;
        while raw.len() - offset >= batch_bytes && batches < MAX_BATCHES_PER_FRAME {
            if let Some(index) =
                self.process_batch(device, queue, &raw[offset..offset + batch_bytes])
            {
                submission = Some(index);
            }
            offset += batch_bytes;
            batches += 1;
            if self.error.is_some() {
                break;
            }
        }
        self.raw = raw;
        if offset > 0 {
            self.raw.drain(..offset);
        }
        submission
    }

    fn process_batch(
        &mut self,
        device: &Device,
        queue: &Queue,
        data: &[u8],
    ) -> Option<wgpu::SubmissionIndex> {
        let Some(spectrogram) = self.spectrogram.as_mut() else {
            return None;
        };
        let format = self.format.expect("format set with spectrogram");
        let frame_bytes = self.fft_size * format.bytes_per_sample();
        debug_assert_eq!(data.len(), self.batch_fft_chunks * frame_bytes);

        queue.write_buffer(&self.input_buffer, 0, data);

        let chunks = self.batch_fft_chunks as u64;
        let frames = self.spectra_per_batch as u64;
        let groups = self.groups_per_batch as u64;
        let width = self.fft_size as u64;
        let row_bytes = width * TILE_POWER_BYTES;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Waterfall GPU chain"),
        });

        let scratch_bytes = spectrogram.scratch_size(chunks);
        if let Err(error) = spectrogram.encode(
            device,
            width,
            &self.input_buffer,
            chunks,
            &self.spectrum_output,
            [
                self.scratch[0].slice(0..scratch_bytes),
                self.scratch[1].slice(0..scratch_bytes),
            ],
            &mut encoder,
        ) {
            let message = format!("waterfall spectrogram encode failed: {error}");
            log::error!("{message}");
            self.error.get_or_insert(message);
            return None;
        }

        if let Err(error) = self.averager.encode(
            device,
            TypedBufferSlice::new(
                self.spectrum_output.slice(0..frames * width * F32_BYTES),
                [frames, width, 1],
            )
            .unwrap(),
            TypedBufferSlice::new(
                self.averaged.slice(0..groups * width * F32_BYTES),
                [groups, width, 1],
            )
            .unwrap(),
            &mut encoder,
        ) {
            let message = format!("waterfall spectrum averaging failed: {error}");
            log::error!("{message}");
            self.error.get_or_insert(message);
            return None;
        }

        if let Err(error) = self.quantiles.encode(
            device,
            TypedBufferSlice::new(
                self.averaged.slice(0..groups * width * F32_BYTES),
                [groups, width, 1],
            )
            .unwrap(),
            TypedBufferSlice::new(
                self.quantiles_output
                    .slice(0..groups * QUANTILE_VALUES_PER_GROUP * F32_BYTES),
                [groups, 2, 1],
            )
            .unwrap(),
            &mut encoder,
        ) {
            let message = format!("waterfall quantile reduction failed: {error}");
            log::error!("{message}");
            self.error.get_or_insert(message);
            return None;
        }

        let averaged = self.averaged.clone();
        for group in 0..self.groups_per_batch {
            self.ensure_segment(device, &mut encoder);
            let (first_row, local_row) = {
                let segment = self.segments.back_mut().unwrap();
                let local_row = segment.valid_rows;
                debug_assert!(local_row < SEGMENT_HEIGHT);
                encoder.copy_buffer_to_buffer(
                    &averaged,
                    group as u64 * row_bytes,
                    &segment.buffer,
                    local_row as u64 * row_bytes,
                    row_bytes,
                );
                segment.valid_rows += 1;
                (segment.first_row, local_row)
            };
            self.next_row = first_row + local_row as u64 + 1;
        }

        self.levels
            .encode(device, &self.quantiles_output, groups as u32, &mut encoder);
        Some(queue.submit([encoder.finish()]))
    }

    fn ensure_segment(&mut self, device: &Device, encoder: &mut wgpu::CommandEncoder) {
        if self.segments.is_empty() {
            self.segments
                .push_back(Segment::new(device, self.next_row, self.fft_size));
            return;
        }

        let (prev_first, prev_valid, prev_buffer) = {
            let last = self.segments.back().unwrap();
            (last.first_row, last.valid_rows as u64, last.buffer.clone())
        };
        if prev_valid < SEGMENT_HEIGHT as u64 {
            return;
        }

        let first_row = prev_first + prev_valid - 1;
        let mut segment = Segment::new(device, first_row, self.fft_size);
        // Row 0 duplicates the previous tile's last row, so the shared
        // boundary instant has identical data on both sides.
        segment.valid_rows = 1;
        encoder.copy_buffer_to_buffer(
            &prev_buffer,
            (prev_valid - 1) * self.fft_size as u64 * TILE_POWER_BYTES,
            &segment.buffer,
            0,
            self.fft_size as u64 * TILE_POWER_BYTES,
        );
        self.segments.push_back(segment);
    }

    pub fn draw(
        &self,
        ui: &mut egui::Ui,
        figure_painter: &egui::Painter,
        figure_rect: egui::Rect,
        viewport: &Viewport,
        is_selected: bool,
        is_hovered: bool,
        is_being_dragged: bool,
    ) -> (egui::Response, Option<egui::Response>, egui::Rect) {
        let y_top = viewport.screen_space_y(self.descriptor.freq_max());
        let y_bottom = viewport.screen_space_y(self.descriptor.freq_min());

        // Tile rectangles are figure-local, so cull fully off-screen tiles
        // against the figure size before they reach the vertex buffer.
        let viewport_width = figure_rect.width();
        let viewport_height = figure_rect.height();
        let draw_list = self
            .segments
            .iter()
            .enumerate()
            .filter(|(_, segment)| segment.valid_rows > 0)
            .filter_map(|(index, segment)| {
                let is_last = index + 1 == self.segments.len();
                let end_row = if is_last {
                    segment.first_row + segment.valid_rows as u64
                } else {
                    // A full tile ends at its last row's instant; the next
                    // tile's duplicated first row covers the interval after it.
                    segment.first_row + segment.valid_rows.saturating_sub(1) as u64
                };
                let x_start = viewport.screen_space_x(self.row_time(segment.first_row));
                let x_end = viewport.screen_space_x(self.row_time(end_row));
                let visible = x_end >= 0.0
                    && x_start <= viewport_width
                    && y_bottom >= 0.0
                    && y_top <= viewport_height;
                visible.then(|| WaterfallDrawInfo {
                    rect: egui::Rect::from_min_max(
                        egui::pos2(x_start, y_top),
                        egui::pos2(x_end, y_bottom),
                    ),
                    buffer: segment.buffer.clone(),
                    spectrum_len: self.fft_size as u32,
                    valid_rows: segment.valid_rows,
                    levels: self.levels.buffer().clone(),
                })
            })
            .collect();

        let id = ui.scope_id().with("waterfall");

        // Draw waterfall
        figure_painter.add(egui_wgpu::Callback::new_paint_callback(
            figure_rect,
            Callback {
                id,
                frame: ui.ctx().cumulative_frame_nr(),
                viewport_size: figure_rect.size(),
                waterfall_chunks: draw_list,
            },
        ));

        // Compute the clip's interaction rectangle from the tile time span,
        // falling back to the document-chunk span when no tile exists yet.
        let (clip_x_left, clip_x_right) =
            if let (Some(first), Some(last)) = (self.segments.front(), self.segments.back()) {
                (
                    viewport.screen_space_x(self.row_time(first.first_row)),
                    viewport.screen_space_x(self.row_time(last.first_row + last.valid_rows as u64)),
                )
            } else {
                (
                    viewport.screen_space_x(self.descriptor.time(self.start_index as f64)),
                    viewport.screen_space_x(self.descriptor.time(self.end_index as f64)),
                )
            };

        // Create interaction area for clip
        let clip_rect = Rect::from_min_max(
            figure_rect.min + egui::vec2(clip_x_left, y_top),
            figure_rect.min + egui::vec2(clip_x_right, y_bottom),
        );

        // Extend interaction area to include name bar above the clip
        let bar_height = 20.0;
        let name_bar_rect = Rect::from_min_max(
            egui::pos2(clip_rect.min.x, clip_rect.min.y - bar_height),
            egui::pos2(clip_rect.max.x, clip_rect.min.y),
        );
        let clip_rect_with_bar =
            Rect::from_min_max(clip_rect.min - egui::vec2(0.0, bar_height), clip_rect.max);

        // Intersect with figure_rect to prevent interaction outside the visible area
        let clip_interact_rect = clip_rect_with_bar.intersect(figure_rect);
        let visible_name_bar_rect = name_bar_rect.intersect(figure_rect);

        let clip_interact_id = ui.scope_id().with("clip_interact");
        // The body senses clicks and drags for selection and processor
        // overlays; clip movement starts from the head bar above it. Processor
        // overlays are registered after this widget and keep pointer priority,
        // so a press on one never reaches the clip body.
        let response = ui.interact(
            clip_interact_rect,
            clip_interact_id,
            egui::Sense::click_and_drag(),
        );

        // Create separate interaction area for the head bar to enable dragging.
        // Only register it when the bar is visible or a drag is in progress so
        // an unselected, unhovered clip has no invisible interactive strip.
        let head_bar_response =
            if head_bar_is_interactive(is_selected, is_hovered, is_being_dragged) {
                let head_bar_id = ui.scope_id().with("clip_head_bar");
                Some(
                    ui.interact(
                        visible_name_bar_rect,
                        head_bar_id,
                        egui::Sense::click_and_drag(),
                    )
                    .on_hover_cursor(egui::CursorIcon::AllScroll),
                )
            } else {
                None
            };

        // The head bar is only registered once the clip is selected or hovered,
        // so apply the move cursor directly as soon as the pointer is over the
        // visible bar.
        let pointer_on_name_bar = ui
            .input(|i| i.pointer.hover_pos())
            .is_some_and(|pos| visible_name_bar_rect.contains(pos));
        if pointer_on_name_bar && response.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::AllScroll);
        }

        // Draw border based on selection and hover state
        let stroke = if is_selected {
            // Selected clips get a brighter border
            egui::Stroke::new(2.0, ui.visuals().widgets.active.fg_stroke.color)
        } else if is_hovered {
            // Hovered clips get the standard hover color
            egui::Stroke::new(1.0, ui.visuals().widgets.hovered.bg_stroke.color)
        } else {
            // No border for non-selected, non-hovered clips
            egui::Stroke::NONE
        };

        if stroke != egui::Stroke::NONE {
            figure_painter.rect_stroke(clip_rect, 0.0, stroke, egui::StrokeKind::Outside);

            // Draw name bar above the clip
            let name_bar_rect = egui::Rect::from_min_max(
                egui::pos2(clip_rect.min.x, clip_rect.min.y - bar_height),
                egui::pos2(clip_rect.max.x, clip_rect.min.y),
            )
            .expand(stroke.width);

            // Fill the bar with the border color
            figure_painter.rect_filled(name_bar_rect, 0.0, stroke.color);

            // Calculate visible text area (keep onscreen)
            let visible_bar_rect = name_bar_rect.intersect(figure_rect);

            if visible_bar_rect.width() > 0.0 {
                // Create a rect for left-aligned text with padding
                let padding = 4.0;
                let text_rect = egui::Rect::from_min_max(
                    egui::pos2(visible_bar_rect.min.x + padding, visible_bar_rect.min.y),
                    egui::pos2(visible_bar_rect.max.x - padding, visible_bar_rect.max.y),
                );

                // Draw the clip name
                crate::ui::paint_elided_text(
                    &figure_painter,
                    text_rect,
                    &self.descriptor.name,
                    egui::FontId::proportional(14.0),
                    egui::Color32::BLACK,
                    false,
                    false,
                );
            }
        }

        (response, head_bar_response, visible_name_bar_rect)
    }
}

/// The head bar only takes input when its name bar is visible (selected or
/// hovered) or while a clip drag is already in progress.
fn head_bar_is_interactive(is_selected: bool, is_hovered: bool, is_being_dragged: bool) -> bool {
    is_selected || is_hovered || is_being_dragged
}

/// Whether a clip should keep its hover state into the next frame.
///
/// The head bar is a separate widget registered above the body, so while the
/// pointer rests on the bar egui reports the bar as hovered and the body is
/// no longer hovered. Feeding the bar's own hover back into the hover set
/// keeps [`head_bar_is_interactive`] true on every frame instead of letting
/// the bar alternate between registered and unregistered.
pub fn clip_keeps_hover(
    body_hovered: bool,
    head_bar_hovered: bool,
    is_being_dragged: bool,
) -> bool {
    body_hovered || head_bar_hovered || is_being_dragged
}

///////////////////////////////////////////////////////////////////////////////

pub struct StaticResources {
    target_format: wgpu::TextureFormat,
    instances: HashMap<egui::Id, CanvasResources>,
}

impl StaticResources {
    /// Evict canvases that were not drawn in `frame` or the frame before it.
    ///
    /// The GUI calls this once per frame so resources are released even when
    /// the document draws no waterfall callback at all (last clip deleted,
    /// File > New, or opening a document with no clips). Relying on
    /// [`CallbackTrait::prepare`] alone left every previous canvas alive
    /// because an empty document never creates a callback.
    pub fn begin_frame(&mut self, frame: u64) {
        self.instances
            .retain(|_, resources| canvas_still_used(resources.last_used_frame, frame));
    }
}

struct CanvasResources {
    viewport_uniform_buffer: wgpu::Buffer,
    waterfall_renderer: WaterfallRenderer,
    /// Egui frame in which `prepare` last ran for this canvas.
    last_used_frame: u64,
}

/// Whether a canvas used at `last_used_frame` is still live at
/// `current_frame`.
///
/// An instance is kept when it was used in the current or the immediately
/// preceding frame, so a deleted clip's renderer resources are released one
/// frame after the clip stops being drawn.
fn canvas_still_used(last_used_frame: u64, current_frame: u64) -> bool {
    last_used_frame.saturating_add(1) >= current_frame
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct ViewportUniforms {
    viewport_size: [f32; 2],
}

pub fn static_init(cc: &eframe::CreationContext<'_>) {
    let wgpu_render_state = cc.wgpu_render_state.as_ref().unwrap();
    let target_format = wgpu_render_state.target_format;

    wgpu_render_state
        .renderer
        .write()
        .callback_resources
        .insert(StaticResources {
            target_format,
            instances: HashMap::new(),
        });
}

struct Callback {
    id: egui::Id,
    frame: u64,
    viewport_size: egui::Vec2,
    waterfall_chunks: Vec<WaterfallDrawInfo>,
}

impl egui_wgpu::CallbackTrait for Callback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let static_resources: &mut StaticResources = callback_resources.get_mut().unwrap();
        let target_format = static_resources.target_format;

        // Release resources for canvases that were not drawn in this frame or
        // the previous one. A clip that is deleted or scrolled away leaves no
        // further `prepare` calls, so its entry ages out here. The GUI also
        // calls `begin_frame` each frame, which covers documents that draw no
        // callback at all.
        static_resources.begin_frame(self.frame);

        // Get or create canvas resources
        let resources = static_resources
            .instances
            .entry(self.id)
            .or_insert_with(|| {
                // Create uniform buffer
                let viewport_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Viewport Uniform Buffer"),
                    size: std::mem::size_of::<ViewportUniforms>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });

                // Create waterfall renderer
                let waterfall_renderer = WaterfallRenderer::new(device, target_format);

                CanvasResources {
                    viewport_uniform_buffer,
                    waterfall_renderer,
                    last_used_frame: self.frame,
                }
            });
        resources.last_used_frame = self.frame;

        // Update uniform buffer with viewport parameters
        let uniforms = ViewportUniforms {
            viewport_size: [self.viewport_size.x, self.viewport_size.y],
        };
        queue.write_buffer(
            &resources.viewport_uniform_buffer,
            0,
            bytemuck::cast_slice(&[uniforms]),
        );

        // Prepare waterfall draw calls
        resources.waterfall_renderer.prepare(
            &self.waterfall_chunks,
            device,
            queue,
            &resources.viewport_uniform_buffer,
        );

        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &egui_wgpu::CallbackResources,
    ) {
        let static_resources: &StaticResources = callback_resources.get().unwrap();

        if let Some(resources) = static_resources.instances.get(&self.id) {
            // Draw waterfall
            resources.waterfall_renderer.render(render_pass);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spectrogram_config::LEVEL_BUFFER_BYTES;
    use crate::spectrogram_levels::{DEFAULT_MAX_DB, DEFAULT_MIN_DB, SpectrogramLevels};
    use num_complex::Complex;
    use std::time::Instant;

    fn test_descriptor(fft_size: usize, averaging_count: usize) -> ClipDescriptor {
        ClipDescriptor {
            name: "Test".into(),
            frequency: 100e6,
            sample_rate: 48_000.0,
            reference_time: 0.0,
            chunk_size: 128,
            fft_size,
            averaging_count,
        }
    }

    /// Drive bounded per-frame work until every clip and rebuild has caught up.
    fn process_until_idle(
        graphics: &mut DocumentGraphics,
        device: &Device,
        queue: &Queue,
        document: &Document,
    ) {
        let active = BTreeSet::new();
        for _ in 0..10_000 {
            graphics.process(device, queue, document, &active);
            let all_present = document
                .clips
                .keys()
                .all(|clip_id| graphics.clips.contains_key(clip_id));
            let caught_up = graphics.pending.is_empty()
                && graphics.deferred_starts.is_empty()
                && all_present
                && graphics.clips.iter().all(|(clip_id, clip_graphics)| {
                    document
                        .clips
                        .get(clip_id)
                        .is_none_or(|clip| clip_graphics.end_index >= clip.chunks.end_index())
                });
            if caught_up {
                return;
            }
        }
        panic!("spectrogram work did not converge");
    }

    fn constant_chunks(descriptor: &ClipDescriptor, count: usize) -> Vec<crate::document::Chunk> {
        let samples: Box<[Complex<f32>]> = (0..descriptor.chunk_size)
            .map(|_| Complex::new(0.5, 0.0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let chunk = crate::document::Chunk::new(RawIqSamples::CF32(samples));
        (0..count).map(|_| chunk.clone()).collect()
    }

    fn document_with_clip(descriptor: ClipDescriptor, count: usize) -> Document {
        let mut clip = crate::document::Clip {
            descriptor,
            chunks: crate::chunked_deque::ChunkedDeque::new(),
        };
        for chunk in constant_chunks(&clip.descriptor, count) {
            clip.chunks.push_back(chunk);
        }
        let mut document = Document::new();
        document.clips.insert(0, std::sync::Arc::new(clip));
        document
    }

    fn document_with_clips(descriptors: &[ClipDescriptor], count: usize) -> Document {
        let mut document = Document::new();
        for (clip_id, descriptor) in descriptors.iter().cloned().enumerate() {
            let mut clip = crate::document::Clip {
                descriptor: descriptor.clone(),
                chunks: crate::chunked_deque::ChunkedDeque::new(),
            };
            for chunk in constant_chunks(&descriptor, count) {
                clip.chunks.push_back(chunk);
            }
            document.clips.insert(clip_id, std::sync::Arc::new(clip));
        }
        document
    }

    /// Append `count` more retained chunks to `clip_id`.
    fn append_chunks(document: &mut Document, clip_id: ClipId, count: usize) {
        let clip = std::sync::Arc::make_mut(
            document
                .clips
                .get_mut(&clip_id)
                .expect("clip exists in test document"),
        );
        for chunk in constant_chunks(&clip.descriptor, count) {
            clip.chunks.push_back(chunk);
        }
    }

    #[test]
    fn canvas_instances_age_out_one_frame_after_the_last_use() {
        assert!(canvas_still_used(10, 10), "used this frame");
        assert!(canvas_still_used(10, 11), "used last frame");
        assert!(!canvas_still_used(10, 12), "idle for two frames");
        assert!(canvas_still_used(0, 0), "used in the first frame");
    }

    #[test]
    fn eviction_tracks_live_canvases() {
        // Frame 20 drew canvases "live" and "previous"; "gone" was last seen
        // on frame 18 and must be evicted.
        let mut instances = HashMap::from([("live", 20u64), ("previous", 19), ("gone", 18)]);
        instances.retain(|_, last_used_frame| canvas_still_used(*last_used_frame, 20));
        assert_eq!(instances.len(), 2, "only live canvases remain");
        assert!(instances.contains_key("live"));
        assert!(instances.contains_key("previous"));
        assert!(!instances.contains_key("gone"));
    }

    fn canvas_resources(device: &Device, last_used_frame: u64) -> CanvasResources {
        CanvasResources {
            viewport_uniform_buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Test Viewport Uniform Buffer"),
                size: std::mem::size_of::<ViewportUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            waterfall_renderer: WaterfallRenderer::new(device, wgpu::TextureFormat::Rgba8Unorm),
            last_used_frame,
        }
    }

    #[test]
    fn begin_frame_evicts_canvases_without_a_drawn_callback() {
        let Some((device, _queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping static resource eviction test");
            return;
        };

        // An empty document draws no waterfall callback, so only the
        // frame-level entry point can age these out.
        let unused = egui::Id::unique("unused canvas");
        let live = egui::Id::unique("live canvas");
        let mut resources = StaticResources {
            target_format: wgpu::TextureFormat::Rgba8Unorm,
            instances: HashMap::new(),
        };
        resources
            .instances
            .insert(unused, canvas_resources(&device, 10));
        resources
            .instances
            .insert(live, canvas_resources(&device, 19));

        resources.begin_frame(20);
        assert!(
            !resources.instances.contains_key(&unused),
            "a canvas idle for two frames is released"
        );
        assert!(
            resources.instances.contains_key(&live),
            "a canvas drawn last frame is retained"
        );

        // With the document still empty, the next frame releases the rest.
        resources.begin_frame(21);
        assert!(resources.instances.is_empty());
    }

    #[test]
    fn head_bar_is_inert_until_visible_or_dragging() {
        // Unselected, unhovered, idle: no invisible interactive strip.
        assert!(!head_bar_is_interactive(false, false, false));
        // Visible name bar (selected or hovered) accepts input.
        assert!(head_bar_is_interactive(true, false, false));
        assert!(head_bar_is_interactive(false, true, false));
        // An in-progress drag keeps the head bar interactive even if the
        // pointer leaves the clip.
        assert!(head_bar_is_interactive(false, false, true));
    }

    #[test]
    fn head_bar_hover_and_drag_keep_the_clip_hovered() {
        // Body hover alone keeps the clip hovered.
        assert!(clip_keeps_hover(true, false, false));
        // Head-bar hover must keep it hovered after the bar takes hover from
        // the body, otherwise the bar deregisters on the next frame and blinks.
        assert!(clip_keeps_hover(false, true, false));
        // An in-progress drag survives the pointer leaving the clip.
        assert!(clip_keeps_hover(false, false, true));
        // Idle and unhovered clips drop out of the hover set.
        assert!(!clip_keeps_hover(false, false, false));

        // The feedback loop is stable: once the bar is hovered, the hover set
        // keeps the bar registered on the following frames.
        let hovered = clip_keeps_hover(false, true, false);
        assert!(head_bar_is_interactive(false, hovered, false));
    }

    #[test]
    fn spectrogram_setting_changes_require_a_rebuild() {
        let base = test_descriptor(128, 2);
        assert!(!descriptor_requires_rebuild(&base, &base));

        let mut changed = base.clone();
        changed.fft_size = 256;
        assert!(descriptor_requires_rebuild(&base, &changed));

        let mut changed = base.clone();
        changed.averaging_count = 4;
        assert!(descriptor_requires_rebuild(&base, &changed));

        let mut changed = base.clone();
        changed.sample_rate = 96_000.0;
        assert!(descriptor_requires_rebuild(&base, &changed));

        let mut changed = base.clone();
        changed.chunk_size = 256;
        assert!(descriptor_requires_rebuild(&base, &changed));

        let mut changed = base.clone();
        changed.name = "Renamed".into();
        changed.reference_time = 1.0;
        changed.frequency = 200e6;
        assert!(!descriptor_requires_rebuild(&base, &changed));
    }

    #[test]
    fn rebuilt_clip_starts_at_the_row_for_its_start_index() {
        let base = test_descriptor(128, 2);
        assert_eq!(initial_row(&base, 0), 0);
        // One chunk is 128 samples = 0.002667 s; a display row is
        // 2 * (128 / 2) / 48000 = 0.002667 s, so each chunk is one row.
        assert_eq!(initial_row(&base, 1), 1);
        assert_eq!(initial_row(&base, 10), 10);
    }

    #[test]
    fn forwarding_expiry_removes_the_rebuild_trigger() {
        let descriptor = test_descriptor(128, 2);
        let chunk = crate::document::Chunk::new(RawIqSamples::CF32(Vec::new().into_boxed_slice()));
        let mut active = crate::document::ActiveDocument::new();
        let mut clip = crate::document::Clip {
            descriptor: descriptor.clone(),
            chunks: crate::chunked_deque::ChunkedDeque::new(),
        };
        for _ in 0..4 {
            clip.chunks.push_back(chunk.clone());
        }
        active.document.clips.insert(0, std::sync::Arc::new(clip));

        let previous = active.document.clone();
        let retain_index = 2;
        let retain_time = descriptor.time(retain_index as f64);
        active.expire(retain_time);

        let expired = active.document.clips.get(&0).unwrap();
        let old = previous.clips.get(&0).unwrap();
        assert_eq!(expired.chunks.start_index(), retain_index);
        assert!(
            !expired.chunks.is_continuation_of(&old.chunks),
            "without forwarding, the advanced start index looks like a discontinuity"
        );

        // `process` compares against `prev_document`. After forwarding expiry
        // the synced prev document no longer triggers the rebuild branch.
        let mut graphics = DocumentGraphics::new();
        graphics.prev_document = previous;
        graphics.process_expiry(&active.document, retain_time);

        assert!(
            graphics
                .prev_document
                .modified_clips(&active.document)
                .next()
                .is_none(),
            "the synced clip must not look modified"
        );
        assert!(
            graphics
                .prev_document
                .added_clips(&active.document)
                .next()
                .is_none()
        );
        let synced = graphics.prev_document.clips.get(&0).unwrap();
        assert!(
            expired.chunks.is_continuation_of(&synced.chunks),
            "the synced previous chunks are a continuation of the expired ones"
        );
    }

    /// Source chunks in one 15 ms-of-audio rebuild unit for `descriptor`.
    fn one_unit(descriptor: &ClipDescriptor) -> usize {
        chunks_for_target_ms(
            descriptor.sample_rate,
            descriptor.chunk_size,
            REBUILD_BUDGET_MS,
        )
    }

    #[test]
    fn per_frame_chunk_budget_is_bounded_and_never_overshoots() {
        assert_eq!(chunks_this_frame(0, 10, 4), 4, "budget caps the work");
        assert_eq!(chunks_this_frame(7, 10, 4), 3, "do not run past the end");
        assert_eq!(chunks_this_frame(10, 10, 4), 0, "caught up");
        assert_eq!(chunks_this_frame(12, 10, 4), 0, "never negative");
        assert_eq!(chunks_this_frame(0, 10, 0), 0, "no budget");
        assert_eq!(chunks_this_frame(isize::MIN, isize::MAX, 4), 4);
    }

    #[test]
    fn rebuild_unit_is_15ms_of_audio_not_a_fixed_chunk_count() {
        // The spectrogram budget follows the processor's 15 ms batch target.
        assert_eq!(
            REBUILD_BUDGET_MS,
            crate::preferences::DEFAULT_PROCESSING_BATCH_TARGET_MS
        );
        assert_eq!(
            REBUILD_FRAME_BUDGET,
            Duration::from_millis(REBUILD_BUDGET_MS as u64)
        );

        // 48 kHz, 128-sample chunks: 15 ms = 720 samples = 5.625 chunks.
        assert_eq!(chunks_for_target_ms(48_000.0, 128, 15.0), 5);
        // 2.4 MSPS with the same chunk size would need 281 chunks for the same
        // audio span; the unit is capped by chunk count (ticket 0122) so a
        // pathological chunk size cannot make one unit enormous. Normal 5 ms
        // capture chunks below are unaffected.
        assert_eq!(
            chunks_for_target_ms(2_400_000.0, 128, 15.0),
            MAX_REBUILD_UNIT_CHUNKS
        );
        // 20 MSPS broadcast-FM recording chunks (5 ms of audio each) need
        // three chunks.
        assert_eq!(chunks_for_target_ms(20_000_000.0, 100_000, 15.0), 3);
        // A chunk longer than the target still forms one unit so progress is
        // always possible.
        assert_eq!(chunks_for_target_ms(48_000.0, 1_000_000, 15.0), 1);
        // Degenerate inputs fall back to a single chunk.
        for (rate, chunk_size) in [(0.0, 128), (-1.0, 128), (f64::NAN, 128), (48_000.0, 0)] {
            assert_eq!(chunks_for_target_ms(rate, chunk_size, 15.0), 1);
        }
        assert_eq!(chunks_for_target_ms(48_000.0, 128, 0.0), 1);
    }

    #[test]
    fn tiny_source_chunks_cannot_schedule_an_unbounded_unit() {
        // Ticket 0122: a valid 1-sample-chunk document used to turn one 15 ms
        // unit into tens of thousands of chunks and block round 0.
        assert_eq!(
            chunks_for_target_ms(2_400_000.0, 1, REBUILD_BUDGET_MS),
            MAX_REBUILD_UNIT_CHUNKS
        );
        assert_eq!(
            chunks_for_target_ms(20_000_000.0, 1, REBUILD_BUDGET_MS),
            MAX_REBUILD_UNIT_CHUNKS
        );
        assert_eq!(MAX_REBUILD_UNIT_CHUNKS, 64, "restores the old chunk bound");
        // The production 5 ms capture path is unchanged: three chunks.
        assert_eq!(
            chunks_for_target_ms(20_000_000.0, 100_000, REBUILD_BUDGET_MS),
            3
        );
    }

    #[test]
    fn frame_pacing_cap_still_beats_realtime_at_sixty_fps() {
        let audio_ms_per_frame = MAX_UNITS_PER_FRAME as f64 * REBUILD_BUDGET_MS;
        assert!(
            audio_ms_per_frame * 60.0 / 1_000.0 >= 1.0,
            "the per-frame unit cap must not make rebuilds slower than realtime at 60 fps"
        );
        assert!(
            audio_ms_per_frame <= 100.0,
            "one frame must not submit more than a few 15 ms units"
        );

        // While growth is waiting, rebuilds yield the last quarter of the
        // frame (ticket 0120); otherwise they may use all of it.
        let budget = Duration::from_millis(15);
        let start = Instant::now();
        assert_eq!(rebuild_phase_deadline(start, budget, false), start + budget);
        assert_eq!(
            rebuild_phase_deadline(start, budget, true),
            start + budget * REBUILD_BUDGET_SHARE_NUM / REBUILD_BUDGET_SHARE_DEN
        );
    }

    #[test]
    fn rebuild_submits_a_bounded_audio_span_per_frame() {
        let _ = env_logger::builder().is_test(true).try_init();
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping rebuild pacing test");
            return;
        };

        let descriptor = test_descriptor(128, 2);
        let unit = one_unit(&descriptor);
        let chunk_count = (MAX_UNITS_PER_FRAME + 2) * unit;
        let mut document = document_with_clip(descriptor, chunk_count);
        let mut graphics = DocumentGraphics::new();
        process_until_idle(&mut graphics, &device, &queue, &document);

        std::sync::Arc::make_mut(document.clips.get_mut(&0).unwrap())
            .descriptor
            .fft_size = 256;

        // A huge wall budget must not let one process call queue the whole
        // rebuild: the unit cap bounds the submitted audio span.
        graphics.process_with_budget(
            &device,
            &queue,
            &document,
            &BTreeSet::new(),
            Duration::from_secs(10),
        );
        let encoded = graphics.clips.get(&0).unwrap().end_index as usize;
        assert!(encoded > 0, "the frame still makes progress");
        assert!(
            encoded <= MAX_UNITS_PER_FRAME * unit,
            "one frame submitted {encoded} chunks, more than {} units",
            MAX_UNITS_PER_FRAME
        );
    }

    /// Build a compute pipeline whose single dispatch runs long enough that a
    /// whole-queue wait would visibly exceed the frame budget.
    fn long_running_pipeline(device: &Device) -> (wgpu::ComputePipeline, Buffer) {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("test long-running shader"),
            source: wgpu::ShaderSource::Wgsl(
                r#"
@group(0) @binding(0) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    var x = id.x;
    for (var i = 0u; i < 20000000u; i = i + 1u) {
        x = x * 1664525u + 1013904223u;
    }
    out[id.x % arrayLength(&out)] = x;
}
"#
                .into(),
            ),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("test long-running pipeline"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test long-running output"),
            size: 64 * 4,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        (pipeline, output)
    }

    #[test]
    fn rebuild_wait_targets_its_own_submission() {
        let _ = env_logger::builder().is_test(true).try_init();
        let Some((device, queue, adapter)) = gpu_with_info(wgpu::PowerPreference::default()) else {
            eprintln!("no GPU adapter, skipping targeted submission wait test");
            return;
        };

        // The rebuild unit's own submission: a trivial clear.
        let unit_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test unit buffer"),
            size: 64,
            usage: BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test unit submission"),
        });
        encoder.clear_buffer(&unit_buffer, 0, None);
        let unit_submission = queue.submit([encoder.finish()]);

        // Unrelated work submitted to the same queue afterwards, as the
        // analysis worker or eframe would.
        let (pipeline, output) = long_running_pipeline(&device);
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("test long-running bind group"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: output.as_entire_binding(),
            }],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test unrelated submission"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("test unrelated pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        let _unrelated = queue.submit([encoder.finish()]);

        let deadline = Instant::now() + REBUILD_FRAME_BUDGET;
        let start = Instant::now();
        assert!(
            gpu_caught_up(&device, deadline, Some(unit_submission.clone())),
            "the unit's own submission completes within the frame budget"
        );
        assert!(
            start.elapsed() < REBUILD_FRAME_BUDGET,
            "the wait must not run past the frame budget"
        );

        // A second targeted wait reports whether the queue still held work.
        // `WaitSucceeded` means the unrelated submission was still in flight
        // and the first wait did not extend to it. The GL backend reports
        // already-submitted work as complete eagerly, so isolation is not
        // observable there; the budget assertion above still applies.
        let status = device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(unit_submission),
                timeout: Some(Duration::from_millis(100)),
            })
            .expect("second targeted poll");
        if adapter.backend == wgpu::Backend::Gl {
            assert!(
                matches!(
                    status,
                    wgpu::PollStatus::WaitSucceeded | wgpu::PollStatus::QueueEmpty
                ),
                "the targeted wait must not fail: {status:?}"
            );
            eprintln!(
                "adapter {:?} {} reports queued work as complete eagerly; \
                 per-submission isolation asserted only on fenced backends",
                adapter.backend, adapter.name
            );
        } else {
            assert_eq!(
                status,
                wgpu::PollStatus::WaitSucceeded,
                "the unrelated submission was still in flight after the unit wait"
            );
        }

        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("drain unrelated work");
    }

    #[test]
    fn rebuild_setup_reuses_cached_device_pipelines() {
        let _ = env_logger::builder().is_test(true).try_init();
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping pipeline cache test");
            return;
        };

        let descriptor = test_descriptor(256, 4);
        let document = document_with_clip(descriptor.clone(), 4);
        let cache = Arc::new(PipelineCache::default());

        let mut first = ClipGraphics::new(&device, Arc::clone(&cache), descriptor.clone(), 0);
        let built_on_setup = cache.built.get();
        assert!(built_on_setup > 0, "the first setup builds its pipelines");
        if let Some(chunk) = document.clips.get(&0).unwrap().chunks.get(0) {
            let _ = first.process(&device, &queue, chunk.as_ref());
        }
        let built_after_encode = cache.built.get();
        assert!(
            built_after_encode > built_on_setup,
            "the lazy spectrogram pipelines are built on first encode"
        );

        // Rebuilding at the same settings, as changing a setting back and
        // forth does, must not compile any pipeline again.
        let mut second = ClipGraphics::new(&device, Arc::clone(&cache), descriptor.clone(), 0);
        if let Some(chunk) = document.clips.get(&0).unwrap().chunks.get(0) {
            let _ = second.process(&device, &queue, chunk.as_ref());
        }
        assert_eq!(
            cache.built.get(),
            built_after_encode,
            "a second allocation at the same settings reuses every cached pipeline"
        );

        // A different averaging count reuses the FFT pipelines for the same
        // chunk size but builds the parameterized averager and levels.
        let mut other = descriptor.clone();
        other.averaging_count = 8;
        let _third = ClipGraphics::new(&device, Arc::clone(&cache), other, 0);
        assert!(
            cache.built.get() > built_after_encode,
            "a different smoothing parameter is a different pipeline"
        );
        let built_after_other = cache.built.get();
        let _fourth = ClipGraphics::new(&device, Arc::clone(&cache), descriptor, 0);
        assert_eq!(
            cache.built.get(),
            built_after_other,
            "returning to the original settings needs no new pipelines"
        );
    }

    #[test]
    fn multi_clip_rebuild_setup_and_round_zero_are_budgeted() {
        let _ = env_logger::builder().is_test(true).try_init();
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping multi-clip rebuild scheduling test");
            return;
        };

        let descriptor = test_descriptor(128, 2);
        let unit = one_unit(&descriptor);
        let descriptors = vec![descriptor; 6];
        let mut document = document_with_clips(&descriptors, 4 * unit);
        let mut graphics = DocumentGraphics::new();
        process_until_idle(&mut graphics, &device, &queue, &document);
        assert_eq!(graphics.clips.len(), 6);

        // A multi-select settings edit changes every clip in one tick.
        for clip in document.clips.values_mut() {
            std::sync::Arc::make_mut(clip).descriptor.fft_size = 256;
        }

        // Every clip must get a turn. The old lowest-id-first order let clip 0
        // consume the single unit each frame while clips 1-5 stayed blank.
        let mut advanced_ids = BTreeSet::new();
        for frame in 0..7 {
            let ends_before: BTreeMap<ClipId, isize> = graphics
                .clips
                .iter()
                .map(|(clip_id, clip)| (*clip_id, clip.end_index))
                .collect();

            graphics.process_with_budget(
                &device,
                &queue,
                &document,
                &BTreeSet::new(),
                Duration::ZERO,
            );

            // Setup is budgeted to one start per frame, not all six.
            assert_eq!(
                graphics.rebuilds,
                (frame as u64 + 1).min(6),
                "frame {frame} must start exactly one deferred rebuild"
            );

            // A zero budget stops after one unit, so no clip advances by more
            // than a unit and only one pending clip advances per frame.
            let mut advanced = Vec::new();
            for (clip_id, clip) in &graphics.clips {
                let before = ends_before.get(clip_id).copied().unwrap_or(0);
                let delta = clip.end_index.saturating_sub(before);
                assert!(
                    delta <= unit as isize,
                    "clip {clip_id} advanced {delta} chunks in one frame, more than one unit"
                );
                if delta > 0 {
                    advanced.push(*clip_id);
                }
            }
            assert!(
                advanced.len() <= 1,
                "frame {frame} encoded units for {} pending rebuilds: {advanced:?}",
                advanced.len()
            );
            advanced_ids.extend(advanced);
        }

        assert!(
            graphics.deferred_starts.is_empty(),
            "all six setups start across six frames"
        );
        assert_eq!(
            advanced_ids,
            (0..6).collect(),
            "every pending rebuild advances within one pass of the cursor"
        );
        process_until_idle(&mut graphics, &device, &queue, &document);
        assert!(graphics.pending.is_empty());
    }

    #[test]
    fn live_growth_advances_while_a_rebuild_is_in_flight() {
        let _ = env_logger::builder().is_test(true).try_init();
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping rebuild/growth fairness test");
            return;
        };

        let descriptor = test_descriptor(128, 2);
        let unit = one_unit(&descriptor);
        let live = ClipDescriptor {
            name: "Live".into(),
            ..descriptor.clone()
        };
        let mut document = document_with_clips(&[descriptor, live], 4 * unit);
        let mut graphics = DocumentGraphics::new();
        process_until_idle(&mut graphics, &device, &queue, &document);

        // Rebuild clip 0 while clip 1 receives new chunks, as a recording
        // would.
        std::sync::Arc::make_mut(document.clips.get_mut(&0).unwrap())
            .descriptor
            .fft_size = 256;
        append_chunks(&mut document, 1, 3 * unit);

        // Even with a zero wall budget, the guaranteed growth unit means the
        // live clip advances on the same frame the rebuild starts.
        graphics.process_with_budget(&device, &queue, &document, &BTreeSet::new(), Duration::ZERO);
        assert_eq!(graphics.rebuilds, 1);
        assert_eq!(
            graphics.clips.get(&0).unwrap().end_index,
            unit as isize,
            "the rebuild advances one unit"
        );
        assert_eq!(
            graphics.clips.get(&1).unwrap().end_index,
            5 * unit as isize,
            "the live clip gains one unit while the rebuild is pending"
        );
        let progress = graphics.rebuild_progress();
        assert_eq!(progress.len(), 1);
        assert_eq!(progress[0].processed, unit as u64);

        // Subsequent frames keep both moving.
        for _ in 0..2 {
            let rebuild_before = graphics.clips.get(&0).unwrap().end_index;
            let live_before = graphics.clips.get(&1).unwrap().end_index;
            graphics.process_with_budget(
                &device,
                &queue,
                &document,
                &BTreeSet::new(),
                Duration::ZERO,
            );
            assert_eq!(
                graphics.clips.get(&0).unwrap().end_index,
                rebuild_before + unit as isize,
                "rebuild progress is not starved by growth"
            );
            assert_eq!(
                graphics.clips.get(&1).unwrap().end_index,
                live_before + unit as isize,
                "live growth is not starved by the rebuild"
            );
        }
    }

    #[test]
    fn settings_rebuild_releases_previous_tiles_and_regenerates_progressively() {
        let _ = env_logger::builder().is_test(true).try_init();
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping incremental rebuild test");
            return;
        };

        let old_descriptor = test_descriptor(128, 2);
        let unit = one_unit(&old_descriptor);
        let chunk_count = 4 * unit + 2;
        let mut document = document_with_clip(old_descriptor.clone(), chunk_count);
        let mut graphics = DocumentGraphics::new();
        process_until_idle(&mut graphics, &device, &queue, &document);

        let old = graphics.clips.get(&0).unwrap();
        assert_eq!(old.fft_size, 128);
        assert!(!old.segments.is_empty(), "the old spectrogram is on screen");

        // Reference: a fresh build at the target settings. If a rebuild never
        // holds two tile sets, its peak allocation cannot exceed this.
        let mut new_descriptor = old_descriptor.clone();
        new_descriptor.fft_size = 256;
        let reference_document = document_with_clip(new_descriptor.clone(), chunk_count);
        let mut reference = DocumentGraphics::new();
        process_until_idle(&mut reference, &device, &queue, &reference_document);
        let reference_memory = reference.document_memory_usage().0.total_bytes();
        assert!(reference_memory > 0);

        // Change the FFT size. A zero wall budget makes the frame encode
        // exactly one 15 ms-of-audio unit, so progress is deterministic.
        std::sync::Arc::make_mut(document.clips.get_mut(&0).unwrap()).descriptor =
            new_descriptor.clone();
        graphics.process_with_budget(&device, &queue, &document, &BTreeSet::new(), Duration::ZERO);

        assert_eq!(graphics.rebuilds, 1);
        // The old tile set is released at rebuild start. The live graphics
        // uses the new FFT and holds only this frame's unit of rows.
        let partial = graphics.clips.get(&0).unwrap();
        assert_eq!(partial.fft_size, 256, "old tiles are gone at rebuild start");
        assert_eq!(partial.end_index, unit as isize);
        assert!(
            partial
                .segments
                .iter()
                .all(|segment| segment.buffer.size() == SEGMENT_HEIGHT as u64 * 256 * 4),
            "no old-FFT tile survives the rebuild start"
        );
        assert!(
            partial.allocated_segments() > 0,
            "the replacement is already partially drawn"
        );
        assert!(
            graphics.document_memory_usage().0.total_bytes() <= reference_memory,
            "peak rebuild allocation must not exceed a fresh build (no duplicate tile set)"
        );

        let progress = graphics.rebuild_progress();
        assert_eq!(progress.len(), 1);
        assert_eq!(progress[0].clip_id, 0);
        assert_eq!(progress[0].total, chunk_count as u64);
        assert_eq!(
            progress[0].processed, unit as u64,
            "one frame encodes one 15 ms-of-audio unit"
        );
        assert!(progress[0].percent() < 100);
        let summary = graphics.rebuild_summary();
        assert!(summary.is_active());
        assert_eq!(summary.clips, 1);
        assert_eq!(summary.processed, unit as u64);
        assert_eq!(summary.total, chunk_count as u64);

        // The next frame advances from where the last one stopped.
        let first_end = partial.end_index;
        graphics.process_with_budget(&device, &queue, &document, &BTreeSet::new(), Duration::ZERO);
        let second = graphics.clips.get(&0).unwrap();
        assert!(second.end_index > first_end, "redraw is progressive");
        assert!(
            second.end_index <= 2 * unit as isize,
            "work stays bounded by the 15 ms-of-audio unit"
        );

        // Finish, then every tile uses the new settings atomically.
        process_until_idle(&mut graphics, &device, &queue, &document);
        assert!(graphics.rebuild_progress().is_empty());
        assert!(!graphics.rebuild_summary().is_active());
        let published = graphics.clips.get(&0).unwrap();
        assert_eq!(published.fft_size, 256);
        assert_eq!(published.end_index, chunk_count as isize);
        assert!(!published.segments.is_empty());
        assert!(
            published
                .segments
                .iter()
                .all(|segment| { segment.buffer.size() == SEGMENT_HEIGHT as u64 * 256 * 4 }),
            "no tile mixes old and new FFT sizes"
        );
    }

    #[test]
    fn changing_settings_again_restarts_rebuild_progress() {
        let _ = env_logger::builder().is_test(true).try_init();
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping rebuild cancellation test");
            return;
        };

        let base = test_descriptor(128, 2);
        let unit = one_unit(&base);
        let chunk_count = 4 * unit + 2;
        let mut document = document_with_clip(base, chunk_count);
        let mut graphics = DocumentGraphics::new();
        process_until_idle(&mut graphics, &device, &queue, &document);

        // First change, partially rebuilt.
        std::sync::Arc::make_mut(document.clips.get_mut(&0).unwrap())
            .descriptor
            .fft_size = 256;
        graphics.process_with_budget(&device, &queue, &document, &BTreeSet::new(), Duration::ZERO);
        assert_eq!(graphics.rebuild_summary().processed, unit as u64);

        // Supersede it while in flight. The new job must restart from zero, so
        // this frame again advances by exactly one unit, not two.
        std::sync::Arc::make_mut(document.clips.get_mut(&0).unwrap())
            .descriptor
            .averaging_count = 4;
        graphics.process_with_budget(&device, &queue, &document, &BTreeSet::new(), Duration::ZERO);
        assert_eq!(
            graphics.rebuilds, 2,
            "each settings change starts a rebuild"
        );
        let progress = graphics.rebuild_progress();
        assert_eq!(progress.len(), 1, "only the newest rebuild remains");
        assert_eq!(progress[0].total, chunk_count as u64);
        assert_eq!(
            progress[0].processed, unit as u64,
            "superseded progress is discarded"
        );

        process_until_idle(&mut graphics, &device, &queue, &document);
        let published = graphics.clips.get(&0).unwrap();
        assert_eq!(published.fft_size, 256);
        assert_eq!(published.descriptor.averaging_count, 4);
        assert_eq!(published.end_index, chunk_count as isize);
        assert!(
            published
                .segments
                .iter()
                .all(|segment| segment.buffer.size() == SEGMENT_HEIGHT as u64 * 256 * 4),
            "all published tiles use the newest settings"
        );
    }

    #[test]
    fn deleting_a_clip_discards_its_pending_rebuild() {
        let _ = env_logger::builder().is_test(true).try_init();
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping rebuild deletion test");
            return;
        };

        let descriptor = test_descriptor(128, 2);
        let mut document = document_with_clip(descriptor.clone(), 4 * one_unit(&descriptor));
        let mut graphics = DocumentGraphics::new();
        process_until_idle(&mut graphics, &device, &queue, &document);

        // Start a rebuild but leave it incomplete.
        std::sync::Arc::make_mut(document.clips.get_mut(&0).unwrap())
            .descriptor
            .fft_size = 256;
        graphics.process_with_budget(&device, &queue, &document, &BTreeSet::new(), Duration::ZERO);
        assert!(!graphics.rebuild_progress().is_empty());

        // Deleting the clip releases the partial graphics and the pending job.
        document.clips.clear();
        graphics.process(&device, &queue, &document, &BTreeSet::new());
        assert!(graphics.clips.is_empty());
        assert!(graphics.pending.is_empty());
        assert!(graphics.rebuild_progress().is_empty());
        assert_eq!(graphics.document_memory_usage().0.total_bytes(), 0);
    }

    #[test]
    fn document_replacement_releases_pending_and_published_buffers() {
        let _ = env_logger::builder().is_test(true).try_init();
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping document replacement test");
            return;
        };

        let descriptor = test_descriptor(128, 2);
        let mut document = document_with_clip(descriptor.clone(), 4 * one_unit(&descriptor));
        let mut graphics = DocumentGraphics::new();
        process_until_idle(&mut graphics, &device, &queue, &document);

        // Leave a rebuild in flight with some rows already encoded.
        std::sync::Arc::make_mut(document.clips.get_mut(&0).unwrap())
            .descriptor
            .fft_size = 256;
        graphics.process_with_budget(&device, &queue, &document, &BTreeSet::new(), Duration::ZERO);
        assert!(!graphics.pending.is_empty());

        // Replace the document with one whose only clip has a different id.
        // The old clip's partial tiles and pending marker must both be
        // released; the replacement gets a fresh, empty graphics.
        let mut replacement = Document::new();
        let new_clip = document_with_clip(descriptor, 8).clips.remove(&0).unwrap();
        replacement.clips.insert(1, new_clip);
        graphics.process_with_budget(
            &device,
            &queue,
            &replacement,
            &BTreeSet::new(),
            Duration::ZERO,
        );

        assert!(
            !graphics.clips.contains_key(&0),
            "old published tiles released"
        );
        assert!(graphics.pending.is_empty(), "pending marker released");
        assert!(graphics.rebuild_progress().is_empty());
        assert!(graphics.clips.contains_key(&1));
        // Only the replacement's fixed working buffers remain; none of the old
        // clip's tiles are counted.
        let remaining = graphics.document_memory_usage().0;
        assert_eq!(remaining.tile_bytes, 0);
        assert!(remaining.total_bytes() > 0, "the replacement is allocated");

        // Removing everything releases the rest.
        graphics.process_with_budget(
            &device,
            &queue,
            &Document::new(),
            &BTreeSet::new(),
            Duration::ZERO,
        );
        assert!(graphics.clips.is_empty());
        assert_eq!(graphics.document_memory_usage().0.total_bytes(), 0);
    }

    #[test]
    fn incremental_rebuild_matches_a_fresh_build() {
        let _ = env_logger::builder().is_test(true).try_init();
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping rebuild equality test");
            return;
        };

        let new_descriptor = test_descriptor(256, 4);
        let chunk_count = 24;
        let document = document_with_clip(new_descriptor.clone(), chunk_count);

        // Reference: allocate the target settings directly from the start.
        let clip = document.clips.get(&0).unwrap();
        let mut reference = ClipGraphics::new(
            &device,
            Arc::new(PipelineCache::default()),
            new_descriptor.clone(),
            0,
        );
        for chunk in clip
            .chunks
            .range(clip.chunks.start_index()..clip.chunks.end_index())
        {
            let _ = reference.process(&device, &queue, chunk.as_ref());
        }
        assert_eq!(reference.end_index, chunk_count as isize);

        // Incremental: render the old settings, then rebuild through the
        // bounded per-frame path.
        let mut document = document_with_clip(test_descriptor(128, 2), chunk_count);
        let mut graphics = DocumentGraphics::new();
        process_until_idle(&mut graphics, &device, &queue, &document);
        std::sync::Arc::make_mut(document.clips.get_mut(&0).unwrap()).descriptor =
            new_descriptor.clone();
        process_until_idle(&mut graphics, &device, &queue, &document);

        let rebuilt = graphics.clips.get(&0).unwrap();
        assert_eq!(rebuilt.fft_size, 256);
        assert_eq!(rebuilt.end_index, chunk_count as isize);
        assert_eq!(rebuilt.segments.len(), reference.segments.len());
        for (incremental, fresh) in rebuilt.segments.iter().zip(reference.segments.iter()) {
            assert_eq!(incremental.first_row, fresh.first_row);
            assert_eq!(incremental.valid_rows, fresh.valid_rows);
            assert_eq!(
                read_buffer(
                    &device,
                    &queue,
                    &incremental.buffer,
                    incremental.buffer.size()
                ),
                read_buffer(&device, &queue, &fresh.buffer, fresh.buffer.size()),
                "the incremental rebuild must equal a fresh build"
            );
        }
    }

    /// Documented minimum rebuild throughput on a hardware adapter. `0108`
    /// requires the rebuild to run faster than realtime.
    const MIN_REBUILD_REALTIME_FACTOR: f64 = 1.0;
    /// Documented floor for software/CPU adapters. They are not the target
    /// GPU, so the measurement only proves the harness is not pathological;
    /// the target-GPU number is recorded by running the command below.
    const SOFTWARE_REBUILD_REALTIME_FACTOR: f64 = 0.5;

    /// Measure the incremental rebuild's throughput and per-frame time.
    ///
    /// Run explicitly, on the target GPU:
    ///
    /// ```text
    /// CARGO_TARGET_DIR=/home/eric/sdr/target \
    ///   cargo test -p sdr --release rebuild_throughput_measurement \
    ///   -- --ignored --nocapture
    /// ```
    ///
    /// The test selects the high-performance adapter, prints its backend, name
    /// and device type, and asserts a documented minimum realtime factor
    /// ([`MIN_REBUILD_REALTIME_FACTOR`] on hardware,
    /// [`SOFTWARE_REBUILD_REALTIME_FACTOR`] on a CPU adapter). It also asserts
    /// that no frame submitted more than [`MAX_UNITS_PER_FRAME`] units (the
    /// pacing bound from `0118`) and that the first, slowest, and p95 frame
    /// times stay within a small multiple of [`REBUILD_FRAME_BUDGET`], so a
    /// setup scheduling regression fails instead of only printing (ticket
    /// `0125`). Target-settings pipelines are warmed before timing; the cache
    /// makes repeat settings changes use the same pipelines. "Frames" here are
    /// `process` calls with
    /// the production 15 ms budget, not presentation frames; the per-frame wall
    /// time is therefore the CPU plus bounded device-wait time of one tick,
    /// and the final device drain is excluded from both the wall clock and the
    /// per-frame times.
    ///
    /// Two multi-second shapes are measured: the 20 MSPS broadcast-FM fixture
    /// (100 k-sample / 5 ms chunks, default 500 Hz FFT, 5 s of audio) and a
    /// 2.4 MSPS clip at the default 500 Hz FFT (12 k-sample chunks, 5 s).
    /// Both start from a published spectrogram at half the target FFT size and
    /// are rebuilt in place through the production frame budget.
    #[test]
    #[ignore = "throughput measurement; run explicitly with --ignored"]
    fn rebuild_throughput_measurement() {
        let _ = env_logger::builder().is_test(true).try_init();
        let Some((device, queue, adapter)) = gpu_with_info(wgpu::PowerPreference::HighPerformance)
        else {
            eprintln!("no GPU adapter, skipping rebuild throughput measurement");
            return;
        };

        measure_rebuild(
            &device,
            &queue,
            &adapter,
            "20 MSPS broadcast-FM, 100k chunks",
            20_000_000.0,
            100_000,
            65_536,
            8,
            1_000,
        );
        measure_rebuild(
            &device,
            &queue,
            &adapter,
            "2.4 MSPS default 500 Hz FFT, 12k chunks",
            2_400_000.0,
            12_000,
            8_192,
            8,
            1_000,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn measure_rebuild(
        device: &Device,
        queue: &Queue,
        adapter: &wgpu::AdapterInfo,
        label: &str,
        sample_rate: f64,
        chunk_size: usize,
        fft_size: usize,
        averaging_count: usize,
        chunk_count: usize,
    ) {
        let old_descriptor = ClipDescriptor {
            name: label.into(),
            frequency: 100e6,
            sample_rate,
            reference_time: 0.0,
            chunk_size,
            fft_size: fft_size / 2,
            averaging_count,
        };
        let target_descriptor = ClipDescriptor {
            fft_size,
            ..old_descriptor.clone()
        };
        let mut document = document_with_clip(old_descriptor, chunk_count);
        let mut graphics = DocumentGraphics::new();
        // Warm up outside the timed region: allocate the old tiles and the
        // device-side pipelines.
        process_until_idle(&mut graphics, device, queue, &document);
        let old_segments = graphics.clips.get(&0).unwrap().allocated_segments();
        assert!(old_segments > 0);

        std::sync::Arc::make_mut(document.clips.get_mut(&0).unwrap()).descriptor =
            target_descriptor;

        // Warm the target settings' device pipelines and the lazy spectrogram
        // outside the timed region. A rebuild at settings this process has
        // already rendered reuses the per-device cache (ticket 0125); this
        // mirrors changing a setting back and forth rather than compiling a
        // never-seen FFT size inside the first tick.
        {
            let target = document.clips.get(&0).unwrap().descriptor.clone();
            let mut warm = ClipGraphics::new(device, Arc::clone(&graphics.pipelines), target, 0);
            // Enough chunks to submit at least one batch, so the adapter's
            // first-use shader work happens outside the timed region too.
            let warm_chunks = batch_grouping(averaging_count).0 + 1;
            for index in 0..warm_chunks {
                let clip = document.clips.get(&0).unwrap();
                if let Some(chunk) = clip.chunks.get(index as isize) {
                    let _ = warm.process(device, queue, chunk.as_ref());
                }
            }
        }
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("warm target pipelines");

        let audio_seconds = chunk_count as f64 * chunk_size as f64 / sample_rate;
        let unit = chunks_for_target_ms(sample_rate, chunk_size, REBUILD_BUDGET_MS);
        let start = Instant::now();
        let mut frames = 0u64;
        let mut max_chunks_per_frame = 0u64;
        let mut frame_times = Vec::new();
        loop {
            let before = graphics.clips.get(&0).map_or(0, |clip| clip.end_index);
            let frame_start = Instant::now();
            graphics.process(device, queue, &document, &BTreeSet::new());
            frame_times.push(frame_start.elapsed());
            let after = graphics.clips.get(&0).map_or(before, |clip| clip.end_index);
            max_chunks_per_frame =
                max_chunks_per_frame.max(after.saturating_sub(before).max(0) as u64);
            frames += 1;
            if graphics.rebuild_progress().is_empty() {
                break;
            }
            assert!(frames < 100_000, "rebuild did not converge");
        }
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("rebuild drain");
        let wall = start.elapsed();

        let mut sorted_times = frame_times.clone();
        sorted_times.sort();
        let max_frame = sorted_times.last().copied().unwrap_or_default();
        let p95_frame = sorted_times[sorted_times.len() * 95 / 100];
        let realtime_factor = audio_seconds / wall.as_secs_f64();

        eprintln!(
            "rebuild {label}: {chunk_count} chunks = {audio_seconds:.3} s audio in \
             {wall:?} ({realtime_factor:.2}x realtime), {frames} frames, \
             max {max_frame:?} p95 {p95_frame:?} per frame, \
             max {max_chunks_per_frame} chunks/frame, fft {fft_size}, \
             averaging {averaging_count}, adapter {:?} {} ({:?})",
            adapter.backend, adapter.name, adapter.device_type
        );

        // Deterministic pacing bound: no frame may submit more than the hard
        // unit cap, independent of CPU speed.
        assert!(
            max_chunks_per_frame <= (MAX_UNITS_PER_FRAME * unit) as u64,
            "one frame submitted {max_chunks_per_frame} chunks, more than {} units of {unit}",
            MAX_UNITS_PER_FRAME
        );
        // Frame-time bound derived from the rebuild budget: the device wait is
        // capped by the budget and the unit cap bounds GPU work, so a bounded
        // setup leaves a small multiple of the budget. Before setup caching the
        // first tick paid ~258 ms of pipeline compilation here.
        const MAX_FRAME_BUDGET_MULTIPLE: u32 = 4;
        const P95_FRAME_BUDGET_MULTIPLE: u32 = 2;
        let first_frame = frame_times.first().copied().unwrap_or_default();
        assert!(
            first_frame <= REBUILD_FRAME_BUDGET * MAX_FRAME_BUDGET_MULTIPLE,
            "the first rebuild frame took {first_frame:?}, more than \
             {MAX_FRAME_BUDGET_MULTIPLE}x the {REBUILD_FRAME_BUDGET:?} budget"
        );
        assert!(
            max_frame <= REBUILD_FRAME_BUDGET * MAX_FRAME_BUDGET_MULTIPLE,
            "slowest rebuild frame took {max_frame:?}, more than \
             {MAX_FRAME_BUDGET_MULTIPLE}x the {REBUILD_FRAME_BUDGET:?} budget"
        );
        assert!(
            p95_frame <= REBUILD_FRAME_BUDGET * P95_FRAME_BUDGET_MULTIPLE,
            "p95 rebuild frame took {p95_frame:?}, more than \
             {P95_FRAME_BUDGET_MULTIPLE}x the {REBUILD_FRAME_BUDGET:?} budget"
        );
        // Throughput assertion. A CPU adapter is not the target GPU, so it
        // gets a documented lower floor (the test still reports the number).
        let software = adapter.device_type == wgpu::DeviceType::Cpu;
        let minimum = if software {
            SOFTWARE_REBUILD_REALTIME_FACTOR
        } else {
            MIN_REBUILD_REALTIME_FACTOR
        };
        assert!(
            realtime_factor >= minimum,
            "rebuild throughput {realtime_factor:.2}x realtime is below the documented \
             minimum {minimum:.2}x for adapter {:?} {} ({:?})",
            adapter.backend,
            adapter.name,
            adapter.device_type
        );
    }

    fn gpu_with_info(
        power_preference: wgpu::PowerPreference,
    ) -> Option<(Device, Queue, wgpu::AdapterInfo)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference,
            ..Default::default()
        }))
        .ok()?;
        let info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("sdr waterfall chain test"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok()?;
        Some((device, queue, info))
    }

    fn gpu() -> Option<(Device, Queue)> {
        gpu_with_info(wgpu::PowerPreference::default())
            .map(|(device, queue, _info)| (device, queue))
    }

    /// Blocking readback of `bytes` from `buffer`, for tests only.
    fn read_buffer(device: &Device, queue: &Queue, buffer: &Buffer, bytes: u64) -> Vec<u8> {
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test readback"),
            size: bytes,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test readback"),
        });
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, bytes);
        queue.submit([encoder.finish()]);

        let slice = staging.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            sender.send(result).ok();
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("readback poll");
        receiver.recv().expect("readback callback").expect("map");
        let data = slice
            .get_mapped_range()
            .expect("readback mapped range")
            .to_vec();
        staging.unmap();
        data
    }

    fn read_levels(device: &Device, queue: &Queue, buffer: &Buffer) -> [f32; 4] {
        let data = read_buffer(device, queue, buffer, LEVEL_BUFFER_BYTES);
        let values: &[f32] = bytemuck::cast_slice(&data);
        [values[0], values[1], values[2], values[3]]
    }

    /// Sequential CPU reference for the GPU level pass.
    fn cpu_levels(alpha: f32, rows: &[(f32, f32)]) -> [f32; 4] {
        let mut min_db = f32::NAN;
        let mut max_db = f32::NAN;
        for &(new_min, new_max) in rows {
            let new_min = new_min.clamp(DB_FLOOR, DB_CEILING);
            let new_max = new_max.clamp(DB_FLOOR, DB_CEILING);
            if min_db.is_finite() && max_db.is_finite() && min_db <= max_db {
                min_db += alpha * (new_min - min_db);
                max_db += alpha * (new_max - max_db);
            } else {
                min_db = new_min;
                max_db = new_max;
            }
            if max_db - min_db < 1.0 {
                max_db = min_db + 1.0;
            }
        }
        let display_min = if min_db.is_finite() {
            min_db
        } else {
            DEFAULT_MIN_DB
        };
        let display_max = if max_db.is_finite() && max_db > display_min {
            max_db
        } else {
            DEFAULT_MAX_DB
        };
        [min_db, max_db, display_min, display_max]
    }

    /// Runs batches of two quantile pairs through [SpectrogramLevels].
    fn gpu_levels(
        device: &Device,
        queue: &Queue,
        alpha: f32,
        batches: &[[(f32, f32); 2]],
    ) -> [f32; 4] {
        let levels = SpectrogramLevels::new(device, alpha, DB_FLOOR, DB_CEILING);
        let quantiles = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test quantiles"),
            size: 2 * 2 * F32_BYTES,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        for batch in batches {
            let values: Vec<f32> = batch.iter().flat_map(|pair| [pair.0, pair.1]).collect();
            queue.write_buffer(&quantiles, 0, bytemuck::cast_slice(&values));
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("test levels"),
            });
            levels.encode(device, &quantiles, 2, &mut encoder);
            queue.submit([encoder.finish()]);
        }
        read_levels(device, queue, levels.buffer())
    }

    #[test]
    fn level_smoothing_matches_the_sequential_cpu_reference() {
        let _ = env_logger::builder().is_test(true).try_init();
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping level equivalence test");
            return;
        };

        // A fixed sequence covering initialization, EMA convergence, the 1 dB
        // span, and out-of-range clamping.
        let batches: [[(f32, f32); 2]; 6] = [
            [(-120.0, -30.0), (-118.0, -28.0)],
            [(-100.0, -20.0), (-80.0, -10.0)],
            [(-200.0, 5.0), (-50.1, -50.05)],
            [(-60.0, -60.0), (-59.0, -58.0)],
            [(-140.0, 0.0), (-139.5, -0.5)],
            [(-90.0, -40.0), (-89.0, -39.0)],
        ];
        let alpha = 0.125f32;
        let gpu = gpu_levels(&device, &queue, alpha, &batches);
        let rows: Vec<(f32, f32)> = batches.iter().flatten().copied().collect();
        let cpu = cpu_levels(alpha, &rows);

        // Both sides run the same ordered f32 operations. WGSL forbids
        // reassociation, but a backend may still contract the multiply-add, so
        // allow 1e-4 dB; the values are bit-identical on the software adapter
        // used by the test suite.
        const TOLERANCE: f32 = 1e-4;
        for (index, (gpu_value, cpu_value)) in gpu.iter().zip(cpu.iter()).enumerate() {
            assert!(
                (gpu_value - cpu_value).abs() <= TOLERANCE,
                "level {index} differs: GPU {gpu_value} vs CPU {cpu_value} (tolerance {TOLERANCE})"
            );
        }
        assert!(gpu[2].is_finite() && gpu[3].is_finite());
        assert!(gpu[3] - gpu[2] >= 1.0 - TOLERANCE);
    }

    #[test]
    fn level_state_starts_at_the_draw_fallback() {
        let _ = env_logger::builder().is_test(true).try_init();
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping level fallback test");
            return;
        };
        let levels = SpectrogramLevels::new(&device, 0.25, DB_FLOOR, DB_CEILING);
        let values = read_levels(&device, &queue, levels.buffer());
        assert!(values[0].is_nan() && values[1].is_nan());
        assert_eq!(values[2], DEFAULT_MIN_DB);
        assert_eq!(values[3], DEFAULT_MAX_DB);
    }

    #[test]
    #[ignore = "timing measurement; run explicitly with --ignored"]
    fn level_readback_wait_measurement() {
        let _ = env_logger::builder().is_test(true).try_init();
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping level wait measurement");
            return;
        };

        // The removed path forced a device-wide wait per batch: submit, then
        // map and block. The current path only submits, so a run of batches
        // queues without a round trip. Measure both on the same device.
        let source = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wait measurement source"),
            size: 16,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wait measurement staging"),
            size: 16,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let batches = 64u32;

        let start = Instant::now();
        for _ in 0..batches {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wait measurement"),
            });
            encoder.copy_buffer_to_buffer(&source, 0, &staging, 0, 16);
            queue.submit([encoder.finish()]);
            let slice = staging.slice(..);
            let (sender, receiver) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| {
                sender.send(result).ok();
            });
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("poll");
            receiver.recv().expect("callback").expect("map");
            drop(slice.get_mapped_range().expect("mapped range"));
            staging.unmap();
        }
        let with_wait = start.elapsed();

        let start = Instant::now();
        for _ in 0..batches {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wait measurement"),
            });
            encoder.copy_buffer_to_buffer(&source, 0, &staging, 0, 16);
            queue.submit([encoder.finish()]);
        }
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("drain");
        let without_wait = start.elapsed();

        eprintln!(
            "levels: {batches} batches with per-batch readback wait {with_wait:?}; \
             submit only {without_wait:?}"
        );
    }

    #[test]
    fn waterfall_tiles_share_their_boundary_row() {
        let _ = env_logger::builder().is_test(true).try_init();
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping waterfall tile test");
            return;
        };

        let descriptor = ClipDescriptor {
            name: "Test".into(),
            frequency: 0.0,
            sample_rate: 48_000.0,
            reference_time: 0.0,
            chunk_size: 128,
            fft_size: 128,
            averaging_count: 2,
        };
        let mut graphics = ClipGraphics::new(
            &device,
            Arc::new(PipelineCache::default()),
            descriptor.clone(),
            0,
        );
        let data: Box<[Complex<f32>]> = (0..descriptor.chunk_size)
            .map(|index| {
                let phase =
                    std::f32::consts::TAU * 1_000.0 * index as f32 / descriptor.sample_rate as f32;
                Complex::new(0.5 * phase.cos(), 0.5 * phase.sin())
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let data = RawIqSamples::CF32(data);

        // Each chunk produces one display row, so this fills the first tile
        // and starts the second one.
        let chunks = SEGMENT_HEIGHT as usize + 1;
        for _ in 0..chunks {
            let _ = graphics.process(&device, &queue, &data);
        }

        assert_eq!(graphics.segments.len(), 2, "the second tile should start");
        let first = graphics.segments[0].clone();
        let second = graphics.segments[1].clone();
        assert_eq!(first.valid_rows, SEGMENT_HEIGHT);
        assert_eq!(second.valid_rows, 2);
        assert_eq!(
            second.first_row,
            first.first_row + SEGMENT_HEIGHT as u64 - 1,
            "the second tile starts with a duplicate of the first tile's last row"
        );
        assert_eq!(graphics.next_row, chunks as u64);
    }

    #[test]
    fn expiry_drops_old_tiles_without_rebuilding() {
        let _ = env_logger::builder().is_test(true).try_init();
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping expiry rebuild test");
            return;
        };

        let descriptor = test_descriptor(128, 2);
        let data: Box<[Complex<f32>]> = (0..descriptor.chunk_size)
            .map(|_index| Complex::new(0.5, 0.0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let chunk = crate::document::Chunk::new(RawIqSamples::CF32(data));
        let mut active = crate::document::ActiveDocument::new();
        let mut clip = crate::document::Clip {
            descriptor: descriptor.clone(),
            chunks: crate::chunked_deque::ChunkedDeque::new(),
        };
        let total_chunks = SEGMENT_HEIGHT as usize + 4;
        for _ in 0..total_chunks {
            clip.chunks.push_back(chunk.clone());
        }
        active.document.clips.insert(0, std::sync::Arc::new(clip));

        let mut graphics = DocumentGraphics::new();
        process_until_idle(&mut graphics, &device, &queue, &active.document);
        let end_before = graphics.clips.get(&0).unwrap().end_index;
        let segments_before = graphics.clips.get(&0).unwrap().segments.len();
        assert_eq!(segments_before, 2, "the clip should fill two tiles");
        assert_eq!(graphics.rebuilds, 0);

        // Expire through the end of the first tile.
        let retain_index = SEGMENT_HEIGHT as isize + 1;
        let retain_time = descriptor.time(retain_index as f64);
        active.expire(retain_time);
        assert_eq!(
            active.document.clips.get(&0).unwrap().chunks.start_index(),
            retain_index
        );

        graphics.process_expiry(&active.document, retain_time);
        {
            let tracked = graphics.clips.get(&0).unwrap();
            assert_eq!(tracked.start_index, retain_index);
            assert_eq!(
                tracked.end_index, end_before,
                "expiry does not change the clip's end index"
            );
            assert!(
                tracked.segments.len() < segments_before,
                "the expired tile should be dropped"
            );
        }
        assert_eq!(graphics.rebuilds, 0, "process_expiry never rebuilds");

        // The following frame must neither rebuild nor encode a retained
        // chunk: only the new start index was forwarded.
        graphics.process(&device, &queue, &active.document, &BTreeSet::new());
        assert_eq!(
            graphics.rebuilds, 0,
            "forwarded expiry must not rebuild the clip"
        );
        let tracked = graphics.clips.get(&0).unwrap();
        assert_eq!(
            tracked.end_index, end_before,
            "no retained chunk should be encoded again"
        );
        assert!(
            tracked.segments.len() < segments_before,
            "the retained tile is kept and the expired one is gone"
        );

        // A steady follow-up frame also stays rebuild-free.
        graphics.process(&device, &queue, &active.document, &BTreeSet::new());
        assert_eq!(graphics.rebuilds, 0);
    }

    #[test]
    fn changing_settings_rebuilds_tiles_without_stale_rows() {
        let _ = env_logger::builder().is_test(true).try_init();
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping waterfall settings rebuild test");
            return;
        };

        let descriptor = test_descriptor(128, 2);
        let data: Box<[Complex<f32>]> = (0..descriptor.chunk_size)
            .map(|_index| Complex::new(0.5, 0.0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let chunk = crate::document::Chunk::new(RawIqSamples::CF32(data));
        let mut clip = crate::document::Clip {
            descriptor: descriptor.clone(),
            chunks: crate::chunked_deque::ChunkedDeque::new(),
        };
        for _ in 0..4 {
            clip.chunks.push_back(chunk.clone());
        }
        let mut document = Document::new();
        document.clips.insert(0, std::sync::Arc::new(clip));

        let mut graphics = DocumentGraphics::new();
        process_until_idle(&mut graphics, &device, &queue, &document);

        let before = graphics.clips.get(&0).unwrap();
        assert_eq!(before.fft_size, 128);
        assert!(!before.segments.is_empty());
        let previous_start = before.start_index;
        let previous_end = before.end_index;
        let previous_reference_time = before.descriptor.reference_time;
        assert!(
            before
                .segments
                .iter()
                .all(|segment| { segment.buffer.size() == SEGMENT_HEIGHT as u64 * 128 * 4 })
        );

        // Change only the FFT size; the chunks themselves are unchanged.
        let clip = document.clips.get_mut(&0).unwrap();
        std::sync::Arc::make_mut(clip).descriptor.fft_size = 256;
        process_until_idle(&mut graphics, &device, &queue, &document);
        assert_eq!(
            graphics.rebuilds, 1,
            "a genuine settings change rebuilds the clip once"
        );

        let after = graphics.clips.get(&0).unwrap();
        assert_eq!(after.fft_size, 256);
        assert_eq!(after.start_index, previous_start);
        assert_eq!(after.end_index, previous_end);
        assert_eq!(after.descriptor.reference_time, previous_reference_time);
        assert!(
            after
                .segments
                .iter()
                .all(|segment| { segment.buffer.size() == SEGMENT_HEIGHT as u64 * 256 * 4 }),
            "every retained tile must use the new FFT size"
        );
        assert!(
            !after.segments.is_empty(),
            "retained chunks were re-encoded"
        );
        assert_eq!(
            after.row_time(after.segments.front().unwrap().first_row),
            previous_reference_time,
            "the rendered time range starts where it did before"
        );
    }

    #[test]
    fn waterfall_chain_produces_adaptive_rows() {
        let _ = env_logger::builder().is_test(true).try_init();
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping waterfall chain test");
            return;
        };

        let descriptor = ClipDescriptor {
            name: "Test".into(),
            frequency: 100e6,
            sample_rate: 2.4e6,
            reference_time: 0.0,
            chunk_size: 12_000,
            fft_size: 8192,
            averaging_count: 3,
        };
        let mut graphics = ClipGraphics::new(
            &device,
            Arc::new(PipelineCache::default()),
            descriptor.clone(),
            0,
        );
        let data: Box<[Complex<f32>]> = (0..descriptor.chunk_size)
            .map(|index| {
                let phase = std::f32::consts::TAU * 100_000.0 * index as f32
                    / descriptor.sample_rate as f32;
                Complex::new(0.5 * phase.cos(), 0.5 * phase.sin())
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let data = RawIqSamples::CF32(data);

        for _ in 0..16 {
            let _ = graphics.process(&device, &queue, &data);
        }

        assert!(!graphics.segments.is_empty(), "a tile should be created");
        let segment = graphics.segments.back().unwrap();
        assert!(segment.valid_rows > 0, "the tile should have rows");
        assert!(
            segment.valid_rows <= SEGMENT_HEIGHT,
            "rows must fit in one tile"
        );
        let levels = read_levels(&device, &queue, graphics.levels.buffer());
        assert!(
            levels[0].is_finite() && levels[1].is_finite(),
            "adaptive levels should be initialized"
        );
        assert!(
            levels[3] > levels[2],
            "adaptive display range should be non-empty"
        );
        assert_eq!(graphics.end_index, 16);
    }
}
