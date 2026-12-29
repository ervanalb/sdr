//! Clipboard payload and operations for clips.
//!
//! Copied clips are transient resolved snapshots of metadata plus immutable
//! chunk handles, so a copy is cheap and remains stable if the recording later
//! appends to the source clip. Pasting registers those chunks under fresh IDs
//! in the current document repository and allocates fresh clip IDs, shifting
//! every clip by the same time delta.

use crate::{
    clip_convert::ConvertPrefill,
    core_state::CoreState,
    document::{ClipData, ClipId, Document},
};
use std::collections::BTreeSet;

/// A clip's selection region remembered by resolved snapshot for conversion
/// on paste.
#[derive(Clone, Debug)]
pub struct ClipboardRegion {
    pub prefill: ConvertPrefill,
    pub clip: ClipData,
}

/// Clips or a clip selection region remembered by the last copy or cut.
#[derive(Clone, Debug, Default)]
pub struct ClipClipboard {
    clips: Vec<ClipData>,
    region: Option<ClipboardRegion>,
    anchor_time: f64,
    text: Option<String>,
}

impl ClipClipboard {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.clips.is_empty() && self.region.is_none()
    }

    pub fn clip_count(&self) -> usize {
        self.clips.len() + usize::from(self.region.is_some())
    }

    pub fn region(&self) -> Option<&ClipboardRegion> {
        self.region.as_ref()
    }

    /// Whether copied clips or the copied region come from transmit clips.
    pub fn has_transmit_clips(&self) -> bool {
        self.clips
            .iter()
            .any(|clip| clip.descriptor.direction == crate::document::ClipDirection::Transmit)
            || self.region.as_ref().is_some_and(|region| {
                region.clip.descriptor.direction == crate::document::ClipDirection::Transmit
            })
    }

    pub fn text(&self) -> Option<&str> {
        self.text.as_deref()
    }

    pub fn matches_text(&self, text: &str) -> bool {
        self.text.as_deref() == Some(text)
    }

    pub fn clear(&mut self) {
        self.clips.clear();
        self.region = None;
        self.anchor_time = 0.0;
        self.text = None;
    }

    pub fn copy_region(&mut self, prefill: ConvertPrefill, clip: ClipData) {
        let text = if clip.descriptor.name.is_empty() {
            "SDR clip region".to_string()
        } else {
            format!("{} region", clip.descriptor.name)
        };
        self.clips.clear();
        self.anchor_time = 0.0;
        self.region = Some(ClipboardRegion { prefill, clip });
        self.text = Some(text);
    }

    /// Copy the clips named by `clip_ids`, resolving each through `resolve`.
    pub fn copy_resolved(
        &mut self,
        clip_ids: &BTreeSet<ClipId>,
        mut resolve: impl FnMut(ClipId) -> Option<ClipData>,
    ) -> Vec<ClipId> {
        let mut copied = Vec::new();
        let mut clips = Vec::new();
        let mut anchor = f64::INFINITY;
        for clip_id in clip_ids {
            let Some(clip) = resolve(*clip_id) else {
                continue;
            };
            let start = clip.descriptor.time(clip.chunks.start_index() as f64);
            if !start.is_finite() {
                continue;
            }
            anchor = anchor.min(start);
            copied.push(*clip_id);
            clips.push(clip);
        }
        if clips.is_empty() {
            return Vec::new();
        }
        let mut text = clips
            .iter()
            .map(|clip| clip.descriptor.name.clone())
            .collect::<Vec<_>>()
            .join("\n");
        if text.is_empty() {
            text = format!("SDR clip{}", if clips.len() == 1 { "" } else { "s" });
        }
        self.clips = clips;
        self.region = None;
        self.anchor_time = anchor;
        self.text = Some(text);
        copied
    }

    /// Copy clips directly from `document`, using `chunk` to resolve immutable
    /// chunk IDs.
    pub fn copy(
        &mut self,
        document: &Document,
        clip_ids: &BTreeSet<ClipId>,
        chunk: impl Fn(crate::document::ChunkId) -> Option<crate::document::Chunk>,
    ) -> Vec<ClipId> {
        self.copy_resolved(clip_ids, |clip_id| {
            let clip = document.clips.get(&clip_id)?;
            crate::document::resolve_clip(clip, &chunk)
        })
    }

    /// Paste copied clips into `state` with their earliest retained data start
    /// at `at_time`. Each clip gets a fresh ID and its chunks are registered
    /// under fresh IDs in the current document repository.
    pub fn paste(&self, state: &mut CoreState, at_time: f64) -> Vec<ClipId> {
        if self.clips.is_empty() || !at_time.is_finite() {
            return Vec::new();
        }
        let shift = at_time - self.anchor_time;
        if !shift.is_finite() {
            return Vec::new();
        }
        for clip in &self.clips {
            if !(clip.descriptor.reference_time + shift).is_finite() {
                return Vec::new();
            }
        }
        let mut pasted = Vec::with_capacity(self.clips.len());
        for clip in &self.clips {
            let mut pasted_clip = clip.clone();
            pasted_clip.descriptor.reference_time += shift;
            pasted.push(state.insert_clip_data(pasted_clip));
        }
        pasted
    }
}

/// Cut every inactive selected clip into `clipboard` and remove it from the
/// document. Returns whether the document changed.
pub fn cut_selection(
    state: &mut CoreState,
    clipboard: &mut ClipClipboard,
    selection: &mut BTreeSet<ClipId>,
) -> bool {
    let active = state.active_clips();
    let cuttable: BTreeSet<ClipId> = selection
        .iter()
        .copied()
        .filter(|clip_id| state.document.clips.contains_key(clip_id) && !active.contains(clip_id))
        .collect();
    if cuttable.is_empty() {
        return false;
    }
    let copied = clipboard.copy_resolved(&cuttable, |clip_id| state.resolve_clip(clip_id));
    if copied.is_empty() {
        return false;
    }
    let ids: Vec<ClipId> = cuttable.iter().copied().collect();
    let (removed, _) = state.delete_clips(&ids);
    if removed.is_empty() {
        return false;
    }
    selection.retain(|clip_id| active.contains(clip_id));
    true
}
