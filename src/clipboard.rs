//! Clipboard payload and operations for clips.
//!
//! Copied clips keep their descriptors and chunk data by reference, so a copy
//! is cheap and remains a stable snapshot even if the recording later appends
//! to the source clip. Pasting allocates fresh document-scoped clip IDs and
//! shifts every clip by the same time delta, preserving relative timing across
//! a multi-clip selection.
//!
//! The clipboard also carries a plain-text description of the copied clips.
//! The GUI places that text on the system clipboard so pasting into a text
//! field works and so a paste can tell whether the system clipboard still holds
//! the clip payload or text copied from somewhere else.

use crate::clip_convert::ConvertPrefill;
use crate::document::{ActiveDocument, Clip, ClipId, Document};
use std::collections::BTreeSet;
use std::sync::Arc;

/// A clip's selection region remembered by reference for conversion on paste.
#[derive(Clone, Debug)]
pub struct ClipboardRegion {
    pub prefill: ConvertPrefill,
    /// Snapshot of the source clip sharing its descriptor and chunk data.
    pub clip: Arc<Clip>,
}

/// Clips or a clip selection region remembered by the last copy or cut.
#[derive(Clone, Debug, Default)]
pub struct ClipClipboard {
    clips: Vec<Arc<Clip>>,
    /// A copied selection region, converted into a new clip on paste.
    region: Option<ClipboardRegion>,
    /// Earliest retained clip start time when the clips were copied.
    anchor_time: f64,
    text: Option<String>,
}

impl ClipClipboard {
    /// Create an empty clipboard.
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether the clipboard holds clip data.
    pub fn is_empty(&self) -> bool {
        self.clips.is_empty() && self.region.is_none()
    }

    /// Number of clips or regions currently held.
    pub fn clip_count(&self) -> usize {
        self.clips.len() + usize::from(self.region.is_some())
    }

    /// The copied selection region, if any.
    pub fn region(&self) -> Option<&ClipboardRegion> {
        self.region.as_ref()
    }

    /// Plain-text representation written to the system clipboard alongside
    /// the clip payload.
    pub fn text(&self) -> Option<&str> {
        self.text.as_deref()
    }

    /// Whether `text` is the text representation of this clipboard payload.
    /// Returns false when the clipboard is empty or holds unrelated text.
    pub fn matches_text(&self, text: &str) -> bool {
        self.text.as_deref() == Some(text)
    }

    /// Drop the clip payload so a later paste is a no-op.
    pub fn clear(&mut self) {
        self.clips.clear();
        self.region = None;
        self.anchor_time = 0.0;
        self.text = None;
    }

    /// Remember a clip selection region by reference. Pasting opens the
    /// conversion dialog for this region instead of inserting clips directly.
    pub fn copy_region(&mut self, prefill: ConvertPrefill, clip: Arc<Clip>) {
        let mut text = if clip.descriptor.name.is_empty() {
            "SDR clip region".to_string()
        } else {
            format!("{} region", clip.descriptor.name)
        };
        if text.is_empty() {
            text = "SDR clip region".to_string();
        }
        self.clips.clear();
        self.anchor_time = 0.0;
        self.region = Some(ClipboardRegion { prefill, clip });
        self.text = Some(text);
    }

    /// Copy the clips named by `clip_ids` from `document`. Missing IDs are
    /// ignored. Returns the IDs actually copied in ascending order. Copying an
    /// empty selection leaves the existing clipboard unchanged.
    pub fn copy(&mut self, document: &Document, clip_ids: &BTreeSet<ClipId>) -> Vec<ClipId> {
        let mut copied = Vec::new();
        let mut clips = Vec::new();
        let mut anchor = f64::INFINITY;
        for clip_id in clip_ids {
            let Some(clip) = document.clips.get(clip_id) else {
                continue;
            };
            let start = clip.descriptor.time(clip.chunks.start_index() as f64);
            if !start.is_finite() {
                continue;
            }
            anchor = anchor.min(start);
            copied.push(*clip_id);
            clips.push(Arc::clone(clip));
        }
        if clips.is_empty() {
            return Vec::new();
        }
        let mut text = clips
            .iter()
            .map(|clip| clip.descriptor.name.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        if text.is_empty() {
            // egui-winit does not emit a paste event for empty system
            // clipboard text, so an all-empty-name selection still needs a
            // non-empty marker to round-trip through the clipboard.
            text = format!("SDR clip{}", if clips.len() == 1 { "" } else { "s" });
        }
        self.clips = clips;
        self.region = None;
        self.anchor_time = anchor;
        self.text = Some(text);
        copied
    }

    /// Paste the copied clips into `document` with their earliest retained data
    /// start at `at_time`. Relative timing between clips is preserved; each
    /// clip gets a fresh ID and shares chunk data with the snapshot. Returns
    /// the new clip IDs in paste order, or empty when there is nothing to paste
    /// or the resulting descriptor would not be finite.
    pub fn paste(&self, document: &mut ActiveDocument, at_time: f64) -> Vec<ClipId> {
        if self.clips.is_empty() || !at_time.is_finite() {
            return Vec::new();
        }
        let shift = at_time - self.anchor_time;
        if !shift.is_finite() {
            return Vec::new();
        }
        // Validate every descriptor before inserting anything so a non-finite
        // result cannot leave a partial paste behind.
        for clip in &self.clips {
            if !(clip.descriptor.reference_time + shift).is_finite() {
                return Vec::new();
            }
        }
        let mut pasted = Vec::with_capacity(self.clips.len());
        for clip in &self.clips {
            let mut pasted_clip = Clip {
                descriptor: clip.descriptor.clone(),
                chunks: clip.chunks.clone(),
            };
            pasted_clip.descriptor.reference_time += shift;
            let clip_id = document.insert_clip(Arc::new(pasted_clip));
            pasted.push(clip_id);
        }
        pasted
    }
}

/// Cut every inactive selected clip into `clipboard` and remove it from the
/// document. Active recording clips stay in the selection and are not copied.
/// Returns whether the document changed.
pub fn cut_selection(
    document: &mut ActiveDocument,
    clipboard: &mut ClipClipboard,
    selection: &mut BTreeSet<ClipId>,
) -> bool {
    let cuttable: BTreeSet<ClipId> = selection
        .iter()
        .copied()
        .filter(|clip_id| {
            document.document.clips.contains_key(clip_id)
                && !document.active_clips.contains(clip_id)
        })
        .collect();
    if cuttable.is_empty() {
        return false;
    }
    let copied = clipboard.copy(&document.document, &cuttable);
    if copied.is_empty() {
        return false;
    }
    let removed = document.delete_selection(selection);
    if !removed {
        return false;
    }
    // `delete_selection` already removed the inactive clips and left active
    // clips selected. Return true because the copy succeeded even if a clip
    // vanished concurrently (not possible in the single-owner core).
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunked_deque::ChunkedDeque;
    use crate::document::{Chunk, ClipDescriptor};
    use crate::hardware::RawIqSamples;
    use num_complex::Complex;

    fn descriptor(name: &str, reference_time: f64) -> ClipDescriptor {
        ClipDescriptor {
            name: name.to_string(),
            frequency: 100e6,
            sample_rate: 2.4e6,
            reference_time,
            chunk_size: 4,
            fft_size: 8192,
            averaging_count: 8,
        }
    }

    fn clip(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        name: &str,
        reference_time: f64,
        seed: u64,
    ) -> Clip {
        let mut chunks = ChunkedDeque::new();
        let samples = (0..4)
            .map(|index| Complex::new((seed + index) as f32, 0.0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        chunks.push_back(Chunk::upload(device, queue, &RawIqSamples::CF32(samples)));
        Clip {
            descriptor: descriptor(name, reference_time),
            chunks,
        }
    }

    fn document_with(clips: &[Clip]) -> ActiveDocument {
        let mut document = ActiveDocument::new();
        for clip in clips {
            document.insert_clip(Arc::new(clip.clone()));
        }
        document
    }

    fn start_time(document: &ActiveDocument, clip_id: ClipId) -> f64 {
        let clip = &document.document.clips[&clip_id];
        clip.descriptor.time(clip.chunks.start_index() as f64)
    }

    #[test]
    fn copy_and_paste_allocates_new_ids_and_preserves_relative_timing() {
        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping clipboard test");
            return;
        };
        let mut document = document_with(&[
            clip(&device, &queue, "first", 1.0, 1),
            clip(&device, &queue, "second", 3.0, 2),
        ]);
        let mut clipboard = ClipClipboard::new();
        let copied = clipboard.copy(&document.document, &BTreeSet::from([0, 1]));
        assert_eq!(copied, vec![0, 1]);
        assert_eq!(clipboard.clip_count(), 2);
        assert_eq!(clipboard.text(), Some("first\nsecond"));

        let pasted = clipboard.paste(&mut document, 10.0);
        assert_eq!(pasted.len(), 2);
        assert!(pasted.iter().all(|id| !copied.contains(id)));
        // Earliest clip now starts at the paste time; the second keeps its
        // two-second offset from the first.
        assert!((start_time(&document, pasted[0]) - 10.0).abs() < 1e-12);
        assert!((start_time(&document, pasted[1]) - 12.0).abs() < 1e-12);
        assert_eq!(document.document.clips[&pasted[0]].descriptor.name, "first");
        assert_eq!(
            document.document.clips[&pasted[1]].descriptor.name,
            "second"
        );
        // Chunk data is shared with the snapshot rather than duplicated.
        assert_eq!(
            document.document.clips[&0]
                .chunks
                .get(0)
                .unwrap()
                .allocation_id(),
            document.document.clips[&pasted[0]]
                .chunks
                .get(0)
                .unwrap()
                .allocation_id()
        );
    }

    #[test]
    fn pasting_an_empty_clipboard_or_invalid_time_is_a_noop() {
        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping clipboard test");
            return;
        };
        let mut document = document_with(&[clip(&device, &queue, "first", 1.0, 1)]);
        let clipboard = ClipClipboard::new();
        assert!(clipboard.paste(&mut document, 5.0).is_empty());
        assert_eq!(document.document.clips.len(), 1);
        assert!(clipboard.paste(&mut document, f64::NAN).is_empty());
        assert_eq!(document.document.clips.len(), 1);
    }

    #[test]
    fn copy_ignores_missing_ids_and_empty_copy_keeps_previous_payload() {
        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping clipboard test");
            return;
        };
        let document = document_with(&[clip(&device, &queue, "first", 1.0, 1)]);
        let mut clipboard = ClipClipboard::new();
        assert!(
            clipboard
                .copy(&document.document, &BTreeSet::new())
                .is_empty()
        );
        assert!(clipboard.is_empty());

        assert_eq!(
            clipboard.copy(&document.document, &BTreeSet::from([7])),
            Vec::<ClipId>::new()
        );
        assert!(clipboard.is_empty());

        assert_eq!(
            clipboard.copy(&document.document, &BTreeSet::from([0])),
            vec![0]
        );
        assert!(
            clipboard
                .copy(&document.document, &BTreeSet::from([99]))
                .is_empty()
        );
        assert_eq!(clipboard.clip_count(), 1);
        assert!(clipboard.matches_text("first"));
        assert!(!clipboard.matches_text("other"));
    }

    #[test]
    fn cut_skips_active_clips_and_leaves_them_selected() {
        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping clipboard test");
            return;
        };
        let mut document = document_with(&[
            clip(&device, &queue, "active", 0.0, 1),
            clip(&device, &queue, "inactive", 5.0, 2),
        ]);
        document.active_clips.insert(0);
        let mut clipboard = ClipClipboard::new();
        let mut selection = BTreeSet::from([0, 1]);

        assert!(cut_selection(&mut document, &mut clipboard, &mut selection));
        assert_eq!(selection, BTreeSet::from([0]));
        assert!(document.document.clips.contains_key(&0));
        assert!(!document.document.clips.contains_key(&1));
        assert_eq!(clipboard.clip_count(), 1);
        assert!(clipboard.matches_text("inactive"));
    }

    #[test]
    fn cut_with_no_inactive_selection_is_a_noop() {
        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping clipboard test");
            return;
        };
        let mut document = document_with(&[clip(&device, &queue, "active", 0.0, 1)]);
        document.active_clips.insert(0);
        let mut clipboard = ClipClipboard::new();
        let mut selection = BTreeSet::from([0]);
        assert!(!cut_selection(
            &mut document,
            &mut clipboard,
            &mut selection
        ));
        assert_eq!(selection, BTreeSet::from([0]));
        assert!(clipboard.is_empty());
    }
}
