//! Undo/redo history for whole-document snapshots.
//!
//! History entries are inline [`Document`] metadata snapshots. Chunk payloads
//! stay in the immutable document-keyed repository and snapshots reference
//! them by [`crate::document::ChunkId`], so an undo entry copies only metadata
//! and ID lists.

use crate::document::{ChunkId, ChunkRepository, Document, DocumentId};
use std::collections::{HashSet, VecDeque};

/// Maximum number of undo steps kept in memory. Older steps are discarded
/// once the limit is reached.
pub const MAX_HISTORY_STEPS: usize = 100;

/// A linear undo/redo stack of whole-document snapshots.
///
/// The stack stores states *before* each edit. [`undo`](Self::undo) takes the
/// live document as input so it can place it on the redo stack.
#[derive(Debug, Default, Clone)]
pub struct DocumentHistory {
    undo: VecDeque<Document>,
    redo: Vec<Document>,
    limit: usize,
    revision: u64,
}

impl DocumentHistory {
    /// Create an empty history with the default step limit.
    pub fn new() -> Self {
        Self::with_limit(MAX_HISTORY_STEPS)
    }

    /// Create an empty history keeping at most `limit` steps (minimum 1).
    pub fn with_limit(limit: usize) -> Self {
        Self {
            undo: VecDeque::new(),
            redo: Vec::new(),
            limit: limit.max(1),
            revision: 0,
        }
    }

    /// Forget every undo and redo entry. Called when the document is replaced
    /// or when capture changes the document outside user edits.
    pub fn clear(&mut self) {
        if self.undo.is_empty() && self.redo.is_empty() {
            return;
        }
        self.undo.clear();
        self.redo.clear();
        self.mark_changed();
    }

    /// Monotonic revision bumped whenever the stack contents change.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    fn mark_changed(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }

    /// Whether any edit can be undone.
    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    /// Whether any undone edit can be redone.
    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    /// Number of undo steps currently available.
    pub fn undo_len(&self) -> usize {
        self.undo.len()
    }

    /// Number of redo steps currently available.
    pub fn redo_len(&self) -> usize {
        self.redo.len()
    }

    /// Record `before` as the state preceding a new edit. A new edit makes any
    /// redo branch unreachable, so the redo stack is cleared.
    pub fn record_before(&mut self, before: Document) {
        self.undo.push_back(before);
        while self.undo.len() > self.limit {
            self.undo.pop_front();
        }
        self.redo.clear();
        self.mark_changed();
    }

    /// Move one step back. Returns the historical document and stores `current`
    /// for a later [`redo`](Self::redo).
    pub fn undo(&mut self, current: &Document) -> Option<Document> {
        let previous = self.undo.pop_back()?;
        self.redo.push(current.clone());
        if self.redo.len() > self.limit {
            self.redo.remove(0);
        }
        self.mark_changed();
        Some(previous)
    }

    /// Move one step forward. Returns the stored document and pushes `current`
    /// back onto the undo stack.
    pub fn redo(&mut self, current: &Document) -> Option<Document> {
        let next = self.redo.pop()?;
        self.undo.push_back(current.clone());
        while self.undo.len() > self.limit {
            self.undo.pop_front();
        }
        self.mark_changed();
        Some(next)
    }

    /// Whether the next undo target or the live document contains a transmit
    /// clip (so undo would modify transmit state).
    pub fn undo_has_transmit_clips(&self, current: &Document) -> bool {
        current.has_transmit_clips()
            || self
                .undo
                .back()
                .is_some_and(|document| document.has_transmit_clips())
    }

    /// Whether the next redo target or the live document contains a transmit
    /// clip.
    pub fn redo_has_transmit_clips(&self, current: &Document) -> bool {
        current.has_transmit_clips()
            || self
                .redo
                .last()
                .is_some_and(|document| document.has_transmit_clips())
    }

    /// Chunk IDs referenced by any undo or redo snapshot.
    pub fn referenced_chunk_ids(&self) -> HashSet<ChunkId> {
        self.undo
            .iter()
            .chain(self.redo.iter())
            .flat_map(|document| {
                document
                    .clips
                    .values()
                    .flat_map(|clip| clip.chunks.iter().copied())
            })
            .collect()
    }

    /// Payload bytes of chunks retained only by undo/redo snapshots and not
    /// by `current`.
    pub fn memory_bytes(
        &self,
        current: &Document,
        repository: &ChunkRepository,
        document_id: DocumentId,
    ) -> u64 {
        if self.undo.is_empty() && self.redo.is_empty() {
            return 0;
        }
        let live_chunks: HashSet<ChunkId> = current
            .clips
            .values()
            .flat_map(|clip| clip.chunks.iter().copied())
            .collect();
        let mut seen = HashSet::new();
        let mut bytes = 0u64;
        for document in self.undo.iter().chain(self.redo.iter()) {
            for clip in document.clips.values() {
                for chunk_id in clip.chunks.iter() {
                    if live_chunks.contains(chunk_id) || !seen.insert(*chunk_id) {
                        continue;
                    }
                    if let Some(chunk) = repository.get(document_id, *chunk_id) {
                        bytes = bytes.saturating_add(chunk.storage_bytes());
                    }
                }
            }
        }
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn document_named(name: &str) -> Document {
        let mut document = Document::new();
        let descriptor = crate::document::ClipDescriptor {
            name: name.to_string(),
            direction: crate::document::ClipDirection::Receive,
            frequency: 100e6,
            sample_rate: 2.4e6,
            reference_time: 0.0,
            chunk_size: 128,
            fft_size: 8192,
            averaging_count: 8,
        };
        document
            .clips
            .insert(0, crate::document::Clip::new(descriptor));
        document
    }

    fn name_of(document: &Document) -> &str {
        &document.clips[&0].descriptor.name
    }

    #[test]
    fn undo_and_redo_walk_a_linear_history() {
        let mut history = DocumentHistory::new();
        let a = document_named("a");
        let b = document_named("b");
        let c = document_named("c");

        history.record_before(a.clone());
        history.record_before(b.clone());
        assert!(history.can_undo());
        assert!(!history.can_redo());

        let previous = history.undo(&c.clone()).unwrap();
        assert_eq!(name_of(&previous), "b");
        assert!(history.can_redo());

        let previous = history.undo(&previous).unwrap();
        assert_eq!(name_of(&previous), "a");
        assert!(!history.can_undo());

        let next = history.redo(&previous).unwrap();
        assert_eq!(name_of(&next), "b");
        let next = history.redo(&next).unwrap();
        assert_eq!(name_of(&next), "c");
        assert!(!history.can_redo());
    }

    #[test]
    fn a_new_edit_clears_the_redo_branch() {
        let mut history = DocumentHistory::new();
        let a = document_named("a");
        let b = document_named("b");
        history.record_before(a.clone());
        let previous = history.undo(&b).unwrap();
        assert!(history.can_redo());

        history.record_before(previous);
        assert!(!history.can_redo());
        assert!(history.can_undo());
    }

    #[test]
    fn history_drops_the_oldest_steps_past_its_limit() {
        let mut history = DocumentHistory::with_limit(2);
        for name in ["a", "b", "c"] {
            history.record_before(document_named(name));
        }
        assert_eq!(history.undo_len(), 2);
        let after_undo = history.undo(&document_named("live")).unwrap();
        assert_eq!(name_of(&after_undo), "c");
        let after_undo = history.undo(&after_undo).unwrap();
        assert_eq!(name_of(&after_undo), "b");
        assert!(!history.can_undo());
    }

    #[test]
    fn clearing_discards_both_stacks() {
        let mut history = DocumentHistory::new();
        history.record_before(document_named("a"));
        history.record_before(document_named("b"));
        history.undo(&document_named("c"));
        assert!(history.can_undo());
        assert!(history.can_redo());
        history.clear();
        assert!(!history.can_undo());
        assert!(!history.can_redo());
    }
    #[test]
    fn memory_bytes_excludes_chunks_shared_with_current_document() {
        use crate::document::{Chunk, ChunkId, ChunkRepository, Clip};
        use crate::hardware::RawIqSamples;
        use num_complex::Complex;

        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping history memory test");
            return;
        };
        let make_chunk = |value: f32| {
            Chunk::upload(
                &device,
                &queue,
                &RawIqSamples::CF32(vec![Complex::new(value, 0.0); 4].into_boxed_slice()),
            )
        };
        let make_clip = |name: &str, chunks: &[ChunkId]| {
            let mut clip = Clip::new(crate::document::ClipDescriptor {
                name: name.to_string(),
                direction: crate::document::ClipDirection::Receive,
                frequency: 100e6,
                sample_rate: 2.4e6,
                reference_time: 0.0,
                chunk_size: 4,
                fft_size: 128,
                averaging_count: 1,
            });
            for chunk_id in chunks {
                clip.chunks.push_back(*chunk_id);
            }
            clip
        };
        let document_id = 1;
        let mut repository = ChunkRepository::new();
        repository.insert(document_id, 0, make_chunk(1.0));
        repository.insert(document_id, 1, make_chunk(2.0));
        let chunk_bytes = 4 * 8;
        let mut history = DocumentHistory::new();

        let mut live = Document::new();
        live.clips.insert(0, make_clip("a", &[0]));
        history.record_before(live.clone());
        assert_eq!(history.memory_bytes(&live, &repository, document_id), 0);

        let deleted = Document::new();
        assert_eq!(
            history.memory_bytes(&deleted, &repository, document_id),
            chunk_bytes
        );
        assert_eq!(history.referenced_chunk_ids(), HashSet::from([0]));

        let mut modified = Document::new();
        modified.clips.insert(0, make_clip("a2", &[0, 1]));
        assert_eq!(history.memory_bytes(&modified, &repository, document_id), 0);

        let mut with_removed = live.clone();
        with_removed.clips.insert(1, make_clip("removed", &[1]));
        history.record_before(with_removed.clone());
        let mut live_without_removed = live.clone();
        live_without_removed.clips.remove(&1);
        history.record_before(live_without_removed.clone());
        assert_eq!(
            history.memory_bytes(&live_without_removed, &repository, document_id),
            chunk_bytes
        );
    }
}
