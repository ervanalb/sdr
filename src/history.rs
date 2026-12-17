//! Undo/redo history for whole-document snapshots.
//!
//! History entries are full [`Document`] snapshots. Clips are reference-counted
//! and copy-on-write, so a snapshot shares unchanged chunk data with the live
//! document and only copies the small descriptor and chunk-deque metadata.

use crate::document::Document;
use std::collections::VecDeque;

/// Maximum number of undo steps kept in memory. Older steps are discarded
/// once the limit is reached.
pub const MAX_HISTORY_STEPS: usize = 100;

/// A linear undo/redo stack of whole-document snapshots.
///
/// The stack stores states *before* each edit. [`undo`](Self::undo) takes the
/// live document as input so it can place it on the redo stack.
#[derive(Debug, Default)]
pub struct DocumentHistory {
    undo: VecDeque<Document>,
    redo: Vec<Document>,
    limit: usize,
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
        }
    }

    /// Forget every undo and redo entry. Called when the document is replaced
    /// or when capture changes the document outside user edits.
    pub fn clear(&mut self) {
        self.undo.clear();
        self.redo.clear();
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
    }

    /// Move one step back. Returns the historical document and stores `current`
    /// for a later [`redo`](Self::redo).
    pub fn undo(&mut self, current: &Document) -> Option<Document> {
        let previous = self.undo.pop_back()?;
        self.redo.push(current.clone());
        if self.redo.len() > self.limit {
            self.redo.remove(0);
        }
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
        Some(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn document_named(name: &str) -> Document {
        let mut document = Document::new();
        let descriptor = crate::document::ClipDescriptor {
            name: name.to_string(),
            frequency: 100e6,
            sample_rate: 2.4e6,
            reference_time: 0.0,
            chunk_size: 128,
            fft_size: 8192,
            averaging_count: 8,
        };
        document.clips.insert(
            0,
            std::sync::Arc::new(crate::document::Clip {
                descriptor,
                chunks: crate::chunked_deque::ChunkedDeque::new(),
            }),
        );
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
}
