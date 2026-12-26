use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

/// Thread-safe monotonic id allocator.
///
/// Clones share the same counter, so an id allocator can be handed to another
/// thread while the owning document keeps allocating from the same sequence.
#[derive(Clone, Debug)]
pub struct IdFactory(Arc<AtomicUsize>);

impl Default for IdFactory {
    fn default() -> Self {
        IdFactory(Arc::new(AtomicUsize::new(0)))
    }
}

impl IdFactory {
    /// An allocator whose next [`create`](Self::create) call returns `next`.
    ///
    /// Used when restoring a document so the high-water mark can be set from
    /// the largest loaded id without iterating every id below it. Callers are
    /// responsible for bounding `next`; the document loader rejects absurd ids
    /// before reaching here.
    pub fn starting_at(next: usize) -> Self {
        IdFactory(Arc::new(AtomicUsize::new(next)))
    }

    pub fn create(&mut self) -> usize {
        self.0.fetch_add(1, Ordering::Relaxed)
    }
}

/// Thread-safe allocator for default `Clip N` names.
#[derive(Clone, Debug)]
pub struct ClipNameAllocator(Arc<AtomicUsize>);

impl Default for ClipNameAllocator {
    fn default() -> Self {
        ClipNameAllocator(Arc::new(AtomicUsize::new(1)))
    }
}

impl ClipNameAllocator {
    pub fn starting_at(next: usize) -> Self {
        ClipNameAllocator(Arc::new(AtomicUsize::new(next)))
    }

    /// Allocate the next default clip name, returning `None` when the counter
    /// cannot advance without overflowing.
    pub fn allocate(&self) -> Option<String> {
        loop {
            let current = self.0.load(Ordering::Relaxed);
            let next = current.checked_add(1)?;
            if self
                .0
                .compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                return Some(format!("Clip {current}"));
            }
        }
    }
}
