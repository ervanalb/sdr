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
    pub fn create(&mut self) -> usize {
        self.0.fetch_add(1, Ordering::Relaxed)
    }
}
