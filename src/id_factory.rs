#[derive(Default, Debug)]
pub struct IdFactory(usize);

impl IdFactory {
    /// An allocator whose next [`create`](Self::create) call returns `next`.
    ///
    /// Used when restoring a document so the high-water mark can be set from
    /// the largest loaded id without iterating every id below it. Callers are
    /// responsible for bounding `next`; the document loader rejects absurd ids
    /// before reaching here.
    pub fn starting_at(next: usize) -> Self {
        IdFactory(next)
    }

    pub fn create(&mut self) -> usize {
        let id = self.0;
        self.0 += 1;
        id
    }
}
