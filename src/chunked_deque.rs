use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::{array, collections::VecDeque, ops::Index, sync::Arc};

const CHUNK_SIZE: usize = 256;

// TODO: Replace Option<T> with MaybeUninit<T>
#[derive(Clone)]
pub struct ChunkedDeque<T> {
    chunks: VecDeque<Arc<[Option<T>; CHUNK_SIZE]>>,
    start_index: isize,
    end_index: isize,
}

pub struct ChunkedDequeIter<'a, T> {
    deque: &'a ChunkedDeque<T>,
    current_chunk_idx: usize,
    current_offset: usize,
    end_chunk_idx: usize,
    end_offset: usize,
}

impl<'a, T> Iterator for ChunkedDequeIter<'a, T> {
    type Item = &'a T;

    fn next(&mut self) -> Option<Self::Item> {
        // Check if we've reached the end
        if self.current_chunk_idx > self.end_chunk_idx
            || (self.current_chunk_idx == self.end_chunk_idx
                && self.current_offset >= self.end_offset)
        {
            return None;
        }

        // Get the current element
        let chunk = self.deque.chunks.get(self.current_chunk_idx)?;
        let element = chunk[self.current_offset].as_ref()?;

        // Advance the iterator
        self.current_offset += 1;
        if self.current_offset >= CHUNK_SIZE {
            self.current_offset = 0;
            self.current_chunk_idx += 1;
        }

        Some(element)
    }
}

impl<T> Default for ChunkedDeque<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> std::fmt::Debug for ChunkedDeque<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "ChunkedDeque({}..{}, {} chunks)",
            self.start_index(),
            self.end_index(),
            self.chunks.len()
        )
    }
}

impl<T> ChunkedDeque<T> {
    pub fn new() -> Self {
        Self {
            chunks: VecDeque::new(),
            start_index: 0,
            end_index: 0,
        }
    }

    pub fn starting_at(index: isize) -> Self {
        Self {
            chunks: VecDeque::new(),
            start_index: index,
            end_index: index,
        }
    }

    pub fn start_index(&self) -> isize {
        self.start_index
    }

    pub fn end_index(&self) -> isize {
        self.end_index
    }

    pub fn len(&self) -> usize {
        (self.end_index - self.start_index) as usize
    }

    pub fn is_empty(&self) -> bool {
        self.start_index == self.end_index
    }

    fn index_to_chunk_and_offset(&self, index: isize) -> (usize, usize) {
        let absolute_chunk = index.div_euclid(CHUNK_SIZE as isize);
        let chunk_offset = self.start_index.div_euclid(CHUNK_SIZE as isize);
        let chunk_index = (absolute_chunk - chunk_offset) as usize;
        let offset_in_chunk = index.rem_euclid(CHUNK_SIZE as isize) as usize;

        (chunk_index, offset_in_chunk)
    }

    pub fn get(&self, index: isize) -> Option<&T> {
        if index < self.start_index || index >= self.end_index {
            return None;
        }
        let (chunk_idx, offset) = self.index_to_chunk_and_offset(index);
        Some(self.chunks[chunk_idx][offset].as_ref().unwrap())
    }

    /// Replace the value at an existing index, returning the previous value.
    /// Returns `None` when `index` is outside the deque.
    pub fn set(&mut self, index: isize, value: T) -> Option<T>
    where
        T: Clone,
    {
        if index < self.start_index || index >= self.end_index {
            return None;
        }
        let (chunk_idx, offset) = self.index_to_chunk_and_offset(index);
        let chunk = Arc::make_mut(&mut self.chunks[chunk_idx]);
        chunk[offset].replace(value)
    }

    pub fn push_back(&mut self, value: T)
    where
        T: Clone,
    {
        let end_idx = self.end_index;
        let end_offset_in_chunk = end_idx.rem_euclid(CHUNK_SIZE as isize) as usize;

        if self.is_empty() || end_offset_in_chunk == 0 {
            let new_chunk = Arc::new(array::from_fn(|_| None));
            self.chunks.push_back(new_chunk);
        }
        let chunk = Arc::make_mut(self.chunks.back_mut().unwrap());
        chunk[end_offset_in_chunk] = Some(value);

        self.end_index = self
            .end_index
            .checked_add(1)
            .expect("ChunkedDeque end index overflow");
    }

    pub fn push_front(&mut self, value: T)
    where
        T: Clone,
    {
        let new_start_idx = self
            .start_index
            .checked_sub(1)
            .expect("ChunkedDeque start index underflow");
        let new_start_offset_in_chunk = new_start_idx.rem_euclid(CHUNK_SIZE as isize) as usize;

        if self.is_empty() || new_start_offset_in_chunk == CHUNK_SIZE - 1 {
            let new_chunk = Arc::new(std::array::from_fn(|_| None));
            self.chunks.push_front(new_chunk);
        }
        let chunk = Arc::make_mut(self.chunks.front_mut().unwrap());
        chunk[new_start_offset_in_chunk] = Some(value);

        self.start_index = new_start_idx;
    }

    pub fn pop_back(&mut self) -> Option<T>
    where
        T: Clone,
    {
        if self.is_empty() {
            return None;
        }

        let back_idx = self.end_index - 1;
        let (chunk_idx, offset) = self.index_to_chunk_and_offset(back_idx);

        let chunk = Arc::make_mut(&mut self.chunks[chunk_idx]);
        let value = chunk[offset].take().unwrap();

        self.end_index -= 1;

        // If the pop emptied the deque at a mid-chunk offset, the chunk still
        // holds no values but would otherwise remain mapped to the old start
        // index. Clear it so the next push re-derives its chunk position.
        if self.is_empty() {
            self.chunks.clear();
        } else if offset == 0 {
            self.chunks.pop_back();
        }

        Some(value)
    }

    pub fn pop_front(&mut self) -> Option<T>
    where
        T: Clone,
    {
        if self.is_empty() {
            return None;
        }

        let start_idx = self.start_index;
        let (chunk_idx, offset) = self.index_to_chunk_and_offset(start_idx);

        let chunk = Arc::make_mut(&mut self.chunks[chunk_idx]);
        let value = chunk[offset].take().unwrap();

        self.start_index += 1;

        // Mirror `pop_back`: a pop that empties the deque mid-chunk must clear
        // the stale chunk so the next push maps to the right position.
        if self.is_empty() {
            self.chunks.clear();
        } else if offset == CHUNK_SIZE - 1 {
            self.chunks.pop_front();
        }

        Some(value)
    }

    pub fn front(&self) -> Option<&T> {
        self.get(self.start_index)
    }

    pub fn back(&self) -> Option<&T> {
        self.get(self.end_index - 1)
    }

    pub fn iter(&self) -> ChunkedDequeIter<'_, T> {
        let (start_chunk_idx, start_offset) = self.index_to_chunk_and_offset(self.start_index);
        let (end_chunk_idx, end_offset) = self.index_to_chunk_and_offset(self.end_index);

        ChunkedDequeIter {
            deque: self,
            current_chunk_idx: start_chunk_idx,
            current_offset: start_offset,
            end_chunk_idx,
            end_offset,
        }
    }

    pub fn range(&self, range: std::ops::Range<isize>) -> ChunkedDequeIter<'_, T> {
        let std::ops::Range { start, end } = range;
        assert!(start >= self.start_index && start <= self.end_index);
        assert!(end >= self.start_index && end <= self.end_index);
        assert!(start <= end);

        let (start_chunk_idx, start_offset) = self.index_to_chunk_and_offset(start);
        let (end_chunk_idx, end_offset) = self.index_to_chunk_and_offset(end);

        ChunkedDequeIter {
            deque: self,
            current_chunk_idx: start_chunk_idx,
            current_offset: start_offset,
            end_chunk_idx,
            end_offset,
        }
    }

    // Returns true if all of the following conditions are met:
    // * `self` and `other` start at the same index
    // * `self` is equal in length or longer than `other`
    // * the data in the overlapping region matches
    //
    // Example of a "true" case:
    // self:  [abcdefghijklmno]
    // other: [abcdefghijk]
    pub fn is_continuation_of(&self, other: &Self) -> bool
    where
        T: PartialEq,
    {
        if self.start_index != other.start_index || self.end_index < other.end_index {
            return false;
        }

        // Region of possible overlap
        let start = self.start_index;
        let end = other.end_index;

        let (mut self_chunk_idx, mut offset) = self.index_to_chunk_and_offset(start);
        let (mut other_chunk_idx, offset2) = other.index_to_chunk_and_offset(start);
        debug_assert_eq!(offset, offset2);
        let mut cur = start;

        while cur < end {
            let self_chunk = &self.chunks[self_chunk_idx];
            let other_chunk = &other.chunks[other_chunk_idx];
            if Arc::ptr_eq(self_chunk, other_chunk) {
                // Entire chunk is equal, advance to the start of the next chunk
                cur = ((cur.div_euclid(CHUNK_SIZE as isize) + 1) * CHUNK_SIZE as isize).min(end);
                self_chunk_idx += 1;
                other_chunk_idx += 1;
                offset = 0;
            } else {
                // Check each element within the current chunk
                while cur < end && offset < CHUNK_SIZE {
                    let self_val = self_chunk[offset].as_ref().unwrap();
                    let other_val = other_chunk[offset].as_ref().unwrap();
                    if self_val != other_val {
                        return false;
                    }
                    offset += 1;
                    cur += 1;
                }
                // It's okay for these to diverge from cur if we are at the end
                // since we will immediately leave the loop
                self_chunk_idx += 1;
                other_chunk_idx += 1;
                offset = 0;
            }
        }
        true
    }

    pub fn remove_front(&mut self, index: isize) {
        if index <= self.start_index() {
            return;
        }

        if index >= self.end_index() {
            self.chunks.clear();
            self.start_index = index;
            self.end_index = index;
            return;
        }

        let (chunk_idx, _offset) = self.index_to_chunk_and_offset(index);
        self.chunks.drain(0..chunk_idx);
        self.start_index = index;
    }
}

impl<T> Index<isize> for ChunkedDeque<T> {
    type Output = T;

    fn index(&self, index: isize) -> &T {
        self.get(index).expect("index out of bounds")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_operations() {
        let mut deque = ChunkedDeque::new();

        deque.push_back(1);
        deque.push_back(2);
        deque.push_back(3);

        assert_eq!(deque.len(), 3);
        assert_eq!(*deque.front().unwrap(), 1);
        assert_eq!(*deque.back().unwrap(), 3);

        deque.push_front(0);
        assert_eq!(deque.len(), 4);
        assert_eq!(*deque.front().unwrap(), 0);

        let val = deque.pop_back().unwrap();
        assert_eq!(val, 3);
        assert_eq!(deque.len(), 3);

        let val = deque.pop_front().unwrap();
        assert_eq!(val, 0);
        assert_eq!(deque.len(), 2);
    }

    #[test]
    fn test_structural_equality() {
        let mut deque1 = ChunkedDeque::new();

        for i in 0..10 {
            deque1.push_front(i);
        }

        for i in 0..10 {
            deque1.push_back(i);
        }

        let mut deque2 = deque1.clone();
        deque2.push_back(10);
        // deque1 has -10..10, deque3 has -10..11
        // They should be equal in the overlapping range -10..10
        assert!(deque2.is_continuation_of(&deque1));

        // Replace front element with a different one
        deque2.pop_front();
        deque2.push_front(999);
        // Since the front element changed, deque3 is no longer a continuation of deque1
        assert!(!deque2.is_continuation_of(&deque1));
    }

    #[test]
    fn test_remove_front() {
        let mut deque = ChunkedDeque::new();

        for i in 0..20 {
            deque.push_back(i);
        }

        assert_eq!(deque.start_index(), 0);
        assert_eq!(deque.end_index(), 20);

        deque.remove_front(5);

        assert_eq!(deque.start_index(), 5);
        assert_eq!(deque.end_index(), 20);
        assert_eq!(deque.len(), 15);
        assert_eq!(*deque.front().unwrap(), 5);
    }

    #[test]
    fn test_push_front_multiple() {
        let mut deque = ChunkedDeque::new();

        for i in 0..10 {
            deque.push_front(i);
        }

        assert_eq!(deque.len(), 10);
        assert_eq!(*deque.front().unwrap(), 9);
        assert_eq!(*deque.back().unwrap(), 0);
    }

    #[test]
    fn test_crossing_chunk_boundaries() {
        let mut deque = ChunkedDeque::new();

        for i in 0..CHUNK_SIZE * 2 + 10 {
            deque.push_back(i);
        }

        for i in 0..CHUNK_SIZE * 2 + 10 {
            assert_eq!(*deque.get(i as isize).unwrap(), i);
        }

        assert_eq!(deque.chunks.len(), 3);
    }

    #[test]
    fn test_postcard_roundtrip() {
        // Documents are saved with postcard, which encodes structs as
        // sequences rather than maps. Make sure the deserializer handles that
        // path.
        let mut deque = ChunkedDeque::starting_at(-3);
        for i in 0..600 {
            deque.push_back(i);
        }

        let bytes = postcard::to_stdvec(&deque).unwrap();
        let restored: ChunkedDeque<i32> = postcard::from_bytes(&bytes).unwrap();

        assert_eq!(restored.start_index(), -3);
        assert_eq!(restored.end_index(), 597);
        assert_eq!(restored.len(), 600);
        for (i, value) in restored.iter().enumerate() {
            assert_eq!(*value, i as i32);
        }
    }

    #[test]
    fn test_negative_indices() {
        let mut deque = ChunkedDeque::new();

        for i in 0..10 {
            deque.push_back(i);
        }

        for i in 0..5 {
            deque.push_front(100 + i);
        }

        assert_eq!(deque.start_index(), -5);
        assert_eq!(deque.end_index(), 10);
        assert_eq!(deque.len(), 15);
        assert_eq!(*deque.get(-5).unwrap(), 104);
        assert_eq!(*deque.get(-1).unwrap(), 100);
        assert_eq!(*deque.get(0).unwrap(), 0);
        assert_eq!(*deque.get(9).unwrap(), 9);
    }

    #[test]
    fn pop_front_to_empty_then_push_back_keeps_chunk_mapping() {
        let mut deque = ChunkedDeque::new();
        deque.push_back(1);
        deque.push_back(2);
        deque.push_back(3);
        for expected in [1, 2, 3] {
            assert_eq!(deque.pop_front(), Some(expected));
        }

        assert!(deque.is_empty());
        assert_eq!(deque.len(), 0);
        assert_eq!(deque.start_index(), 3);
        assert_eq!(deque.end_index(), 3);

        deque.push_back(4);
        assert_eq!(deque.len(), 1);
        assert_eq!(deque.get(3), Some(&4));
        assert_eq!(deque.back(), Some(&4));
        assert_eq!(deque[3], 4);
        assert_eq!(deque.iter().copied().collect::<Vec<_>>(), vec![4]);
    }

    #[test]
    fn pop_back_to_empty_then_push_back_keeps_chunk_mapping() {
        let mut deque = ChunkedDeque::starting_at(5);
        deque.push_back(1);
        deque.push_back(2);
        deque.push_back(3);
        for expected in [3, 2, 1] {
            assert_eq!(deque.pop_back(), Some(expected));
        }

        assert!(deque.is_empty());
        assert_eq!(deque.len(), 0);
        assert_eq!(deque.start_index(), 5);
        assert_eq!(deque.end_index(), 5);

        deque.push_back(4);
        assert_eq!(deque.len(), 1);
        assert_eq!(deque.get(5), Some(&4));
        assert_eq!(deque.back(), Some(&4));
        assert_eq!(deque.front(), Some(&4));
        assert_eq!(deque[5], 4);
        assert_eq!(deque.iter().copied().collect::<Vec<_>>(), vec![4]);
    }

    #[test]
    fn pop_to_empty_then_push_round_trips_through_serde() {
        let mut deque = ChunkedDeque::new();
        for value in 0..3 {
            deque.push_back(value);
        }
        for _ in 0..3 {
            deque.pop_front().unwrap();
        }
        deque.push_back(42);
        deque.push_front(7);

        let bytes = postcard::to_stdvec(&deque).unwrap();
        let restored: ChunkedDeque<i32> = postcard::from_bytes(&bytes).unwrap();

        assert_eq!(restored.start_index(), deque.start_index());
        assert_eq!(restored.end_index(), deque.end_index());
        assert_eq!(restored.len(), deque.len());
        let expected: Vec<i32> = deque.iter().copied().collect();
        let actual: Vec<i32> = restored.iter().copied().collect();
        assert_eq!(actual, expected);
        assert_eq!(actual, vec![7, 42]);
    }

    /// Mirrors the serialized field layout so a test can craft an index range
    /// no in-memory `ChunkedDeque` can represent without overflowing.
    #[derive(Serialize)]
    struct RawDeque<T> {
        elements: Vec<T>,
        start_index: isize,
    }

    #[test]
    fn deserializer_rejects_an_index_range_that_would_overflow() {
        let raw = RawDeque {
            elements: vec![1i32],
            start_index: isize::MAX,
        };

        let bytes = postcard::to_stdvec(&raw).unwrap();
        assert!(postcard::from_bytes::<ChunkedDeque<i32>>(&bytes).is_err());

        // The legacy v1 reader uses bincode, which takes the same seq visitor.
        let bytes = bincode::serialize(&raw).unwrap();
        assert!(bincode::deserialize::<ChunkedDeque<i32>>(&bytes).is_err());
    }

    #[test]
    fn deserializer_accepts_an_index_range_that_fits() {
        // `isize::MAX - 1` plus one element ends at `isize::MAX`; it must not
        // be treated as corrupt.
        let raw = RawDeque {
            elements: vec![7i32],
            start_index: isize::MAX - 1,
        };

        let bytes = postcard::to_stdvec(&raw).unwrap();
        let restored: ChunkedDeque<i32> = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(restored.start_index(), isize::MAX - 1);
        assert_eq!(restored.end_index(), isize::MAX);
        assert_eq!(restored.get(isize::MAX - 1), Some(&7));
    }
}

impl<T: Serialize> Serialize for ChunkedDeque<T> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        use serde::ser::SerializeStruct;
        let mut state = serializer.serialize_struct("ChunkedDeque", 2)?;

        // Collect all elements into a Vec
        let elements: Vec<&T> = self.iter().collect();
        state.serialize_field("elements", &elements)?;
        state.serialize_field("start_index", &self.start_index)?;
        state.end()
    }
}

impl<'de, T: Deserialize<'de> + Clone> Deserialize<'de> for ChunkedDeque<T> {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        use serde::de::{self, MapAccess, SeqAccess, Visitor};

        struct ChunkedDequeVisitor<T>(std::marker::PhantomData<T>);

        impl<T: Clone> ChunkedDequeVisitor<T> {
            /// Rebuild from the serialized parts. The index range is checked
            /// before any `push_back`, so a hostile `start_index` cannot
            /// overflow (and panic in debug builds) during decoding. The
            /// serialized range must satisfy
            /// `start_index.checked_add(elements.len())`.
            fn from_parts(
                elements: Vec<T>,
                start_index: isize,
            ) -> Result<ChunkedDeque<T>, &'static str> {
                let element_count = isize::try_from(elements.len())
                    .map_err(|_| "ChunkedDeque element count exceeds isize")?;
                start_index
                    .checked_add(element_count)
                    .ok_or("ChunkedDeque index range overflows isize")?;

                // Reconstruct the ChunkedDeque by pushing elements. The
                // checked range above makes these increments safe.
                let mut deque = ChunkedDeque::new();
                deque.start_index = start_index;
                deque.end_index = start_index;

                for element in elements {
                    deque.push_back(element);
                }

                Ok(deque)
            }
        }

        impl<'de, T: Deserialize<'de> + Clone> Visitor<'de> for ChunkedDequeVisitor<T> {
            type Value = ChunkedDeque<T>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("struct ChunkedDeque")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut elements: Option<Vec<T>> = None;
                let mut start_index: Option<isize> = None;

                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "elements" => {
                            elements = Some(map.next_value()?);
                        }
                        "start_index" => {
                            start_index = Some(map.next_value()?);
                        }
                        _ => {
                            let _: serde::de::IgnoredAny = map.next_value()?;
                        }
                    }
                }

                let elements = elements.ok_or_else(|| de::Error::missing_field("elements"))?;
                let start_index =
                    start_index.ok_or_else(|| de::Error::missing_field("start_index"))?;

                Ok(Self::from_parts(elements, start_index).map_err(de::Error::custom)?)
            }

            // Formats such as bincode encode structs as a sequence of fields
            // (no field names), so this path is required to load saved documents.
            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let elements = seq
                    .next_element::<Vec<T>>()?
                    .ok_or_else(|| de::Error::invalid_length(0, &self))?;
                let start_index = seq
                    .next_element::<isize>()?
                    .ok_or_else(|| de::Error::invalid_length(1, &self))?;

                Ok(Self::from_parts(elements, start_index).map_err(de::Error::custom)?)
            }
        }

        const FIELDS: &[&str] = &["elements", "start_index"];
        deserializer.deserialize_struct(
            "ChunkedDeque",
            FIELDS,
            ChunkedDequeVisitor(std::marker::PhantomData),
        )
    }
}
