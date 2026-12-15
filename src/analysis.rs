use crate::{
    document::{Clip, ClipDescriptor, ClipId, Document, ProcessorId},
    id_factory::IdFactory,
    processor::{Processor, ProcessorHistory, ProcessorParameters},
};
use rayon::prelude::*;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::mpsc::{Receiver, Sender, channel},
    thread::{JoinHandle, spawn},
};

pub type ProcessorInstanceId = usize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum ClipCursor {
    Before,
    Index(isize),
    After,
}

#[derive(Clone, Debug)]
struct Cursor {
    cursors: BTreeMap<ClipId, ClipCursor>,
}

impl Cursor {
    fn new_empty() -> Self {
        Cursor {
            cursors: BTreeMap::new(),
        }
    }

    fn start_of_document(document: &Document) -> Self {
        Self {
            cursors: document
                .clips
                .keys()
                .map(|clip_id| (*clip_id, ClipCursor::Before))
                .collect(),
        }
    }

    fn get(&mut self, clip_id: ClipId) -> ClipCursor {
        self.cursors.get(&clip_id).unwrap().clone()
    }

    fn add_clip(&mut self, clip_id: ClipId) {
        self.cursors.insert(clip_id, ClipCursor::Before);
    }

    fn remove_clip(&mut self, clip_id: ClipId) {
        self.cursors.remove(&clip_id);
    }

    // Calculate the time of this cursor position.
    // Returns None if there are no clips in the document.
    //
    // Clips that are in the cursor but not in `document` are ignored: while a
    // message is applied, newly added clips are inserted into the cursor
    // before `prev_document` is replaced.
    fn time(&self, document: &Document) -> Option<f64> {
        self.cursors
            .iter()
            .filter_map(|(clip_id, clip_cursor)| {
                document
                    .clips
                    .get(clip_id)
                    .map(|clip| Self::clip_time_at_index(clip, *clip_cursor))
            })
            .min_by(|a, b| a.partial_cmp(b).unwrap())
    }

    fn clip_time_at_index(clip: &Clip, clip_cursor: ClipCursor) -> f64 {
        let chunk_index = match clip_cursor {
            ClipCursor::Before => clip.chunks.start_index(),
            ClipCursor::Index(index) => index,
            ClipCursor::After => clip.chunks.end_index(),
        };
        let chunk_period = clip.descriptor.chunk_size as f64 / clip.descriptor.sample_rate;
        clip.descriptor.reference_time
            + (chunk_index - clip.chunks.start_index()) as f64 * chunk_period
    }

    fn is_before(&self, other: &Cursor) -> bool {
        assert_eq!(self.cursors.len(), other.cursors.len());

        for (clip_id, cursor_a) in self.cursors.iter() {
            let cursor_b = other.cursors.get(clip_id).unwrap();
            if cursor_a < cursor_b {
                return true;
            }
        }
        false
    }

    fn advance(&mut self, document: &Document, active_clips: &BTreeSet<ClipId>) -> Option<Event> {
        // Collect all clips with their times and sort by time
        let mut clips_by_time: Vec<_> = self
            .cursors
            .iter()
            .map(|(&clip_id, clip_cursor)| {
                let clip = document.clips.get(&clip_id).unwrap();
                let time = Self::clip_time_at_index(clip, *clip_cursor);
                (
                    time,
                    clip_id,
                    clip.chunks.start_index(),
                    clip.chunks.end_index(),
                )
            })
            .collect();

        clips_by_time.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

        // Try to advance each clip in order of earliest time
        for (_time, clip_id, start_index, end_index) in clips_by_time {
            let clip_cursor = self.cursors.get_mut(&clip_id).unwrap();

            let event = match *clip_cursor {
                ClipCursor::Before => {
                    // Transition from Before to Index(start_index)
                    *clip_cursor = ClipCursor::Index(start_index);
                    Some(Some(Event::ClipStart(clip_id)))
                }
                ClipCursor::Index(chunk_index) => {
                    if chunk_index < end_index {
                        // We have a chunk to process
                        let event = Event::Chunk(clip_id, chunk_index);
                        // Advance to next chunk
                        *clip_cursor = ClipCursor::Index(chunk_index + 1);
                        Some(Some(event))
                    } else {
                        // We're at the end of available chunks
                        if active_clips.contains(&clip_id) {
                            // Clip is still active, don't advance to After,
                            // and furthermore, stop iteration here
                            Some(None) // Return None; don't try to advance a different clip
                        } else {
                            // Clip is finished, transition to After
                            *clip_cursor = ClipCursor::After;
                            Some(Some(Event::ClipEnd(clip_id)))
                        }
                    }
                }
                ClipCursor::After => {
                    // Already finished, nothing to do on this clip
                    None // Don't return; try to advance a different clip
                }
            };

            // If we got an event, return it; otherwise try the next clip
            if let Some(event) = event {
                return event;
            }
        }

        // No clips could be advanced
        None
    }
}

pub struct Analysis {
    instance_id_factory: IdFactory,
    processors: BTreeMap<ProcessorId, MainThreadProcessorState>,
    processing_thread_sender: Sender<ProcessingInputMessage>,
    _processing_thread_handle: JoinHandle<()>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    prev_document: Document,
}

impl Analysis {
    pub fn new(device: wgpu::Device, queue: wgpu::Queue) -> Analysis {
        let (main_thread_sender, child_thread_receiver) = channel::<ProcessingInputMessage>();

        let _processing_thread_handle = spawn(move || {
            processing_thread_loop(child_thread_receiver);
        });

        Analysis {
            instance_id_factory: IdFactory::default(),
            processors: BTreeMap::new(),
            processing_thread_sender: main_thread_sender,
            _processing_thread_handle,
            device,
            queue,
            prev_document: Document::new(),
        }
    }

    /// Drop all processor instances and histories, for a document switch.
    pub fn reset(&mut self) {
        *self = Analysis::new(self.device.clone(), self.queue.clone());
    }

    pub fn process(&mut self, document: &Document, active_clips: &BTreeSet<ClipId>) {
        let processor_parameters = &document.processors;

        // 1. Add & remove processor states
        let mut removed_processors = vec![];
        self.processors.retain(|&processor_id, processor_state| {
            // Keep processor if it exists in parameters and is enabled
            let keep = processor_parameters
                .get(&processor_id)
                .map_or(false, |p| p.enabled);
            if !keep {
                removed_processors.push(processor_state.instance_id);
            }
            keep
        });

        let mut new_processors = vec![];
        for (processor_id, processor_parameters) in processor_parameters.iter() {
            // Only create instances for enabled processors
            if !processor_parameters.enabled {
                continue;
            }

            if !self.processors.contains_key(processor_id) {
                let (processor, history) = processor_parameters
                    .specific_parameters
                    .create_instance(&self.device, &self.queue);
                let instance_id = self.instance_id_factory.create();
                self.processors.insert(
                    *processor_id,
                    MainThreadProcessorState {
                        instance_id,
                        last_parameters: processor_parameters.clone(),
                        history,
                    },
                );
                new_processors.push((instance_id, processor_parameters.associated_clip, processor));
            }
        }

        // Recreate when specific parameters or the clip association changes.
        // A name or enabled toggle keeps the existing instance and history.
        for (processor_id, processor_state) in self.processors.iter_mut() {
            let parameters = processor_parameters.get(processor_id).unwrap();
            if parameters_require_recreation(&processor_state.last_parameters, parameters) {
                removed_processors.push(processor_state.instance_id);
                let instance_id = self.instance_id_factory.create();
                let (processor, history) = parameters
                    .specific_parameters
                    .create_instance(&self.device, &self.queue);
                *processor_state = MainThreadProcessorState {
                    instance_id,
                    last_parameters: parameters.clone(),
                    history,
                };
                new_processors.push((instance_id, parameters.associated_clip, processor));
            } else {
                // Update last_parameters to reflect name changes without recreating
                processor_state.last_parameters = parameters.clone();
            }
        }

        // 2. Update processor histories
        for processor_state in self.processors.values_mut() {
            processor_state.history.update();
        }

        // 3. Send document snapshot to processing thread
        let msg = ProcessingInputMessage::Process {
            removed_processors,
            new_processors,
            document: document.clone(),
            active_clips: active_clips.clone(),
        };
        self.processing_thread_sender.send(msg).unwrap();
        self.prev_document = document.clone();
    }

    // Call this after calling .expire() on the document.
    // It is invalid to call this if the document has been modified
    // in a way that is not consistent with .expire()
    // since the last call to .process().
    pub fn process_expiry(&mut self, document: &Document, retain_time: f64) {
        // 1. Call expire on all processor histories
        for processor_state in self.processors.values_mut() {
            processor_state.history.expire(retain_time);
        }

        // 2. Send document snapshot to proecssing thread
        let msg = ProcessingInputMessage::ProcessExpiry {
            document: document.clone(),
        };
        self.processing_thread_sender.send(msg).unwrap();
        self.prev_document = document.clone();
    }

    pub fn get_processor_history_mut(
        &mut self,
        processor_id: ProcessorId,
    ) -> Option<&mut Box<dyn ProcessorHistory>> {
        self.processors
            .get_mut(&processor_id)
            .map(|p| &mut p.history)
    }

    /// Get both the processor instance ID and mutable history reference
    pub fn get_processor_instance_and_history_mut(
        &mut self,
        processor_id: ProcessorId,
    ) -> Option<(ProcessorInstanceId, &mut Box<dyn ProcessorHistory>)> {
        self.processors
            .get_mut(&processor_id)
            .map(|p| (p.instance_id, &mut p.history))
    }
}

pub struct MainThreadProcessorState {
    instance_id: ProcessorInstanceId,
    last_parameters: ProcessorParameters,
    history: Box<dyn ProcessorHistory>,
}

/// Whether a processor instance must be recreated to apply `current`.
///
/// Changing the clip association discards the instance and its history so
/// data from previously allowed clips is never retained.
fn parameters_require_recreation(
    last: &ProcessorParameters,
    current: &ProcessorParameters,
) -> bool {
    current.specific_parameters != last.specific_parameters
        || current.associated_clip != last.associated_clip
}

struct ChildThreadProcessorState {
    processor: Box<dyn Processor>,
    cursor: Cursor,
    /// Document-scoped clip this instance is bound to, or `None` for every
    /// matching clip.
    associated_clip: Option<ClipId>,
}

impl ChildThreadProcessorState {
    fn processes_clip(&self, clip_id: ClipId) -> bool {
        self.associated_clip
            .map_or(true, |associated| associated == clip_id)
    }
}

enum ProcessingInputMessage {
    Process {
        removed_processors: Vec<ProcessorInstanceId>,
        new_processors: Vec<(ProcessorInstanceId, Option<ClipId>, Box<dyn Processor>)>,
        document: Document,
        active_clips: BTreeSet<ClipId>,
    },
    ProcessExpiry {
        document: Document,
    },
}

#[derive(Debug)]
enum Event {
    ClipStart(ClipId),
    ClipEnd(ClipId),
    Chunk(ClipId, isize), // ClipId and chunk index
}

fn processing_thread_loop(child_thread_receiver: Receiver<ProcessingInputMessage>) {
    let mut prev_document = Document::new();
    let mut prev_active_clips = BTreeSet::new();
    let mut preprocessor_cursor = Cursor::new_empty();
    let mut processors = BTreeMap::<ProcessorInstanceId, ChildThreadProcessorState>::new();

    while let Ok(mut msg) = child_thread_receiver.recv() {
        'interrupted: loop {
            match msg {
                ProcessingInputMessage::Process {
                    removed_processors,
                    document: new_document,
                    new_processors,
                    active_clips,
                } => {
                    // 1. Remove processors
                    for instance_id in removed_processors {
                        processors.remove(&instance_id);
                    }

                    // 2. Get the document update
                    // and see if we need to restart all processors from the beginning.
                    let mut restart_all = false;

                    // 2a. Deleted clips
                    for (clip_id, _prev_clip) in prev_document.removed_clips(&new_document) {
                        // See if this clip removal invalidates the cursor
                        let clip_cursor = preprocessor_cursor.get(clip_id);
                        if matches!(clip_cursor, ClipCursor::Index(_) | ClipCursor::After) {
                            // This clip invalidates all cursors
                            restart_all = true;
                        } else {
                            // Remove this clip from all cursors
                            preprocessor_cursor.remove_clip(clip_id);
                            for processor in processors.values_mut() {
                                processor.cursor.remove_clip(clip_id);
                            }
                        }
                    }

                    // 2b. Modified clips
                    if let Some(cursor_t) = preprocessor_cursor.time(&prev_document) {
                        for (clip_id, prev_clip, new_clip) in
                            prev_document.modified_clips(&new_document)
                        {
                            let ClipDescriptor {
                                name: _,
                                frequency: prev_frequency,
                                sample_rate: prev_sample_rate,
                                reference_time: prev_start_time,
                                chunk_size: prev_chunk_size,
                                fft_size: _,
                                averaging_count: _,
                            } = prev_clip.descriptor;
                            let ClipDescriptor {
                                name: _,
                                frequency,
                                sample_rate,
                                reference_time: start_time,
                                chunk_size,
                                fft_size: _,
                                averaging_count: _,
                            } = new_clip.descriptor;

                            let clip_cursor = preprocessor_cursor.get(clip_id);
                            let new_clip_start_t = new_clip
                                .descriptor
                                .time(new_clip.chunks.start_index() as f64);
                            let clip_affects_history =
                                matches!(clip_cursor, ClipCursor::Index(_) | ClipCursor::After)
                                    || new_clip_start_t < cursor_t;

                            let descriptor_changed = frequency != prev_frequency
                                || sample_rate != prev_sample_rate
                                || start_time != prev_start_time
                                || chunk_size != prev_chunk_size;

                            if clip_affects_history
                                && (descriptor_changed
                                    || !new_clip.chunks.is_continuation_of(&prev_clip.chunks)
                                    || {
                                        // If we are are `After` the clip, it has already been "finalized" in the processors.
                                        // So we don't allow any further edits to the chunk data,
                                        // even if the edits constitute a continuation.
                                        matches!(clip_cursor, ClipCursor::After)
                                            && new_clip.chunks.end_index()
                                                > prev_clip.chunks.end_index()
                                    })
                            {
                                // This clip invalidates all cursors
                                restart_all = true;
                            }
                        }
                    }

                    // 2c. New clips
                    for (clip_id, new_clip) in prev_document.added_clips(&new_document) {
                        if let Some(cursor_t) = preprocessor_cursor.time(&prev_document)
                            && {
                                let clip_start_t = new_clip
                                    .descriptor
                                    .time(new_clip.chunks.start_index() as f64);
                                clip_start_t < cursor_t
                            }
                        {
                            // This clip invalidates all cursors
                            restart_all = true;
                        } else {
                            // Add this clip to all cursors
                            preprocessor_cursor.add_clip(clip_id);
                            for processor in processors.values_mut() {
                                processor.cursor.add_clip(clip_id);
                            }
                        }
                    }

                    // 2d. Invalidate all cursors if the flag was set
                    if restart_all {
                        preprocessor_cursor = Cursor::start_of_document(&new_document);
                        for processor in processors.values_mut() {
                            processor.processor.reset();
                            processor.cursor = preprocessor_cursor.clone();
                        }
                    }

                    // 3. Add new processors
                    for (instance_id, associated_clip, processor) in new_processors {
                        // Adding a new processor means we need to preprocess from the beginning
                        // (but we don't need to invalidate existing processors)
                        preprocessor_cursor = Cursor::start_of_document(&new_document);
                        processors.insert(
                            instance_id,
                            ChildThreadProcessorState {
                                processor,
                                cursor: preprocessor_cursor.clone(),
                                associated_clip,
                            },
                        );
                    }

                    prev_document = new_document.clone();
                    prev_active_clips = active_clips.clone();
                }
                ProcessingInputMessage::ProcessExpiry {
                    document: new_document,
                } => {
                    // 1. Get the document update
                    // and see if we need to restart all processors from the beginning.
                    let mut restart_all = false;

                    // 1a. Deleted clips
                    // These only invalidate the cursor if the cursor is not After them.
                    for (clip_id, _prev_clip) in prev_document.removed_clips(&new_document) {
                        let clip_cursor = preprocessor_cursor.get(clip_id);
                        if matches!(clip_cursor, ClipCursor::Before | ClipCursor::Index(_)) {
                            // This clip invalidates all cursors
                            restart_all = true;
                        } else {
                            // Remove this clip from all cursors.
                            preprocessor_cursor.remove_clip(clip_id);
                            for processor in processors.values_mut() {
                                processor.cursor.remove_clip(clip_id);
                            }
                        }
                    }

                    // 2b. Modified clips
                    // These only invalidate the cursor if the cursor is not after the clip's new start_index
                    // (indicating a discontinuity in the data)
                    for (clip_id, _prev_clip, new_clip) in
                        prev_document.modified_clips(&new_document)
                    {
                        let clip_cursor = preprocessor_cursor.get(clip_id);
                        if matches!(clip_cursor, ClipCursor::Before)
                            || matches!(clip_cursor, ClipCursor::Index(i) if i < new_clip.chunks.start_index())
                        {
                            restart_all = true;
                        }
                    }

                    // 2c. New clips (invalid--expiry never creates new clips)
                    if prev_document.added_clips(&new_document).next().is_some() {
                        panic!("process_expiry() called with added clips--expiry cannot add clips")
                    }

                    // 2d. Invalidate all cursors if the flag was set
                    if restart_all {
                        preprocessor_cursor = Cursor::start_of_document(&new_document);
                        for processor in processors.values_mut() {
                            processor.processor.reset();
                            processor.cursor = preprocessor_cursor.clone();
                        }
                    }

                    prev_document = new_document.clone();
                }
            }

            // Process from the preprocessor cursor (which will be the earliest)
            let new_document = &prev_document;
            let active_clips = &prev_active_clips;
            while let Some(event) = preprocessor_cursor.advance(new_document, active_clips) {
                match event {
                    Event::ClipStart(clip_id) => {
                        let clip = new_document.clips.get(&clip_id).unwrap();

                        // Notify eligible processors of clip start. Cursors for
                        // processors bound to other clips still advance so the
                        // cursors stay comparable.
                        for processor_state in processors
                            .values_mut()
                            .filter(|ps| ps.cursor.is_before(&preprocessor_cursor))
                        {
                            processor_state.cursor = preprocessor_cursor.clone();
                            if processor_state.processes_clip(clip_id) {
                                processor_state
                                    .processor
                                    .start_clip(clip_id, &clip.descriptor);
                            }
                        }
                    }
                    Event::ClipEnd(clip_id) => {
                        // Notify eligible processors of clip end
                        for processor_state in processors
                            .values_mut()
                            .filter(|ps| ps.cursor.is_before(&preprocessor_cursor))
                        {
                            processor_state.cursor = preprocessor_cursor.clone();
                            if processor_state.processes_clip(clip_id) {
                                processor_state.processor.end_clip(clip_id);
                            }
                        }
                    }
                    Event::Chunk(clip_id, chunk_index) => {
                        let clip = new_document.clips.get(&clip_id).unwrap();
                        let chunk = clip.chunks.get(chunk_index).unwrap();

                        // Process with all processors bound to this clip
                        let work: Vec<_> = processors
                            .values_mut()
                            .filter(|ps| ps.cursor.is_before(&preprocessor_cursor))
                            .filter_map(|ps| {
                                ps.cursor = preprocessor_cursor.clone();
                                ps.processes_clip(clip_id).then_some(&mut ps.processor)
                            })
                            .collect();

                        work.into_par_iter().for_each(|processor| {
                            processor.process_chunk(clip_id, chunk_index, chunk.as_ref());
                        });
                    }
                }

                // Check for interrupting messages
                if let Ok(new_msg) = child_thread_receiver.try_recv() {
                    msg = new_msg;
                    for processor_state in processors.values_mut() {
                        processor_state.processor.flush();
                    }
                    // Continue outer loop to handle new message
                    continue 'interrupted;
                }
            }

            // Caught up: submit and read back queued GPU work.
            for processor_state in processors.values_mut() {
                processor_state.processor.flush();
            }
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        chunked_deque::ChunkedDeque,
        document::{Chunk, Clip},
        hardware::RawIqSamples,
        processor::{SpecificProcessorParameters, fm::FmProcessorParameters},
    };
    use num_complex::Complex;
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum MockCall {
        Reset,
        Start(ClipId),
        Chunk(ClipId, isize),
        End(ClipId),
    }

    struct MockProcessor {
        calls: Arc<Mutex<Vec<MockCall>>>,
    }

    impl Processor for MockProcessor {
        fn reset(&mut self) {
            self.calls.lock().unwrap().push(MockCall::Reset);
        }

        fn start_clip(&mut self, clip_id: ClipId, _descriptor: &ClipDescriptor) {
            self.calls.lock().unwrap().push(MockCall::Start(clip_id));
        }

        fn process_chunk(&mut self, clip_id: ClipId, index: isize, _data: &RawIqSamples) {
            self.calls
                .lock()
                .unwrap()
                .push(MockCall::Chunk(clip_id, index));
        }

        fn end_clip(&mut self, clip_id: ClipId) {
            self.calls.lock().unwrap().push(MockCall::End(clip_id));
        }
    }

    fn mock() -> (Arc<Mutex<Vec<MockCall>>>, Box<dyn Processor>) {
        let calls = Arc::new(Mutex::new(Vec::new()));
        (
            calls.clone(),
            Box::new(MockProcessor {
                calls: calls.clone(),
            }),
        )
    }

    fn test_document() -> Document {
        let mut document = Document::new();
        for (clip_id, reference_time) in [(1usize, 0.0), (2usize, 10.0)] {
            let descriptor = ClipDescriptor {
                name: format!("Clip {clip_id}"),
                frequency: 100e6,
                sample_rate: 2.4e6,
                reference_time,
                chunk_size: 8,
                fft_size: 8192,
                averaging_count: 1,
            };
            let mut chunks = ChunkedDeque::new();
            for seed in 0..2 {
                let samples = (0..descriptor.chunk_size)
                    .map(|index| Complex::new((seed * descriptor.chunk_size + index) as f32, 0.0))
                    .collect::<Vec<_>>()
                    .into_boxed_slice();
                chunks.push_back(Chunk::new(RawIqSamples::CF32(samples)));
            }
            document
                .clips
                .insert(clip_id, Arc::new(Clip { descriptor, chunks }));
        }
        document
    }

    fn process_message(
        removed_processors: Vec<ProcessorInstanceId>,
        new_processors: Vec<(ProcessorInstanceId, Option<ClipId>, Box<dyn Processor>)>,
        document: Document,
    ) -> ProcessingInputMessage {
        ProcessingInputMessage::Process {
            removed_processors,
            new_processors,
            document,
            active_clips: BTreeSet::new(),
        }
    }

    /// Run the processing thread over `messages`, then disconnect and join.
    fn run_messages(messages: Vec<ProcessingInputMessage>) {
        let (sender, receiver) = channel::<ProcessingInputMessage>();
        let handle = spawn(move || processing_thread_loop(receiver));
        for message in messages {
            sender.send(message).unwrap();
        }
        drop(sender);
        handle.join().unwrap();
    }

    #[test]
    fn none_association_dispatches_every_clip_in_time_order() {
        let (calls, processor) = mock();
        run_messages(vec![process_message(
            vec![],
            vec![(0, None, processor)],
            test_document(),
        )]);

        assert_eq!(
            *calls.lock().unwrap(),
            vec![
                MockCall::Start(1),
                MockCall::Chunk(1, 0),
                MockCall::Chunk(1, 1),
                MockCall::End(1),
                MockCall::Start(2),
                MockCall::Chunk(2, 0),
                MockCall::Chunk(2, 1),
                MockCall::End(2),
            ]
        );
    }

    #[test]
    fn association_dispatches_only_the_associated_clip() {
        let (calls, processor) = mock();
        run_messages(vec![process_message(
            vec![],
            vec![(0, Some(2), processor)],
            test_document(),
        )]);

        assert_eq!(
            *calls.lock().unwrap(),
            vec![
                MockCall::Start(2),
                MockCall::Chunk(2, 0),
                MockCall::Chunk(2, 1),
                MockCall::End(2),
            ]
        );
    }

    #[test]
    fn missing_association_dispatches_nothing() {
        let (calls, processor) = mock();
        run_messages(vec![process_message(
            vec![],
            vec![(0, Some(99), processor)],
            test_document(),
        )]);

        assert!(
            calls.lock().unwrap().is_empty(),
            "a missing association must not fall back to other clips"
        );
    }

    #[test]
    fn recreated_processor_starts_associated_clip_from_the_beginning() {
        let (first_calls, first) = mock();
        let (second_calls, second) = mock();
        let document = test_document();
        run_messages(vec![
            process_message(vec![], vec![(0, None, first)], document.clone()),
            // Changing the association recreates the instance; the new
            // instance must replay the associated clip from its first chunk.
            process_message(vec![0], vec![(1, Some(2), second)], document),
        ]);

        assert!(!first_calls.lock().unwrap().is_empty());
        assert_eq!(
            *second_calls.lock().unwrap(),
            vec![
                MockCall::Start(2),
                MockCall::Chunk(2, 0),
                MockCall::Chunk(2, 1),
                MockCall::End(2),
            ]
        );
    }

    fn parameters(associated_clip: Option<ClipId>) -> ProcessorParameters {
        ProcessorParameters {
            name: "FM Demodulator 1".to_string(),
            enabled: true,
            specific_parameters: SpecificProcessorParameters::Fm(FmProcessorParameters::default()),
            associated_clip,
        }
    }

    #[test]
    fn associated_clip_change_requires_recreation() {
        let all = parameters(None);
        let clip_one = parameters(Some(1));
        assert!(parameters_require_recreation(&all, &clip_one));
        assert!(parameters_require_recreation(
            &clip_one,
            &parameters(Some(2))
        ));
        assert!(!parameters_require_recreation(&clip_one, &clip_one));
    }

    #[test]
    fn name_and_enabled_changes_do_not_require_recreation() {
        let original = parameters(Some(1));
        let mut renamed = original.clone();
        renamed.name = "Renamed".to_string();
        assert!(!parameters_require_recreation(&original, &renamed));

        let mut disabled = original.clone();
        disabled.enabled = false;
        assert!(!parameters_require_recreation(&original, &disabled));
    }
}
