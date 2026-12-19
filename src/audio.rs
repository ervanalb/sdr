#[cfg(feature = "audio")]
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
#[cfg(feature = "audio")]
use std::fmt;
use std::sync::Arc;
#[cfg(feature = "audio")]
use std::sync::Mutex;
#[cfg(any(feature = "audio", test))]
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};

pub const SAMPLE_RATE: f64 = 48000.;

/// Failure to open an audio output stream.
#[cfg(feature = "audio")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioInitError {
    /// The host reported no default output device.
    NoOutputDevice,
}

#[cfg(feature = "audio")]
impl fmt::Display for AudioInitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoOutputDevice => write!(f, "no audio output device available"),
        }
    }
}

#[cfg(feature = "audio")]
impl std::error::Error for AudioInitError {}

#[derive(Debug, Clone, Copy)]
pub struct FeedResult {
    pub last_played_seq_num: Option<isize>,
    pub underrun: bool,
}

pub struct AudioBuffer {
    pub seq_num: isize,
    pub data: Arc<[f32]>,
}

/// Playback's view of the buffer currently being consumed.
///
/// The data is shared with the transmission history, so starting a buffer is
/// a refcount bump rather than a copy.
#[cfg(any(feature = "audio", test))]
struct PlaybackInput {
    data: Arc<[f32]>,
    pos: usize,
}

#[cfg(any(feature = "audio", test))]
impl PlaybackInput {
    fn new() -> Self {
        Self {
            data: Arc::from([]),
            pos: 0,
        }
    }

    fn is_empty(&self) -> bool {
        self.pos >= self.data.len()
    }

    fn len(&self) -> usize {
        self.data.len() - self.pos
    }

    fn set(&mut self, data: Arc<[f32]>) {
        self.data = data;
        self.pos = 0;
    }

    fn copy_into(&mut self, out: &mut [f32]) {
        let len = out.len().min(self.len());
        out[..len].copy_from_slice(&self.data[self.pos..self.pos + len]);
        self.pos += len;
    }
}

#[cfg(any(feature = "audio", test))]
enum AudioResponse {
    Played(isize),
    Underrun,
}

/// Fill one audio callback's `out_data` from queued input buffers.
///
/// A disconnected input channel means [`AudioOutput`] was dropped: silence the
/// rest of the callback and return instead of panicking on the audio thread.
/// A disconnected response channel means the owner is gone, so reporting is
/// skipped but already-queued audio is still played out.
#[cfg(any(feature = "audio", test))]
fn service_output(
    mut out_data: &mut [f32],
    in_data: &mut PlaybackInput,
    to_audio_rx: &Receiver<AudioBuffer>,
    from_audio_tx: &Sender<AudioResponse>,
    underrun: &mut bool,
) {
    while !out_data.is_empty() {
        // See if we need to read more input data
        if in_data.is_empty() {
            match to_audio_rx.try_recv() {
                Ok(buffer) => {
                    let _ = from_audio_tx.send(AudioResponse::Played(buffer.seq_num));
                    *underrun = false;
                    in_data.set(buffer.data);
                }
                Err(TryRecvError::Empty) => {
                    // No buffer available - underrun
                    // Fill rest with zeros and report it
                    out_data.fill(0.);
                    if !*underrun {
                        let _ = from_audio_tx.send(AudioResponse::Underrun);
                        *underrun = true;
                    }
                    return;
                }
                Err(TryRecvError::Disconnected) => {
                    // The output was dropped. Stop cleanly rather than
                    // panicking the audio callback.
                    out_data.fill(0.);
                    return;
                }
            };
        }

        let len = out_data.len().min(in_data.len());
        in_data.copy_into(&mut out_data[..len]);
        out_data = &mut out_data[len..];
    }
}

#[cfg(feature = "audio")]
pub struct AudioOutput {
    to_audio_thread: Sender<AudioBuffer>,
    from_audio_thread: Receiver<AudioResponse>,
    last_played_seq_num: Option<isize>,
    /// The stream is optional so `Drop` can stop the callback before the
    /// channels are dropped. Otherwise the callback observes a disconnected
    /// channel during normal playback teardown.
    _stream: Option<cpal::Stream>,
    /// First error reported by the stream's error callback. A device loss or
    /// fatal stream error is surfaced from [`Self::feed`] so playback stops
    /// instead of continuing to claim it is running.
    stream_error: Arc<Mutex<Option<String>>>,
}

#[cfg(feature = "audio")]
impl Drop for AudioOutput {
    fn drop(&mut self) {
        // Stop the audio callback first. Dropping the stream blocks until the
        // callback has finished, so by the time the channels drop below the
        // callback is no longer running.
        self._stream.take();
    }
}

#[cfg(feature = "audio")]
impl AudioOutput {
    pub fn new() -> Result<Self, Box<dyn std::error::Error>> {
        // Setup cpal
        let host = cpal::default_host();
        let device = host.default_output_device();
        Self::with_device(device)
    }

    /// Open a stream on `device`, or report [`AudioInitError::NoOutputDevice`].
    ///
    /// Split out from [`Self::new`] so the missing-device path is testable
    /// without depending on the host's device inventory.
    fn with_device(device: Option<cpal::Device>) -> Result<Self, Box<dyn std::error::Error>> {
        let device = device.ok_or(AudioInitError::NoOutputDevice)?;

        let config = cpal::StreamConfig {
            channels: 1,
            sample_rate: SAMPLE_RATE as u32,
            buffer_size: cpal::BufferSize::Default,
        };

        // Create channels with capacity for all buffers
        let (to_audio_tx, to_audio_rx) = mpsc::channel::<AudioBuffer>();
        // (plus an underrun message)
        let (from_audio_tx, from_audio_rx) = mpsc::channel::<AudioResponse>();

        // Spawn audio thread
        let stream_error = Arc::new(Mutex::new(None));
        let stream = {
            // Setting this to true will avoid emitting underruns
            // until the first real audio data arrives
            let mut underrun = true;
            let mut in_data = PlaybackInput::new();
            let data_callback = move |out_data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                service_output(
                    out_data,
                    &mut in_data,
                    &to_audio_rx,
                    &from_audio_tx,
                    &mut underrun,
                );
            };
            let error_sink = Arc::clone(&stream_error);
            let error_callback = move |err: cpal::StreamError| {
                log::error!("Audio stream error: {err}");
                if let Ok(mut slot) = error_sink.lock()
                    && slot.is_none()
                {
                    *slot = Some(err.to_string());
                }
            };

            let stream =
                device.build_output_stream(&config, data_callback, error_callback, None)?;

            stream.play()?;
            stream
        };

        Ok(Self {
            to_audio_thread: to_audio_tx,
            from_audio_thread: from_audio_rx,
            last_played_seq_num: None,
            _stream: Some(stream),
            stream_error,
        })
    }

    pub fn feed(
        &mut self,
        bufs: impl Iterator<Item = AudioBuffer>,
    ) -> Result<FeedResult, Box<dyn std::error::Error>> {
        // A stream error means the output device changed or failed. Stop the
        // callback and report it so the owner stops playback instead of
        // feeding audio into a dead stream.
        let stream_error = self
            .stream_error
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        if let Some(error) = stream_error {
            self._stream.take();
            return Err(format!("audio stream error: {error}").into());
        }

        let mut underrun = false;

        // Receive from the audio thread
        loop {
            match self.from_audio_thread.try_recv() {
                Ok(AudioResponse::Played(seq_num)) => {
                    // Update last played index from the buffer we just got back
                    self.last_played_seq_num = Some(seq_num);
                }
                Ok(AudioResponse::Underrun) => {
                    underrun = true;
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    return Err("Audio thread disconnected".into());
                }
            }
        }

        for buf in bufs {
            if self.to_audio_thread.send(buf).is_err() {
                return Err("Audio output disconnected".into());
            }
        }

        Ok(FeedResult {
            last_played_seq_num: self.last_played_seq_num,
            underrun,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn response_channel() -> (Sender<AudioResponse>, Receiver<AudioResponse>) {
        mpsc::channel()
    }

    #[test]
    fn playback_input_shares_and_consumes_the_buffer_in_place() {
        let data: Arc<[f32]> = Arc::from([0.5, -0.5, 1.0]);
        let mut input = PlaybackInput::new();
        assert!(input.is_empty());

        input.set(data.clone());
        assert_eq!(
            Arc::strong_count(&data),
            2,
            "starting playback must not copy"
        );

        let mut out = [0.0; 2];
        input.copy_into(&mut out);
        assert_eq!(out, [0.5, -0.5]);
        assert_eq!(input.len(), 1);

        input.copy_into(&mut out[..1]);
        assert_eq!(out[0], 1.0);
        assert!(input.is_empty());
    }

    #[test]
    fn callback_silences_a_disconnected_input() {
        let (input_tx, input_rx) = mpsc::channel::<AudioBuffer>();
        drop(input_tx);
        let (response_tx, _response_rx) = response_channel();
        let mut in_data = PlaybackInput::new();
        let mut underrun = false;
        let mut out_data = [1.0; 8];

        service_output(
            &mut out_data,
            &mut in_data,
            &input_rx,
            &response_tx,
            &mut underrun,
        );

        assert_eq!(out_data, [0.0; 8]);
    }

    #[test]
    fn callback_ignores_a_disconnected_response_channel() {
        let (input_tx, input_rx) = mpsc::channel::<AudioBuffer>();
        input_tx
            .send(AudioBuffer {
                seq_num: 7,
                data: Arc::from([0.25; 4]),
            })
            .unwrap();
        let (response_tx, response_rx) = response_channel();
        drop(response_rx);
        let mut in_data = PlaybackInput::new();
        let mut underrun = false;
        let mut out_data = [1.0; 4];

        service_output(
            &mut out_data,
            &mut in_data,
            &input_rx,
            &response_tx,
            &mut underrun,
        );

        assert_eq!(out_data, [0.25; 4]);
    }

    #[cfg(feature = "audio")]
    #[test]
    fn feed_reports_a_disconnected_output() {
        let (to_audio_tx, to_audio_rx) = mpsc::channel::<AudioBuffer>();
        drop(to_audio_rx);
        let (_from_audio_tx, from_audio_rx) = response_channel();
        let mut output = AudioOutput {
            to_audio_thread: to_audio_tx,
            from_audio_thread: from_audio_rx,
            last_played_seq_num: None,
            _stream: None,
            stream_error: Arc::new(Mutex::new(None)),
        };

        let result = output.feed(std::iter::once(AudioBuffer {
            seq_num: 0,
            data: Arc::from([0.0; 4]),
        }));

        assert!(result.is_err());
    }

    #[cfg(feature = "audio")]
    #[test]
    fn feed_stops_playback_after_a_stream_error() {
        // A cpal stream error (for example the output device disappearing) is
        // recorded by the error callback. The next feed must report it so the
        // frontend stops playback rather than continuing as if audio works.
        let (to_audio_tx, to_audio_rx) = mpsc::channel::<AudioBuffer>();
        let (_from_audio_tx, from_audio_rx) = response_channel();
        let mut output = AudioOutput {
            to_audio_thread: to_audio_tx,
            from_audio_thread: from_audio_rx,
            last_played_seq_num: None,
            _stream: None,
            stream_error: Arc::new(Mutex::new(Some("device lost".to_string()))),
        };

        let error = output.feed(std::iter::empty()).unwrap_err();
        assert!(
            error.to_string().contains("device lost"),
            "stream error is surfaced: {error}"
        );

        // The sender is still alive, so the error came from the stream state
        // rather than a disconnected channel.
        assert!(to_audio_rx.try_recv().is_err());
    }

    #[cfg(feature = "audio")]
    #[test]
    fn missing_output_device_is_a_recoverable_error() {
        let result = AudioOutput::with_device(None);

        match result {
            Ok(_) => panic!("opening a stream without a device must fail"),
            Err(error) => assert_eq!(error.to_string(), "no audio output device available"),
        }
    }
}
