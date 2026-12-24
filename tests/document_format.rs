//! Document format v2 tests: v1 fixtures, postcard round trips, processor
//! allocation, and typed load errors.

use num_complex::Complex;
use sdr::chunked_deque::ChunkedDeque;
use sdr::document::{
    ActiveDocument, Chunk, Clip, ClipDescriptor, Document, LoadError, MAX_LOADED_ID, ProcessorId,
};
use sdr::hardware::RawIqSamples;
use sdr::processor::ProcessorParameters;
use sdr::processor::SpecificProcessorParameters;
use sdr::processor::am::AmProcessorParameters;
use sdr::processor::fm::FmProcessorParameters;
use sdr::spectrogram_config::{SpectrogramTargets, resolve_averaging_count, resolve_fft_size};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

mod common;

struct TestGpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

fn gpu() -> Option<&'static TestGpu> {
    static GPU: OnceLock<Option<TestGpu>> = OnceLock::new();
    GPU.get_or_init(|| common::gpu().map(|(device, queue)| TestGpu { device, queue }))
        .as_ref()
}

const V1_MAGIC: [u8; 5] = [0x53, 0x44, 0x52, 0x00, 0x01];

const V1_EMPTY: &[u8] = include_bytes!("../testing/fixtures/v1_empty.sdr");
const V1_ONE_CS8_CLIP: &[u8] = include_bytes!("../testing/fixtures/v1_one_cs8_clip.sdr");

fn temporary_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("sdr-format-v2-{}-{name}", std::process::id()))
}

fn save_bytes(document: &ActiveDocument, name: &str) -> Vec<u8> {
    let path = temporary_path(name);
    document.save_to_file(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    bytes
}

fn load_bytes(bytes: &[u8], name: &str) -> Result<ActiveDocument, LoadError> {
    let path = temporary_path(name);
    std::fs::write(&path, bytes).unwrap();
    let result = match gpu() {
        Some(gpu) => ActiveDocument::load_from_file(&path, &gpu.device, &gpu.queue),
        None => ActiveDocument::load_from_file_without_gpu(&path),
    };
    let _ = std::fs::remove_file(&path);
    result
}

fn default_processor_parameters() -> SpecificProcessorParameters {
    SpecificProcessorParameters::Fm(FmProcessorParameters::default())
}

fn processor(name: &str) -> ProcessorParameters {
    ProcessorParameters {
        name: name.to_string(),
        enabled: true,
        specific_parameters: default_processor_parameters(),
        associated_clip: None,
        start_time: None,
        end_time: None,
    }
}

fn descriptor(name: &str, sample_rate: f64, chunk_size: usize) -> ClipDescriptor {
    ClipDescriptor {
        name: name.to_string(),
        frequency: 100e6,
        sample_rate,
        reference_time: 0.0,
        chunk_size,
        fft_size: resolve_fft_size(sample_rate, 500.0),
        averaging_count: resolve_averaging_count(1.0),
    }
}

fn cs8_samples(length: usize, seed: i8) -> RawIqSamples {
    RawIqSamples::CS8(
        (0..length)
            .map(|index| Complex::new(seed.wrapping_add(index as i8), -(index as i8)))
            .collect::<Vec<_>>()
            .into_boxed_slice(),
    )
}

fn cs8_chunk(gpu: &TestGpu, length: usize, seed: i8) -> Chunk {
    Chunk::upload(&gpu.device, &gpu.queue, &cs8_samples(length, seed))
}

fn cs16_chunk(gpu: &TestGpu, length: usize, full_scale: f32) -> Chunk {
    Chunk::upload(
        &gpu.device,
        &gpu.queue,
        &RawIqSamples::cs16(
            (0..length)
                .map(|index| {
                    Complex::new(
                        (index as i32 * 37 - 100).clamp(-32768, 32767) as i16,
                        (index as i32 * -53 + 200).clamp(-32768, 32767) as i16,
                    )
                })
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            full_scale,
        ),
    )
}

fn cf32_chunk(gpu: &TestGpu, length: usize) -> Chunk {
    Chunk::upload(
        &gpu.device,
        &gpu.queue,
        &RawIqSamples::CF32(
            (0..length)
                .map(|index| Complex::new(index as f32 * 0.25, -(index as f32) * 0.5))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        ),
    )
}

/// Writers mirroring the two intermediate bincode v1 layouts that were
/// written under the same magic/version byte as the oldest v1 layout. They
/// exist only in tests so the loader can be exercised without a historical
/// build.
#[derive(Serialize)]
struct BakedSavedFixture {
    magic: [u8; 5],
    document: BakedDocumentFixture,
}

#[derive(Serialize)]
struct BakedDocumentFixture {
    clips: BTreeMap<usize, BakedClipFixture>,
}

#[derive(Clone)]
struct FixtureChunk(RawIqSamples);

impl Serialize for FixtureChunk {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        self.0.serialize(serializer)
    }
}

#[derive(Serialize)]
struct BakedClipFixture {
    descriptor: BakedDescriptorFixture,
    chunks: ChunkedDeque<FixtureChunk>,
}

#[derive(Serialize)]
struct BakedDescriptorFixture {
    name: String,
    frequency: f64,
    sample_rate: f64,
    reference_time: f64,
    chunk_size: usize,
    fft_size: usize,
    averaging_count: usize,
}

#[derive(Serialize)]
struct ProcessorsSavedFixture {
    magic: [u8; 5],
    document: ProcessorsDocumentFixture,
}

#[derive(Serialize)]
struct ProcessorsDocumentFixture {
    clips: BTreeMap<usize, BakedClipFixture>,
    processors: BTreeMap<usize, LegacyProcessorFixture>,
}

/// Processor parameters matching the legacy layout before `start_time`.
#[derive(Serialize)]
struct LegacyProcessorFixture {
    name: String,
    enabled: bool,
    specific_parameters: SpecificProcessorParameters,
    associated_clip: Option<usize>,
}

fn baked_clip(name: &str) -> BakedClipFixture {
    let mut chunks = ChunkedDeque::new();
    chunks.push_back(FixtureChunk(cs8_samples(16, 5)));
    BakedClipFixture {
        // Deliberately not the values the oldest layout would derive for a
        // 2.4 MSPS / 12,000-sample clip, so a misdecode is visible.
        descriptor: BakedDescriptorFixture {
            name: name.to_string(),
            frequency: 100e6,
            sample_rate: 2.4e6,
            reference_time: 12.5,
            chunk_size: 12_000,
            fft_size: 512,
            averaging_count: 7,
        },
        chunks,
    }
}

fn baked_fixture() -> Vec<u8> {
    bincode::serialize(&BakedSavedFixture {
        magic: V1_MAGIC,
        document: BakedDocumentFixture {
            clips: BTreeMap::from([(4, baked_clip("Baked"))]),
        },
    })
    .unwrap()
}

fn processors_fixture() -> Vec<u8> {
    let processor = LegacyProcessorFixture {
        name: "Baked FM".to_string(),
        enabled: false,
        specific_parameters: SpecificProcessorParameters::Fm(FmProcessorParameters {
            frequency: 101.7e6,
            bandwidth: 180e3,
            squelch_db: -90.0,
            squelch_hysteresis_db: 2.5,
        }),
        associated_clip: Some(4),
    };
    bincode::serialize(&ProcessorsSavedFixture {
        magic: V1_MAGIC,
        document: ProcessorsDocumentFixture {
            clips: BTreeMap::from([(4, baked_clip("Baked"))]),
            processors: BTreeMap::from([(3, processor)]),
        },
    })
    .unwrap()
}

fn clip_with_chunks(descriptor: ClipDescriptor, chunks: Vec<Chunk>) -> Clip {
    let mut deque = ChunkedDeque::new();
    for chunk in chunks {
        deque.push_back(chunk);
    }
    Clip {
        descriptor,
        chunks: deque,
    }
}

fn assert_document_eq(expected: &Document, actual: &Document) {
    assert_eq!(
        expected.clips.keys().collect::<Vec<_>>(),
        actual.clips.keys().collect::<Vec<_>>()
    );
    for (clip_id, expected_clip) in expected.clips.iter() {
        let actual_clip = actual.clips.get(clip_id).unwrap();
        assert_eq!(expected_clip.descriptor, actual_clip.descriptor);
        assert_eq!(
            expected_clip.chunks.start_index(),
            actual_clip.chunks.start_index()
        );
        assert_eq!(
            expected_clip.chunks.end_index(),
            actual_clip.chunks.end_index()
        );
        let expected_chunks: Vec<_> = expected_clip.chunks.iter().collect();
        let actual_chunks: Vec<_> = actual_clip.chunks.iter().collect();
        assert_eq!(expected_chunks.len(), actual_chunks.len());
        for (expected_chunk, actual_chunk) in expected_chunks.into_iter().zip(actual_chunks) {
            match (
                expected_chunk.read_samples().unwrap(),
                actual_chunk.read_samples().unwrap(),
            ) {
                (RawIqSamples::CS8(expected), RawIqSamples::CS8(actual)) => {
                    assert_eq!(&expected[..], &actual[..]);
                }
                (RawIqSamples::CF32(expected), RawIqSamples::CF32(actual)) => {
                    assert_eq!(&expected[..], &actual[..]);
                }
                (
                    RawIqSamples::CS16 {
                        samples: expected,
                        full_scale: expected_scale,
                    },
                    RawIqSamples::CS16 {
                        samples: actual,
                        full_scale: actual_scale,
                    },
                ) => {
                    assert_eq!(expected_scale, actual_scale);
                    assert_eq!(&expected[..], &actual[..]);
                }
                _ => panic!("IQ sample formats differ"),
            }
        }
    }
    assert_eq!(expected.processors, actual.processors);
}

fn load_fixture(bytes: &[u8], name: &str) -> ActiveDocument {
    load_bytes(bytes, name).unwrap()
}

#[test]
fn v1_empty_fixture_loads() {
    let document = load_fixture(V1_EMPTY, "v1-empty");
    assert!(document.document.clips.is_empty());
    assert!(document.document.processors.is_empty());
    assert_eq!(document.spectrogram_targets, SpectrogramTargets::default());
}

#[test]
fn v1_clip_fixture_restores_legacy_spectrogram_settings() {
    let Some(gpu) = gpu() else {
        eprintln!("no GPU adapter, skipping document format test");
        return;
    };
    let _ = gpu;
    let document = load_fixture(V1_ONE_CS8_CLIP, "v1-clip");
    assert_eq!(document.document.clips.len(), 1);
    assert!(document.document.processors.is_empty());

    let clip = document.document.clips.get(&0).unwrap();
    assert_eq!(clip.descriptor.name, "Clip 1");
    assert_eq!(clip.descriptor.frequency, 100e6);
    assert_eq!(clip.descriptor.sample_rate, 2.4e6);
    assert_eq!(clip.descriptor.chunk_size, 12_000);
    // The v1 renderer derived these from sample rate and chunk size.
    assert_eq!(clip.descriptor.fft_size, 8192);
    assert_eq!(clip.descriptor.averaging_count, 3);
    assert_eq!(clip.chunks.start_index(), 0);
    assert_eq!(clip.chunks.end_index(), 1);
    match clip.chunks.get(0).unwrap().read_samples().unwrap() {
        RawIqSamples::CS8(samples) => {
            assert_eq!(samples.len(), 16);
            assert_eq!(samples[0], Complex::new(1, -1));
        }
        RawIqSamples::CF32(_) | RawIqSamples::CS16 { .. } => panic!("fixture should be CS8"),
    }
}

#[test]
fn v1_baked_layout_loads_and_preserves_baked_settings() {
    let Some(gpu) = gpu() else {
        eprintln!("no GPU adapter, skipping document format test");
        return;
    };
    let _ = gpu;
    let document = load_fixture(&baked_fixture(), "v1-baked");
    assert_eq!(document.document.clips.len(), 1);
    assert!(document.document.processors.is_empty());

    let clip = document.document.clips.get(&4).unwrap();
    assert_eq!(clip.descriptor.name, "Baked");
    assert_eq!(clip.descriptor.frequency, 100e6);
    assert_eq!(clip.descriptor.sample_rate, 2.4e6);
    assert_eq!(clip.descriptor.reference_time, 12.5);
    assert_eq!(clip.descriptor.chunk_size, 12_000);
    // The baked values, not the oldest layout's derived 8192 / 3.
    assert_eq!(clip.descriptor.fft_size, 512);
    assert_eq!(clip.descriptor.averaging_count, 7);
    assert_eq!(clip.chunks.end_index(), 1);
    match clip.chunks.get(0).unwrap().read_samples().unwrap() {
        RawIqSamples::CS8(samples) => assert_eq!(samples.len(), 16),
        RawIqSamples::CF32(_) | RawIqSamples::CS16 { .. } => panic!("fixture should be CS8"),
    }
}

#[test]
fn v1_processors_layout_loads_processors() {
    let Some(gpu) = gpu() else {
        eprintln!("no GPU adapter, skipping document format test");
        return;
    };
    let _ = gpu;
    let document = load_fixture(&processors_fixture(), "v1-processors");
    assert_eq!(document.document.clips.len(), 1);
    assert_eq!(document.document.clips[&4].descriptor.fft_size, 512);
    assert_eq!(document.document.clips[&4].descriptor.averaging_count, 7);

    assert_eq!(document.document.processors.len(), 1);
    let processor = document.document.processors.get(&3).unwrap();
    assert_eq!(processor.name, "Baked FM");
    assert!(!processor.enabled);
    assert_eq!(processor.associated_clip, Some(4));
    assert_eq!(processor.start_time, None);
    match &processor.specific_parameters {
        SpecificProcessorParameters::Fm(parameters) => {
            assert_eq!(parameters.frequency, 101.7e6);
            assert_eq!(parameters.bandwidth, 180e3);
            assert_eq!(parameters.squelch_db, -90.0);
            assert_eq!(parameters.squelch_hysteresis_db, 2.5);
        }
        SpecificProcessorParameters::Am(_) | SpecificProcessorParameters::Adsb(_) => {
            panic!("fixture should decode as FM")
        }
    }
}

#[test]
fn v1_intermediate_layouts_reject_trailing_and_truncated_bytes() {
    for (name, fixture) in [
        ("v1-baked", baked_fixture()),
        ("v1-processors", processors_fixture()),
    ] {
        let mut trailing = fixture.clone();
        trailing.push(0);
        assert!(
            matches!(
                load_bytes(&trailing, &format!("{name}-trailing")),
                Err(LoadError::TrailingLegacyBytes { .. })
            ),
            "{name} with a trailing byte should be rejected"
        );

        // Cut through the clip payload so no layout can decode a complete
        // value; truncating only the trailing processor map would instead
        // leave a valid clips-only prefix and be reported as trailing bytes.
        let truncated = &fixture[..fixture.len() / 2];
        assert!(
            matches!(
                load_bytes(truncated, &format!("{name}-truncated")),
                Err(LoadError::MalformedLegacy(_))
            ),
            "{name} truncated should be malformed"
        );
    }
}

#[test]
fn v2_empty_document_round_trips() {
    let document = ActiveDocument::new();
    let bytes = save_bytes(&document, "v2-empty");
    assert_eq!(&bytes[..4], &[0x53, 0x44, 0x52, 0x00][..]);
    assert_eq!(bytes[4], 2);
    assert_eq!(bytes[5], 0);
    assert_eq!(
        u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize,
        bytes.len() - 16
    );

    let loaded = load_bytes(&bytes, "v2-empty-load").unwrap();
    assert_document_eq(&document.document, &loaded.document);
    assert_eq!(loaded.document.clips.len(), 0);
    assert_eq!(loaded.document.processors.len(), 0);
}

#[test]
fn v2_multiple_clips_and_both_sample_formats_round_trip() {
    let Some(gpu) = gpu() else {
        eprintln!("no GPU adapter, skipping document format test");
        return;
    };
    let mut document = ActiveDocument::new();
    document.document.clips.insert(
        2,
        Arc::new(clip_with_chunks(
            descriptor("CS8", 2.4e6, 12_000),
            vec![cs8_chunk(gpu, 32, 3), cs8_chunk(gpu, 16, -7)],
        )),
    );
    document.document.clips.insert(
        9,
        Arc::new(clip_with_chunks(
            descriptor("CF32", 48_000.0, 1_024),
            vec![cf32_chunk(gpu, 64)],
        )),
    );

    let bytes = save_bytes(&document, "v2-clips");
    let loaded = load_bytes(&bytes, "v2-clips-load").unwrap();
    assert_document_eq(&document.document, &loaded.document);
    assert_eq!(
        loaded.document.clips.get(&2).unwrap().descriptor.fft_size,
        8192
    );
    assert_eq!(
        loaded
            .document
            .clips
            .get(&2)
            .unwrap()
            .descriptor
            .averaging_count,
        8
    );
    assert_eq!(
        loaded.document.clips.get(&9).unwrap().descriptor.fft_size,
        128
    );
}

#[test]
fn v2_cs16_clip_with_custom_full_scale_round_trips() {
    let Some(gpu) = gpu() else {
        eprintln!("no GPU adapter, skipping document format test");
        return;
    };
    let mut document = ActiveDocument::new();
    document.document.clips.insert(
        4,
        Arc::new(clip_with_chunks(
            descriptor("CS16", 2.4e6, 12_000),
            vec![cs16_chunk(gpu, 24, 2048.0), cs16_chunk(gpu, 8, 2048.0)],
        )),
    );

    let bytes = save_bytes(&document, "v2-cs16");
    let loaded = load_bytes(&bytes, "v2-cs16-load").unwrap();
    assert_document_eq(&document.document, &loaded.document);
    let clip = loaded.document.clips.get(&4).unwrap();
    match clip.chunks.get(0).unwrap().read_samples().unwrap() {
        RawIqSamples::CS16 {
            samples,
            full_scale,
        } => {
            assert_eq!(samples.len(), 24);
            assert_eq!(full_scale, 2048.0);
        }
        other => panic!("expected CS16, got {other:?}"),
    }
}

#[test]
fn v2_custom_spectrogram_overrides_round_trip() {
    let Some(gpu) = gpu() else {
        eprintln!("no GPU adapter, skipping document format test");
        return;
    };
    let mut document = ActiveDocument::new();
    document.document.clips.insert(
        2,
        Arc::new(clip_with_chunks(
            descriptor("CS8", 2.4e6, 12_000),
            vec![cs8_chunk(gpu, 32, 3)],
        )),
    );
    let selection = BTreeSet::from([2]);
    document
        .set_selected_fft_size(&selection, 256, u64::MAX)
        .unwrap();
    document
        .set_selected_averaging_count(&selection, 5, u64::MAX)
        .unwrap();

    let bytes = save_bytes(&document, "v2-spectrogram-overrides");
    let loaded = load_bytes(&bytes, "v2-spectrogram-overrides-load").unwrap();
    assert_document_eq(&document.document, &loaded.document);
    let descriptor = &loaded.document.clips.get(&2).unwrap().descriptor;
    assert_eq!(descriptor.fft_size, 256);
    assert_eq!(descriptor.averaging_count, 5);
}

#[test]
fn v2_processors_round_trip() {
    let mut document = ActiveDocument::new();
    document.add_processor(default_processor_parameters());
    document.add_processor(default_processor_parameters());
    document.document.processors.get_mut(&1).unwrap().enabled = false;
    document.document.processors.get_mut(&1).unwrap().start_time = Some(12.5);
    document.document.processors.get_mut(&1).unwrap().end_time = Some(22.5);

    let bytes = save_bytes(&document, "v2-processors");
    let loaded = load_bytes(&bytes, "v2-processors-load").unwrap();
    assert_document_eq(&document.document, &loaded.document);
    assert_eq!(loaded.document.processors.len(), 2);
    assert_eq!(loaded.document.processors.get(&1).unwrap().name, "");
    assert_eq!(
        loaded.document.processors.get(&1).unwrap().display_title(),
        "FM - 100 MHz"
    );
    assert!(!loaded.document.processors.get(&1).unwrap().enabled);
    assert_eq!(
        loaded.document.processors.get(&1).unwrap().start_time,
        Some(12.5)
    );
    assert_eq!(
        loaded.document.processors.get(&1).unwrap().end_time,
        Some(22.5)
    );
    assert_eq!(
        loaded.document.processors.get(&1).unwrap().associated_clip,
        None
    );
}

#[test]
fn v2_am_processor_round_trips() {
    let mut document = ActiveDocument::new();
    let id = document.add_processor(SpecificProcessorParameters::Am(AmProcessorParameters {
        frequency: 118.5e6,
        bandwidth: 8_330.0,
        gain_up_time_constant: 0.25,
        gain_down_time_constant: 0.02,
        dc_time_constant: 0.75,
        target_max_amplitude: 0.9,
    }));
    assert_eq!(document.document.processors[&id].name, "");
    assert_eq!(
        document.document.processors[&id].display_title(),
        "AM - 118.5 MHz"
    );

    let bytes = save_bytes(&document, "v2-am-processor");
    let loaded = load_bytes(&bytes, "v2-am-processor-load").unwrap();
    assert_document_eq(&document.document, &loaded.document);
    match &loaded.document.processors[&id].specific_parameters {
        SpecificProcessorParameters::Am(am) => {
            assert_eq!(am.frequency, 118.5e6);
            assert_eq!(am.bandwidth, 8_330.0);
            assert_eq!(am.gain_up_time_constant, 0.25);
            assert_eq!(am.gain_down_time_constant, 0.02);
            assert_eq!(am.dc_time_constant, 0.75);
            assert_eq!(am.target_max_amplitude, 0.9);
        }
        _ => panic!("expected AM processor"),
    }
}

#[test]
fn v2_processor_clip_association_round_trips() {
    let mut document = ActiveDocument::new();
    let associated = document.add_processor(default_processor_parameters());
    let unassociated = document.add_processor(default_processor_parameters());
    document
        .document
        .processors
        .get_mut(&associated)
        .unwrap()
        .associated_clip = Some(7);

    let bytes = save_bytes(&document, "v2-processor-association");
    let loaded = load_bytes(&bytes, "v2-processor-association-load").unwrap();

    assert_eq!(
        loaded
            .document
            .processors
            .get(&associated)
            .unwrap()
            .associated_clip,
        Some(7)
    );
    assert_eq!(
        loaded
            .document
            .processors
            .get(&unassociated)
            .unwrap()
            .associated_clip,
        None
    );
}

#[test]
fn processor_ids_are_never_reused() {
    let mut document = ActiveDocument::new();
    assert_eq!(document.add_processor(default_processor_parameters()), 1);
    assert_eq!(document.add_processor(default_processor_parameters()), 2);
    assert_eq!(document.document.processors.get(&1).unwrap().name, "");
    assert_eq!(document.document.processors.get(&2).unwrap().name, "");

    let removed = document.remove_processor(1).unwrap();
    assert_eq!(removed.name, "");

    // ID 1 is not reused even though the name becomes available again.
    assert_eq!(document.add_processor(default_processor_parameters()), 3);
    assert_eq!(document.document.processors.len(), 2);
}

#[test]
fn processor_allocation_continues_after_load() {
    let mut source = ActiveDocument::new();
    source
        .document
        .processors
        .insert(5, processor("Existing 5"));
    source
        .document
        .processors
        .insert(9, processor("Existing 9"));

    let bytes = save_bytes(&source, "allocation-source");
    let mut loaded = load_bytes(&bytes, "allocation-load").unwrap();
    assert_eq!(loaded.document.processors.len(), 2);
    assert_eq!(loaded.add_processor(default_processor_parameters()), 10);
    assert_eq!(loaded.document.processors.get(&10).unwrap().name, "");
}

#[test]
fn processors_are_document_scoped() {
    let mut first = ActiveDocument::new();
    let first_id: ProcessorId = first.add_processor(default_processor_parameters());
    let mut second = ActiveDocument::new();
    let second_id: ProcessorId = second.add_processor(default_processor_parameters());

    assert_eq!(first_id, 1);
    assert_eq!(second_id, 1);
    assert_eq!(first.document.processors.len(), 1);
    assert_eq!(second.document.processors.len(), 1);

    let first_bytes = save_bytes(&first, "scope-first");
    let second_bytes = save_bytes(&second, "scope-second");
    let reloaded_first = load_bytes(&first_bytes, "scope-first-load").unwrap();
    let reloaded_second = load_bytes(&second_bytes, "scope-second-load").unwrap();
    assert_eq!(reloaded_first.document.processors.len(), 1);
    assert_eq!(reloaded_second.document.processors.len(), 1);
    assert_eq!(reloaded_first.document.processors.get(&1).unwrap().name, "");
    assert_eq!(
        reloaded_second.document.processors.get(&1).unwrap().name,
        ""
    );
}

#[test]
fn v2_odd_length_cs8_chunk_round_trips() {
    let Some(gpu) = gpu() else {
        eprintln!("no GPU adapter, skipping document format test");
        return;
    };
    let mut document = ActiveDocument::new();
    document.document.clips.insert(
        0,
        Arc::new(clip_with_chunks(
            descriptor("Odd", 2.4e6, 5),
            vec![cs8_chunk(gpu, 5, 9)],
        )),
    );
    let bytes = save_bytes(&document, "v2-odd-cs8");
    let loaded = load_bytes(&bytes, "v2-odd-cs8-load").unwrap();
    assert_document_eq(&document.document, &loaded.document);
    match loaded.document.clips[&0]
        .chunks
        .get(0)
        .unwrap()
        .read_samples()
        .unwrap()
    {
        RawIqSamples::CS8(samples) => assert_eq!(samples.len(), 5),
        other => panic!("expected CS8, got {other:?}"),
    }
}

#[test]
fn v2_byte_output_is_deterministic() {
    let Some(gpu) = gpu() else {
        eprintln!("no GPU adapter, skipping document format test");
        return;
    };
    let mut document = ActiveDocument::new();
    document.document.clips.insert(
        1,
        Arc::new(clip_with_chunks(
            descriptor("Deterministic", 2.4e6, 4_096),
            vec![cs8_chunk(gpu, 32, 1)],
        )),
    );
    document.add_processor(default_processor_parameters());

    let first = save_bytes(&document, "deterministic-1");
    let second = save_bytes(&document, "deterministic-2");
    assert_eq!(first, second);
}

#[test]
fn v2_header_errors_are_typed() {
    let bytes = save_bytes(&ActiveDocument::new(), "header-base");

    assert!(matches!(
        load_bytes(&[], "header-empty"),
        Err(LoadError::HeaderTooShort { len: 0 })
    ));
    assert!(matches!(
        load_bytes(&bytes[..3], "header-short"),
        Err(LoadError::HeaderTooShort { len: 3 })
    ));
    assert!(matches!(
        load_bytes(&bytes[..10], "header-mid"),
        Err(LoadError::HeaderTooShort { len: 10 })
    ));

    let mut bad_magic = bytes.clone();
    bad_magic[0] = 0x00;
    assert!(matches!(
        load_bytes(&bad_magic, "bad-magic"),
        Err(LoadError::InvalidMagic([0, 0x44, 0x52, 0x00]))
    ));

    let mut bad_version = bytes.clone();
    bad_version[4] = 0x07;
    assert!(matches!(
        load_bytes(&bad_version, "bad-version"),
        Err(LoadError::UnsupportedVersion(7))
    ));

    let mut bad_flags = bytes.clone();
    bad_flags[5] = 1;
    assert!(matches!(
        load_bytes(&bad_flags, "bad-flags"),
        Err(LoadError::InvalidHeaderFlags(1))
    ));

    let mut bad_reserved = bytes.clone();
    bad_reserved[6] = 1;
    assert!(matches!(
        load_bytes(&bad_reserved, "bad-reserved"),
        Err(LoadError::InvalidReservedHeader(1))
    ));

    let mut beyond_eof = bytes.clone();
    let declared = u64::from_le_bytes(beyond_eof[8..16].try_into().unwrap()) + 1;
    beyond_eof[8..16].copy_from_slice(&declared.to_le_bytes());
    assert!(matches!(
        load_bytes(&beyond_eof, "beyond-eof"),
        Err(LoadError::PayloadBeyondEof { .. })
    ));

    let mut trailing_file = bytes.clone();
    trailing_file.push(0);
    assert!(matches!(
        load_bytes(&trailing_file, "trailing-file"),
        Err(LoadError::TrailingFileBytes { .. })
    ));
}

#[test]
fn v2_payload_errors_are_typed() {
    let mut bytes = save_bytes(&ActiveDocument::new(), "payload-base");

    let mut corrupt = bytes.clone();
    corrupt[16] = 0xff;
    assert!(matches!(
        load_bytes(&corrupt, "corrupt-payload"),
        Err(LoadError::Postcard(_))
    ));

    // A valid payload with an extra trailing byte and a matching length.
    bytes.push(0);
    let declared = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) + 1;
    bytes[8..16].copy_from_slice(&declared.to_le_bytes());
    assert!(matches!(
        load_bytes(&bytes, "trailing-payload"),
        Err(LoadError::TrailingPayloadBytes(1))
    ));
}

#[test]
fn v1_errors_are_typed() {
    let truncated = &V1_ONE_CS8_CLIP[..V1_ONE_CS8_CLIP.len() - 4];
    assert!(matches!(
        load_bytes(truncated, "v1-truncated"),
        Err(LoadError::MalformedLegacy(_))
    ));

    let mut trailing = V1_EMPTY.to_vec();
    trailing.push(0);
    assert!(matches!(
        load_bytes(&trailing, "v1-trailing"),
        Err(LoadError::TrailingLegacyBytes { .. })
    ));
}

#[test]
fn v2_invalid_clip_descriptors_are_rejected_with_typed_errors() {
    // A zero/NaN sample rate produces a NaN clip time and would panic the
    // analysis sort; the other fields would fail later in graphics or DSP.
    let cases: [(&str, fn(&mut ClipDescriptor)); 8] = [
        ("sample_rate", |descriptor| descriptor.sample_rate = 0.0),
        ("sample_rate", |descriptor| {
            descriptor.sample_rate = f64::NAN
        }),
        ("frequency", |descriptor| descriptor.frequency = f64::NAN),
        ("reference_time", |descriptor| {
            descriptor.reference_time = f64::INFINITY
        }),
        ("chunk_size", |descriptor| descriptor.chunk_size = 0),
        ("fft_size", |descriptor| descriptor.fft_size = 6),
        ("fft_size", |descriptor| descriptor.fft_size = 2),
        ("averaging_count", |descriptor| {
            descriptor.averaging_count = 0
        }),
    ];

    for (index, (expected_field, mutate)) in cases.into_iter().enumerate() {
        let mut clip_descriptor = descriptor("Clip 1", 2.4e6, 128);
        mutate(&mut clip_descriptor);

        let mut document = ActiveDocument::new();
        document.document.clips.insert(
            0,
            Arc::new(Clip {
                descriptor: clip_descriptor,
                chunks: ChunkedDeque::new(),
            }),
        );

        let saved_name = format!("invalid-descriptor-{index}");
        let bytes = save_bytes(&document, &saved_name);
        match load_bytes(&bytes, &format!("{saved_name}-load")) {
            Err(LoadError::InvalidClipDescriptor { clip_id, field, .. }) => {
                assert_eq!(clip_id, 0);
                assert_eq!(field, expected_field);
            }
            other => panic!("expected an invalid descriptor error, got {other:?}"),
        }
    }
}

#[test]
fn v2_clip_ids_above_the_load_limit_are_rejected_quickly() {
    let huge_id = 1usize << 40;
    let mut document = ActiveDocument::new();
    document.document.clips.insert(
        huge_id,
        Arc::new(clip_with_chunks(
            descriptor("Clip 1", 2.4e6, 128),
            Vec::new(),
        )),
    );

    let bytes = save_bytes(&document, "huge-clip-id");
    assert!(matches!(
        load_bytes(&bytes, "huge-clip-id-load"),
        Err(LoadError::IdTooLarge { kind: "clip", id, limit })
            if id == huge_id && limit == MAX_LOADED_ID
    ));
}

#[test]
fn v2_overflowing_clip_names_and_processor_ids_are_rejected() {
    // A usize::MAX clip number would overflow the name counter.
    let mut document = ActiveDocument::new();
    let mut clip_descriptor = descriptor("Clip 1", 2.4e6, 128);
    clip_descriptor.name = format!("Clip {}", usize::MAX);
    document.document.clips.insert(
        0,
        Arc::new(Clip {
            descriptor: clip_descriptor,
            chunks: ChunkedDeque::new(),
        }),
    );
    let bytes = save_bytes(&document, "max-clip-name");
    assert!(matches!(
        load_bytes(&bytes, "max-clip-name-load"),
        Err(LoadError::IdOverflow {
            kind: "clip name counter"
        })
    ));

    // A usize::MAX processor id is rejected instead of wrapping to 0 and
    // reusing an existing id.
    let mut document = ActiveDocument::new();
    document
        .document
        .processors
        .insert(usize::MAX, processor("Existing"));
    let bytes = save_bytes(&document, "max-processor-id");
    assert!(matches!(
        load_bytes(&bytes, "max-processor-id-load"),
        Err(LoadError::IdTooLarge { kind: "processor", id, .. }) if id == usize::MAX
    ));
}
