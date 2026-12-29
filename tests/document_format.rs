//! Version 3 document format tests: header validation, deterministic
//! postcard round trips through the centralized state, fresh runtime IDs,
//! zeroed versions on load, and typed load errors.

use num_complex::Complex;
use sdr::core_state::CoreState;
use sdr::document::{
    Chunk, ChunkId, Clip, ClipData, ClipDescriptor, ClipDirection, ClipVersions, DocumentId,
    LoadError, ProcessorId, SaveError, StoredDocument, read_stored_document,
    validate_stored_for_device, write_stored_document,
};
use sdr::hardware::RawIqSamples;
use sdr::processor::am::AmProcessorParameters;
use sdr::processor::fm::FmProcessorParameters;
use sdr::processor::{ProcessorParameters, SpecificProcessorParameters};
use sdr::spectrogram_config::{resolve_averaging_count, resolve_fft_size};
use std::path::PathBuf;
use std::sync::OnceLock;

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

fn load_with_gpu(
    state: &mut CoreState,
    stored: StoredDocument,
    gpu: &TestGpu,
) -> Result<(), LoadError> {
    let uploads = CoreState::upload_stored_chunks(&stored, &gpu.device, &gpu.queue);
    state.load_from_stored(stored, Some(&uploads)).map(|_| ())
}

fn temporary_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("sdr-format-v3-{}-{name}", std::process::id()))
}

fn descriptor(name: &str, sample_rate: f64, chunk_size: usize) -> ClipDescriptor {
    ClipDescriptor {
        name: name.to_string(),
        direction: sdr::document::ClipDirection::Receive,
        frequency: 100e6,
        sample_rate,
        reference_time: 12.5,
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

fn cf32_samples(length: usize) -> RawIqSamples {
    RawIqSamples::CF32(
        (0..length)
            .map(|index| Complex::new(index as f32 * 0.25, -(index as f32) * 0.5))
            .collect::<Vec<_>>()
            .into_boxed_slice(),
    )
}

fn cs16_samples(length: usize, full_scale: f32) -> RawIqSamples {
    RawIqSamples::cs16(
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
    )
}

fn processor(name: &str, parameters: SpecificProcessorParameters) -> ProcessorParameters {
    ProcessorParameters {
        name: name.to_string(),
        enabled: true,
        specific_parameters: parameters,
        associated_clip: None,
        start_time: Some(1.5),
        end_time: Some(25.0),
    }
}

fn insert_clip_with_chunks(
    state: &mut CoreState,
    name: &str,
    chunks: Vec<Chunk>,
    versions: ClipVersions,
) -> (sdr::document::ClipId, Vec<ChunkId>) {
    let descriptor = descriptor(name, 2.4e6, 16);
    let document_id = state.document_id;
    let clip_id = state.ids.clip();
    let mut clip = Clip::new(descriptor);
    clip.versions = versions;
    let mut chunk_ids = Vec::new();
    for chunk in chunks {
        let chunk_id = state.ids.chunk();
        state.chunks.insert(document_id, chunk_id, chunk);
        clip.chunks.push_back(chunk_id);
        chunk_ids.push(chunk_id);
    }
    state.document.clips.insert(clip_id, clip);
    (clip_id, chunk_ids)
}

fn save_state(state: &CoreState, name: &str) -> Vec<u8> {
    let path = temporary_path(name);
    state.save_to_file(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    bytes
}

fn load_state(bytes: &[u8], name: &str) -> Result<CoreState, LoadError> {
    let path = temporary_path(name);
    std::fs::write(&path, bytes).unwrap();
    let stored = read_stored_document(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    let mut state = CoreState::new(wgpu::Limits::default().max_storage_buffer_binding_size);
    match gpu() {
        Some(gpu) => {
            load_with_gpu(&mut state, stored, gpu)?;
        }
        None => {
            state.load_from_stored(stored, None)?;
        }
    }
    Ok(state)
}

fn assert_samples_equal(expected: &RawIqSamples, actual: &RawIqSamples) {
    match (expected, actual) {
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

#[test]
fn header_is_magic_version_3_with_declared_payload_length() {
    let stored = StoredDocument::default();
    let bytes = {
        let path = temporary_path("empty");
        write_stored_document(&stored, &path).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        bytes
    };
    assert_eq!(&bytes[..4], b"SDR\0");
    assert_eq!(bytes[4], 3);
    assert_eq!(bytes[5], 0);
    assert_eq!(&bytes[6..8], &[0, 0]);
    let declared = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    assert_eq!(declared as usize, bytes.len() - 16);
}

#[test]
fn round_trip_assigns_fresh_ids_zeroes_versions_and_preserves_payloads() {
    let Some(gpu) = gpu() else {
        eprintln!("no GPU adapter, skipping document format round-trip test");
        return;
    };
    let mut state = CoreState::new(gpu.device.limits().max_storage_buffer_binding_size);
    let old_document_id: DocumentId = state.document_id;
    let versions = ClipVersions {
        metadata: 9,
        content: 7,
        processing_descriptor: 5,
        spectrogram_descriptor: 3,
    };
    let (first_clip, first_chunks) = insert_clip_with_chunks(
        &mut state,
        "First",
        vec![
            Chunk::upload(&gpu.device, &gpu.queue, &cs8_samples(16, 5)),
            Chunk::upload(&gpu.device, &gpu.queue, &cf32_samples(16)),
        ],
        versions,
    );
    let (second_clip, second_chunks) = insert_clip_with_chunks(
        &mut state,
        "Second",
        vec![Chunk::upload(
            &gpu.device,
            &gpu.queue,
            &cs16_samples(16, 2048.0),
        )],
        versions,
    );
    let fm_id = state.add_processor(processor(
        "FM",
        SpecificProcessorParameters::Fm(FmProcessorParameters {
            frequency: 101.7e6,
            bandwidth: 180e3,
            squelch_db: -90.0,
            squelch_hysteresis_db: 2.5,
        }),
    ));
    let fm_parameters = state
        .document
        .processors
        .get(&fm_id)
        .unwrap()
        .parameters
        .clone();
    let mut fm_parameters = fm_parameters;
    fm_parameters.associated_clip = Some(first_clip);
    state
        .document
        .processors
        .get_mut(&fm_id)
        .unwrap()
        .parameters = fm_parameters;
    let am_id = state.add_processor(processor(
        "AM",
        SpecificProcessorParameters::Am(AmProcessorParameters::default()),
    ));

    let path = temporary_path("round-trip");
    state.save_to_file(&path).unwrap();
    let stored = read_stored_document(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    load_with_gpu(&mut state, stored, gpu).unwrap();
    let loaded = state;

    assert_ne!(loaded.document_id, old_document_id);
    assert_eq!(loaded.document.clips.len(), 2);
    assert_eq!(loaded.document.processors.len(), 2);
    assert!(loaded.history.undo_len() == 0);

    // Fresh clip IDs, same metadata and sample payloads.
    for old_clip_id in [first_clip, second_clip] {
        assert!(!loaded.document.clips.contains_key(&old_clip_id));
    }
    let loaded_first = loaded
        .document
        .clips
        .values()
        .find(|clip| clip.descriptor.name == "First")
        .unwrap();
    let loaded_second = loaded
        .document
        .clips
        .values()
        .find(|clip| clip.descriptor.name == "Second")
        .unwrap();
    assert_eq!(
        loaded_first.versions,
        ClipVersions::default(),
        "versions are runtime-only and reset on load"
    );
    assert_eq!(loaded_second.versions, ClipVersions::default());
    assert_eq!(loaded_first.descriptor, descriptor("First", 2.4e6, 16));
    assert_eq!(loaded_first.chunks.len(), 2);
    let loaded_first_data = loaded
        .resolve_clip(
            *loaded
                .document
                .clips
                .iter()
                .find(|(_, clip)| clip.descriptor.name == "First")
                .unwrap()
                .0,
        )
        .unwrap();
    let expected_raw = [cs8_samples(16, 5), cf32_samples(16)];
    for (expected, actual) in expected_raw.iter().zip(loaded_first_data.chunks.iter()) {
        assert_samples_equal(expected, &actual.read_samples().unwrap());
    }
    assert_eq!(
        loaded_first_data.chunks.get(0).unwrap().format().as_str(),
        "i8"
    );
    assert_eq!(
        loaded_first_data.chunks.get(1).unwrap().format().as_str(),
        "f32"
    );
    let _ = first_chunks;
    let _ = second_chunks;

    // Processor parameters and association are remapped to the fresh clip ID.
    let loaded_fm = loaded
        .document
        .processors
        .values()
        .find(|entry| entry.parameters.name == "FM")
        .unwrap();
    let loaded_first_id = *loaded
        .document
        .clips
        .iter()
        .find(|(_, clip)| clip.descriptor.name == "First")
        .unwrap()
        .0;
    assert_eq!(loaded_fm.parameters.associated_clip, Some(loaded_first_id));
    assert_eq!(loaded_fm.parameters.start_time, Some(1.5));
    assert_eq!(loaded_fm.parameters.end_time, Some(25.0));
    assert_eq!(loaded_fm.processing_version, 0);
    assert_eq!(loaded_fm.display_version, 0);
    match &loaded_fm.parameters.specific_parameters {
        SpecificProcessorParameters::Fm(parameters) => {
            assert_eq!(parameters.frequency, 101.7e6);
            assert_eq!(parameters.bandwidth, 180e3);
            assert_eq!(parameters.squelch_db, -90.0);
            assert_eq!(parameters.squelch_hysteresis_db, 2.5);
        }
        _ => panic!("expected FM"),
    }
    let loaded_am = loaded
        .document
        .processors
        .values()
        .find(|entry| entry.parameters.name == "AM")
        .unwrap();
    assert!(matches!(
        loaded_am.parameters.specific_parameters,
        SpecificProcessorParameters::Am(_)
    ));
    assert_ne!(loaded_fm.processing_version, 1);
    let _ = (am_id, ProcessorId::default());
}

#[test]
fn chunks_payloads_survive_all_storage_formats() {
    let Some(gpu) = gpu() else {
        eprintln!("no GPU adapter, skipping storage format test");
        return;
    };
    let mut state = CoreState::new(gpu.device.limits().max_storage_buffer_binding_size);
    let raw = [cs8_samples(7, 3), cf32_samples(7), cs16_samples(7, 4096.0)];
    let chunk_list = |raw: &RawIqSamples| Chunk::upload(&gpu.device, &gpu.queue, raw);
    let _ = insert_clip_with_chunks(
        &mut state,
        "Formats",
        raw.iter().map(chunk_list).collect(),
        ClipVersions::default(),
    );
    let bytes = save_state(&state, "formats");
    let loaded = load_state(&bytes, "formats-load").unwrap();
    let (loaded_id, _) = loaded.document.clips.iter().next().unwrap();
    let data = loaded.resolve_clip(*loaded_id).unwrap();
    assert_eq!(data.chunks.len(), 3);
    for (expected, actual) in raw.iter().zip(data.chunks.iter()) {
        assert_samples_equal(expected, &actual.read_samples().unwrap());
    }
}

#[test]
fn loader_rejects_legacy_versions_and_malformed_headers() {
    let path = temporary_path("legacy");
    let write = |bytes: &[u8]| {
        std::fs::write(&path, bytes).unwrap();
        read_stored_document(&path)
    };
    let mut header = [0u8; 16];
    header[..4].copy_from_slice(b"SDR\0");
    header[4] = 2;
    assert!(matches!(
        write(&header),
        Err(LoadError::UnsupportedVersion(2))
    ));
    header[4] = 3;
    header[5] = 1;
    assert!(matches!(
        write(&header),
        Err(LoadError::InvalidHeaderFlags(1))
    ));
    header[5] = 0;
    header[6] = 1;
    assert!(matches!(
        write(&header),
        Err(LoadError::InvalidReservedHeader(1))
    ));
    header[6] = 0;
    header[8..16].copy_from_slice(&10u64.to_le_bytes());
    assert!(matches!(
        write(&header),
        Err(LoadError::PayloadBeyondEof { declared: 10, .. })
    ));
    assert!(matches!(
        write(&[0u8; 3]),
        Err(LoadError::HeaderTooShort { len: 3 })
    ));
    let mut bad_magic = [0u8; 16];
    bad_magic[..4].copy_from_slice(b"XXXX");
    assert!(matches!(write(&bad_magic), Err(LoadError::InvalidMagic(_))));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn loader_rejects_trailing_bytes_and_validation_errors() {
    let Some(gpu) = gpu() else {
        eprintln!("no GPU adapter, skipping loader validation test");
        return;
    };
    let mut state = CoreState::new(gpu.device.limits().max_storage_buffer_binding_size);
    let (clip_id, _) = insert_clip_with_chunks(
        &mut state,
        "Clip",
        vec![Chunk::upload(&gpu.device, &gpu.queue, &cf32_samples(16))],
        ClipVersions::default(),
    );
    let mut fm = processor(
        "FM",
        SpecificProcessorParameters::Fm(FmProcessorParameters::default()),
    );
    fm.associated_clip = Some(clip_id);
    let fm_id = state.add_processor(fm);
    let bytes = save_state(&state, "validation");
    let path = temporary_path("validation-load");
    std::fs::write(&path, &bytes).unwrap();
    let stored = read_stored_document(&path).unwrap();

    // Trailing file bytes after the declared payload.
    let mut trailing = bytes.clone();
    trailing.push(0);
    std::fs::write(&path, &trailing).unwrap();
    assert!(matches!(
        read_stored_document(&path),
        Err(LoadError::TrailingFileBytes { .. })
    ));

    // A truncated payload (with a matching declared length) fails postcard
    // decoding instead of loading a partial document.
    let mut corrupt = bytes[..bytes.len() - 3].to_vec();
    let declared = (corrupt.len() - 16) as u64;
    corrupt[8..16].copy_from_slice(&declared.to_le_bytes());
    std::fs::write(&path, &corrupt).unwrap();
    assert!(matches!(
        read_stored_document(&path),
        Err(LoadError::Postcard(_))
    ));

    // Invalid sample rate and averaging count.
    let mut invalid = stored.clone();
    invalid
        .clips
        .get_mut(&clip_id)
        .unwrap()
        .descriptor
        .sample_rate = 1e-308;
    assert!(matches!(
        {
            let mut state = CoreState::new(u64::MAX);
            load_with_gpu(&mut state, invalid, &gpu)
        },
        Err(LoadError::InvalidClipDescriptor {
            field: "sample_rate",
            ..
        })
    ));
    let mut invalid = stored.clone();
    invalid
        .clips
        .get_mut(&clip_id)
        .unwrap()
        .descriptor
        .averaging_count = 0;
    assert!(matches!(
        {
            let mut state = CoreState::new(u64::MAX);
            load_with_gpu(&mut state, invalid, &gpu)
        },
        Err(LoadError::InvalidClipDescriptor {
            field: "averaging_count",
            ..
        })
    ));

    // Non-finite processor bounds.
    let mut invalid = stored.clone();
    invalid.processors.get_mut(&fm_id).unwrap().start_time = Some(f64::NAN);
    assert!(matches!(
        {
            let mut state = CoreState::new(u64::MAX);
            load_with_gpu(&mut state, invalid, &gpu)
        },
        Err(LoadError::InvalidProcessorParameters {
            field: "start_time",
            ..
        })
    ));

    // Missing associated clip.
    let mut invalid = stored.clone();
    invalid.processors.get_mut(&fm_id).unwrap().associated_clip = Some(999);
    assert!(matches!(
        {
            let mut state = CoreState::new(u64::MAX);
            load_with_gpu(&mut state, invalid, &gpu)
        },
        Err(LoadError::InvalidProcessorParameters {
            field: "associated_clip",
            ..
        })
    ));

    // Device limits are validated before installing.
    let mut invalid = stored.clone();
    invalid.clips.get_mut(&clip_id).unwrap().descriptor.fft_size = 1 << 20;
    assert!(matches!(
        validate_stored_for_device(&invalid, 131_072),
        Err(LoadError::InvalidClipSpectrogramSettings {
            field: "fft_size",
            ..
        })
    ));
    assert!(matches!(
        {
            let mut state = CoreState::new(131_072);
            load_with_gpu(&mut state, invalid, &gpu)
        },
        Err(LoadError::InvalidClipSpectrogramSettings {
            field: "fft_size",
            ..
        })
    ));

    // No GPU and a clip with chunks is unavailable.
    assert!(matches!(
        CoreState::new(gpu.device.limits().max_storage_buffer_binding_size)
            .load_from_stored(stored, None),
        Err(LoadError::GpuUnavailable)
    ));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn save_reports_missing_chunk_reference() {
    let mut state = CoreState::new(wgpu::Limits::default().max_storage_buffer_binding_size);
    let clip_id = state.ids.clip();
    let mut clip = Clip::new(descriptor("Broken", 2.4e6, 128));
    clip.chunks.push_back(77);
    state.document.clips.insert(clip_id, clip);
    let path = temporary_path("missing-chunk");
    let error = state.save_to_file(&path).unwrap_err();
    assert!(matches!(error, SaveError::Gpu(_)));
    assert!(!path.exists());
}

#[test]
fn clip_data_resolution_copies_immutable_handles() {
    let Some(gpu) = gpu() else {
        eprintln!("no GPU adapter, skipping clip resolution test");
        return;
    };
    let mut state = CoreState::new(gpu.device.limits().max_storage_buffer_binding_size);
    let raw = cf32_samples(8);
    let (clip_id, chunk_ids) = insert_clip_with_chunks(
        &mut state,
        "Resolved",
        vec![Chunk::upload(&gpu.device, &gpu.queue, &raw)],
        ClipVersions::default(),
    );
    let data: ClipData = state.resolve_clip(clip_id).unwrap();
    assert_eq!(data.descriptor.name, "Resolved");
    assert_eq!(data.chunks.len(), 1);
    assert_eq!(data.chunks.start_index(), 0);
    assert!(state.chunks.get(state.document_id, chunk_ids[0]).is_some());
}

#[test]
fn descriptor_version_bumps_follow_field_semantics() {
    let mut clip = Clip::new(descriptor("Clip", 2.4e6, 128));
    let mut moved = clip.descriptor.clone();
    moved.name = "Renamed".into();
    moved.frequency += 100e3;
    moved.reference_time += 1.0;
    assert!(clip.update_descriptor(moved));
    assert_eq!(clip.versions.metadata, 1);
    assert_eq!(clip.versions.processing_descriptor, 1);
    assert_eq!(clip.versions.spectrogram_descriptor, 0);

    let mut fft_changed = clip.descriptor.clone();
    fft_changed.fft_size *= 2;
    assert!(clip.update_descriptor(fft_changed));
    assert_eq!(clip.versions.metadata, 2);
    assert_eq!(clip.versions.processing_descriptor, 1);
    assert_eq!(clip.versions.spectrogram_descriptor, 1);

    // Direction changes processor eligibility but not the spectrogram.
    let mut transmit = clip.descriptor.clone();
    transmit.direction = ClipDirection::Transmit;
    assert!(clip.update_descriptor(transmit));
    assert_eq!(clip.versions.metadata, 3);
    assert_eq!(clip.versions.processing_descriptor, 2);
    assert_eq!(clip.versions.spectrogram_descriptor, 1);

    let mut content = Clip::new(descriptor("Clip", 2.4e6, 128));
    content.push_chunk(4);
    assert_eq!(content.versions.content, 1);
    assert!(content.remove_front_chunks(1));
    assert_eq!(content.versions.content, 2);
    assert!(!content.remove_front_chunks(1));
}

#[test]
fn repository_keys_include_document_id_and_retain_only_referenced() {
    let Some(gpu) = gpu() else {
        eprintln!("no GPU adapter, skipping chunk repository test");
        return;
    };
    let mut state = CoreState::new(gpu.device.limits().max_storage_buffer_binding_size);
    let shared = Chunk::upload(&gpu.device, &gpu.queue, &cf32_samples(4));
    let (clip_id, chunk_ids) = insert_clip_with_chunks(
        &mut state,
        "Clip",
        vec![shared.clone()],
        ClipVersions::default(),
    );
    let (other_doc, other_id) = (state.ids.new_document(), state.ids.chunk());
    state.chunks.insert(other_doc, other_id, shared);
    assert!(state.chunks.get(state.document_id, chunk_ids[0]).is_some());
    assert!(state.chunks.get(other_doc, other_id).is_some());

    // Undo snapshots keep removed chunks alive.
    let before = state.document.clone();
    state.history.record_before(before);
    state.document.clips.remove(&clip_id);
    state.cleanup_unreferenced_chunks();
    assert!(state.chunks.get(state.document_id, chunk_ids[0]).is_some());
    assert_eq!(state.shared_chunk_count(), 1);

    // Once history no longer references it, cleanup drops the chunk handle.
    state.history.clear();
    state.cleanup_unreferenced_chunks();
    assert!(state.chunks.get(state.document_id, chunk_ids[0]).is_none());
    let _ = state.take_deferred_drops();
}
