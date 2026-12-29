//! Spectrum paste/accumulate stage tests against a host reference.

use crate::common::*;
use sdr::{Complex, SpectrumPaste, TypedBufferSlice};

fn run_paste(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    rows: usize,
    input_width: usize,
    output_width: usize,
    dest: usize,
    accumulate: bool,
    input: &[Complex<f32>],
    initial: &[Complex<f32>],
) -> Vec<Complex<f32>> {
    let input_buffer = upload(device, queue, bytemuck::cast_slice(input));
    let output_buffer = upload(device, queue, bytemuck::cast_slice(initial));
    let mut stage =
        SpectrumPaste::new(device, input_width, output_width, dest, accumulate).unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    stage
        .encode(
            device,
            TypedBufferSlice::new(input_buffer.slice(..), [rows as u64, input_width as u64, 1])
                .unwrap(),
            TypedBufferSlice::new(
                output_buffer.slice(..),
                [rows as u64, output_width as u64, 1],
            )
            .unwrap(),
            0,
            &mut encoder,
        )
        .unwrap();
    submit(device, queue, encoder);
    bytemuck::cast_slice(&read(device, queue, &output_buffer)).to_vec()
}

#[test]
fn spectrum_paste_overwrites_or_accumulates_at_the_requested_offset() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let rows = 3usize;
    let input_width = 5usize;
    let output_width = 11usize;
    let dest = 3usize;
    let input: Vec<Complex<f32>> = (0..rows * input_width)
        .map(|i| Complex::new(i as f32, -(i as f32) * 0.5))
        .collect();
    let initial: Vec<Complex<f32>> = (0..rows * output_width)
        .map(|i| Complex::new(100.0 + i as f32, -2.0))
        .collect();

    for accumulate in [false, true] {
        let actual = run_paste(
            &device,
            &queue,
            rows,
            input_width,
            output_width,
            dest,
            accumulate,
            &input,
            &initial,
        );
        let mut expected = if accumulate {
            initial.clone()
        } else {
            vec![Complex::new(0.0, 0.0); rows * output_width]
        };
        for row in 0..rows {
            for bin in 0..input_width {
                expected[row * output_width + dest + bin] += input[row * input_width + bin];
            }
        }
        let worst = actual
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-5, "accumulate {accumulate}: max error {worst:e}");
    }
}
