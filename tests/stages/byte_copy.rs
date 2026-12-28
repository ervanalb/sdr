//! End-to-end tests for the byte copy stage against a CPU reference.
//!
//! When no adapter is available these tests print a skip notice and pass, so
//! the suite remains usable on headless machines.

use crate::common;
use crate::common::*;
use sdr::{ByteCopy, TypedBufferSlice};

#[test]
fn byte_copy_handles_unaligned_slices_and_preserves_neighbors() {
    let Some((device, queue)) = common::gpu() else {
        return;
    };
    let mut copy = ByteCopy::new(&device).unwrap();
    let src_bytes: Vec<u8> = (0..64u8)
        .map(|index| index.wrapping_mul(7).wrapping_add(3))
        .collect();
    let src = upload(&device, &queue, &src_bytes);
    for (src_offset, dst_offset, len) in
        [(2usize, 3usize, 7usize), (0, 2, 2), (6, 0, 11), (0, 0, 12)]
    {
        let dst_bytes = [0xAAu8; 64];
        let dst = upload(&device, &queue, &dst_bytes);
        let mut encoder = device.create_command_encoder(&Default::default());
        copy.encode(
            &device,
            TypedBufferSlice::<u8>::new(
                src.slice(src_offset as u64..(src_offset + len) as u64),
                [len as u64, 1, 1],
            )
            .unwrap(),
            TypedBufferSlice::<u8>::new(
                dst.slice(dst_offset as u64..(dst_offset + len) as u64),
                [len as u64, 1, 1],
            )
            .unwrap(),
            &mut encoder,
        )
        .unwrap();
        queue.submit([encoder.finish()]);
        let actual = common::read(&device, &queue, &dst);
        let mut expected = dst_bytes;
        expected[dst_offset..dst_offset + len]
            .copy_from_slice(&src_bytes[src_offset..src_offset + len]);
        assert_eq!(
            &actual[..64],
            &expected[..],
            "src {src_offset} dst {dst_offset} len {len}"
        );
    }
}
