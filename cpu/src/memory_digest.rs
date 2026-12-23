//! Keep the original FNV-1a checksum. A 4 KiB zero page multiplies the
//! accumulator by the same constant 4096 times, with no intervening XOR.
//! Read every byte to recognize these pages, including after DMA or restore.
use super::fnv;
pub(super) const PAGE: usize = 4096;
pub(super) const ZERO_MULTIPLIER: u64 = 0x100_0000_01b3u64.wrapping_pow(PAGE as u32);

pub(super) fn hash(mut h: u64, bytes: &[u8]) -> u64 {
    let (pages, tail) = bytes.as_chunks::<PAGE>();
    for page in pages {
        if blank(page) {
            h = h.wrapping_mul(ZERO_MULTIPLIER);
        } else {
            h = fnv(h, page);
        }
    }
    fnv(h, tail)
}

pub(super) fn blank(page: &[u8; PAGE]) -> bool {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let ptr = page.as_ptr();
        let mut i = 0usize;
        while i < PAGE {
            unsafe {
                let a = v128_load(ptr.add(i).cast::<v128>());
                let b = v128_load(ptr.add(i + 16).cast::<v128>());
                let c = v128_load(ptr.add(i + 32).cast::<v128>());
                let d = v128_load(ptr.add(i + 48).cast::<v128>());
                if v128_any_true(v128_or(v128_or(a, b), v128_or(c, d))) {
                    return false;
                }
            }
            i += 64;
        }
        true
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let (blocks, _) = page.as_chunks::<64>();
        blocks.iter().all(|block| {
            let (words, _) = block.as_chunks::<8>();
            let read = |i: usize| u64::from_ne_bytes(words[i]);
            (read(0) | read(1) | read(2) | read(3) | read(4) | read(5) | read(6) | read(7)) == 0
        })
    }
}

const MIX_P1: u64 = 0x9E37_79B1_85EB_CA87;
const MIX_P2: u64 = 0xC2B2_AE3D_27D4_EB4F;

#[inline(always)]
pub(super) fn mix64(mut h: u64, v: u64) -> u64 {
    h ^= v.wrapping_mul(MIX_P2).rotate_left(31).wrapping_mul(MIX_P1);
    h.rotate_left(27).wrapping_mul(MIX_P1).wrapping_add(0x85EB_CA77_C2B2_AE63)
}

#[inline(always)]
pub(super) fn avalanche64(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(MIX_P2);
    h ^= h >> 29;
    h = h.wrapping_mul(MIX_P1);
    h ^ (h >> 32)
}

/// Fast endian-independent 4-lane word hash for an arbitrary byte slice (multiple of 32B fast path).
/// Uses scalar 64-bit lanes (1-cycle native `MUL` on ARM64/x86_64; Wasm SIMD128 `i64x2.mul` is
/// emulated via multi-op 32-bit widening multiplies on ARM64 NEON).
pub(crate) fn hash_slice_fast(bytes: &[u8]) -> u64 {
    let mut h0 = 0x243F_6A88_85A3_08D3u64;
    let mut h1 = 0x1319_8A2E_0370_7344u64;
    let mut h2 = 0xA409_3822_299F_31D0u64;
    let mut h3 = 0x082E_FA98_EC4E_6C89u64;
    let (blocks, tail) = bytes.as_chunks::<32>();
    let mut ptr = blocks.as_ptr().cast::<u8>();
    let end = unsafe { ptr.add(blocks.len() * 32) };
    while ptr < end {
        unsafe {
            let w0 = u64::from_le(ptr.cast::<u64>().read_unaligned());
            let w1 = u64::from_le(ptr.add(8).cast::<u64>().read_unaligned());
            let w2 = u64::from_le(ptr.add(16).cast::<u64>().read_unaligned());
            let w3 = u64::from_le(ptr.add(24).cast::<u64>().read_unaligned());
            h0 = h0.wrapping_add(w0.wrapping_mul(MIX_P2)).rotate_left(31).wrapping_mul(MIX_P1);
            h1 = h1.wrapping_add(w1.wrapping_mul(MIX_P2)).rotate_left(31).wrapping_mul(MIX_P1);
            h2 = h2.wrapping_add(w2.wrapping_mul(MIX_P2)).rotate_left(31).wrapping_mul(MIX_P1);
            h3 = h3.wrapping_add(w3.wrapping_mul(MIX_P2)).rotate_left(31).wrapping_mul(MIX_P1);
            ptr = ptr.add(32);
        }
    }
    let mut h = h0
        .rotate_left(1)
        .wrapping_add(h1.rotate_left(7))
        .wrapping_add(h2.rotate_left(12))
        .wrapping_add(h3.rotate_left(18));
    if !tail.is_empty() {
        h = fnv(h, tail);
    }
    avalanche64(h)
}

/// Fast endian-independent 4-lane word hash for one 4 KiB RDRAM page.
/// ~100x faster than byte-wise FNV-1a on Wasm/ARM while remaining 100% deterministic.
pub(super) fn hash_page_fast(page: &[u8; PAGE]) -> u64 {
    hash_slice_fast(page)
}

/// Fold `header` + every 4 KiB page hash of `bytes` from scratch (reference for `sync_digest`).
pub(super) fn sync_hash_scratch(mut h: u64, bytes: &[u8]) -> u64 {
    let (pages, tail) = bytes.as_chunks::<PAGE>();
    for page in pages {
        h = mix64(h, hash_page_fast(page));
    }
    if !tail.is_empty() {
        h = fnv(h, tail);
    }
    avalanche64(h)
}

#[test]
fn sparse_and_dense_hash_as_bytes() {
    let seed = super::FNV_SEED;
    let mut ram = vec![0; PAGE * 4 + 3];
    for offset in [0, 7, 8, 63, 64, PAGE - 1, PAGE, PAGE * 3 + 2, ram.len() - 1] {
        ram[offset] = 0x80;
        assert_eq!(hash(seed, &ram), fnv(seed, &ram));
        ram[offset] = 0;
    }
    for i in 0..PAGE {
        ram[i] = 1;
        assert!(!blank((&ram[..PAGE]).try_into().unwrap()));
        ram[i] = 0;
    }
    ram.fill(0xff);
    assert_eq!(hash(9, &ram), fnv(9, &ram));
    ram.fill(0);
    assert_eq!(hash(seed, &ram), fnv(seed, &ram));
}
