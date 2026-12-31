//! Keep the original FNV-1a checksum. A 4 KiB zero page multiplies the
//! accumulator by the same constant 4096 times, with no intervening XOR.
//! Read every byte to recognize these pages, including after DMA or restore.
use super::fnv;
pub(super) const PAGE: usize = 4096;
pub(super) const ZERO_MULTIPLIER: u64 = 0x100_0000_01b3u64.wrapping_pow(PAGE as u32);

#[inline(never)]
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

/// Return a 64-byte-aligned byte offset `<=` the first non-zero byte in `page[start..PAGE]`,
/// or `PAGE` if `page[start..PAGE]` is all zero. (`start` must be a multiple of 64.)
#[inline]
pub(super) fn first_nonzero_chunk64_from(page: &[u8; PAGE], start: usize) -> usize {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let ptr = page.as_ptr();
        unsafe {
            let mut i = start;
            if i == 0 {
                // Fast early reject on the first 64 bytes (most non-zero pages fail here).
                let a = v128_load(ptr.cast::<v128>());
                let b = v128_load(ptr.add(16).cast::<v128>());
                let c = v128_load(ptr.add(32).cast::<v128>());
                let d = v128_load(ptr.add(48).cast::<v128>());
                if v128_any_true(v128_or(v128_or(a, b), v128_or(c, d))) {
                    return 0;
                }
                i = 64;
            }
            while i + 128 <= PAGE {
                let v0 = v128_load(ptr.add(i).cast::<v128>());
                let v1 = v128_load(ptr.add(i + 16).cast::<v128>());
                let v2 = v128_load(ptr.add(i + 32).cast::<v128>());
                let v3 = v128_load(ptr.add(i + 48).cast::<v128>());
                let v4 = v128_load(ptr.add(i + 64).cast::<v128>());
                let v5 = v128_load(ptr.add(i + 80).cast::<v128>());
                let v6 = v128_load(ptr.add(i + 96).cast::<v128>());
                let v7 = v128_load(ptr.add(i + 112).cast::<v128>());
                let lo = v128_or(v128_or(v0, v1), v128_or(v2, v3));
                let hi = v128_or(v128_or(v4, v5), v128_or(v6, v7));
                if v128_any_true(v128_or(lo, hi)) {
                    return i;
                }
                i += 128;
            }
            if i < PAGE {
                let e0 = v128_load(ptr.add(PAGE - 64).cast::<v128>());
                let e1 = v128_load(ptr.add(PAGE - 48).cast::<v128>());
                let e2 = v128_load(ptr.add(PAGE - 32).cast::<v128>());
                let e3 = v128_load(ptr.add(PAGE - 16).cast::<v128>());
                if v128_any_true(v128_or(v128_or(e0, e1), v128_or(e2, e3))) {
                    return PAGE - 64;
                }
            }
            PAGE
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let (blocks, _) = page[start..].as_chunks::<64>();
        for (bi, block) in blocks.iter().enumerate() {
            let (words, _) = block.as_chunks::<8>();
            let read = |i: usize| u64::from_ne_bytes(words[i]);
            if (read(0) | read(1) | read(2) | read(3) | read(4) | read(5) | read(6) | read(7)) != 0
            {
                return start + bi * 64;
            }
        }
        PAGE
    }
}

#[inline(always)]
pub(super) fn blank(page: &[u8; PAGE]) -> bool {
    first_nonzero_chunk64_from(page, 0) == PAGE
}

const MIX_P1: u64 = 0x9E37_79B1_85EB_CA87;
const MIX_P2: u64 = 0xC2B2_AE3D_27D4_EB4F;

#[inline(always)]
pub(super) const fn premix64(v: u64) -> u64 {
    v.wrapping_mul(MIX_P2).rotate_left(31).wrapping_mul(MIX_P1)
}

#[inline(always)]
pub(super) fn mix64_premixed(h: u64, premixed: u64) -> u64 {
    (h ^ premixed)
        .rotate_left(27)
        .wrapping_mul(MIX_P1)
        .wrapping_add(0x85EB_CA77_C2B2_AE63)
}

#[inline(always)]
pub(super) fn mix64(h: u64, v: u64) -> u64 {
    mix64_premixed(h, premix64(v))
}

#[inline(always)]
pub(super) const fn avalanche64(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(MIX_P2);
    h ^= h >> 29;
    h = h.wrapping_mul(MIX_P1);
    h ^ (h >> 32)
}

const fn compute_zero_page_raw() -> u64 {
    let mut h0 = 0x243F_6A88_85A3_08D3u64;
    let mut h1 = 0x1319_8A2E_0370_7344u64;
    let mut h2 = 0xA409_3822_299F_31D0u64;
    let mut h3 = 0x082E_FA98_EC4E_6C89u64;
    let mut i = 0;
    while i < PAGE / 32 {
        h0 = h0.rotate_left(31).wrapping_mul(MIX_P1);
        h1 = h1.rotate_left(31).wrapping_mul(MIX_P1);
        h2 = h2.rotate_left(31).wrapping_mul(MIX_P1);
        h3 = h3.rotate_left(31).wrapping_mul(MIX_P1);
        i += 1;
    }
    h0.rotate_left(1)
        .wrapping_add(h1.rotate_left(7))
        .wrapping_add(h2.rotate_left(12))
        .wrapping_add(h3.rotate_left(18))
}

const ZERO_PAGE_HASH: u64 = avalanche64(compute_zero_page_raw());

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
/// Short-circuits all-zero pages via SIMD `blank()` to `ZERO_PAGE_HASH` (100% bit-exact).
pub(super) fn hash_page_fast(page: &[u8; PAGE]) -> u64 {
    let ptr = page.as_ptr();
    unsafe {
        let w0 = u64::from_le(ptr.cast::<u64>().read_unaligned());
        let w1 = u64::from_le(ptr.add(8).cast::<u64>().read_unaligned());
        let w2 = u64::from_le(ptr.add(16).cast::<u64>().read_unaligned());
        let w3 = u64::from_le(ptr.add(24).cast::<u64>().read_unaligned());
        if (w0 | w1 | w2 | w3) == 0 && blank(page) {
            return ZERO_PAGE_HASH;
        }
        let mut h0 = 0x243F_6A88_85A3_08D3u64
            .wrapping_add(w0.wrapping_mul(MIX_P2))
            .rotate_left(31)
            .wrapping_mul(MIX_P1);
        let mut h1 = 0x1319_8A2E_0370_7344u64
            .wrapping_add(w1.wrapping_mul(MIX_P2))
            .rotate_left(31)
            .wrapping_mul(MIX_P1);
        let mut h2 = 0xA409_3822_299F_31D0u64
            .wrapping_add(w2.wrapping_mul(MIX_P2))
            .rotate_left(31)
            .wrapping_mul(MIX_P1);
        let mut h3 = 0x082E_FA98_EC4E_6C89u64
            .wrapping_add(w3.wrapping_mul(MIX_P2))
            .rotate_left(31)
            .wrapping_mul(MIX_P1);
        let mut p = ptr.add(32);
        let end = ptr.add(PAGE);
        while p < end {
            let w0 = u64::from_le(p.cast::<u64>().read_unaligned());
            let w1 = u64::from_le(p.add(8).cast::<u64>().read_unaligned());
            let w2 = u64::from_le(p.add(16).cast::<u64>().read_unaligned());
            let w3 = u64::from_le(p.add(24).cast::<u64>().read_unaligned());
            h0 = h0.wrapping_add(w0.wrapping_mul(MIX_P2)).rotate_left(31).wrapping_mul(MIX_P1);
            h1 = h1.wrapping_add(w1.wrapping_mul(MIX_P2)).rotate_left(31).wrapping_mul(MIX_P1);
            h2 = h2.wrapping_add(w2.wrapping_mul(MIX_P2)).rotate_left(31).wrapping_mul(MIX_P1);
            h3 = h3.wrapping_add(w3.wrapping_mul(MIX_P2)).rotate_left(31).wrapping_mul(MIX_P1);
            p = p.add(32);
        }
        avalanche64(
            h0.rotate_left(1)
                .wrapping_add(h1.rotate_left(7))
                .wrapping_add(h2.rotate_left(12))
                .wrapping_add(h3.rotate_left(18)),
        )
    }
}

/// Hash FOUR 4 KiB pages in lockstep: pages `a`, `b`, `c` execute on scalar 64-bit integer
/// multiplier pipes while page `d` executes concurrently on Wasm SIMD128 (`i64x2`)
/// vector units (separate execution ports & register files on ARM64 NEON / x86_64!).
/// 100% bit-exact with calling `hash_page_fast` on each page individually.
#[inline(never)]
pub(super) fn hash_4pages_fast(
    a: &[u8; PAGE],
    b: &[u8; PAGE],
    c: &[u8; PAGE],
    d: &[u8; PAGE],
) -> [u64; 4] {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let mut pa = a.as_ptr();
        let mut pb = b.as_ptr();
        let mut pc = c.as_ptr();
        let mut pd = d.as_ptr();
        let end_a = unsafe { pa.add(PAGE) };
        const S0: u64 = 0x243F_6A88_85A3_08D3;
        const S1: u64 = 0x1319_8A2E_0370_7344;
        const S2: u64 = 0xA409_3822_299F_31D0;
        const S3: u64 = 0x082E_FA98_EC4E_6C89;
        let (mut a0, mut a1, mut a2, mut a3) = (S0, S1, S2, S3);
        let (mut b0, mut b1, mut b2, mut b3) = (S0, S1, S2, S3);
        let (mut c0, mut c1, mut c2, mut c3) = (S0, S1, S2, S3);
        let mut vd01 = u64x2(S0, S1);
        let mut vd23 = u64x2(S2, S3);
        let vp1 = u64x2_splat(MIX_P1);
        let vp2 = u64x2_splat(MIX_P2);
        while pa < end_a {
            unsafe {
                let aw0 = u64::from_le(pa.cast::<u64>().read_unaligned());
                let bw0 = u64::from_le(pb.cast::<u64>().read_unaligned());
                let cw0 = u64::from_le(pc.cast::<u64>().read_unaligned());
                let dw01 = v128_load(pd.cast::<v128>());
                a0 = a0.wrapping_add(aw0.wrapping_mul(MIX_P2)).rotate_left(31).wrapping_mul(MIX_P1);
                b0 = b0.wrapping_add(bw0.wrapping_mul(MIX_P2)).rotate_left(31).wrapping_mul(MIX_P1);
                c0 = c0.wrapping_add(cw0.wrapping_mul(MIX_P2)).rotate_left(31).wrapping_mul(MIX_P1);
                let td01 = i64x2_add(vd01, i64x2_mul(dw01, vp2));
                vd01 = i64x2_mul(v128_or(i64x2_shl(td01, 31), u64x2_shr(td01, 33)), vp1);

                let aw1 = u64::from_le(pa.add(8).cast::<u64>().read_unaligned());
                let bw1 = u64::from_le(pb.add(8).cast::<u64>().read_unaligned());
                let cw1 = u64::from_le(pc.add(8).cast::<u64>().read_unaligned());
                a1 = a1.wrapping_add(aw1.wrapping_mul(MIX_P2)).rotate_left(31).wrapping_mul(MIX_P1);
                b1 = b1.wrapping_add(bw1.wrapping_mul(MIX_P2)).rotate_left(31).wrapping_mul(MIX_P1);
                c1 = c1.wrapping_add(cw1.wrapping_mul(MIX_P2)).rotate_left(31).wrapping_mul(MIX_P1);

                let aw2 = u64::from_le(pa.add(16).cast::<u64>().read_unaligned());
                let bw2 = u64::from_le(pb.add(16).cast::<u64>().read_unaligned());
                let cw2 = u64::from_le(pc.add(16).cast::<u64>().read_unaligned());
                let dw23 = v128_load(pd.add(16).cast::<v128>());
                a2 = a2.wrapping_add(aw2.wrapping_mul(MIX_P2)).rotate_left(31).wrapping_mul(MIX_P1);
                b2 = b2.wrapping_add(bw2.wrapping_mul(MIX_P2)).rotate_left(31).wrapping_mul(MIX_P1);
                c2 = c2.wrapping_add(cw2.wrapping_mul(MIX_P2)).rotate_left(31).wrapping_mul(MIX_P1);
                let td23 = i64x2_add(vd23, i64x2_mul(dw23, vp2));
                vd23 = i64x2_mul(v128_or(i64x2_shl(td23, 31), u64x2_shr(td23, 33)), vp1);

                let aw3 = u64::from_le(pa.add(24).cast::<u64>().read_unaligned());
                let bw3 = u64::from_le(pb.add(24).cast::<u64>().read_unaligned());
                let cw3 = u64::from_le(pc.add(24).cast::<u64>().read_unaligned());
                a3 = a3.wrapping_add(aw3.wrapping_mul(MIX_P2)).rotate_left(31).wrapping_mul(MIX_P1);
                b3 = b3.wrapping_add(bw3.wrapping_mul(MIX_P2)).rotate_left(31).wrapping_mul(MIX_P1);
                c3 = c3.wrapping_add(cw3.wrapping_mul(MIX_P2)).rotate_left(31).wrapping_mul(MIX_P1);

                pa = pa.add(32);
                pb = pb.add(32);
                pc = pc.add(32);
                pd = pd.add(32);
            }
        }
        let d0 = u64x2_extract_lane::<0>(vd01);
        let d1 = u64x2_extract_lane::<1>(vd01);
        let d2 = u64x2_extract_lane::<0>(vd23);
        let d3 = u64x2_extract_lane::<1>(vd23);
        [
            avalanche64(a0.rotate_left(1).wrapping_add(a1.rotate_left(7)).wrapping_add(a2.rotate_left(12)).wrapping_add(a3.rotate_left(18))),
            avalanche64(b0.rotate_left(1).wrapping_add(b1.rotate_left(7)).wrapping_add(b2.rotate_left(12)).wrapping_add(b3.rotate_left(18))),
            avalanche64(c0.rotate_left(1).wrapping_add(c1.rotate_left(7)).wrapping_add(c2.rotate_left(12)).wrapping_add(c3.rotate_left(18))),
            avalanche64(d0.rotate_left(1).wrapping_add(d1.rotate_left(7)).wrapping_add(d2.rotate_left(12)).wrapping_add(d3.rotate_left(18))),
        ]
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let (ha, hb) = hash_2pages_fast(a, b);
        let (hc, hd) = hash_2pages_fast(c, d);
        [ha, hb, hc, hd]
    }
}

/// Hash TWO 4 KiB pages in lockstep (8 independent 64-bit accumulator lanes) to hide
/// the 7-cycle `MADD -> ROR -> MUL` dependency chain on wide out-of-order CPUs.
/// 100% bit-exact with `(hash_page_fast(a), hash_page_fast(b))`.
pub(super) fn hash_2pages_fast(a: &[u8; PAGE], b: &[u8; PAGE]) -> (u64, u64) {
    let mut pa = a.as_ptr();
    let mut pb = b.as_ptr();
    let end_a = unsafe { pa.add(PAGE) };
    let mut a0 = 0x243F_6A88_85A3_08D3u64;
    let mut a1 = 0x1319_8A2E_0370_7344u64;
    let mut a2 = 0xA409_3822_299F_31D0u64;
    let mut a3 = 0x082E_FA98_EC4E_6C89u64;
    let mut b0 = a0;
    let mut b1 = a1;
    let mut b2 = a2;
    let mut b3 = a3;
    while pa < end_a {
        unsafe {
            let aw0 = u64::from_le(pa.cast::<u64>().read_unaligned());
            let aw1 = u64::from_le(pa.add(8).cast::<u64>().read_unaligned());
            let aw2 = u64::from_le(pa.add(16).cast::<u64>().read_unaligned());
            let aw3 = u64::from_le(pa.add(24).cast::<u64>().read_unaligned());
            let bw0 = u64::from_le(pb.cast::<u64>().read_unaligned());
            let bw1 = u64::from_le(pb.add(8).cast::<u64>().read_unaligned());
            let bw2 = u64::from_le(pb.add(16).cast::<u64>().read_unaligned());
            let bw3 = u64::from_le(pb.add(24).cast::<u64>().read_unaligned());
            a0 = a0.wrapping_add(aw0.wrapping_mul(MIX_P2)).rotate_left(31).wrapping_mul(MIX_P1);
            b0 = b0.wrapping_add(bw0.wrapping_mul(MIX_P2)).rotate_left(31).wrapping_mul(MIX_P1);
            a1 = a1.wrapping_add(aw1.wrapping_mul(MIX_P2)).rotate_left(31).wrapping_mul(MIX_P1);
            b1 = b1.wrapping_add(bw1.wrapping_mul(MIX_P2)).rotate_left(31).wrapping_mul(MIX_P1);
            a2 = a2.wrapping_add(aw2.wrapping_mul(MIX_P2)).rotate_left(31).wrapping_mul(MIX_P1);
            b2 = b2.wrapping_add(bw2.wrapping_mul(MIX_P2)).rotate_left(31).wrapping_mul(MIX_P1);
            a3 = a3.wrapping_add(aw3.wrapping_mul(MIX_P2)).rotate_left(31).wrapping_mul(MIX_P1);
            b3 = b3.wrapping_add(bw3.wrapping_mul(MIX_P2)).rotate_left(31).wrapping_mul(MIX_P1);
            pa = pa.add(32);
            pb = pb.add(32);
        }
    }
    let ha = avalanche64(
        a0.rotate_left(1)
            .wrapping_add(a1.rotate_left(7))
            .wrapping_add(a2.rotate_left(12))
            .wrapping_add(a3.rotate_left(18)),
    );
    let hb = avalanche64(
        b0.rotate_left(1)
            .wrapping_add(b1.rotate_left(7))
            .wrapping_add(b2.rotate_left(12))
            .wrapping_add(b3.rotate_left(18)),
    );
    (ha, hb)
}

/// Fold `header` + every 4 KiB page hash of `bytes` from scratch (reference for `sync_digest`).
pub(super) fn sync_hash_scratch(mut h: u64, bytes: &[u8]) -> u64 {
    let (pages, tail) = bytes.as_chunks::<PAGE>();
    let (quads, rem) = pages.as_chunks::<4>();
    for q in quads {
        let [h0, h1, h2, h3] = hash_4pages_fast(&q[0], &q[1], &q[2], &q[3]);
        h = mix64(h, h0);
        h = mix64(h, h1);
        h = mix64(h, h2);
        h = mix64(h, h3);
    }
    for page in rem {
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

#[test]
fn fast_fnv_matches_reference_byte_loop() {
    fn ref_fnv(h: u64, bytes: &[u8]) -> u64 {
        bytes
            .iter()
            .fold(h, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
    }
    let mut buf = vec![0u8; 4096 + 73];
    for len in [0, 1, 7, 8, 9, 15, 16, 63, 64, 65, 128, 135, buf.len()] {
        assert_eq!(fnv(super::FNV_SEED, &buf[..len]), ref_fnv(super::FNV_SEED, &buf[..len]));
    }
    for pos in [0, 1, 7, 8, 63, 64, 65, 127, 128, 255, 4095, buf.len() - 1] {
        buf[pos] = (pos as u8).wrapping_mul(37) | 1;
        assert_eq!(fnv(super::FNV_SEED, &buf), ref_fnv(super::FNV_SEED, &buf));
        buf[pos] = 0;
    }
    for (i, b) in buf.iter_mut().enumerate() {
        *b = (i.wrapping_mul(131) ^ 0x5a) as u8;
    }
    for len in [0, 1, 7, 8, 63, 64, 65, 127, 128, 513, buf.len()] {
        assert_eq!(fnv(0x1234_5678, &buf[..len]), ref_fnv(0x1234_5678, &buf[..len]));
    }
    buf.fill(0xff);
    assert_eq!(fnv(super::FNV_SEED, &buf), ref_fnv(super::FNV_SEED, &buf));
}

#[test]
fn multi_page_hash_and_zero_fast_path_match_hash_slice_fast() {
    let zero = [0u8; PAGE];
    assert_eq!(hash_page_fast(&zero), hash_slice_fast(&zero));
    assert_eq!(ZERO_PAGE_HASH, hash_slice_fast(&zero));
    for v in [0u64, 1, u64::MAX, 0x0123_4567_89AB_CDEF, ZERO_PAGE_HASH] {
        assert_eq!(mix64_premixed(0x9E37_79B1, premix64(v)), mix64(0x9E37_79B1, v));
    }

    let mut pages = vec![[0u8; PAGE]; 7];
    let mut seed = 0xDEAD_BEEF_CAFE_BABEu64;
    for (pi, p) in pages.iter_mut().enumerate() {
        if pi == 0 {
            continue; // keep all-zero
        }
        if pi == 1 {
            p[PAGE - 1] = 1; // single non-zero byte at end
            continue;
        }
        for b in p.iter_mut() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (seed >> 56) as u8;
        }
    }
    for p in &pages {
        assert_eq!(hash_page_fast(p), hash_slice_fast(p));
    }
    let (h0, h1) = hash_2pages_fast(&pages[0], &pages[1]);
    assert_eq!(h0, hash_slice_fast(&pages[0]));
    assert_eq!(h1, hash_slice_fast(&pages[1]));

    let [q0, q1, q2, q3] = hash_4pages_fast(&pages[2], &pages[3], &pages[4], &pages[5]);
    assert_eq!(q0, hash_slice_fast(&pages[2]));
    assert_eq!(q1, hash_slice_fast(&pages[3]));
    assert_eq!(q2, hash_slice_fast(&pages[4]));
    assert_eq!(q3, hash_slice_fast(&pages[5]));

    let mut flat = Vec::with_capacity(pages.len() * PAGE + 13);
    for p in &pages {
        flat.extend_from_slice(p);
    }
    flat.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]);
    let mut ref_h = 0x1234_5678u64;
    for p in &pages {
        ref_h = mix64(ref_h, hash_slice_fast(p));
    }
    ref_h = fnv(ref_h, &flat[pages.len() * PAGE..]);
    ref_h = avalanche64(ref_h);
    assert_eq!(sync_hash_scratch(0x1234_5678u64, &flat), ref_h);
}
