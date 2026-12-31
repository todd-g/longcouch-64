//! Exact, generic idle-loop folding for [`Machine::step_frame_fast`].
//!
//! When a small backward loop executes only pure, non-trapping, side-effect-free
//! instructions (no stores, no traps/overflows, no COP0/FPU/HI/LO writes), takes
//! its backward branch back to `pc_0`, and leaves all GPRs identical after one
//! complete iteration, then any whole number of additional iterations strictly
//! before the next external event (budget exhaustion, COP0 timer compare match,
//! SI DMA completion, or VI event/observed `V_CURRENT` edge) is provably
//! bit-identical to single stepping.

// @ref LLP 0002#d3 [implements] — skip only what the game can't notice
use crate::{cop0, sext32, vi, Fault, Machine};

/// Maximum number of instructions in a straight-line candidate idle loop
/// (including the branch and its delay slot).
pub(crate) const MAX_LOOP_LEN: usize = 8;

/// Maximum `delay_pc - target` distance in bytes for a straight-line idle loop.
pub(crate) const MAX_STRAIGHT_BACK_BYTES: u64 = 4 * (MAX_LOOP_LEN as u64 - 1);

/// Maximum dynamic executed instructions in a forward-branching or call-polling pure idle loop.
const MAX_PATH_STEPS: usize = 48;

/// Maximum `delay_pc - target` distance in bytes for any candidate idle loop
/// (covers multi-flag forward-branching polling loops up to 17 words).
pub(crate) const MAX_BACK_BYTES: u64 = 64;

/// Returns true if `word` is in the pure, non-trapping, non-branch, side-effect-free
/// instruction subset (ALU ops that cannot trap or write HI/LO, MFHI/MFLO, aligned
/// integer loads, read-only `MFC0 STATUS`, and on cartridge machines coherent `CACHE`).
#[inline(always)]
fn is_pure_body_op(word: u32, is_cartridge: bool) -> bool {
    let op = word >> 26;
    match op {
        0 => matches!(
            word & 63,
            0 | 2
                | 3
                | 4
                | 6
                | 7
                | 16
                | 18
                | 20
                | 22
                | 23
                | 33
                | 35
                | 36
                | 37
                | 38
                | 39
                | 42
                | 43
                | 45
                | 47
                | 56
                | 58
                | 59
                | 60
                | 62
                | 63
        ),
        9..=15 | 25 | 32 | 33 | 35 | 36 | 37 | 39 | 55 => true,
        16 => (word & 0x03E0_FFFF) == (cop0::STATUS << 11), // MFC0 rt, STATUS
        47 => is_cartridge,
        _ => false,
    }
}

#[inline(always)]
fn is_mfc0_count(word: u32) -> bool {
    (word >> 26) == 16 && (word & 0x03E0_FFFF) == (cop0::COUNT << 11)
}

#[inline(always)]
fn is_mtc0_status(word: u32) -> bool {
    (word >> 26) == 16 && (word & 0x03E0_FFFF) == ((4 << 21) | (cop0::STATUS << 11))
}

#[inline(always)]
fn is_jal(word: u32) -> bool {
    (word >> 26) == 3
}

#[inline(always)]
fn is_jr(word: u32) -> bool {
    (word >> 26) == 0 && (word & 0x001F_FFFF) == 8
}

#[inline(always)]
fn is_ram_store_op(word: u32) -> bool {
    matches!(word >> 26, 40 | 41 | 43 | 63)
}

#[inline(always)]
fn decode_jal_target(word: u32, delay_pc: u64) -> u64 {
    (delay_pc & !0x0FFF_FFFF) | ((u64::from(word) & 0x03FF_FFFF) << 2)
}

/// Returns true if `word` is an internal non-linking branch/jump (`BEQ..BGTZL`,
/// `BLTZ`/`BGEZ`/`BLTZL`/`BGEZL`, or `J`), returning `(target_pc, is_likely)`.
#[inline(always)]
fn decode_internal_branch(word: u32, delay_pc: u64) -> Option<(u64, bool)> {
    let op = word >> 26;
    let rt = (word >> 16) & 31;
    if op == 2 {
        let target = (delay_pc & !0x0FFF_FFFF) | ((word as u64 & 0x03FF_FFFF) << 2);
        return Some((target, false));
    }
    let (valid, likely) = match op {
        4 | 5 => (true, false),
        20 | 21 => (true, true),
        6 | 7 => (rt == 0, false),
        22 | 23 => (rt == 0, true),
        1 => (rt <= 3, rt >= 2),
        _ => (false, false),
    };
    if !valid {
        return None;
    }
    let simm = (word as u16) as i16 as i64 as u64;
    Some((delay_pc.wrapping_add(simm << 2), likely))
}

/// Returns true if `word` is a supported loop-closing branch/jump at `branch_pc`
/// whose taken target equals `pc_0` (with no side effects such as link writes).
#[inline(always)]
fn is_loop_branch_to(word: u32, delay_pc: u64, pc_0: u64) -> bool {
    let op = word >> 26;
    let rt = (word >> 16) & 31;
    if op == 2 {
        let target = (delay_pc & !0x0FFF_FFFF) | ((word as u64 & 0x03FF_FFFF) << 2);
        return target == pc_0;
    }
    let valid_branch = match op {
        4 | 5 | 20 | 21 => true,
        6 | 7 | 22 | 23 => rt == 0,
        1 => rt <= 3,
        _ => false,
    };
    if !valid_branch {
        return false;
    }
    let simm = (word as u16) as i16 as i64 as u64;
    delay_pc.wrapping_add(simm << 2) == pc_0
}

#[inline(always)]
fn eval_branch(word: u32, s: u64, t: u64) -> bool {
    let op = word >> 26;
    if op == 2 {
        return true;
    }
    let rt = ((word >> 16) & 31) as usize;
    match op {
        4 | 20 => s == t,
        5 | 21 => s != t,
        6 | 22 => (s as i64) <= 0,
        7 | 23 => (s as i64) > 0,
        1 => ((s as i64) >= 0) == (rt & 1 == 1),
        _ => unreachable!("checked by is_loop_branch_to"),
    }
}

/// Modular inverse of an odd 32-bit integer modulo 2^32 (integer-only Newton-Raphson).
#[inline]
fn inv_odd_u32(a: u32) -> u32 {
    debug_assert!(a & 1 == 1);
    let mut x = a;
    for _ in 0..4 {
        x = x.wrapping_mul(2u32.wrapping_sub(a.wrapping_mul(x)));
    }
    x
}

struct LinearCounter {
    reg: usize,
    delta: i32,
    cmp_write: Option<(usize, u64)>,
    max_iters: u64,
}

/// Recognize a pure linear-counter delay or `libultra` cache-maintenance loop
/// (at most 6 instructions: one `ADDIU r, r, imm` with `r != 0, imm != 0`,
/// optional `NOP`/`CACHE` no-ops, an optional `SLT`/`SLTU`/`SLTI`/`SLTIU`
/// comparison against `r`, and a supported loop-closing branch), given that
/// dry-run already verified iteration 0 takes the branch.
/// Returns `LinearCounter` where `max_iters >= 1` is the exact number of
/// consecutive whole iterations guaranteed to take the branch before exiting
/// (or `u64::MAX` if never).
#[inline(never)]
fn detect_linear_counter(
    words: &[u32],
    gpr: &[u64; 32],
    is_cartridge: bool,
) -> Option<LinearCounter> {
    let len = words.len();
    if len > 6 {
        return None;
    }
    let branch_idx = len - 2;
    let mut inc: Option<(usize, usize, i32)> = None;
    let mut cmp: Option<(usize, u32)> = None;
    for (i, &w) in words.iter().enumerate() {
        if i == branch_idx || w == 0 {
            continue;
        }
        let op = w >> 26;
        if op == 47 && is_cartridge {
            continue;
        }
        let rs = ((w >> 21) & 31) as usize;
        let rt = ((w >> 16) & 31) as usize;
        if op == 9 {
            let delta = (w as u16) as i16 as i32;
            if rs == rt && rt != 0 && delta != 0 && inc.is_none() {
                inc = Some((i, rt, delta));
                continue;
            }
            return None;
        }
        let is_cmp = (op == 0 && matches!(w & 0x7FF, 42 | 43) && ((w >> 11) & 31) != 0)
            || ((op == 10 || op == 11) && rt != 0);
        if is_cmp && i < branch_idx && cmp.is_none() {
            cmp = Some((i, w));
            continue;
        }
        return None;
    }
    let (inc_idx, reg, delta) = inc?;
    if sext32(gpr[reg]) != gpr[reg] {
        return None;
    }
    let x0 = gpr[reg] as u32;
    let bw = words[branch_idx];
    let bop = bw >> 26;
    let brs = ((bw >> 21) & 31) as usize;
    let brt = ((bw >> 16) & 31) as usize;

    if let Some((cmp_idx, cw)) = cmp {
        let cop = cw >> 26;
        let (cmp_reg, is_unsigned, reg_on_left, limit_val) = if cop == 0 {
            let crs = ((cw >> 21) & 31) as usize;
            let crt = ((cw >> 16) & 31) as usize;
            let crd = ((cw >> 11) & 31) as usize;
            if crd == reg {
                return None;
            }
            let uns = (cw & 63) == 43;
            if crs == reg && crt != reg && crt != crd {
                (crd, uns, true, gpr[crt])
            } else if crt == reg && crs != reg && crs != crd {
                (crd, uns, false, gpr[crs])
            } else {
                return None;
            }
        } else {
            let crs = ((cw >> 21) & 31) as usize;
            let crt = ((cw >> 16) & 31) as usize;
            if crt == reg || crs != reg {
                return None;
            }
            let simm = (cw as u16) as i16 as i64 as u64;
            (crt, cop == 11, true, simm)
        };
        let want_true = match bop {
            5 | 21 if (brs == cmp_reg && brt == 0) || (brt == cmp_reg && brs == 0) => true,
            4 | 20 if (brs == cmp_reg && brt == 0) || (brt == cmp_reg && brs == 0) => false,
            _ => return None,
        };
        let v0 = if inc_idx < cmp_idx {
            x0.wrapping_add(delta as u32)
        } else {
            x0
        };
        let max_iters = if !is_unsigned {
            let s0 = (v0 as i32) as i64;
            let lim = limit_val as i64;
            if delta > 0 && reg_on_left && want_true {
                // v < lim
                debug_assert!(s0 < lim);
                let hi = lim.min(i32::MAX as i64 + 1);
                let dist = (hi - s0) as u64;
                let step = delta as u64;
                (dist + step - 1) / step
            } else if delta > 0 && !reg_on_left && !want_true {
                // v <= lim
                debug_assert!(s0 <= lim);
                let hi = lim.saturating_add(1).min(i32::MAX as i64 + 1);
                let dist = (hi - s0) as u64;
                let step = delta as u64;
                (dist + step - 1) / step
            } else if delta < 0 && !reg_on_left && want_true {
                // v > lim
                debug_assert!(s0 > lim);
                let lo = lim.max(i32::MIN as i64 - 1);
                let dist = (s0 - lo) as u64;
                let step = (-delta) as u64;
                (dist + step - 1) / step
            } else if delta < 0 && reg_on_left && !want_true {
                // v >= lim
                debug_assert!(s0 >= lim);
                let lo = lim.saturating_sub(1).max(i32::MIN as i64 - 1);
                let dist = (s0 - lo) as u64;
                let step = (-delta) as u64;
                (dist + step - 1) / step
            } else {
                return None;
            }
        } else {
            let u0 = u128::from(sext32(u64::from(v0)));
            let lim = u128::from(limit_val);
            let (hmin, hmax): (u128, u128) = if (v0 as i32) >= 0 {
                (0, 0x7FFF_FFFF)
            } else {
                (u128::from(0xFFFF_FFFF_8000_0000u64), u128::from(u64::MAX))
            };
            if delta > 0 && reg_on_left && want_true {
                // u < lim
                debug_assert!(u0 < lim);
                let hi = lim.min(hmax + 1);
                let dist = (hi - u0) as u64;
                let step = delta as u64;
                (dist + step - 1) / step
            } else if delta > 0 && !reg_on_left && !want_true {
                // u <= lim
                debug_assert!(u0 <= lim);
                let hi = (lim + 1).min(hmax + 1);
                let dist = (hi - u0) as u64;
                let step = delta as u64;
                (dist + step - 1) / step
            } else if delta < 0 && !reg_on_left && want_true {
                // u > lim
                debug_assert!(u0 > lim);
                let lo_inc = (lim + 1).max(hmin);
                let dist = (u0 - lo_inc) as u64 + 1;
                let step = (-delta) as u64;
                (dist + step - 1) / step
            } else if delta < 0 && reg_on_left && !want_true {
                // u >= lim
                debug_assert!(u0 >= lim);
                let lo_inc = lim.max(hmin);
                let dist = (u0 - lo_inc) as u64 + 1;
                let step = (-delta) as u64;
                (dist + step - 1) / step
            } else {
                return None;
            }
        };
        if max_iters == 0 {
            return None;
        }
        return Some(LinearCounter {
            reg,
            delta,
            cmp_write: Some((cmp_reg, u64::from(want_true))),
            max_iters,
        });
    }

    let v0 = if inc_idx < branch_idx {
        x0.wrapping_add(delta as u32)
    } else {
        x0
    };
    let max_iters = match bop {
        // BNE / BNEL
        5 | 21 => {
            let lim = if brs == reg && brt != reg {
                brt
            } else if brt == reg && brs != reg {
                brs
            } else {
                return None;
            };
            if sext32(gpr[lim]) != gpr[lim] {
                u64::MAX
            } else {
                let target = gpr[lim] as u32;
                let step = delta as u32;
                let diff = target.wrapping_sub(v0);
                let tz = step.trailing_zeros();
                let low_mask = (1u32 << tz) - 1;
                if diff & low_mask != 0 {
                    u64::MAX
                } else {
                    let odd = step >> tz;
                    let period_mask = u32::MAX >> tz;
                    ((diff >> tz).wrapping_mul(inv_odd_u32(odd)) & period_mask) as u64
                }
            }
        }
        // BGTZ / BGTZL with negative delta
        7 | 23 if brs == reg && brt == 0 && delta < 0 => {
            let s0 = v0 as i32;
            debug_assert!(s0 > 0);
            let step_mag = (-delta) as u64;
            (s0 as u64 + step_mag - 1) / step_mag
        }
        // BGEZ / BGEZL with negative delta
        1 if brs == reg && (brt == 1 || brt == 3) && delta < 0 => {
            let s0 = v0 as i32;
            debug_assert!(s0 >= 0);
            let step_mag = (-delta) as u64;
            (s0 as u64 / step_mag) + 1
        }
        _ => return None,
    };
    if max_iters == 0 {
        return None;
    }
    Some(LinearCounter {
        reg,
        delta,
        cmp_write: None,
        max_iters,
    })
}

struct CountPoll {
    iter_steps: u64,
    cnt_step: u64,
    cnt_reg: usize,
    jal_link: Option<u64>,
    sub_diff: Option<(usize, u32)>,
    cmp_write: Option<(usize, u64)>,
    max_iters: u64,
}

/// Optional verified `JAL osGetCount` leaf-callee info for `detect_count_poll`.
struct CountCallee {
    jal_idx: usize,
    link_pc: u64,
    cnt_reg: usize,
    callee_steps: usize,
    /// Dynamic step offset of `MFC0 COUNT` within the callee (`0` for `mfc0; jr ra; nop`,
    /// `1` for `jr ra; mfc0`).
    cnt_offset_in_callee: usize,
}

/// Recognize a straight-line cartridge `MFC0 COUNT` or `JAL osGetCount`
/// (`mfc0 rt, COUNT; jr $ra; nop` or `jr $ra; mfc0 rt, COUNT`) spin-wait loop:
/// - `mfc0 cnt, COUNT` or `jal osGetCount; nop/cache`
/// - optional `subu diff, cnt, base` (where `base` is loop-invariant; `diff == cnt` allowed)
/// - `sltu`/`sltiu`/`slt`/`slti` + `BEQ`/`BEQL`/`BNE`/`BNEL` against `$0`, OR direct
///   signed `BLTZ`/`BLTZL`/`BLEZ`/`BLEZL` on `diff`/`cnt`
/// - optional `NOP`/`CACHE` no-ops
/// Monotonic within a single 32-bit sign half-interval (`sext32`), matching `detect_linear_counter`.
#[inline(never)]
fn detect_count_poll(
    words: &[u32],
    gpr: &[u64; 32],
    count_0: u32,
    callee: Option<CountCallee>,
) -> Option<CountPoll> {
    let len = words.len();
    if len > MAX_LOOP_LEN {
        return None;
    }
    let branch_idx = len - 2;
    let mut cnt: Option<(usize, usize)> = None;
    let mut sub: Option<(usize, usize, usize, usize)> = None; // (idx, rd, rs, rt)
    let mut cmp: Option<(usize, u32)> = None;

    let (jal_skip_idx, jal_link, callee_steps, min_after_cnt_idx, cnt_step_pre) =
        if let Some(c) = callee {
            if c.jal_idx + 1 >= branch_idx || c.cnt_reg == 0 || c.cnt_reg == 31 {
                return None;
            }
            let dslot = words[c.jal_idx + 1];
            if dslot != 0 && (dslot >> 26) != 47 {
                return None;
            }
            cnt = Some((c.jal_idx, c.cnt_reg));
            (
                Some(c.jal_idx),
                Some(c.link_pc),
                c.callee_steps,
                c.jal_idx + 2,
                (c.jal_idx + 2 + c.cnt_offset_in_callee) as u64,
            )
        } else {
            (None, None, 0, 0, 0)
        };

    for (i, &w) in words.iter().enumerate() {
        if i == branch_idx || w == 0 || (w >> 26) == 47 || jal_skip_idx == Some(i) {
            continue;
        }
        if is_mfc0_count(w) {
            let rt = ((w >> 16) & 31) as usize;
            if i < branch_idx && rt != 0 && cnt.is_none() {
                cnt = Some((i, rt));
                continue;
            }
            return None;
        }
        let op = w >> 26;
        // SUBU rd, rs, rt
        if op == 0 && (w & 0x7FF) == 35 {
            let rs = ((w >> 21) & 31) as usize;
            let rt = ((w >> 16) & 31) as usize;
            let rd = ((w >> 11) & 31) as usize;
            if i < branch_idx && rd != 0 && sub.is_none() {
                sub = Some((i, rd, rs, rt));
                continue;
            }
            return None;
        }
        // SLT / SLTU / SLTI / SLTIU
        let is_cmp = (op == 0 && matches!(w & 0x7FF, 42 | 43) && ((w >> 11) & 31) != 0)
            || ((op == 10 || op == 11) && ((w >> 16) & 31) != 0);
        if is_cmp && i < branch_idx && cmp.is_none() {
            cmp = Some((i, w));
            continue;
        }
        return None;
    }

    let (cnt_idx, cnt_reg) = cnt?;
    let after_cnt = if jal_link.is_some() { min_after_cnt_idx } else { cnt_idx + 1 };
    let cnt_step = if jal_link.is_some() { cnt_step_pre } else { cnt_idx as u64 };
    let iter_steps = (len + callee_steps) as u64;

    let (val_reg, sub_diff, sub_base_reg, after_val) = if let Some((sub_idx, rd, rs, rt)) = sub {
        if sub_idx < after_cnt
            || rs != cnt_reg
            || rt == cnt_reg
            || rt == rd
            || (jal_link.is_some() && (rd == 31 || rt == 31))
        {
            return None;
        }
        (rd, Some((rd, gpr[rt] as u32)), Some(rt), sub_idx + 1)
    } else {
        (cnt_reg, None, None, after_cnt)
    };

    let bw = words[branch_idx];
    let bop = bw >> 26;
    let brs = ((bw >> 21) & 31) as usize;
    let brt = ((bw >> 16) & 31) as usize;

    let (is_unsigned, reg_on_left, want_true, limit_val, cmp_write) = if let Some((cmp_idx, cw)) =
        cmp
    {
        if cmp_idx < after_val {
            return None;
        }
        let cop = cw >> 26;
        let (cmp_reg, uns, on_left, lim_val) = if cop == 0 {
            let crs = ((cw >> 21) & 31) as usize;
            let crt = ((cw >> 16) & 31) as usize;
            let crd = ((cw >> 11) & 31) as usize;
            if jal_link.is_some() && crd == 31 {
                return None;
            }
            let uns = (cw & 63) == 43;
            let inv_reg = |r: usize| {
                r != val_reg
                    && r != cnt_reg
                    && r != crd
                    && !(jal_link.is_some() && r == 31)
            };
            if crs == val_reg && inv_reg(crt) {
                (crd, uns, true, gpr[crt])
            } else if crt == val_reg && inv_reg(crs) {
                (crd, uns, false, gpr[crs])
            } else {
                return None;
            }
        } else {
            let crs = ((cw >> 21) & 31) as usize;
            let crt = ((cw >> 16) & 31) as usize;
            if crs != val_reg || (jal_link.is_some() && crt == 31) {
                return None;
            }
            let simm = (cw as u16) as i16 as i64 as u64;
            (crt, cop == 11, true, simm)
        };
        if sub_base_reg == Some(cmp_reg) {
            return None;
        }
        let want_t = match bop {
            5 | 21 if (brs == cmp_reg && brt == 0) || (brt == cmp_reg && brs == 0) => true,
            4 | 20 if (brs == cmp_reg && brt == 0) || (brt == cmp_reg && brs == 0) => false,
            _ => return None,
        };
        (uns, on_left, want_t, lim_val, Some((cmp_reg, u64::from(want_t))))
    } else if bop == 1 && (brt == 0 || brt == 2) && brs == val_reg {
        // BLTZ / BLTZL: (v as i32) < 0
        (false, true, true, 0u64, None)
    } else if (bop == 6 || bop == 22) && brt == 0 && brs == val_reg {
        // BLEZ / BLEZL: (v as i32) <= 0
        (false, false, false, 0u64, None)
    } else {
        return None;
    };

    let c0 = count_0.wrapping_add(cnt_step as u32);
    let base_u32 = sub_diff.map_or(0, |(_, b)| b);
    let v0 = c0.wrapping_sub(base_u32);
    let max_iters = if is_unsigned {
        let u0 = u128::from(sext32(u64::from(v0)));
        let lim = u128::from(limit_val);
        let hmax: u128 = if (v0 as i32) >= 0 {
            0x7FFF_FFFF
        } else {
            u128::from(u64::MAX)
        };
        if reg_on_left && want_true {
            if u0 >= lim {
                return None;
            }
            let hi = lim.min(hmax + 1);
            ((hi - u0) as u64).div_ceil(iter_steps)
        } else if !reg_on_left && !want_true {
            if u0 > lim {
                return None;
            }
            let hi = (lim + 1).min(hmax + 1);
            ((hi - u0) as u64).div_ceil(iter_steps)
        } else {
            return None;
        }
    } else {
        let s0 = (v0 as i32) as i64;
        let lim = limit_val as i64;
        if reg_on_left && want_true {
            if s0 >= lim {
                return None;
            }
            let hi = lim.min(i32::MAX as i64 + 1);
            ((hi - s0) as u64).div_ceil(iter_steps)
        } else if !reg_on_left && !want_true {
            if s0 > lim {
                return None;
            }
            let hi = lim.saturating_add(1).min(i32::MAX as i64 + 1);
            ((hi - s0) as u64).div_ceil(iter_steps)
        } else {
            return None;
        }
    };
    if max_iters == 0 {
        return None;
    }
    Some(CountPoll {
        iter_steps,
        cnt_step,
        cnt_reg,
        jal_link,
        sub_diff,
        cmp_write,
        max_iters,
    })
}

/// One step in a traced forward-branching pure idle loop iteration.
#[derive(Clone, Copy, Default)]
struct PathStep {
    word: u32,
    is_branch: bool,
    post_pc: u64,
    post_next_pc: u64,
    post_delay: bool,
}

/// Device reads one loop iteration makes that decide what can run beside it.
#[derive(Default)]
struct Reads {
    /// `VI_V_CURRENT`: the beam may not cross a line.
    v_current: bool,
    /// DMEM or IMEM: RSP DMEM stores end a quiet RSP batch.
    sp_mem: bool,
    /// `SP_PC`, which every RSP instruction moves: no folding beside the RSP.
    sp_pc: bool,
    /// AI registers (`AI_LEN`/`AI_STATUS`): cannot cross an AI sample tick.
    ai: bool,
}

/// Tiny slice-backed overlay tracking modified GPRs during dry-run, avoiding
/// both a 256-byte GPR array copy and generic monomorphization of `dry_exec_pure`.
struct GprOverlay<'a> {
    base: &'a [u64; 32],
    writes: &'a mut [(usize, u64)],
    count: usize,
}

impl<'a> GprOverlay<'a> {
    #[inline(always)]
    fn new(base: &'a [u64; 32], writes: &'a mut [(usize, u64)]) -> Self {
        Self {
            base,
            writes,
            count: 0,
        }
    }

    #[inline(always)]
    fn get(&self, r: usize) -> u64 {
        for i in 0..self.count {
            if self.writes[i].0 == r {
                return self.writes[i].1;
            }
        }
        self.base[r]
    }

    #[inline(always)]
    fn set(&mut self, r: usize, v: u64) {
        if r == 0 {
            return;
        }
        for i in 0..self.count {
            if self.writes[i].0 == r {
                self.writes[i].1 = v;
                return;
            }
        }
        self.writes[self.count] = (r, v);
        self.count += 1;
    }

    #[inline(always)]
    fn is_unchanged(&self) -> bool {
        for i in 0..self.count {
            let (r, v) = self.writes[i];
            if self.base[r] != v {
                return false;
            }
        }
        true
    }
}

impl Machine {
    /// Attempt to fold whole iterations of an exact idle loop starting at `pc_0`
    /// with backward distance `back_bytes` (`delay_pc - pc_0`), consuming at
    /// most `remaining_budget` step calls. Returns the number of steps folded
    /// (0 if the loop is not provably safe to fold).
    ///
    /// While the RSP runs, the loop instead folds beside a batch of quiet RSP
    /// ticks (`Rsp::run_quiet`), which it cannot observe, and stops wherever
    /// the batch stops, mid-iteration included. If the RSP instruction after
    /// the batch faults, the step that runs it is completed here and its
    /// fault returned, exactly as [`Machine::step`] would.
    /// Ultra-fast exact folding for a verified KSEG0/KSEG1 `b .; nop` (`0x1000_FFFF, 0`)
    /// idle spin loop starting at either `pc_0` (`start_at = 0`, `delay = false`) or its
    /// `nop` delay slot `pc_0 + 4` (`start_at = 1`, `delay = true`).
    /// Reads zero memory/devices and writes zero GPRs; 100% bit-exact with single stepping.
    #[inline(never)]
    pub(crate) fn fold_trivial_spin(&mut self, remaining_budget: u64) -> Result<u64, Fault> {
        let pc_0 = self.trivial_spin_pc;
        if self.fault.is_some()
            || self.frame_done
            || remaining_budget == 0
            || self.dirty.code_epoch() != self.trivial_spin_epoch
            || self.cartridge.as_deref().map_or(0, |c| c.tlb.cache_gen()) != self.trivial_spin_tlb_gen
            || self.rdp_guard_overlaps(self.trivial_spin_phys, 8)
        {
            return Ok(0);
        }
        let delay = self.system.as_ref().is_some_and(|s| s.delay);
        if self.system.as_ref().is_some_and(|s| s.interrupt_pending()) {
            return Ok(0);
        }
        let start_at: u64 = if !delay
            && self.cpu.pc == pc_0
            && self.cpu.next_pc == pc_0.wrapping_add(4)
        {
            0
        } else if delay
            && self.cpu.pc == pc_0.wrapping_add(4)
            && self.cpu.next_pc == pc_0
        {
            1
        } else {
            return Ok(0);
        };

        let rsp_active = self.cartridge.as_ref().is_some_and(|c| c.rsp.is_active());
        let need = if rsp_active { 1 } else if start_at == 1 { 1 } else { 2 };
        if remaining_budget < need {
            return Ok(0);
        }

        let reads = Reads::default();
        let safe_steps = self.compute_idle_safe_steps(remaining_budget, need, &reads);
        if safe_steps < need {
            return Ok(0);
        }

        let (folded, rsp_fault) = if rsp_active {
            let mut total = 0u64;
            let mut fault: Option<crate::rsp::RspFault> = None;
            let has_video = self.video.is_some();
            let ram_len = self.ram.len();
            let ai_range = {
                let cart = self.cartridge.as_deref().unwrap();
                if cart.audio.state.is_clocking() {
                    cart.audio.state.dma_dram_range()
                } else {
                    None
                }
            };
            if !self.profiling {
                let mut cached_imem: Option<std::sync::Arc<crate::rsp::ImemCache>> = {
                    let cart = self.cartridge.as_deref_mut().unwrap();
                    cart.sync_rsp_dpc_regs();
                    if !cart.rsp.halted() && !cart.rsp.single_step() && !cart.rsp.is_dma_full() {
                        Some(cart.rsp.take_imem_cache())
                    } else {
                        None
                    }
                };
                while total < safe_steps {
                    let rem = safe_steps - total;
                    let mut ran_cached_check = false;
                    let fast_ticks = {
                        let cart = self.cartridge.as_deref_mut().unwrap();
                        let rsp = &mut cart.rsp;
                        let dr = rsp.dma_remaining();
                        if dr == 1 {
                            ran_cached_check = true;
                            0u64
                        } else if rsp.halted() {
                            ran_cached_check = true;
                            let lim = if dr > 1 { rem.min(u64::from(dr - 1)) } else { rem };
                            rsp.advance_dma_countdown(lim as u32);
                            lim
                        } else if !rsp.single_step() && !rsp.is_dma_full() {
                            ran_cached_check = true;
                            let lim = if dr > 1 { rem.min(u64::from(dr - 1)) } else { rem };
                            let c = cached_imem.get_or_insert_with(|| rsp.take_imem_cache());
                            let t = rsp.run_quiet_cached(lim, c);
                            self.profile.rsp_steps += t;
                            t
                        } else {
                            0u64
                        }
                    };
                    if fast_ticks > 0 {
                        total += fast_ticks;
                        if total >= safe_steps {
                            break;
                        }
                    }
                    if !ran_cached_check {
                        let rsp_quiet = {
                            let rsp = &self.cartridge.as_deref().unwrap().rsp;
                            !rsp.single_step()
                                && crate::rsp::Rsp::instr_quiet(rsp.fetch_pc(), false)
                        };
                        if rsp_quiet {
                            if let Some(c) = cached_imem.take() {
                                self.cartridge.as_deref_mut().unwrap().rsp.put_imem_cache(c);
                            }
                            let batch = self.run_quiet_rsp(safe_steps - total, false);
                            total += batch.ticks;
                            if batch.fault.is_some() {
                                fault = batch.fault;
                                break;
                            }
                            if total >= safe_steps {
                                break;
                            }
                        }
                    }
                    if !has_video {
                        break;
                    }
                    let (dma_landing, dma_imem) = {
                        let cart = self.cartridge.as_deref().unwrap();
                        if cart.rsp_starts_timed_draw() {
                            break;
                        }
                        let landing = cart.rsp.dma_remaining() == 1;
                        if landing {
                            if let Some((da, dl)) = cart.rsp.dma_dram_range(ram_len) {
                                if self.rdp_guard_active && cart.rdp_queue.overlaps(da, dl) {
                                    break;
                                }
                                if total > 0
                                    && ai_range
                                        .is_some_and(|(aa, al)| da < aa + al && aa < da + dl)
                                {
                                    break;
                                }
                            }
                            (true, cart.rsp.dma_writes_imem())
                        } else {
                            (false, false)
                        }
                    };
                    if dma_imem {
                        if let Some(c) = cached_imem.take() {
                            self.cartridge.as_deref_mut().unwrap().rsp.put_imem_cache(c);
                        }
                    } else if let Some(ref c) = cached_imem {
                        let cart = self.cartridge.as_deref_mut().unwrap();
                        let fast = cart.rsp.tick_nonquiet_fast(&mut self.ram, &self.dirty, c);
                        if fast == 1 {
                            self.profile.rsp_steps += 1;
                            total += 1;
                            continue;
                        }
                        if fast >= 2 {
                            self.profile.sp_dmas += 1;
                            continue;
                        }
                        let cur_pc_fast = if ((start_at + total) & 1) == 0 {
                            pc_0
                        } else {
                            pc_0.wrapping_add(4)
                        };
                        let v = self.video.as_mut().unwrap();
                        if let Some(res) = cart.tick_rsp_dpc_fast(
                            &mut self.ram,
                            &self.dirty,
                            &mut v.state,
                            &mut self.profile,
                            cur_pc_fast,
                            c,
                            self.rdp_guard_active,
                        ) {
                            cart.sync_rsp_dpc_regs();
                            self.sync_rdp_guard_bounds();
                            match res {
                                Err(rf) => {
                                    fault = Some(rf);
                                    break;
                                }
                                Ok(mi_changed) => {
                                    total += 1;
                                    if mi_changed {
                                        if let (Some(v), Some(sys)) = (&self.video, &mut self.system)
                                        {
                                            crate::drive_ip2(v, sys);
                                            if sys.interrupt_pending() {
                                                break;
                                            }
                                        }
                                    }
                                    let cart = self.cartridge.as_deref().unwrap();
                                    if cart.rdp_queue.need_sync
                                        || cart.rdp_queue.want_push
                                        || !cart.rsp.is_active()
                                        || self.dirty.code_epoch() != self.trivial_spin_epoch
                                    {
                                        break;
                                    }
                                    if self.rdp_guard_active
                                        && (cart.rdp_queue.overlaps(self.trivial_spin_phys, 8)
                                            || ai_range.is_some_and(|(a, l)| {
                                                cart.rdp_queue.overlaps(a, l)
                                            }))
                                    {
                                        break;
                                    }
                                    continue;
                                }
                            }
                        }
                    }
                    let cur_pc = if ((start_at + total) & 1) == 0 {
                        pc_0
                    } else {
                        pc_0.wrapping_add(4)
                    };
                    let tick_res = {
                        let cart = self.cartridge.as_deref_mut().unwrap();
                        let v = self.video.as_mut().unwrap();
                        let suppress =
                            dma_landing && (!self.rdp_guard_active || !cart.rdp_queue.gpu_mode);
                        if suppress {
                            cart.rdp_queue.no_new_batch = true;
                        }
                        let r = cart.tick_rsp_only(
                            &mut self.ram,
                            &self.dirty,
                            &mut v.state,
                            &mut self.profile,
                            false,
                            cur_pc,
                        );
                        if suppress {
                            cart.rdp_queue.no_new_batch = false;
                        }
                        cart.sync_rsp_dpc_regs();
                        r
                    };
                    self.sync_rdp_guard_bounds();
                    let cart = self.cartridge.as_deref().unwrap();
                    match tick_res {
                        Err(rf) => {
                            fault = Some(rf);
                            break;
                        }
                        Ok(mi_changed) => {
                            total += 1;
                            if mi_changed {
                                if let (Some(v), Some(sys)) = (&self.video, &mut self.system) {
                                    crate::drive_ip2(v, sys);
                                    if sys.interrupt_pending() {
                                        break;
                                    }
                                }
                            }
                            if cart.rdp_queue.need_sync
                                || cart.rdp_queue.want_push
                                || !cart.rsp.is_active()
                                || self.dirty.code_epoch() != self.trivial_spin_epoch
                            {
                                break;
                            }
                            if self.rdp_guard_active
                                && (cart.rdp_queue.overlaps(self.trivial_spin_phys, 8)
                                    || ai_range.is_some_and(|(a, l)| cart.rdp_queue.overlaps(a, l)))
                            {
                                break;
                            }
                        }
                    }
                }
                if let Some(c) = cached_imem {
                    self.cartridge.as_deref_mut().unwrap().rsp.put_imem_cache(c);
                }
            } else {
                (total, fault) = self.fold_trivial_spin_profiled(
                    pc_0,
                    start_at,
                    safe_steps,
                    has_video,
                    ram_len,
                    ai_range,
                );
            }
            if total == 0 && fault.is_none() {
                return Ok(0);
            }
            (total, fault)
        } else {
            let f = if start_at == 1 {
                1 + ((safe_steps - 1) & !1)
            } else {
                safe_steps & !1
            };
            if f == 0 {
                return Ok(0);
            }
            (f, None)
        };

        self.commit_idle_clocks(folded);

        let end_at = (start_at + folded) & 1;
        if end_at == 0 {
            self.cpu.pc = pc_0;
            self.cpu.next_pc = pc_0.wrapping_add(4);
            if let Some(sys) = &mut self.system {
                sys.delay = false;
            }
        } else {
            self.cpu.pc = pc_0.wrapping_add(4);
            self.cpu.next_pc = pc_0;
            if let Some(sys) = &mut self.system {
                sys.delay = true;
            }
        }
        if let Some(rf) = rsp_fault {
            let fault_pc = self.cpu.pc;
            if end_at == 0 {
                self.cpu.pc = pc_0.wrapping_add(4);
                self.cpu.next_pc = pc_0;
                if let Some(sys) = &mut self.system {
                    sys.delay = true;
                }
            } else {
                self.cpu.pc = pc_0;
                self.cpu.next_pc = pc_0.wrapping_add(4);
                if let Some(sys) = &mut self.system {
                    sys.delay = false;
                }
            }
            return Err(self.finish_rsp_fault_step(fault_pc, rf));
        }
        Ok(folded)
    }

    #[cold]
    #[inline(never)]
    fn fold_trivial_spin_profiled(
        &mut self,
        pc_0: u64,
        start_at: u64,
        safe_steps: u64,
        has_video: bool,
        ram_len: usize,
        ai_range: Option<(usize, usize)>,
    ) -> (u64, Option<crate::rsp::RspFault>) {
        let mut total = 0u64;
        let mut fault: Option<crate::rsp::RspFault> = None;
        while total < safe_steps {
            let rem = safe_steps - total;
            let rsp_quiet = {
                let rsp = &self.cartridge.as_deref().unwrap().rsp;
                rsp.dma_remaining() != 1
                    && (rsp.halted()
                        || (!rsp.single_step() && {
                            let w = rsp.fetch_pc();
                            crate::rsp::Rsp::instr_quiet(w, false)
                                || (!rsp.is_dma_full() && crate::rsp::Rsp::instr_quiet_no_dpc(w))
                        }))
            };
            if rsp_quiet {
                let batch = self.run_quiet_rsp(rem, false);
                total += batch.ticks;
                if batch.fault.is_some() {
                    fault = batch.fault;
                    break;
                }
                if total >= safe_steps {
                    break;
                }
            }
            if !has_video {
                break;
            }
            let dma_landing = {
                let cart = self.cartridge.as_deref().unwrap();
                if cart.rsp_starts_timed_draw() {
                    break;
                }
                let landing = cart.rsp.dma_remaining() == 1;
                if landing {
                    if let Some((da, dl)) = cart.rsp.dma_dram_range(ram_len) {
                        if self.rdp_guard_active && cart.rdp_queue.overlaps(da, dl) {
                            break;
                        }
                        if total > 0
                            && ai_range.is_some_and(|(aa, al)| da < aa + al && aa < da + dl)
                        {
                            break;
                        }
                    }
                }
                landing
            };
            let cur_pc = if ((start_at + total) & 1) == 0 {
                pc_0
            } else {
                pc_0.wrapping_add(4)
            };
            let tick_res = {
                let cart = self.cartridge.as_deref_mut().unwrap();
                let v = self.video.as_mut().unwrap();
                let suppress = dma_landing && (!self.rdp_guard_active || !cart.rdp_queue.gpu_mode);
                if suppress {
                    cart.rdp_queue.no_new_batch = true;
                }
                let r = cart.tick_rsp_only(
                    &mut self.ram,
                    &self.dirty,
                    &mut v.state,
                    &mut self.profile,
                    true,
                    cur_pc,
                );
                if suppress {
                    cart.rdp_queue.no_new_batch = false;
                }
                r
            };
            self.sync_rdp_guard_bounds();
            let cart = self.cartridge.as_deref().unwrap();
            match tick_res {
                Err(rf) => {
                    fault = Some(rf);
                    break;
                }
                Ok(mi_changed) => {
                    total += 1;
                    if mi_changed {
                        if let (Some(v), Some(sys)) = (&self.video, &mut self.system) {
                            crate::drive_ip2(v, sys);
                            if sys.interrupt_pending() {
                                break;
                            }
                        }
                    }
                    if cart.rdp_queue.need_sync
                        || cart.rdp_queue.want_push
                        || !cart.rsp.is_active()
                        || self.dirty.code_epoch() != self.trivial_spin_epoch
                    {
                        break;
                    }
                    if self.rdp_guard_active
                        && (cart.rdp_queue.overlaps(self.trivial_spin_phys, 8)
                            || ai_range.is_some_and(|(a, l)| cart.rdp_queue.overlaps(a, l)))
                    {
                        break;
                    }
                }
            }
        }
        (total, fault)
    }

    /// Try to fold a VR4300 busy-wait/polling loop at `self.cpu.pc` without losing bit-exactness.
    #[inline(never)]
    pub(crate) fn try_fold_idle_loop(
        &mut self,
        pc_0: u64,
        back_bytes: u64,
        remaining_budget: u64,
    ) -> Result<u64, Fault> {
        if back_bytes & 3 != 0 || back_bytes < 4 || back_bytes > MAX_BACK_BYTES {
            return Ok(0);
        }
        if self.fault.is_some()
            || self.frame_done
            || remaining_budget == 0
            || self.cpu.pc != pc_0
            || self.cpu.next_pc != pc_0.wrapping_add(4)
        {
            return Ok(0);
        }
        if let Some(sys) = &self.system {
            if sys.delay || sys.interrupt_pending() {
                return Ok(0);
            }
        }
        let rsp_active = self.cartridge.as_ref().is_some_and(|c| c.rsp.is_active());
        if rsp_active {
            let rsp = &self.cartridge.as_deref().unwrap().rsp;
            if rsp.dma_remaining() == 1
                || (!rsp.halted()
                    && (rsp.single_step()
                        || rsp.is_dma_full()
                        || !crate::rsp::Rsp::instr_quiet_no_dpc(rsp.fetch_pc())))
            {
                return Ok(0);
            }
        }
        if back_bytes > MAX_STRAIGHT_BACK_BYTES {
            return self.try_fold_branching_or_cop0_idle(
                pc_0,
                back_bytes,
                remaining_budget,
                rsp_active,
            );
        }
        let len = (back_bytes as usize >> 2) + 1;
        // Whole iterations only, unless quiet RSP ticks set the length.
        let need = if rsp_active { 1 } else { len as u64 };
        if remaining_budget < need {
            return Ok(0);
        }

        // Fetch and validate all `len` instructions from RAM, supporting both
        // KSEG0/KSEG1 and TLB-mapped KUSEG/KSSEG/KSEG3 (even across 4 KiB page
        // boundaries). Check body instructions and delay slot first so store-heavy
        // hot loops reject on the first word.
        let mut words = [0u32; MAX_LOOP_LEN];
        let branch_idx = len - 2;
        let is_cartridge = self.cartridge.is_some();
        let tlb_gen = self.cartridge.as_deref().map_or(0, |c| c.tlb.cache_gen());
        let cached_trivial = len == 2
            && pc_0 == self.trivial_spin_pc
            && self.dirty.code_epoch() == self.trivial_spin_epoch
            && tlb_gen == self.trivial_spin_tlb_gen
            && !self.rdp_guard_overlaps(self.trivial_spin_phys, 8);
        let is_trivial_spin = if cached_trivial {
            words[0] = 0x1000_FFFF;
            words[1] = 0;
            true
        } else {
            let delay_pc = pc_0.wrapping_add(4 * (len as u64 - 1));
            let same_page = (pc_0 & !0xFFF) == (delay_pc & !0xFFF);
            let mut same_page_phys: Option<usize> = None;
            if same_page {
                let Some(phys_0) = self.translate_readonly(pc_0, 4) else {
                    return Ok(0);
                };
                let phys_start = phys_0 as usize;
                if !crate::in_ram(phys_start, 4 * len, self.ram.len())
                    || self.rdp_guard_overlaps(phys_start, 4 * len)
                {
                    return Ok(0);
                }
                same_page_phys = Some(phys_start);
            }
            let read_word = |idx: usize| -> Option<u32> {
                if let Some(phys_start) = same_page_phys {
                    let off = phys_start + idx * 4;
                    Some(u32::from_be_bytes([
                        self.ram[off],
                        self.ram[off + 1],
                        self.ram[off + 2],
                        self.ram[off + 3],
                    ]))
                } else {
                    self.read_ram_word_readonly(pc_0.wrapping_add(4 * idx as u64))
                }
            };
            let mut need_extended = false;
            for i in 0..branch_idx {
                let Some(w) = read_word(i) else {
                    return Ok(0);
                };
                if !is_pure_body_op(w, is_cartridge) {
                    if is_mfc0_count(w)
                        || is_mtc0_status(w)
                        || (is_cartridge && is_jal(w))
                        || is_ram_store_op(w)
                        || decode_internal_branch(w, pc_0.wrapping_add(4 * (i as u64 + 1)))
                            .is_some()
                    {
                        need_extended = true;
                        break;
                    }
                    return Ok(0);
                }
                words[i] = w;
            }
            if need_extended {
                return self.try_fold_branching_or_cop0_idle(
                    pc_0,
                    back_bytes,
                    remaining_budget,
                    rsp_active,
                );
            }
            let Some(delay_word) = read_word(len - 1) else {
                return Ok(0);
            };
            if !is_pure_body_op(delay_word, is_cartridge) {
                if is_mtc0_status(delay_word) || is_ram_store_op(delay_word) {
                    return self.try_fold_branching_or_cop0_idle(
                        pc_0,
                        back_bytes,
                        remaining_budget,
                        rsp_active,
                    );
                }
                return Ok(0);
            }
            words[len - 1] = delay_word;
            let Some(branch_word) = read_word(branch_idx) else {
                return Ok(0);
            };
            if !is_loop_branch_to(branch_word, delay_pc, pc_0) {
                return Ok(0);
            }
            words[branch_idx] = branch_word;
            let trivial = len == 2
                && words[1] == 0
                && (words[0] == 0x1000_FFFF || (words[0] >> 26) == 2);
            if trivial {
                if let Some(phys_start) = same_page_phys {
                    self.trivial_spin_pc = pc_0;
                    self.trivial_spin_phys = phys_start;
                    self.trivial_spin_epoch = self.dirty.code_epoch();
                    self.trivial_spin_tlb_gen = tlb_gen;
                }
            }
            trivial
        };

        // Pure dry-run of one full iteration to verify:
        // 1. No load faults.
        // 2. Branch at `branch_idx` is taken.
        // 3. Either final GPR state is bit-identical (fixed-point idle loop) or
        //    the loop is an exact pure linear-counter delay loop.
        // 4. Track which device state the loop reads.
        // Fast path for the universal N64 OS idle thread loop (`b .; nop`:
        // `words = [0x1000_FFFF, 0]`), which reads no memory/devices and writes no GPRs.
        let mut reads = Reads::default();
        let counter = if is_trivial_spin {
            None
        } else {
            let mut gpr_buf = [(0usize, 0u64); MAX_LOOP_LEN];
            let mut gpr = GprOverlay::new(&self.cpu.gpr, &mut gpr_buf);
            for (i, &word) in words[..len].iter().enumerate() {
                if i == branch_idx {
                    let rs = ((word >> 21) & 31) as usize;
                    let rt = ((word >> 16) & 31) as usize;
                    if !eval_branch(word, gpr.get(rs), gpr.get(rt)) {
                        return Ok(0);
                    }
                    continue;
                }
                if !self.dry_exec_pure(word, &mut gpr, &mut reads) {
                    return Ok(0);
                }
            }
            if gpr.is_unchanged() {
                None
            } else {
                let Some(c) = detect_linear_counter(&words[..len], &self.cpu.gpr, is_cartridge)
                else {
                    return Ok(0);
                };
                Some(c)
            }
        };
        if rsp_active && reads.sp_pc {
            return Ok(0);
        }

        // Compute the strict upper bound of steps before ANY external event.
        let safe_steps = self.compute_idle_safe_steps(remaining_budget, need, &reads);
        if safe_steps < need {
            return Ok(0);
        }

        let (folded, rsp_fault) = if rsp_active {
            // Every step of the batch retires one loop instruction beside one
            // quiet RSP tick. The two commute, so the loop's reads see what
            // they saw in the dry run. For linear counter loops, cap strictly
            // before iteration `max_iters` so any faulting step still runs inside
            // a guaranteed-taken iteration.
            let rsp_cap = match &counter {
                Some(c) => {
                    let cap = c.max_iters.saturating_mul(len as u64).saturating_sub(1);
                    safe_steps.min(cap)
                }
                None => safe_steps,
            };
            if rsp_cap == 0 {
                return Ok(0);
            }
            let batch = self.run_quiet_rsp(rsp_cap, reads.sp_mem);
            if batch.ticks == 0 && batch.fault.is_none() {
                return Ok(0);
            }
            (batch.ticks, batch.fault)
        } else {
            let mut iters = safe_steps / (len as u64);
            if let Some(c) = &counter {
                iters = iters.min(c.max_iters);
            }
            if iters == 0 {
                return Ok(0);
            }
            (iters * (len as u64), None)
        };

        if let Some(c) = &counter {
            let full_iters = folded / (len as u64);
            if full_iters > 0 {
                let next_val = (self.cpu.gpr[c.reg] as u32)
                    .wrapping_add((full_iters as u32).wrapping_mul(c.delta as u32));
                self.cpu.gpr[c.reg] = sext32(next_val as u64);
                if let Some((cmp_reg, cmp_val)) = c.cmp_write {
                    self.cpu.gpr[cmp_reg] = cmp_val;
                }
            }
        }

        // Apply exact state updates for `folded` completed instructions.
        self.commit_idle_clocks(folded);

        if rsp_active {
            let at = (folded % len as u64) as usize;
            if is_trivial_spin && rsp_fault.is_none() {
                if at == 1 {
                    self.cpu.pc = pc_0.wrapping_add(4);
                    self.cpu.next_pc = pc_0;
                    if let Some(sys) = &mut self.system {
                        sys.delay = true;
                    }
                }
            } else {
                self.run_loop_span(pc_0, &words[..len], 0, at);
                if let Some(rf) = rsp_fault {
                    // The faulting step retires the loop's next instruction first.
                    let pc = self.cpu.pc;
                    self.run_loop_span(pc_0, &words[..len], at, at + 1);
                    return Err(self.finish_rsp_fault_step(pc, rf));
                }
            }
        }
        Ok(folded)
    }

    #[inline(never)]
    fn read_ram_word_readonly(&self, va: u64) -> Option<u32> {
        let p = self.translate_readonly(va, 4)? as usize;
        if !crate::in_ram(p, 4, self.ram.len()) || self.rdp_guard_overlaps(p, 4) {
            return None;
        }
        Some(u32::from_be_bytes([
            self.ram[p],
            self.ram[p + 1],
            self.ram[p + 2],
            self.ram[p + 3],
        ]))
    }

    /// Recognize an exact LibUltra `osGetCount` leaf callee at `callee_pc`:
    /// - 2-word scheduled form: `jr $ra; mfc0 rt, COUNT` -> `(rt, 2, 1)`
    /// - 3-word canonical form: `mfc0 rt, COUNT; jr $ra; nop` -> `(rt, 3, 0)`
    #[inline]
    fn match_os_get_count_callee(&self, callee_pc: u64) -> Option<(usize, usize, usize)> {
        const JR_RA: u32 = 0x03E0_0008;
        let w0 = self.read_ram_word_readonly(callee_pc)?;
        if w0 == JR_RA {
            let w1 = self.read_ram_word_readonly(callee_pc.wrapping_add(4))?;
            if is_mfc0_count(w1) {
                let rt = ((w1 >> 16) & 31) as usize;
                if rt != 0 && rt != 31 {
                    return Some((rt, 2, 1));
                }
            }
        } else if is_mfc0_count(w0) {
            let rt = ((w0 >> 16) & 31) as usize;
            if rt != 0 && rt != 31 {
                let w1 = self.read_ram_word_readonly(callee_pc.wrapping_add(4))?;
                if w1 == JR_RA && self.read_ram_word_readonly(callee_pc.wrapping_add(8))? == 0 {
                    return Some((rt, 3, 0));
                }
            }
        }
        None
    }

    /// Extended exact idle folding for:
    /// 1. Cartridge `MFC0 COUNT` / `JAL osGetCount` (`osGetCount()` / `osGetTime()`) polling loops.
    /// 2. Forward-branching pure fixed-point polling loops (up to 17 words / 48 dynamic steps,
    ///    such as multi-flag wait loops skipping cold `JAL`s) and balanced `MTC0 STATUS`
    ///    (`osSetIntMask()`) save/restore spin-wait loops.
    #[cold]
    #[inline(never)]
    fn try_fold_branching_or_cop0_idle(
        &mut self,
        pc_0: u64,
        back_bytes: u64,
        remaining_budget: u64,
        rsp_active: bool,
    ) -> Result<u64, Fault> {
        let is_cartridge = self.cartridge.is_some();
        let delay_pc = pc_0.wrapping_add(back_bytes);
        let branch_pc = delay_pc.wrapping_sub(4);

        // 1. Cartridge `MFC0 COUNT` or `JAL osGetCount` polling loop (`<= 8` words, `!rsp_active`).
        if !rsp_active && is_cartridge && back_bytes <= MAX_STRAIGHT_BACK_BYTES {
            let len = (back_bytes as usize >> 2) + 1;
            if remaining_budget >= len as u64 {
                if let Some(sys) = &self.system {
                    let mut words = [0u32; MAX_LOOP_LEN];
                    let mut ok = true;
                    let mut has_count = false;
                    let mut jal_callee: Option<CountCallee> = None;
                    for i in 0..len {
                        let Some(w) = self.read_ram_word_readonly(pc_0.wrapping_add(4 * i as u64))
                        else {
                            ok = false;
                            break;
                        };
                        if is_mfc0_count(w) {
                            has_count = true;
                        } else if is_jal(w) {
                            if jal_callee.is_some() || i + 1 >= len - 2 {
                                ok = false;
                                break;
                            }
                            let d_pc = pc_0.wrapping_add(4 * (i as u64 + 1));
                            let tgt = decode_jal_target(w, d_pc);
                            let Some((cnt_reg, callee_steps, cnt_offset_in_callee)) =
                                self.match_os_get_count_callee(tgt)
                            else {
                                ok = false;
                                break;
                            };
                            jal_callee = Some(CountCallee {
                                jal_idx: i,
                                link_pc: d_pc.wrapping_add(4),
                                cnt_reg,
                                callee_steps,
                                cnt_offset_in_callee,
                            });
                        }
                        words[i] = w;
                    }
                    if ok
                        && (has_count ^ jal_callee.is_some())
                        && is_loop_branch_to(words[len - 2], delay_pc, pc_0)
                    {
                        if let Some(poll) =
                            detect_count_poll(&words[..len], &self.cpu.gpr, sys.count, jal_callee)
                        {
                            let reads = Reads::default();
                            let safe_steps = self.compute_idle_safe_steps(
                                remaining_budget,
                                poll.iter_steps,
                                &reads,
                            );
                            let iters = (safe_steps / poll.iter_steps).min(poll.max_iters);
                            if iters > 0 {
                                let folded = iters * poll.iter_steps;
                                let c_last = sys.count.wrapping_add(
                                    ((iters - 1) * poll.iter_steps + poll.cnt_step) as u32,
                                );
                                if let Some(ra) = poll.jal_link {
                                    self.cpu.gpr[31] = ra;
                                }
                                self.cpu.gpr[poll.cnt_reg] = sext32(u64::from(c_last));
                                if let Some((diff_reg, base_u32)) = poll.sub_diff {
                                    self.cpu.gpr[diff_reg] =
                                        sext32(u64::from(c_last.wrapping_sub(base_u32)));
                                }
                                if let Some((cmp_reg, cmp_val)) = poll.cmp_write {
                                    self.cpu.gpr[cmp_reg] = cmp_val;
                                }
                                self.commit_idle_clocks(folded);
                                return Ok(folded);
                            }
                            return Ok(0);
                        }
                    }
                }
            }
        }

        // 2. Forward-branching pure fixed-point polling loop (and/or balanced `MTC0 STATUS`).
        // Quick pre-screen the closing branch and its delay slot before zeroing stack buffers,
        // rejecting store/non-loop back-branches cheaply.
        let Some(closing_word) = self.read_ram_word_readonly(branch_pc) else {
            return Ok(0);
        };
        if !is_loop_branch_to(closing_word, delay_pc, pc_0) {
            return Ok(0);
        }
        let Some(closing_delay_word) = self.read_ram_word_readonly(delay_pc) else {
            return Ok(0);
        };
        if !is_pure_body_op(closing_delay_word, is_cartridge)
            && !is_mtc0_status(closing_delay_word)
            && !is_ram_store_op(closing_delay_word)
        {
            return Ok(0);
        }
        let mut path = [PathStep::default(); MAX_PATH_STEPS];
        let mut path_len = 0usize;
        let mut reads = Reads::default();
        let init_status = self.system.as_ref().map_or(0, |s| s.status);
        let init_cause = self.system.as_ref().map_or(0, |s| s.cause);
        let mut sim_status = init_status;
        let mut touched_status = false;

        let ok = {
            let mut gpr_buf = [(0usize, 0u64); 32];
            let mut gpr = GprOverlay::new(&self.cpu.gpr, &mut gpr_buf);
            let mut cur = pc_0;
            let mut call_depth = 0usize;
            let mut ret_stack = [0u64; 2];
            let mut closed = false;
            loop {
                if path_len >= MAX_PATH_STEPS
                    || (call_depth == 0 && cur.wrapping_sub(pc_0) > back_bytes)
                {
                    break;
                }
                let Some(word) = self.read_ram_word_readonly(cur) else {
                    break;
                };
                let d_pc = cur.wrapping_add(4);
                let is_closing = call_depth == 0 && cur == branch_pc;
                let branch_dest = if is_closing {
                    if !is_loop_branch_to(word, delay_pc, pc_0) {
                        break;
                    }
                    let rs = ((word >> 21) & 31) as usize;
                    let rt = ((word >> 16) & 31) as usize;
                    if !eval_branch(word, gpr.get(rs), gpr.get(rt)) {
                        break;
                    }
                    Some((pc_0, false))
                } else if is_cartridge && is_jal(word) && call_depth < ret_stack.len() {
                    let link_pc = d_pc.wrapping_add(4);
                    let target = decode_jal_target(word, d_pc);
                    ret_stack[call_depth] = link_pc;
                    call_depth += 1;
                    gpr.set(31, link_pc);
                    Some((target, false))
                } else if call_depth > 0 && is_jr(word) {
                    let rs = ((word >> 21) & 31) as usize;
                    let target = gpr.get(rs);
                    if target != ret_stack[call_depth - 1] {
                        break;
                    }
                    call_depth -= 1;
                    Some((target, false))
                } else if let Some((target, likely)) = decode_internal_branch(word, d_pc) {
                    if call_depth == 0 {
                        let cur_off = cur.wrapping_sub(pc_0);
                        let tgt_off = target.wrapping_sub(pc_0);
                        if tgt_off <= cur_off || tgt_off > back_bytes - 4 {
                            break;
                        }
                    }
                    let rs = ((word >> 21) & 31) as usize;
                    let rt = ((word >> 16) & 31) as usize;
                    let taken = eval_branch(word, gpr.get(rs), gpr.get(rt));
                    if taken {
                        Some((target, false))
                    } else {
                        Some((cur.wrapping_add(8), likely))
                    }
                } else {
                    None
                };

                if let Some((next_cur, annul_delay)) = branch_dest {
                    if annul_delay {
                        path[path_len] = PathStep {
                            word,
                            is_branch: true,
                            post_pc: next_cur,
                            post_next_pc: next_cur.wrapping_add(4),
                            post_delay: false,
                        };
                        path_len += 1;
                    } else {
                        if path_len + 2 > MAX_PATH_STEPS {
                            break;
                        }
                        let Some(d_word) = self.read_ram_word_readonly(d_pc) else {
                            break;
                        };
                        path[path_len] = PathStep {
                            word,
                            is_branch: true,
                            post_pc: d_pc,
                            post_next_pc: next_cur,
                            post_delay: true,
                        };
                        path_len += 1;
                        if !self.dry_exec_pure_or_status(
                            d_word,
                            is_cartridge,
                            &mut gpr,
                            &mut reads,
                            init_status,
                            init_cause,
                            &mut sim_status,
                            &mut touched_status,
                        ) {
                            break;
                        }
                        path[path_len] = PathStep {
                            word: d_word,
                            is_branch: false,
                            post_pc: next_cur,
                            post_next_pc: next_cur.wrapping_add(4),
                            post_delay: false,
                        };
                        path_len += 1;
                    }
                    if is_closing {
                        closed = true;
                        break;
                    }
                    cur = next_cur;
                    continue;
                }
                if !self.dry_exec_pure_or_status(
                    word,
                    is_cartridge,
                    &mut gpr,
                    &mut reads,
                    init_status,
                    init_cause,
                    &mut sim_status,
                    &mut touched_status,
                ) {
                    break;
                }
                path[path_len] = PathStep {
                    word,
                    is_branch: false,
                    post_pc: d_pc,
                    post_next_pc: d_pc.wrapping_add(4),
                    post_delay: false,
                };
                path_len += 1;
                cur = d_pc;
            }
            closed
                && call_depth == 0
                && path_len >= 2
                && gpr.is_unchanged()
                && sim_status == init_status
        };
        if !ok {
            return Ok(0);
        }
        if rsp_active && (reads.sp_pc || touched_status) {
            return Ok(0);
        }
        let need = if rsp_active { 1 } else { path_len as u64 };
        let safe_steps = self.compute_idle_safe_steps(remaining_budget, need, &reads);
        if safe_steps < need {
            return Ok(0);
        }
        let (folded, rsp_fault) = if rsp_active {
            let batch = self.run_quiet_rsp(safe_steps, reads.sp_mem);
            if batch.ticks == 0 && batch.fault.is_none() {
                return Ok(0);
            }
            (batch.ticks, batch.fault)
        } else {
            let iters = safe_steps / (path_len as u64);
            if iters == 0 {
                return Ok(0);
            }
            (iters * (path_len as u64), None)
        };
        self.commit_idle_clocks(folded);
        if rsp_active {
            let at = (folded % path_len as u64) as usize;
            self.run_path_span(&path[..path_len], 0, at);
            if let Some(rf) = rsp_fault {
                let pc = self.cpu.pc;
                self.run_path_span(&path[..path_len], at, at + 1);
                return Err(self.finish_rsp_fault_step(pc, rf));
            }
        }
        Ok(folded)
    }

    #[inline(never)]
    fn compute_idle_safe_steps(&self, remaining_budget: u64, need: u64, reads: &Reads) -> u64 {
        let mut safe_steps = remaining_budget;
        if safe_steps < need {
            return 0;
        }
        if let Some(cart) = &self.cartridge {
            if cart.state.remaining > 0 {
                safe_steps = safe_steps.min(u64::from(cart.state.remaining - 1));
            }
            if cart.flash.busy_steps > 0 {
                safe_steps = safe_steps.min(u64::from(cart.flash.busy_steps - 1));
            }
            if let Some(n) = cart.state.dp_steps_to_irq() {
                safe_steps = safe_steps.min(u64::from(n - 1));
            }
            if cart.audio.state.is_clocking() {
                let ai_hazard = cart.rdp_queue.active
                    && cart
                        .audio
                        .state
                        .dma_dram_range()
                        .is_some_and(|(a, l)| cart.rdp_queue.overlaps(a, l));
                let rem = if reads.ai || ai_hazard {
                    u64::from(cart.audio.state.steps_to_next_sample())
                } else {
                    cart.audio.state.steps_to_fifo_empty()
                };
                if rem <= 1 {
                    return 0;
                }
                safe_steps = safe_steps.min(rem - 1);
            }
            if safe_steps < need {
                return 0;
            }
        }
        if let Some(sys) = &self.system {
            let diff = sys.compare.wrapping_sub(sys.count) as u64;
            let ticks_to_match = if diff == 0 { 1u64 << 32 } else { diff };
            let steps_to_match = if self.cartridge.is_some() {
                ticks_to_match
            } else {
                ticks_to_match * 2 - (self.cpu.steps & 1)
            };
            safe_steps = safe_steps.min(steps_to_match - 1);
            if safe_steps < need {
                return 0;
            }
        }
        if let Some(si) = &self.serial {
            let rem = si.remaining();
            if rem > 0 {
                safe_steps = safe_steps.min((rem - 1) as u64);
                if safe_steps < need {
                    return 0;
                }
            }
        }
        if let Some(v) = &self.video {
            let s = &v.state;
            if s.v_sync != 0 {
                let line_steps = s.line_steps();
                if s.v_current % 2 != 0 || s.v_current > s.v_sync || s.phase >= line_steps {
                    return 0;
                }
                let line_steps_u64 = line_steps as u64;
                let total_lines = (s.v_sync as u64 / 2) + 1;
                let cur_idx = (s.v_current as u64) / 2;
                let lines_to = |tgt: u32| -> u64 {
                    let tgt_idx = (tgt as u64) / 2;
                    if tgt_idx > cur_idx {
                        tgt_idx - cur_idx
                    } else {
                        total_lines - cur_idx + tgt_idx
                    }
                };
                let min_lines = if reads.v_current {
                    Some(1u64)
                } else {
                    let mut m: Option<u64> = None;
                    let mut consider = |d: u64| {
                        m = Some(match m {
                            Some(cur) => cur.min(d),
                            None => d,
                        });
                    };
                    let (intr, frame) = v.event_lines();
                    if let Some(line) = intr {
                        consider(lines_to(line));
                    }
                    if let Some(line) = frame {
                        consider(lines_to(line));
                    }
                    m
                };
                if let Some(d) = min_lines {
                    let steps_to_event =
                        (line_steps_u64 - s.phase as u64) + (d - 1) * line_steps_u64;
                    safe_steps = safe_steps.min(steps_to_event - 1);
                    if safe_steps < need {
                        return 0;
                    }
                }
            }
        }
        safe_steps
    }

    #[inline(never)]
    fn commit_idle_clocks(&mut self, folded: u64) {
        let prev_steps = self.cpu.steps;
        self.cpu.steps = prev_steps.wrapping_add(folded);
        if let Some(sys) = &mut self.system {
            let count_inc = if self.cartridge.is_some() {
                folded
            } else {
                (folded + (prev_steps & 1)) / 2
            };
            sys.count = sys.count.wrapping_add(count_inc as u32);
        }
        if let Some(cart) = &mut self.cartridge {
            if cart.state.remaining > 0 {
                cart.state.remaining -= folded as u32;
            }
            if cart.flash.busy_steps > 0 {
                cart.flash.busy_steps -= folded as u32;
            }
            cart.state.dp_advance(folded as u32);
            if cart.audio.state.is_clocking() {
                let mut dummy_mi = 0u32;
                let irq = cart.audio.advance(folded, &self.ram, &mut dummy_mi);
                debug_assert!(!irq && dummy_mi == 0);
            }
        }
        if let Some(si) = &mut self.serial {
            if si.remaining() > 0 {
                si.advance_idle(folded as u32);
            }
        }
        if let Some(v) = &mut self.video {
            let s = &mut v.state;
            if s.v_sync != 0 {
                let line_steps = s.line_steps() as u64;
                let total_lines = (s.v_sync as u64 / 2) + 1;
                let total_phase = s.phase as u64 + folded;
                if total_phase < line_steps {
                    s.phase = total_phase as u32;
                } else {
                    let lines_crossed = total_phase / line_steps;
                    s.phase = (total_phase % line_steps) as u32;
                    let new_idx =
                        ((s.v_current as u64 / 2) + (lines_crossed % total_lines)) % total_lines;
                    s.v_current = (new_idx * 2) as u32;
                }
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn dry_exec_pure_or_status(
        &self,
        word: u32,
        is_cartridge: bool,
        gpr: &mut GprOverlay<'_>,
        reads: &mut Reads,
        init_status: u32,
        init_cause: u32,
        sim_status: &mut u32,
        touched_status: &mut bool,
    ) -> bool {
        if (word >> 26) == 16 {
            if self.system.is_none() {
                return false;
            }
            let rt = ((word >> 16) & 31) as usize;
            if (word & 0x03E0_FFFF) == (cop0::STATUS << 11) {
                gpr.set(rt, sext32(u64::from(*sim_status)));
                return true;
            }
            if is_mtc0_status(word) {
                let v = gpr.get(rt) as u32;
                if (v & (cop0::KSU | cop0::RE)) != 0 {
                    return false;
                }
                let ns = v & cop0::STATUS_WRITABLE;
                if ((ns ^ init_status) & (cop0::CU1 | cop0::FR)) != 0
                    || ns == cop0::STATUS_RESET
                    || ((ns & (cop0::IE | cop0::EXL | cop0::ERL)) == cop0::IE
                        && (init_cause & ns & 0xFF00) != 0)
                {
                    return false;
                }
                *sim_status = ns;
                *touched_status = true;
                return true;
            }
            return false;
        }
        if is_ram_store_op(word) {
            return self.dry_exec_idempotent_store(word, gpr);
        }
        if !is_pure_body_op(word, is_cartridge) {
            return false;
        }
        self.dry_exec_pure(word, gpr, reads)
    }

    #[inline(never)]
    fn dry_exec_idempotent_store(&self, word: u32, gpr: &GprOverlay<'_>) -> bool {
        let op = word >> 26;
        let rs = ((word >> 21) & 31) as usize;
        let rt = ((word >> 16) & 31) as usize;
        let simm = (word as u16) as i16 as i64 as u64;
        let addr = gpr.get(rs).wrapping_add(simm);
        if addr.wrapping_sub(0xFFFF_FFFF_8000_0000) >= 0x4000_0000 {
            return false;
        }
        let phys = (addr as usize) & 0x1FFF_FFFF;
        let size = match op {
            40 => 1,
            41 => 2,
            43 => 4,
            _ => 8,
        };
        if (phys & (size - 1)) != 0
            || !crate::in_ram(phys, size, self.ram.len())
            || self.rdp_guard_overlaps(phys, size)
            || !self.dirty.is_dirty_data_page(phys >> 12)
        {
            return false;
        }
        let t = gpr.get(rt);
        match op {
            40 => self.ram[phys] == (t as u8),
            41 => self.ram[phys..phys + 2] == (t as u16).to_be_bytes(),
            43 => self.ram[phys..phys + 4] == (t as u32).to_be_bytes(),
            _ => self.ram[phys..phys + 8] == t.to_be_bytes(),
        }
    }

    #[inline(never)]
    fn run_path_span(&mut self, path: &[PathStep], from: usize, to: usize) {
        if from == to {
            return;
        }
        let mut writes = [(0usize, 0u64); 32];
        let count = {
            let mut gpr = GprOverlay::new(&self.cpu.gpr, &mut writes);
            let mut reads = Reads::default();
            for step in &path[from..to] {
                if step.is_branch {
                    if is_jal(step.word) {
                        gpr.set(31, step.post_pc.wrapping_add(4));
                    }
                } else if !is_ram_store_op(step.word) {
                    let ok = self.dry_exec_pure(step.word, &mut gpr, &mut reads);
                    debug_assert!(ok, "verified path step failed");
                }
            }
            gpr.count
        };
        for &(r, v) in &writes[..count] {
            self.cpu.gpr[r] = v;
        }
        let last = path[to - 1];
        self.cpu.pc = last.post_pc;
        self.cpu.next_pc = last.post_next_pc;
        if let Some(sys) = &mut self.system {
            sys.delay = last.post_delay;
        }
    }

    /// Move the CPU from position `from` to position `to` (`from <= to <= len`)
    /// of the verified idle loop at `pc_0` whose instructions are `words`,
    /// applying their register writes. Position `len` is the next iteration's
    /// start. Clocks are the caller's.
    fn run_loop_span(&mut self, pc_0: u64, words: &[u32], from: usize, to: usize) {
        let len = words.len();
        let branch_idx = len - 2;
        let mut writes = [(0usize, 0u64); MAX_LOOP_LEN];
        let count = {
            let mut gpr = GprOverlay::new(&self.cpu.gpr, &mut writes);
            let mut reads = Reads::default();
            for (i, &word) in words.iter().enumerate().take(to).skip(from) {
                if i != branch_idx {
                    let ok = self.dry_exec_pure(word, &mut gpr, &mut reads);
                    debug_assert!(ok, "verified loop instruction failed");
                }
            }
            gpr.count
        };
        for &(r, v) in &writes[..count] {
            self.cpu.gpr[r] = v;
        }
        let at = to % len;
        // Just past the loop branch the delay slot is next and the branch
        // target after it; anywhere else execution is sequential.
        let in_delay = at == len - 1;
        self.cpu.pc = pc_0.wrapping_add(4 * at as u64);
        self.cpu.next_pc = if in_delay {
            pc_0
        } else {
            self.cpu.pc.wrapping_add(4)
        };
        if let Some(sys) = &mut self.system {
            sys.delay = in_delay;
        }
    }

    /// Execute one pre-screened pure instruction against `gpr` without mutating `self`.
    /// Returns `false` if a load faults.
    #[inline(never)]
    fn dry_exec_pure(
        &self,
        word: u32,
        gpr: &mut GprOverlay<'_>,
        reads: &mut Reads,
    ) -> bool {
        let op = word >> 26;
        let rs = ((word >> 21) & 31) as usize;
        let rt = ((word >> 16) & 31) as usize;
        let rd = ((word >> 11) & 31) as usize;
        let sa = (word >> 6) & 31;
        let funct = word & 63;
        let imm = word as u16;
        let simm = imm as i16 as i64 as u64;
        let s = gpr.get(rs);
        let t = gpr.get(rt);

        let (dst, val) = match op {
            0 => {
                let v = match funct {
                    0 => sext32(t << sa),
                    2 => sext32((t as u32 >> sa) as u64),
                    3 => sext32(((t as i64) >> sa) as u64),
                    4 => sext32(t << (s & 31)),
                    6 => sext32((t as u32 >> (s & 31)) as u64),
                    7 => sext32(((t as i64) >> (s & 31)) as u64),
                    16 => self.cpu.hi,
                    18 => self.cpu.lo,
                    20 => t << (s & 63),
                    22 => t >> (s & 63),
                    23 => ((t as i64) >> (s & 63)) as u64,
                    33 => sext32(s.wrapping_add(t)),
                    35 => sext32(s.wrapping_sub(t)),
                    36 => s & t,
                    37 => s | t,
                    38 => s ^ t,
                    39 => !(s | t),
                    42 => ((s as i64) < (t as i64)) as u64,
                    43 => (s < t) as u64,
                    45 => s.wrapping_add(t),
                    47 => s.wrapping_sub(t),
                    56 => t << sa,
                    58 => t >> sa,
                    59 => ((t as i64) >> sa) as u64,
                    60 => t << (sa + 32),
                    62 => t >> (sa + 32),
                    63 => ((t as i64) >> (sa + 32)) as u64,
                    _ => return false,
                };
                (rd, v)
            }
            9 => (rt, sext32(s.wrapping_add(simm))),
            10 => (rt, ((s as i64) < simm as i64) as u64),
            11 => (rt, (s < simm) as u64),
            12 => (rt, s & imm as u64),
            13 => (rt, s | imm as u64),
            14 => (rt, s ^ imm as u64),
            15 => (rt, sext32((imm as u64) << 16)),
            25 => (rt, s.wrapping_add(simm)),
            32 | 33 | 35 | 36 | 37 | 39 | 55 => {
                let addr = s.wrapping_add(simm);
                let size = match op {
                    32 | 36 => 1,
                    33 | 37 => 2,
                    35 | 39 => 4,
                    55 => 8,
                    _ => unreachable!(),
                };
                let Some(phys) = self.translate_readonly(addr, size) else {
                    return false;
                };
                if self.rdp_guard_overlaps(phys as usize, size as usize) {
                    return false;
                }
                let Ok(raw) = self.read_phys(phys, addr, size) else {
                    return false;
                };
                // Direct PIF reads can complete SI; SP_SEMAPHORE and FlashRAM reads mutate latches.
                if (crate::si::PIF_RAM..crate::si::PIF_RAM + 64).contains(&phys)
                    || phys == crate::rsp::SP_SEMAPHORE
                    || ((crate::flashram::BASE..crate::flashram::END).contains(&phys)
                        && self.cartridge.as_ref().is_some_and(|c| c.flash.is_present()))
                {
                    return false;
                }
                match phys {
                    vi::VI_V_CURRENT => reads.v_current = true,
                    crate::rsp::SP_PC => reads.sp_pc = true,
                    p if (crate::rsp::DMEM_BASE..crate::rsp::MEM_END).contains(&p) => {
                        reads.sp_mem = true
                    }
                    p if crate::ai::Audio::decodes(p) => {
                        if (p & !3) != crate::ai::AI_STATUS {
                            reads.ai = true;
                        }
                    }
                    _ => {}
                }
                let v = match op {
                    32 => raw as i8 as i64 as u64,
                    33 => raw as i16 as i64 as u64,
                    35 => sext32(raw),
                    36 | 37 | 39 | 55 => raw,
                    _ => unreachable!(),
                };
                (rt, v)
            }
            16 => {
                // MFC0 rt, STATUS (pre-screened by is_pure_body_op)
                let Some(sys) = &self.system else {
                    return false;
                };
                (rt, sext32(u64::from(sys.status)))
            }
            47 => {
                return self.cartridge.is_some();
            }
            _ => return false,
        };
        gpr.set(dst, val);
        true
    }
}

#[cfg(test)]
mod tests {
    use crate::{cartridge, Pad};

    fn make_cart_rom(entry: u32, words: &[u32]) -> Vec<u8> {
        let mut rom = vec![0u8; 4096 + (1 << 20)];
        rom[0..4].copy_from_slice(&0x8037_1240u32.to_be_bytes());
        rom[8..12].copy_from_slice(&entry.to_be_bytes());
        for (i, &w) in words.iter().enumerate() {
            rom[4096 + i * 4..4096 + i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        rom
    }

    #[test]
    fn idempotent_call_polling_and_ai_status_fold_bit_exact() {
        // Synthetic cartridge program matching a stack-preserving `JAL` polling loop that
        // calls an `osAiGetStatus` leaf callee (`AI_STATUS = 0xA450_000C`) and returns early
        // while `AI_FULL` (bit 31) is set, then exits once the first AI DMA buffer finishes.
        const ENTRY: u32 = 0x8000_0400;
        let lui = |rt: u32, imm: u32| (15 << 26) | (rt << 16) | (imm & 0xFFFF);
        let ori = |rt: u32, rs: u32, imm: u32| (13 << 26) | (rs << 21) | (rt << 16) | (imm & 0xFFFF);
        let addiu = |rt: u32, rs: u32, imm: i32| {
            (9 << 26) | (rs << 21) | (rt << 16) | ((imm as u32) & 0xFFFF)
        };
        let lw = |rt: u32, off: i32, rs: u32| {
            (35 << 26) | (rs << 21) | (rt << 16) | ((off as u32) & 0xFFFF)
        };
        let sw = |rt: u32, off: i32, rs: u32| {
            (43 << 26) | (rs << 21) | (rt << 16) | ((off as u32) & 0xFFFF)
        };
        let bne = |rs: u32, rt: u32, off: i32| {
            (5 << 26) | (rs << 21) | (rt << 16) | ((off as u32) & 0xFFFF)
        };
        let bltz = |rs: u32, off: i32| (1 << 26) | (rs << 21) | ((off as u32) & 0xFFFF);
        let jal = |addr: u32| (3 << 26) | ((addr >> 2) & 0x03FF_FFFF);
        let jr = |rs: u32| (rs << 21) | 8;

        let mut c: Vec<u32> = Vec::new();
        // Configure VI so a full frame completes.
        c.extend_from_slice(&[
            lui(8, 0xA440),
            ori(9, 0, 0x302),
            sw(9, 0x00, 8),
            lui(9, 0x0010),
            sw(9, 0x04, 8),
            ori(9, 0, 160),
            sw(9, 0x08, 8),
            ori(9, 0, 256),
            sw(9, 0x0C, 8),
            ori(9, 0, 1791),
            sw(9, 0x1C, 8),
            ori(9, 0, 259),
            sw(9, 0x18, 8),
            // Set up SP = 0x8001_0000 and flag *(0x8001_0100) = 1
            lui(29, 0x8001),
            ori(16, 0, 1),
            sw(16, 0x0100, 29),
            // Start 2 AI DMA buffers (AI_FULL = bit 31 set until buffer 0 completes!)
            lui(10, 0xA450),
            ori(11, 0, 1),
            sw(11, 0x08, 10), // AI_CONTROL = 1
            ori(11, 0, 127),
            sw(11, 0x10, 10), // AI_DACRATE = 127 (128 steps/sample)
            ori(11, 0, 15),
            sw(11, 0x14, 10), // AI_BITRATE = 15
            lui(11, 0x0002),
            sw(11, 0x00, 10), // AI_DRAM_ADDR = 0x0002_0000
            ori(11, 0, 128),
            sw(11, 0x04, 10), // AI_LEN = 128 (32 samples * 128 = 4096 steps)
            sw(11, 0x04, 10), // Second buffer -> AI_STATUS bit 31 (FULL) = 1!
        ]);
        let loop_pc = ENTRY + (c.len() as u32) * 4;
        let jal_idx = c.len();
        c.push(0); // patched: jal poll_fn
        c.push(0); // nop
        c.push(lw(2, 0x0100, 29)); // lw v0, 0x100(sp)
        let bne_off = -(((c.len() as u32 * 4 + ENTRY) - loop_pc) as i32 / 4) - 1;
        c.push(bne(2, 0, bne_off));
        c.push(0); // nop
        // After loop exits (AI_FULL cleared -> poll_fn clears flag), spin until VI frame end.
        c.push(0x1000_FFFF);
        c.push(0);

        // poll_fn: save ra/s0, call get_ai_status, if < 0 return early, else clear flag & return.
        let poll_pc = ENTRY + (c.len() as u32) * 4;
        c[jal_idx] = jal(poll_pc);
        c.push(addiu(29, 29, -16));
        c.push(sw(31, 12, 29));
        let jal_ai_idx = c.len();
        c.push(0); // patched: jal get_ai_status
        c.push(sw(16, 8, 29));
        let bltz_idx = c.len();
        c.push(0); // patched: bltz v0, epilogue
        c.push(0);
        // Non-full path: clear flag *(sp + 16 + 0x100) = 0
        c.push(sw(0, 0x0110, 29));
        let epilogue_idx = c.len();
        c[bltz_idx] = bltz(2, (epilogue_idx - bltz_idx - 1) as i32);
        c.push(lw(31, 12, 29));
        c.push(lw(16, 8, 29));
        c.push(jr(31));
        c.push(addiu(29, 29, 16));

        // get_ai_status leaf callee
        let ai_pc = ENTRY + (c.len() as u32) * 4;
        c[jal_ai_idx] = jal(ai_pc);
        c.push(lui(2, 0xA450));
        c.push(ori(2, 2, 0x000C));
        c.push(jr(31));
        c.push(lw(2, 0, 2));

        let rom = make_cart_rom(ENTRY, &c);
        let mut fast = cartridge::load(&rom, 4).expect("load fast");
        let mut slow = cartridge::load(&rom, 4).expect("load slow");
        let pad = Pad::default();
        for _ in 0..2 {
            let sf = fast.step_frame_fast(pad, 2_000_000).expect("fast step");
            let ss = slow.step_frame(pad, 2_000_000).expect("slow step");
            assert_eq!(sf, ss);
            assert_eq!(fast.digest(), slow.digest());
            assert_eq!(fast.sync_digest(), slow.sync_digest());
        }
        assert!(
            fast.frame_profile().stat(1) > 1000,
            "expected AI_STATUS call-polling loop to fold idle steps"
        );
    }
}
