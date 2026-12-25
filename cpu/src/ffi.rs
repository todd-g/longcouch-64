//! C ABI for Wasm (and native) hosts. Handles are boxed pointers owned by the caller.
//! Build: `cargo build --release --target wasm32-unknown-unknown`.

use crate::{arith, pattern, program, timer, Machine, Pad, Snapshot};

/// The synthetic demo machine. Free with `oc_free`.
#[no_mangle]
pub extern "C" fn oc_new_demo() -> *mut Machine {
    Box::into_raw(Box::new(program::machine()))
}

/// The multiply/divide diagnostic machine (`arith.rs`). Free with `oc_free`.
/// Takes the same pad words and frame calls as the demo.
#[no_mangle]
pub extern "C" fn oc_new_arith() -> *mut Machine {
    Box::into_raw(Box::new(arith::machine()))
}

/// The system-control diagnostic (`timer.rs`): COP0 timer interrupts,
/// SYSCALL and overflow exceptions. Takes the same pad words and frame calls,
/// and writes version 3 checkpoints of `oc_machine_checkpoint_size` bytes.
#[no_mangle]
pub extern "C" fn oc_new_timer() -> *mut Machine {
    Box::into_raw(Box::new(timer::machine()))
}

/// The video diagnostic (`pattern.rs`): guest code draws into RAM and the
/// MI/VI scan it out. Takes the same pad words; each `oc_step_frame` runs to
/// the next scanout (pass a budget of at least `pattern::BUDGET`, 40000).
/// Writes version 4 checkpoints of `oc_machine_checkpoint_size` bytes.
#[no_mangle]
pub extern "C" fn oc_new_video() -> *mut Machine {
    Box::into_raw(Box::new(pattern::machine()))
}

/// Width of the last scanned picture, or 0 if there is none.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_video_width(m: *const Machine) -> u32 {
    unsafe { &*m }.picture().map_or(0, |p| p.width)
}

/// Height of the last scanned picture, or 0 if there is none.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_video_height(m: *const Machine) -> u32 {
    unsafe { &*m }.picture().map_or(0, |p| p.height)
}

/// The last scanned picture, `width * height * 4` RGBA bytes, or null. Valid
/// until the next call that steps or restores this machine; copy it out.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_video_picture(m: *const Machine) -> *const u8 {
    unsafe { &*m }
        .picture()
        .map_or(std::ptr::null(), |p| p.rgba.as_ptr())
}

/// FNV-1a 64 of the last picture (width, height, RGBA), or 0 if there is none.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_video_picture_hash(m: *const Machine) -> u64 {
    unsafe { &*m }.picture().map_or(0, |p| p.hash())
}

/// Completed scanouts, or `u32::MAX` for a machine without video.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_video_fields(m: *const Machine) -> u32 {
    unsafe { &*m }.vi().map_or(u32::MAX, |v| v.fields)
}

/// Host readback of a modeled MI, VI or SI register by physical address
/// (e.g. 0x04400010 for V_CURRENT), or `u64::MAX`.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_device_peek(m: *const Machine, phys: u32) -> u64 {
    unsafe { &*m }.device_peek(phys).map_or(u64::MAX, u64::from)
}

/// Why a halted video machine stopped on a feature it does not model:
/// `kind << 32 | physical address` with kind 1 read, 2 write, 3 value,
/// 4 scanout; 0 otherwise.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_unsupported(m: *const Machine) -> u64 {
    unsafe { &*m }.unsupported().map_or(0, |u| {
        let (kind, addr) = u.code();
        (kind as u64) << 32 | addr as u64
    })
}

/// A COP0 register (9 Count, 11 Compare, 12 Status, 13 Cause, 14 EPC,
/// 30 ErrorEPC; 32-bit ones zero-extended), or `u64::MAX` for a machine
/// without system control or another register number.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_cop0(m: *const Machine, reg: u32) -> u64 {
    let m = unsafe { &*m };
    m.cop0().and_then(|c| c.read(reg)).unwrap_or(u64::MAX)
}

/// Snapshot and checkpoint layout version demo and arith machines write
/// (system machines write version 3, video machines version 4, controller machines version 5,
/// float machines version 6 and full RDRAM machines version 7).
#[no_mangle]
pub extern "C" fn oc_snapshot_format() -> u32 {
    crate::SNAPSHOT_FORMAT
}

/// # Safety
/// `m` must come from a machine constructor (`oc_new_*` or `oc_load_elf*`) and not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn oc_free(m: *mut Machine) {
    if !m.is_null() {
        drop(unsafe { Box::from_raw(m) });
    }
}

/// Runs one frame with a pad word (`buttons << 16 | x << 8 | y`). Returns
/// instructions retired, or -1 on any fault (the machine stays halted until restored).
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_step_frame(m: *mut Machine, pad: u32, budget: u32) -> i64 {
    let m = unsafe { &mut *m };
    let pad = Pad {
        buttons: (pad >> 16) as u16,
        x: (pad >> 8) as u8 as i8,
        y: pad as u8 as i8,
    };
    m.step_frame(pad, budget as u64).map_or(-1, |n| n as i64)
}

/// Like `oc_step_frame`, using the exact idle-loop fast path when safe.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_step_frame_fast(m: *mut Machine, pad: u32, budget: u32) -> i64 {
    let m = unsafe { &mut *m };
    let pad = Pad {
        buttons: (pad >> 16) as u16,
        x: (pad >> 8) as u8 as i8,
        y: pad as u8 as i8,
    };
    m.step_frame_fast(pad, budget as u64)
        .map_or(-1, |n| n as i64)
}

/// Latch a pad word without running (for single-stepping into a frame).
/// Ignored while halted, like `oc_step_frame`.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_latch(m: *mut Machine, pad: u32) {
    let m = unsafe { &mut *m };
    if m.fault().is_none() {
        m.latch(Pad {
            buttons: (pad >> 16) as u16,
            x: (pad >> 8) as u8 as i8,
            y: pad as u8 as i8,
        });
    }
}

/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_digest(m: *const Machine) -> u64 {
    unsafe { &*m }.digest()
}

/// Fast dirty-page-cached 64-bit sync checksum (bit-exact across architectures & rollbacks).
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_sync_digest(m: *const Machine) -> u64 {
    unsafe { &*m }.sync_digest()
}

/// RAM doubleword at an aligned KSEG0/KSEG1 address, or 0 if unmapped.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_peek64(m: *const Machine, addr: u32) -> u64 {
    unsafe { &*m }.peek64(addr).unwrap_or(0)
}

/// RAM word at a KSEG0/KSEG1 address, or 0 if unmapped.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_peek(m: *const Machine, addr: u32) -> u32 {
    unsafe { &*m }.peek(addr).unwrap_or(0)
}

/// Free with `oc_snapshot_free`.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_snapshot(m: *const Machine) -> *mut Snapshot {
    Box::into_raw(Box::new(unsafe { &*m }.snapshot()))
}

/// 0 on success, 1 if the format, RAM size or program differs.
/// # Safety
/// Both must be live handles.
#[no_mangle]
pub unsafe extern "C" fn oc_restore(m: *mut Machine, s: *const Snapshot) -> i32 {
    unsafe { &mut *m }.restore(unsafe { &*s }).map_or(1, |_| 0)
}

/// # Safety
/// `s` must come from `oc_snapshot` and not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn oc_snapshot_free(s: *mut Snapshot) {
    if !s.is_null() {
        drop(unsafe { Box::from_raw(s) });
    }
}

/// Single diagnostic instruction. Does not latch a new pad. Returns 0 on success.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_step(m: *mut Machine) -> i32 {
    unsafe { &mut *m }.step().map_or(1, |_| 0)
}

/// Bytes in a version 2 checkpoint, which demo and arith machines write.
#[no_mangle]
pub extern "C" fn oc_checkpoint_size() -> usize {
    crate::CHECKPOINT_SIZE
}

/// Exact bytes required for this machine's checkpoints. With full RDRAM
/// use the sized transfer functions below.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_machine_checkpoint_size(m: *const Machine) -> usize {
    unsafe { &*m }.checkpoint_size()
}

/// Capacity of an `oc_checkpoint_alloc` buffer (versions 1–6).
#[no_mangle]
pub extern "C" fn oc_checkpoint_capacity() -> usize {
    crate::CHECKPOINT_CAPACITY
}

/// Caller-owned transfer buffer of `oc_checkpoint_capacity` bytes, large
/// enough for default machines. Free with `oc_checkpoint_free`.
#[no_mangle]
pub extern "C" fn oc_checkpoint_alloc() -> *mut u8 {
    oc_checkpoint_alloc_sized(crate::CHECKPOINT_CAPACITY)
}

/// # Safety
/// A non-null `ptr` must be a live allocation from `oc_checkpoint_alloc`.
/// It may not be used after this call.
#[no_mangle]
pub unsafe extern "C" fn oc_checkpoint_free(ptr: *mut u8) {
    unsafe { oc_checkpoint_free_sized(ptr, crate::CHECKPOINT_CAPACITY) }
}

/// Allocate a transfer buffer for a checkpoint, ELF, or cartridge ROM (up to 64 MiB).
/// Returns null for zero bytes or more than the maximum supported buffer size.
#[no_mangle]
pub extern "C" fn oc_checkpoint_alloc_sized(len: usize) -> *mut u8 {
    let max_len = crate::cartridge::MAX_ROM.max(crate::checkpoint::CART_EXPANDED_SIZE);
    if len == 0 || len > max_len {
        return std::ptr::null_mut();
    }
    Box::into_raw(vec![0u8; len].into_boxed_slice()).cast()
}

/// # Safety
/// A non-null `ptr` must be a live allocation from `oc_checkpoint_alloc_sized`
/// with exactly the original `len`. It may not be used after this call.
#[no_mangle]
pub unsafe extern "C" fn oc_checkpoint_free_sized(ptr: *mut u8, len: usize) {
    if !ptr.is_null() {
        let slice = std::ptr::slice_from_raw_parts_mut(ptr, len);
        drop(unsafe { Box::from_raw(slice) });
    }
}

/// Write a version 2–6 checkpoint. Returns 0 on success. Full RDRAM machines
/// return 1 without accessing the legacy buffer.
/// # Safety
/// `m` and `ptr` must be separate live machine and legacy checkpoint buffer handles.
/// The caller must have exclusive access to the buffer.
#[no_mangle]
pub unsafe extern "C" fn oc_write_checkpoint(m: *const Machine, ptr: *mut u8) -> i32 {
    if m.is_null() || ptr.is_null() {
        return 1;
    }
    let len = unsafe { &*m }.checkpoint_size();
    if len > crate::CHECKPOINT_CAPACITY {
        return 1;
    }
    unsafe { oc_write_checkpoint_sized(m, ptr, len) }
}

/// Write a checkpoint with an explicit byte count. Reject a mismatched
/// length before accessing the buffer.
/// # Safety
/// `m` must be live and `ptr` exclusively writable for `len` bytes outside `m`.
#[no_mangle]
pub unsafe extern "C" fn oc_write_checkpoint_sized(
    m: *const Machine,
    ptr: *mut u8,
    len: usize,
) -> i32 {
    if m.is_null() || ptr.is_null() {
        return 1;
    }
    let m = unsafe { &*m };
    if len != m.checkpoint_size() {
        return 1;
    }
    let bytes = unsafe { std::slice::from_raw_parts_mut(ptr, len) };
    m.write_checkpoint(bytes).map_or(1, |_| 0)
}

/// Returns 0 on success, 1 on rejection. Pass the actual received length:
/// a version 2 checkpoint (`oc_checkpoint_size`), a version 1 one, which is
/// 16 bytes shorter, a version 3 one for a system machine, or a version 4
/// one for video, version 5 for SI, version 6 for SI plus FP32.
/// # Safety
/// `m` must be a live machine with exclusive access. For a compatible version
/// 1–6 length, `ptr` must point to `len` readable bytes outside the machine.
#[no_mangle]
pub unsafe extern "C" fn oc_restore_checkpoint(m: *mut Machine, ptr: *const u8, len: usize) -> i32 {
    if len > crate::CHECKPOINT_CAPACITY {
        return 1;
    }
    unsafe { oc_restore_checkpoint_sized(m, ptr, len) }
}

/// Restore any supported version from an explicitly sized buffer.
/// # Safety
/// `m` must be live with exclusive access. For a compatible length, `ptr`
/// must point to `len` readable bytes outside the machine.
#[no_mangle]
pub unsafe extern "C" fn oc_restore_checkpoint_sized(
    m: *mut Machine,
    ptr: *const u8,
    len: usize,
) -> i32 {
    if m.is_null() || ptr.is_null() {
        return 1;
    }
    let m = unsafe { &mut *m };
    let size = m.checkpoint_size();
    if len != size && !(size == crate::CHECKPOINT_SIZE && len == crate::CHECKPOINT_SIZE_V1) {
        return 1;
    }
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
    m.restore_checkpoint(bytes).map_or(1, |_| 0)
}

/// SI, video and single-precision multiply diagnostic.
#[no_mangle]
pub extern "C" fn oc_new_float() -> *mut Machine {
    Box::into_raw(Box::new(crate::joypad::float_machine()))
}

/// Original four-controller SI and video diagnostic.
#[no_mangle]
pub extern "C" fn oc_new_controller() -> *mut Machine {
    Box::into_raw(Box::new(crate::joypad::machine()))
}

/// Stage four independent pad words. Return zero on success.
/// # Safety
/// The caller must own a live, exclusive machine handle.
#[no_mangle]
pub unsafe extern "C" fn oc_latch_four(m: *mut Machine, a: u32, b: u32, c: u32, d: u32) -> i32 {
    let pads = [a, b, c, d].map(|word| Pad {
        buttons: (word >> 16) as u16,
        x: (word >> 8) as i8,
        y: word as i8,
    });
    i32::from(!unsafe { &mut *m }.latch_four(pads))
}

/// Configure which controller ports (bits 0..=3) have a Rumble Pak attached.
/// Clearing a port's bit also clears its active motor state.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_set_rumble_pak_mask(m: *mut Machine, mask: u32) {
    if !m.is_null() {
        unsafe { &mut *m }.set_rumble_pak_mask((mask & 0x0F) as u8);
    }
}

/// 4-bit bitmask of controller ports whose Rumble Pak motor is currently spinning.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rumble_state(m: *const Machine) -> u32 {
    if m.is_null() {
        return 0;
    }
    u32::from(unsafe { &*m }.rumble_state())
}

/// Why the machine is halted: field 0 kind, 1 program counter, 2 detail,
/// 3 RSP fault (see `Machine::fault_words`). Zero for other fields.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_fault(m: *const Machine, field: u32) -> u64 {
    unsafe { &*m }
        .fault_words()
        .get(field as usize)
        .copied()
        .unwrap_or(0)
}

/// RAM capacity in bytes, including any expansion.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_ram_bytes(m: *const Machine) -> usize {
    unsafe { &*m }.ram_bytes()
}

/// Read-only base pointer to guest RDRAM in Wasm linear memory.
/// Valid until the machine is freed. Hosts must never write through it.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_ram_ptr(m: *const Machine) -> *const u8 {
    unsafe { &*m }.ram_ptr()
}

/// Pointer to interleaved 16-bit signed stereo PCM emitted during the last frame
/// (`2 * oc_audio_frames(m)` i16 samples), or null when silent. Valid until the
/// next step or restore; copy it out.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_audio_ptr(m: *const Machine) -> *const i16 {
    let pcm = unsafe { &*m }.audio_pcm();
    if pcm.is_empty() {
        std::ptr::null()
    } else {
        pcm.as_ptr()
    }
}

/// Number of interleaved stereo audio frames buffered from the last frame.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_audio_frames(m: *const Machine) -> usize {
    unsafe { &*m }.audio_pcm().len() / 2
}

/// Sample rate in Hz of buffered audio PCM, or 0 if AI DAC rate is unconfigured.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_audio_rate(m: *const Machine) -> u32 {
    unsafe { &*m }.audio_rate()
}

/// Load a freestanding static MIPS ELF with 4 or 8 MiB of RDRAM.
/// Returns null on unsupported capacity or invalid input.
/// # Safety
/// `ptr` must point to `len` readable bytes for the duration of this call.
/// For large inputs allocate with `oc_checkpoint_alloc_sized(len)`.
#[no_mangle]
pub unsafe extern "C" fn oc_load_elf_ram(ptr: *const u8, len: usize, ram_mib: u32) -> *mut Machine {
    if ptr.is_null() || len > crate::checkpoint::EXPANDED_CHECKPOINT_SIZE {
        return std::ptr::null_mut();
    }
    crate::elf::load_ram(unsafe { std::slice::from_raw_parts(ptr, len) }, ram_mib)
        .map_or(std::ptr::null_mut(), |m| Box::into_raw(Box::new(m)))
}

/// Load a freestanding static MIPS ELF from the existing host transfer buffer.
/// Returns null on malformed, oversized or unsupported input.
/// # Safety
/// `ptr` must point to `len` readable bytes for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn oc_load_elf(ptr: *const u8, len: usize) -> *mut Machine {
    if ptr.is_null() || len > crate::CHECKPOINT_CAPACITY {
        return std::ptr::null_mut();
    }
    crate::elf::load(unsafe { std::slice::from_raw_parts(ptr, len) })
        .map_or(std::ptr::null_mut(), |m| Box::into_raw(Box::new(m)))
}

/// # Safety
/// Machine must be live. Previous must be null or a live save from oc_save_pages
/// on this thread. Neither handle is consumed.
#[no_mangle]
pub unsafe extern "C" fn oc_save_pages(
    m: *const Machine,
    previous: *const crate::PageSnapshot,
) -> *mut crate::PageSnapshot {
    let save = unsafe { (&*m).save_pages(previous.as_ref()) };
    Box::into_raw(Box::new(save))
}

/// # Safety
/// Both handles must be live on this thread, with exclusive access to the machine.
#[no_mangle]
pub unsafe extern "C" fn oc_restore_pages(m: *mut Machine, s: *const crate::PageSnapshot) -> i32 {
    unsafe { (&mut *m).restore_pages(&*s) }.map_or(1, |_| 0)
}

/// # Safety
/// A non-null handle must be from oc_save_pages on this thread and never used again.
#[no_mangle]
pub unsafe extern "C" fn oc_free_pages(s: *mut crate::PageSnapshot) {
    if !s.is_null() {
        drop(unsafe { Box::from_raw(s) });
    }
}

/// # Safety
/// The save must be a live page snapshot on this thread. It may be freed
/// immediately after this call. Release the result with oc_digest_end.
#[no_mangle]
pub unsafe extern "C" fn oc_digest_begin(s: *const crate::PageSnapshot) -> *mut crate::PageDigest {
    Box::into_raw(Box::new(unsafe { &*s }.begin_digest()))
}

/// Returns 1 when the full digest is available, 0 if more pages remain.
/// # Safety
/// The cursor must be live and exclusively owned on this thread.
#[no_mangle]
pub unsafe extern "C" fn oc_digest_advance(d: *mut crate::PageDigest, pages: usize) -> i32 {
    i32::from(unsafe { &mut *d }.advance(pages).is_some())
}

/// # Safety
/// The cursor must be live and exclusively owned on this thread.
/// Check that oc_digest_advance returned 1 first. Returns 0 if incomplete.
#[no_mangle]
pub unsafe extern "C" fn oc_digest_value(d: *mut crate::PageDigest) -> u64 {
    unsafe { &mut *d }.advance(0).unwrap_or(0)
}

/// # Safety
/// A non-null cursor must be from oc_digest_begin on this thread. Do not reuse.
#[no_mangle]
pub unsafe extern "C" fn oc_digest_end(d: *mut crate::PageDigest) {
    if !d.is_null() {
        drop(unsafe { Box::from_raw(d) });
    }
}

/// Load a big-endian cartridge at its post-IPL3 entry point.
/// # Safety
/// The buffer must be readable for len bytes. No guest pointers escape.
#[no_mangle]
pub unsafe extern "C" fn oc_load_cart(ptr: *const u8, len: usize, ram_mib: u32) -> *mut Machine {
    if ptr.is_null() || len > crate::cartridge::MAX_ROM {
        return std::ptr::null_mut();
    }
    crate::cartridge::load(unsafe { std::slice::from_raw_parts(ptr, len) }, ram_mib)
        .map_or(std::ptr::null_mut(), |m| Box::into_raw(Box::new(m)))
}

/// Enable or disable native nanosecond wall-clock subsystem profiling (no-op on wasm32).
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_set_profiling(m: *mut Machine, enabled: u32) {
    unsafe { &mut *m }.set_profiling(enabled != 0);
}

/// Read one per-frame subsystem profile metric from the last completed frame:
/// 0 cpu_steps, 1 idle_steps, 2 rsp_steps, 3 rdp_lists, 4 rdp_cmds,
/// 5 sp_dmas, 6 pi_dmas, 7 vi_scans, 8 total_ns, 9 cpu_ns, 10 rsp_ns, 11 rdp_ns, 12 vi_ns.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_profile_stat(m: *const Machine, metric: u32) -> u64 {
    unsafe { &*m }.frame_profile().stat(metric)
}

// ---------------------------------------------------------------------------
// Parallel scanline-band software RDP (Host yielding stepper + Worker engine)
// ---------------------------------------------------------------------------

/// Tracked host write. Returns 1 on success and 0 for an invalid range or width.
/// # Safety
/// `m` must be a live, exclusively owned machine between frames.
#[no_mangle]
pub unsafe extern "C" fn oc_patch_ram(m: *mut Machine, address: u32, width: u32, value: u32) -> u32 {
    unsafe { &mut *m }.patch_ram(address as usize, width as usize, value as u16) as u32
}

/// Writable base pointer to guest RDRAM in Wasm linear memory, for merging
/// completed parallel RDP scanline strips back into RDRAM at sync barriers.
/// # Safety
/// `m` must be a live handle with exclusive access.
#[no_mangle]
pub unsafe extern "C" fn oc_ram_ptr_mut(m: *mut Machine) -> *mut u8 {
    unsafe { &mut *m }.ram_ptr_mut()
}

/// Enable or disable host-side deferred RDP batching. Returns 1 on cartridge machines, 0 otherwise.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rdp_parallel_enable(m: *mut Machine, enabled: u32) -> i32 {
    i32::from(unsafe { &mut *m }.rdp_parallel_enable(enabled != 0))
}

/// Enable or disable deterministic WebGL2 GPU-assisted RDP batching.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rdp_gpu_enable(m: *mut Machine, enabled: u32) -> i32 {
    i32::from(unsafe { &mut *m }.rdp_gpu_enable(enabled != 0))
}

/// Deterministically materialize all retained closed GPU shadows into RDRAM (used before
/// portable checkpoint export so exporter and late-joining peers share canonical RDRAM).
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rdp_materialize_shadows(m: *mut Machine) {
    unsafe { &mut *m }.rdp_materialize_shadows();
}

/// Mark GPU worker TMEM stale so the next batch sends full 4 KiB TMEM without discarding
/// retained GPU shadow state (used when resuming GPU submission mid-rollback).
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rdp_reset_worker_tmem(m: *mut Machine) {
    unsafe { &mut *m }.rdp_reset_worker_tmem();
}

/// Replay the currently queued unpushed GPU batch synchronously on Host software RDP
/// into RDRAM (used when `oc_rdp_batch_meta(m, 6) != 0`). Returns 0 on success, -1 on error.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rdp_replay_on_host(m: *mut Machine) -> i32 {
    if unsafe { &mut *m }.rdp_replay_on_host() { 0 } else { -1 }
}

/// Skip VI software RGBA scanout during frame ticks when `skip != 0` (100% bit-exact with
/// emulation state; used for rollback replay frames and GPU-FBO presentation).
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_set_skip_vi(m: *mut Machine, skip: u32) {
    unsafe { &mut *m }.set_skip_vi(skip != 0);
}

/// Immediately run VI software RGBA scanout from current RDRAM into the picture buffer.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_vi_scan_now(m: *mut Machine) {
    unsafe { &mut *m }.vi_scan_now();
}

/// Read VI register metadata (`0=origin, 1=width, 2=ctrl, 3=h_video, 4=v_video, 5=x_scale, 6=y_scale`).
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_vi_meta(m: *const Machine, field: u32) -> u32 {
    unsafe { &*m }.vi_meta(field)
}

/// Poll one GPU color target base invalidated by host CPU/DMA RDRAM writes (`0xFFFF_FFFF` when empty).
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rdp_gpu_poll_invalidated(m: *mut Machine) -> u32 {
    unsafe { &mut *m }.rdp_gpu_poll_invalidated()
}

/// Begin a yielding parallel-RDP frame (`fold_idle != 0` matches `oc_step_frame_fast`).
/// Returns 0 on success, -1 if halted.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rdp_begin_frame(
    m: *mut Machine,
    pad: u32,
    budget: u32,
    fold_idle: u32,
) -> i32 {
    let pad = Pad {
        buttons: (pad >> 16) as u16,
        x: (pad >> 8) as u8 as i8,
        y: pad as u8 as i8,
    };
    if unsafe { &mut *m }.rdp_begin_frame(pad, budget as u64, fold_idle != 0) {
        0
    } else {
        -1
    }
}

/// Advance the active yielding frame:
/// `0` = frame done, `1` = push staged chunk to workers, `2` = sync barrier, `-1` = fault.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rdp_step_chunk(m: *mut Machine) -> i32 {
    unsafe { &mut *m }.rdp_step_chunk()
}

/// Retired instructions from the last frame finished by `oc_rdp_step_chunk`.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rdp_frame_steps(m: *const Machine) -> i64 {
    unsafe { &*m }.rdp_frame_steps() as i64
}

/// Pointer to staged packet bytes queued for parallel RDP workers.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rdp_queue_ptr(m: *const Machine) -> *const u8 {
    unsafe { &*m }.rdp_queue_ptr()
}

/// Byte length of staged packets queued for parallel RDP workers.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rdp_queue_len(m: *const Machine) -> u32 {
    unsafe { &*m }.rdp_queue_len() as u32
}

/// Clear staged packets after copying them into the shared command buffer.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rdp_queue_clear(m: *mut Machine) {
    unsafe { &mut *m }.rdp_queue_clear();
}

/// Read active batch metadata (`0=c_base, 1=z_base, 2=has_z, 3=fb_w, 4=batch_rows, 5=need_init_fb`).
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rdp_batch_meta(m: *const Machine, field: u32) -> u32 {
    unsafe { &*m }.rdp_batch_meta(field)
}

/// Writable temporary buffer in Host Wasm linear memory for copying hidden bits in/out.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rdp_hidden_tmp_ptr(m: *mut Machine, min_bytes: u32) -> *mut u8 {
    unsafe { &mut *m }.rdp_hidden_tmp_ptr(min_bytes as usize)
}

/// Non-zero if all `count` unpacked hidden bytes starting at `base_word` are sparse default `3`s.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rdp_hidden_is_default(
    m: *const Machine,
    base_word: u32,
    count: u32,
) -> u32 {
    u32::from(unsafe { &*m }.rdp_hidden_is_default(base_word as usize, count as usize))
}

/// Non-zero if `[byte_base, byte_base + byte_len)` in Host RDRAM is a uniform repeated 4-byte word.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rdp_ram_is_uniform_u32(
    m: *const Machine,
    byte_base: u32,
    byte_len: u32,
) -> u32 {
    u32::from(unsafe { &*m }.rdp_ram_is_uniform_u32(byte_base as usize, byte_len as usize))
}

/// Copy `count` unpacked hidden bytes starting at 16-bit RDRAM word `base_word` into `hidden_tmp`.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rdp_copy_hidden_out(m: *mut Machine, base_word: u32, count: u32) {
    unsafe { &mut *m }.rdp_copy_hidden_out(base_word as usize, count as usize);
}

/// Copy `count` unpacked hidden bytes from `hidden_tmp[..count]` into Host hidden bits at `base_word`.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rdp_copy_hidden_in(m: *mut Machine, base_word: u32, count: u32) {
    unsafe { &mut *m }.rdp_copy_hidden_in(base_word as usize, count as usize);
}

/// Finish a sync barrier after merging dirty strips back into Host RDRAM/hidden.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rdp_sync_done(
    m: *mut Machine,
    c_lo: u32,
    c_hi: u32,
    z_lo: u32,
    z_hi: u32,
) {
    unsafe { &mut *m }.rdp_sync_done(c_lo as usize, c_hi as usize, z_lo as usize, z_hi as usize);
}

/// Create a standalone scanline-band RDP worker (`index` in `0..workers`). Free with `oc_rdp_worker_free`.
#[no_mangle]
pub extern "C" fn oc_rdp_worker_new(
    ram_bytes: u32,
    workers: u32,
    index: u32,
) -> *mut crate::rdp::RdpWorker {
    if ram_bytes == 0 || ram_bytes as usize > crate::EXPANDED_RDRAM_SIZE || workers == 0 {
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new(crate::rdp::RdpWorker::new(
        ram_bytes as usize,
        workers,
        index,
    )))
}

/// # Safety
/// `w` must come from `oc_rdp_worker_new` and not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn oc_rdp_worker_free(w: *mut crate::rdp::RdpWorker) {
    if !w.is_null() {
        drop(unsafe { Box::from_raw(w) });
    }
}

/// Writable pointer to this worker's private RDRAM mirror.
/// # Safety
/// `w` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rdp_worker_ram_ptr(w: *mut crate::rdp::RdpWorker) -> *mut u8 {
    unsafe { &mut *w }.ram_ptr_mut()
}

/// Writable pointer to this worker's packet staging buffer (grown to at least `min_bytes`).
/// # Safety
/// `w` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rdp_worker_cmd_buf(
    w: *mut crate::rdp::RdpWorker,
    min_bytes: u32,
) -> *mut u8 {
    unsafe { &mut *w }.cmd_buf_ptr_mut(min_bytes as usize)
}

/// Writable pointer to this worker's hidden-bit transfer buffer (grown to at least `min_bytes`).
/// # Safety
/// `w` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rdp_worker_hidden_buf(
    w: *mut crate::rdp::RdpWorker,
    min_bytes: u32,
) -> *mut u8 {
    unsafe { &mut *w }.hidden_buf_ptr_mut(min_bytes as usize)
}

/// Load `count` unpacked hidden bytes from `hidden_buf[..count]` into worker `rdp.hidden` at `base_word`.
/// # Safety
/// `w` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rdp_worker_load_hidden(
    w: *mut crate::rdp::RdpWorker,
    base_word: u32,
    count: u32,
) {
    unsafe { &mut *w }.load_hidden_from_buf(base_word as usize, count as usize);
}

/// Reset `count` unpacked hidden bytes in worker `rdp.hidden` starting at `base_word` to default `3`.
/// # Safety
/// `w` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rdp_worker_clear_hidden(
    w: *mut crate::rdp::RdpWorker,
    base_word: u32,
    count: u32,
) {
    unsafe { &mut *w }.clear_hidden_range(base_word as usize, count as usize);
}

/// Fill `[byte_base, byte_base + byte_len)` in worker RDRAM with repeated little-endian `fill_u32`.
/// # Safety
/// `w` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rdp_worker_fill_ram(
    w: *mut crate::rdp::RdpWorker,
    byte_base: u32,
    byte_len: u32,
    fill_u32: u32,
) {
    unsafe { &mut *w }.fill_ram_u32(byte_base as usize, byte_len as usize, fill_u32);
}

/// Store `count` unpacked hidden bytes from worker `rdp.hidden` at `base_word` into `hidden_buf[..count]`.
/// # Safety
/// `w` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rdp_worker_store_hidden(
    w: *mut crate::rdp::RdpWorker,
    base_word: u32,
    count: u32,
) {
    unsafe { &mut *w }.store_hidden_to_buf(base_word as usize, count as usize);
}

/// Execute `byte_len` bytes of encoded RDP packets currently in `cmd_buf`. Returns 0 ok, -1 error.
/// # Safety
/// `w` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rdp_worker_exec(w: *mut crate::rdp::RdpWorker, byte_len: u32) -> i32 {
    unsafe { &mut *w }
        .exec_packets(byte_len as usize)
        .map_or(-1, |_| 0)
}

/// Take and clear the 64-bit bitmask of 8-row color strips touched by this worker.
/// # Safety
/// `w` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rdp_worker_take_dirty_c(w: *mut crate::rdp::RdpWorker) -> u64 {
    unsafe { &mut *w }.take_dirty_c_strips()
}

/// Take and clear the 64-bit bitmask of 8-row Z-buffer strips touched by this worker.
/// # Safety
/// `w` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rdp_worker_take_dirty_z(w: *mut crate::rdp::RdpWorker) -> u64 {
    unsafe { &mut *w }.take_dirty_z_strips()
}

// ---------------------------------------------------------------------------
// Clean-room deterministic RSP-to-Wasm (+simd128) microcode JIT hooks
// ---------------------------------------------------------------------------

/// Safe-quiet RSP helper imported by dynamically compiled RSP microcode Wasm modules (`e.h`).
/// # Safety
/// `rsp` must point to the live `Rsp` owned by the currently executing `Machine`.
#[no_mangle]
pub unsafe extern "C" fn oc_rsp_jit_helper(rsp: *mut crate::rsp::Rsp, instr: u32) {
    unsafe { &mut *rsp }.exec_jit_helper(instr);
}

/// Non-zero 64-bit IMEM hash if the active RSP microcode does not yet have an attached JIT module.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rsp_jit_pending_hash(m: *const Machine) -> u64 {
    unsafe { &*m }.rsp_jit_pending_hash()
}

/// Compile the active RSP IMEM into a Wasm (+simd128) module in an internal buffer; returns byte len.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rsp_jit_emit(m: *mut Machine) -> u32 {
    unsafe { &mut *m }.rsp_jit_emit() as u32
}

/// Pointer to the Wasm bytes emitted by the last `oc_rsp_jit_emit`.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_rsp_jit_buf_ptr(m: *const Machine) -> *const u8 {
    unsafe { &*m }.rsp_jit_buf_ptr()
}

/// Attach a `__indirect_function_table` index for the compiled RSP microcode module.
/// # Safety
/// `m` must be a live handle and `table_idx` must be a valid `(i32,i32,i32,i32)->i32` entry or `0`.
#[no_mangle]
pub unsafe extern "C" fn oc_rsp_jit_attach(m: *mut Machine, table_idx: u32) {
    unsafe { &mut *m }.rsp_jit_attach(table_idx);
}

// ---------------------------------------------------------------------------
// Clean-room deterministic single-module VR4300-to-Wasm hot-region JIT hooks
// ---------------------------------------------------------------------------

/// COP1 arithmetic/compare helper imported by compiled VR4300 JIT modules (`e.f`).
/// # Safety
/// `ctx` must point to the live `CpuJitCtx` of the currently executing `Machine`.
#[no_mangle]
pub unsafe extern "C" fn oc_cpu_jit_fpu(ctx: *mut crate::vr4300_jit::CpuJitCtx, word: u32) -> i32 {
    let ctx = unsafe { &mut *ctx };
    let m = unsafe { &mut *(ctx.machine as usize as *mut Machine) };
    let fr = (ctx.fpu_flags & 2) != 0;
    m.cpu_jit_fpu(word, fr)
}

/// `MULT..DDIVU` helper imported by compiled VR4300 JIT modules (`e.d`).
/// # Safety
/// `ctx` must point to the live `CpuJitCtx` of the currently executing `Machine`.
#[no_mangle]
pub unsafe extern "C" fn oc_cpu_jit_muldiv(
    ctx: *mut crate::vr4300_jit::CpuJitCtx,
    funct: u32,
    rs: u32,
    rt: u32,
) {
    let ctx = unsafe { &mut *ctx };
    let m = unsafe { &*(ctx.machine as usize as *const Machine) };
    let (h, l) = m.cpu_jit_muldiv(funct, rs as usize, rt as usize);
    ctx.hi = h;
    ctx.lo = l;
}

/// Slow-path RAM store helper imported by compiled VR4300 JIT modules (`e.s`).
/// # Safety
/// `ctx` must point to the live `CpuJitCtx` of the currently executing `Machine`.
#[no_mangle]
pub unsafe extern "C" fn oc_cpu_jit_store_slow(
    ctx: *mut crate::vr4300_jit::CpuJitCtx,
    phys: u32,
    bytes: u32,
    val: u64,
) -> i32 {
    let ctx = unsafe { &mut *ctx };
    let m = unsafe { &mut *(ctx.machine as usize as *mut Machine) };
    m.cpu_jit_store_slow(phys, bytes, val)
}

/// Rare burst-safe op helper imported by compiled VR4300 JIT modules (`e.x`).
/// # Safety
/// `ctx` must point to the live `CpuJitCtx` of the currently executing `Machine`.
#[no_mangle]
pub unsafe extern "C" fn oc_cpu_jit_misc(
    ctx: *mut crate::vr4300_jit::CpuJitCtx,
    raw_lo: u32,
    raw_hi: u32,
    cur_done: u32,
) -> i32 {
    let ctx = unsafe { &mut *ctx };
    let m = unsafe { &mut *(ctx.machine as usize as *mut Machine) };
    m.cpu_jit_misc(raw_lo, raw_hi, cur_done)
}

/// In-Wasm RSP chunk refill helper imported by compiled VR4300 JIT modules (`e.r`).
/// # Safety
/// `ctx` must point to the live `CpuJitCtx` of the currently executing `Machine`.
#[no_mangle]
pub unsafe extern "C" fn oc_cpu_jit_rsp_refill(
    ctx: *mut crate::vr4300_jit::CpuJitCtx,
    cur_rem: u32,
    min_steps: u32,
) -> u32 {
    #[cfg(target_arch = "wasm32")]
    {
        let ctx = unsafe { &mut *ctx };
        let m = unsafe { &mut *(ctx.machine as usize as *mut Machine) };
        m.cpu_jit_rsp_refill(cur_rem, min_steps)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = (ctx, min_steps);
        cur_rem
    }
}

/// Non-zero 64-bit content hash if a hot-region VR4300 Wasm JIT module is ready to compile.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_cpu_jit_pending_hash(m: *const Machine) -> u64 {
    unsafe { &*m }.cpu_jit_pending_hash()
}

/// Compile the pending hot-region VR4300 pages into a single Wasm module; returns byte len.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_cpu_jit_emit(m: *mut Machine) -> u32 {
    unsafe { &mut *m }.cpu_jit_emit() as u32
}

/// Pointer to the Wasm bytes emitted by the last `oc_cpu_jit_emit`.
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_cpu_jit_buf_ptr(m: *const Machine) -> *const u8 {
    unsafe { &*m }.cpu_jit_buf_ptr()
}

/// Attach a `__indirect_function_table` index for the compiled VR4300 JIT module.
/// Returns `1` on success, `0` if stale/rejected.
/// # Safety
/// `m` must be a live handle and `table_idx` must be a valid `run` entry.
#[no_mangle]
pub unsafe extern "C" fn oc_cpu_jit_attach(m: *mut Machine, table_idx: u32) -> i32 {
    i32::from(unsafe { &mut *m }.cpu_jit_attach(table_idx))
}

/// Diagnostic counters for the VR4300 JIT (`0=hits..6=recompiles`).
/// # Safety
/// `m` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn oc_cpu_jit_diag(m: *const Machine, field: u32) -> u64 {
    unsafe { &*m }.cpu_jit_diag(field)
}
