import type { Slot } from '../pad.ts';
type Read32 = (address: number) => number | null;
import { ZERO_INPUT, type PadInput } from '../pad.ts';
import type {
  MachineAudio,
  MachineCapabilities,
  MachineCheckpoint,
  MachineDiagnostics,
  MachineInfo,
  MachinePicture,
  MachineTickResult,
  MemoryRegion,
  MemoryRegionName,
  PictureSurface,
  SimulationBoundary,
  SystemMachine,
  TickInput,
} from './machine.mts';
import {
  defaultRdpWorkerCount,
  hasParallelRdpExports,
  openRustRdpPool,
  type ParallelRdpHostExports,
  type RustRdpPool,
} from './rust-rdp-pool.mts';
import {
  isBuiltinWebGl2RdpRenderer,
  type ViMeta,
  type WebGl2RdpQualityTier,
  type WebGl2RdpRenderer,
} from './rust-rdp-webgl2.mts';

const N64_SYSTEM = 'n64';
const N64_TICK_RATE_HZ = 60;
const N64_PORTS = 4;
const CHECKPOINT_VERSION = 1;
const N64_AXIS_MAX = 83;
const C_AXIS_THRESHOLD = 32;
const MAX_ROLLBACK_MAX = 4096;
const DEFAULT_CARTRIDGE_STEP_BUDGET = 48_000_000;
const DEFAULT_ELF_STEP_BUDGET = 2_000_000;

/** Exports provided by cpu compiled to wasm32-unknown-unknown. */
export interface RustN64WasmExports {
  readonly memory: WebAssembly.Memory;
  oc_load_cart(ptr: number, len: number, ramMib: number): number;
  oc_load_elf(ptr: number, len: number): number;
  oc_load_elf_ram(ptr: number, len: number, ramMib: number): number;
  oc_free(m: number): void;
  oc_latch_four(m: number, a: number, b: number, c: number, d: number): number;
  oc_set_rumble_pak_mask?(m: number, mask: number): void;
  oc_rumble_state?(m: number): number;
  oc_step_frame(m: number, pad0: number, budget: number): bigint;
  oc_step_frame_fast(m: number, pad0: number, budget: number): bigint;
  oc_digest(m: number): bigint;
  oc_sync_digest?(m: number): bigint;
  oc_ram_ptr(m: number): number;
  oc_patch_ram?(m: number, address: number, width: number, value: number): number;
  oc_ram_bytes(m: number): number;
  oc_video_width(m: number): number;
  oc_video_height(m: number): number;
  oc_video_picture(m: number): number;
  oc_audio_ptr?(m: number): number;
  oc_audio_frames?(m: number): number;
  oc_audio_rate?(m: number): number;
  oc_save_pages(m: number, previous: number): number;
  oc_restore_pages(m: number, snap: number): number;
  oc_free_pages(snap: number): void;
  oc_snapshot(m: number): number;
  oc_restore(m: number, snap: number): number;
  oc_snapshot_free(snap: number): void;
  oc_machine_checkpoint_size(m: number): number;
  oc_checkpoint_alloc_sized(len: number): number;
  oc_checkpoint_free_sized(ptr: number, len: number): void;
  oc_write_checkpoint_sized(m: number, ptr: number, len: number): number;
  oc_restore_checkpoint_sized(m: number, ptr: number, len: number): number;
  oc_unsupported?(m: number): bigint;
  oc_fault?(m: number, field: number): bigint;
  readonly __indirect_function_table?: WebAssembly.Table;
  oc_rsp_jit_helper?(rsp: number, instr: number): void;
  oc_rsp_jit_pending_hash?(m: number): bigint;
  oc_rsp_jit_emit?(m: number): number;
  oc_rsp_jit_buf_ptr?(m: number): number;
  oc_rsp_jit_attach?(m: number, tableIdx: number): void;
  oc_cpu_jit_fpu?(ctx: number, word: number): number;
  oc_cpu_jit_muldiv?(ctx: number, funct: number, rs: number, rt: number): void;
  oc_cpu_jit_store_slow?(ctx: number, phys: number, bytes: number, val: bigint): number;
  oc_cpu_jit_misc?(ctx: number, rawLo: number, rawHi: number, curDone: number): number;
  oc_cpu_jit_rsp_refill?(ctx: number, curRem: number, minSteps: number): number;
  oc_cpu_jit_pending_hash?(m: number): bigint;
  oc_cpu_jit_emit?(m: number): number;
  oc_cpu_jit_buf_ptr?(m: number): number;
  oc_cpu_jit_attach?(m: number, tableIdx: number): number;
  oc_rdp_gpu_enable?(m: number, enabled: number): number;
  oc_rdp_gpu_poll_invalidated?(m: number): number;
  oc_rdp_reset_worker_tmem?(m: number): void;
  oc_rdp_replay_on_host?(m: number): number;
  oc_set_skip_vi?(m: number, skip: number): void;
  oc_vi_scan_now?(m: number): void;
  oc_vi_meta?(m: number, field: number): number;
  oc_profile_stat?(m: number, metric: number): bigint;
}

export interface Canvas2DContextLike {
  putImageData(imageData: ImageData, dx: number, dy: number): void;
}

export interface RustPictureCanvas extends PictureSurface {
  width: number;
  height: number;
  getContext(contextId: '2d', options?: { alpha?: boolean }): Canvas2DContextLike | null;
}

export interface RustN64OpenOptions {
  /** Compiled Wasm module or raw .wasm bytes for longcouch-64. */
  readonly wasm: WebAssembly.Module | Uint8Array | ArrayBuffer;
  /** Big-endian cartridge (.z64) or static MIPS ELF image bytes. */
  readonly rom: Uint8Array;
  readonly format?: 'cartridge' | 'elf';
  /** RDRAM size in MiB: 4 or 8 for cartridge/expanded ELF; 0 for legacy 64 KiB ELF. */
  readonly ramMiB?: 0 | 4 | 8;
  readonly gameId: string;
  readonly contentId: string;
  readonly activeSlots?: readonly Slot[];
  readonly localSlot?: Slot;
  readonly delay?: number;
  readonly rollbackMax?: number;
  readonly fast?: boolean;
  readonly paged?: boolean;
  readonly stepBudget?: number;
  readonly hashInterval?: number;
  readonly build?: string;
  readonly canvas?: RustPictureCanvas | null;
  /** Optional zero-copy VI RGBA callback (used by WebGL2 presenter to avoid 2D putImageData stalls). */
  readonly onPicture?: (rgba: Uint8Array, width: number, height: number) => void;
  /** Optional raw V14 OC64 checkpoint bytes restored immediately after ROM load. */
  readonly checkpoint?: Uint8Array | null;
  /** Optional raw Wasm bytes (for SharedArrayBuffer parallel RDP workers when `wasm` is a Module). */
  readonly wasmBytes?: Uint8Array | ArrayBuffer;
  /** Optional Wasm URL fallback for parallel RDP workers. */
  readonly wasmUrl?: string;
  /** Parallel scanline-band RDP worker count (0 disables; default auto-detects when SAB+COI available). */
  readonly rdpWorkers?: number;
  /** URL (or file path in Node) for `rust-rdp-worker.js`. */
  readonly rdpWorkerUrl?: string;
  /** Optional deterministic WebGL2 GPU-assisted RDP renderer (disables CPU RDP worker pool). */
  readonly rdpGpuRenderer?: WebGl2RdpRenderer | null;
  /**
   * Automatically step down local WebGL2 GPU-RDP detail (`2x HD -> 1x native -> 1x + fastTex`)
   * on slow/thermally throttled devices without affecting RDRAM determinism (default `true` in browsers).
   */
  readonly rdpAdaptiveQuality?: boolean;
  /** Optional initial GPU-RDP quality tier (`0` = 2x HD, `1` = 1x native, `2` = 1x + fastTex). */
  readonly rdpQualityTier?: WebGl2RdpQualityTier;
  /** Optional callback fired when the adaptive GPU-RDP governor changes quality tier. */
  readonly onGpuQualityChange?: (
    tier: WebGl2RdpQualityTier,
    metrics: { cpuP95Ms: number; gpuP95Ms: number; totP95Ms: number },
  ) => void;
  /** Compile RSP JIT Wasm modules asynchronously on a background thread in browsers (default true in browsers, false in Node). */
  readonly rspJitAsync?: boolean;
  /** Enable single-module VR4300 hot-region Wasm JIT (default true). */
  readonly cpuJit?: boolean;
  /** Compile VR4300 JIT Wasm modules asynchronously on a background thread in browsers (default true in browsers, false in Node). */
  readonly cpuJitAsync?: boolean;
  /**
   * Opt-in low-overhead per-step performance trace separating CPU/RSP/RDP chunks, host software
   * readbacks, WebGL2 batch submission, present/VI scanout, JIT attach, rollback, audio, and
   * adaptive quality-tier transitions. Disabled by default (zero overhead when omitted/false).
   */
  readonly stepTrace?: boolean | RustN64StepTraceOptions;
  readonly onBoundary?: (boundary: SimulationBoundary) => void;
}

export interface RustN64StepTraceOptions {
  /** Maximum per-step samples kept in `diagnostics().stepTrace.samples` (default `600`; `0` keeps only `worst` and `tierTransitions`). */
  readonly maxSamples?: number;
  /** Number of slowest outlier steps retained in `diagnostics().stepTrace.worst` (default `24`). */
  readonly worstCount?: number;
  /** Optional per-step callback invoked with each completed step trace record. */
  readonly onSample?: (sample: RustN64StepTraceSample) => void;
}

export interface RustN64StepTraceSample {
  readonly frame: number;
  readonly stepMs: number;
  readonly gapMs: number;
  readonly chunkMs: number;
  readonly chunks: number;
  readonly hostReplayMs: number;
  readonly readbacks: number;
  readonly gpuBatchMs: number;
  readonly batches: number;
  readonly queueBytes: number;
  readonly presentMs: number;
  readonly fboHit: number;
  readonly viScanMs: number;
  readonly presentRgbaMs: number;
  readonly jitMs: number;
  readonly rspJitNew: number;
  readonly cpuJitNew: number;
  /** Wall time spent in rollback restore + replay frames on this tick (subtotal; replay chunks/batches are also included in `chunkMs`/`gpuBatchMs`). */
  readonly rollbackMs: number;
  readonly replayedFrames: number;
  /** Wall time spent in `presentAudio()` on this tick (ms). */
  readonly audioMs: number;
  /** Wall time spent saving rollback page snapshots (`saveSnapshotAt`) on this tick (ms). */
  readonly snapMs: number;
  readonly tierChangeMs: number;
  readonly tierBefore: WebGl2RdpQualityTier;
  readonly tierAfter: WebGl2RdpQualityTier;
  readonly draws: number;
  readonly glDrawCalls: number;
  readonly flushes: number;
  readonly fbAttaches: number;
  readonly clears: number;
  readonly cpuActive: number;
  readonly idleSteps: number;
  readonly rspSteps: number;
  readonly rdpCmds: number;
}

export interface RustN64StepTraceSummary {
  readonly totalSteps: number;
  readonly droppedSteps: number;
  readonly samples: readonly RustN64StepTraceSample[];
  readonly worst: readonly RustN64StepTraceSample[];
  readonly tierTransitions: readonly RustN64StepTraceSample[];
}

/** Per-core-module cache of compiled RSP JIT WebAssembly.Modules so rematches attach in 0 ms. */
const RSP_JIT_MODULE_CACHE = new WeakMap<WebAssembly.Module, Map<bigint, WebAssembly.Module>>();
const MAX_CACHED_RSP_JIT_MODULES = 64;
/** Per-core-module cache of compiled single-module VR4300 JIT WebAssembly.Modules. */
const CPU_JIT_MODULE_CACHE = new WeakMap<WebAssembly.Module, Map<bigint, WebAssembly.Module>>();
const MAX_CACHED_CPU_JIT_MODULES = 16;

export interface RustN64Diagnostics extends MachineDiagnostics {
  readonly rdpWorkers: number;
  readonly rspJitActive: number;
  readonly rspJitModules: number;
  readonly cpuP50Ms?: number;
  readonly cpuP95Ms?: number;
  readonly gpuP50Ms?: number;
  readonly gpuP95Ms?: number;
  readonly gpuTier?: WebGl2RdpQualityTier;
  readonly gpuScale?: 1 | 2;
  readonly gpuFastTex?: number;
  readonly gpuTierChanges?: number;
  readonly stepTrace?: RustN64StepTraceSummary;
}

export interface RustN64Machine extends SystemMachine {
  /** Export the current machine state as portable V14 OC64 checkpoint bytes. */
  exportCheckpointBytes(): Uint8Array;
  /** Hex digest of RDRAM at the current boundary for a full room comparison. */
  checkpointDigest(): Promise<string>;
  /**
   * Restore portable V14 OC64 checkpoint bytes in-place (for mid-match guest
   * reconnect / resync) and advance or rewind the local frame counter.
   */
  importCheckpointBytes(
    bytes: Uint8Array,
    targetFrame?: number,
    options?: { readonly allPeersRewind?: boolean },
  ): void;
  /** Current linear memory capacity of the Wasm instance in bytes. */
  wasmMemoryBytes(): number;
  /** Apply deterministic big-endian RDRAM cheat/unlock patches (8-bit or 16-bit). */
  applyRamPatches(patches: readonly { address: number; width: 1 | 2; value: number }[]): void;
  /** Configure which controller ports (bits 0..3) have a Rumble Pak attached. */
  setRumblePakMask(mask: number): void;
  /** 4-bit bitmask of controller ports whose Rumble Pak motor is currently spinning. */
  rumbleState(): number;
  diagnostics(): RustN64Diagnostics;
}

function clampAxis(value: number): number {
  const n = Math.trunc(Number(value) || 0);
  if (n > N64_AXIS_MAX) return N64_AXIS_MAX;
  if (n < -N64_AXIS_MAX) return -N64_AXIS_MAX;
  return n;
}

/**
 * Convert a LongCouch PadInput (RetroPad button bitmask + signed axes) into
 * the 32-bit big-endian N64 Joybus controller word (`buttons << 16 | x << 8 | y`).
 * Matches DEFAULT_N64_KEYMAP in web/static/shared.js and kn_write_controller.
 */
export function padInputToN64Word(pad: PadInput): number {
  if (pad === ZERO_INPUT) return 0;
  const b = pad.buttons | 0;
  const lx = pad.lx | 0;
  const ly = pad.ly | 0;
  const cx = pad.cx | 0;
  const cy = pad.cy | 0;
  if ((b | lx | ly | cx | cy) === 0) return 0;
  let n64 = 0;
  if (b & (1 << 0)) n64 |= 0x8000; // A (JOYPAD_B)
  if (b & (1 << 1)) n64 |= 0x4000; // B (JOYPAD_Y)
  if (b & (1 << 12)) n64 |= 0x2000; // Z (JOYPAD_L2)
  if (b & (1 << 3)) n64 |= 0x1000; // Start
  if (b & (1 << 4)) n64 |= 0x0800; // D-Up
  if (b & (1 << 5)) n64 |= 0x0400; // D-Down
  if (b & (1 << 6)) n64 |= 0x0200; // D-Left
  if (b & (1 << 7)) n64 |= 0x0100; // D-Right
  if (b & (1 << 10)) n64 |= 0x0020; // L
  if (b & (1 << 11)) n64 |= 0x0010; // R
  if (b & (1 << 23) || cy < -C_AXIS_THRESHOLD) n64 |= 0x0008; // C-Up
  if (b & (1 << 22) || cy > C_AXIS_THRESHOLD) n64 |= 0x0004; // C-Down
  if (b & (1 << 20) || cx > C_AXIS_THRESHOLD) n64 |= 0x0002; // C-Left
  if (b & (1 << 21) || cx < -C_AXIS_THRESHOLD) n64 |= 0x0001; // C-Right

  const x = clampAxis(lx);
  // LongCouch ly is +down/-up (RetroArch convention); N64 hardware stick Y is +up/-down.
  const y = clampAxis(-ly);
  return ((n64 << 16) | ((x & 0xff) << 8) | (y & 0xff)) >>> 0;
}

function clonePad(p: PadInput): PadInput {
  return { buttons: p.buttons | 0, lx: p.lx | 0, ly: p.ly | 0, cx: p.cx | 0, cy: p.cy | 0 };
}

interface SavedCheckpointData {
  readonly frame: number;
  readonly confirmedFloor: number;
  readonly stateBytes: Uint8Array;
  readonly confirmedInputs: Map<Slot, Map<number, PadInput>>;
  readonly latestConfirmed: Map<Slot, { frame: number; pad: PadInput }>;
}

const REQUIRED_EXPORTS = [
  'oc_load_cart',
  'oc_load_elf',
  'oc_load_elf_ram',
  'oc_free',
  'oc_latch_four',
  'oc_step_frame',
  'oc_step_frame_fast',
  'oc_digest',
  'oc_ram_ptr',
  'oc_ram_bytes',
  'oc_video_width',
  'oc_video_height',
  'oc_video_picture',
  'oc_save_pages',
  'oc_restore_pages',
  'oc_free_pages',
  'oc_snapshot',
  'oc_restore',
  'oc_snapshot_free',
  'oc_machine_checkpoint_size',
  'oc_checkpoint_alloc_sized',
  'oc_checkpoint_free_sized',
  'oc_write_checkpoint_sized',
  'oc_restore_checkpoint_sized',
] as const;

function parseWasmExports(raw: WebAssembly.Exports): RustN64WasmExports {
  if (!(raw.memory instanceof WebAssembly.Memory)) {
    throw new Error('Rust N64 Wasm module is missing exported linear memory');
  }
  for (const name of REQUIRED_EXPORTS) {
    if (typeof raw[name] !== 'function') {
      throw new Error(`Rust N64 Wasm module is missing export ${name}`);
    }
  }
  // SAFETY: Checked `raw.memory` is a WebAssembly.Memory and every required `oc_*` export is a function above.
  return raw as unknown as RustN64WasmExports;
}

/**
 * Open the original Rust N64 emulator core behind the shared SystemMachine
 * console interface (sdk/room/machine.mts).
 *
 * Keeps Wasm handles, page-snapshot rollback rings, Joybus pad translation,
 * RDRAM pointers and portable OC64 checkpoints private to this adapter.
 */
export async function openRustN64Machine(options: RustN64OpenOptions): Promise<RustN64Machine> {
  const activeSlots: readonly Slot[] = options.activeSlots ? [...options.activeSlots] : [0, 1];
  const localSlot: Slot = options.localSlot ?? activeSlots[0] ?? 0;
  const delay = options.delay ?? 2;
  const rollbackMax = options.rollbackMax ?? 12;
  const format = options.format ?? 'cartridge';
  const ramMiB = options.ramMiB ?? (format === 'cartridge' ? 4 : 0);
  const fast = options.fast ?? true;
  const paged = options.paged ?? true;
  const stepBudget =
    options.stepBudget ??
    (format === 'cartridge' ? DEFAULT_CARTRIDGE_STEP_BUDGET : DEFAULT_ELF_STEP_BUDGET);
  const hashInterval = options.hashInterval ?? 1;
  const build = options.build ?? 'n64-open-console-rust';

  if (!Number.isInteger(delay) || delay < 0) throw new RangeError('Invalid input delay');
  if (!Number.isInteger(rollbackMax) || rollbackMax < 1 || rollbackMax > MAX_ROLLBACK_MAX) {
    throw new RangeError('Invalid rollbackMax');
  }
  if (!Number.isInteger(stepBudget) || stepBudget < 1 || stepBudget > 0x7fff_ffff) {
    throw new RangeError('Invalid stepBudget');
  }
  if (!Number.isInteger(hashInterval) || hashInterval < 1) throw new RangeError('Invalid hashInterval');
  if (!activeSlots.includes(localSlot)) throw new RangeError('localSlot must be in activeSlots');

  let parentWasmMod: WebAssembly.Module;
  let instantiated: WebAssembly.Instance;
  if (options.wasm instanceof WebAssembly.Module) {
    parentWasmMod = options.wasm;
    instantiated = await WebAssembly.instantiate(options.wasm);
  } else {
    const res = await WebAssembly.instantiate(options.wasm as BufferSource);
    parentWasmMod = res.module;
    instantiated = res.instance;
  }
  const exports = parseWasmExports(instantiated.exports);
  let sharedRspJitModules = RSP_JIT_MODULE_CACHE.get(parentWasmMod);
  if (!sharedRspJitModules) {
    sharedRspJitModules = new Map<bigint, WebAssembly.Module>();
    RSP_JIT_MODULE_CACHE.set(parentWasmMod, sharedRspJitModules);
  }
  let sharedCpuJitModules = CPU_JIT_MODULE_CACHE.get(parentWasmMod);
  if (!sharedCpuJitModules) {
    sharedCpuJitModules = new Map<bigint, WebAssembly.Module>();
    CPU_JIT_MODULE_CACHE.set(parentWasmMod, sharedCpuJitModules);
  }

  const romPtr = exports.oc_checkpoint_alloc_sized(options.rom.byteLength);
  if (!romPtr) throw new Error('Rust N64 core rejected image allocation');
  let handle = 0;
  try {
    new Uint8Array(exports.memory.buffer, romPtr, options.rom.byteLength).set(options.rom);
    handle =
      format === 'cartridge'
        ? exports.oc_load_cart(romPtr, options.rom.byteLength, ramMiB)
        : ramMiB > 0
          ? exports.oc_load_elf_ram(romPtr, options.rom.byteLength, ramMiB)
          : exports.oc_load_elf(romPtr, options.rom.byteLength);
  } finally {
    exports.oc_checkpoint_free_sized(romPtr, options.rom.byteLength);
  }
  if (!handle) throw new Error(`Rust N64 core rejected ${format} image`);

  if (options.checkpoint && options.checkpoint.byteLength > 0) {
    const cpLen = options.checkpoint.byteLength;
    const cpPtr = exports.oc_checkpoint_alloc_sized(cpLen);
    if (!cpPtr) {
      exports.oc_free(handle);
      throw new Error('Rust N64 checkpoint allocation failed');
    }
    try {
      new Uint8Array(exports.memory.buffer, cpPtr, cpLen).set(options.checkpoint);
      const rc = exports.oc_restore_checkpoint_sized(handle, cpPtr, cpLen);
      if (rc !== 0) {
        exports.oc_free(handle);
        throw new Error(`Rust N64 initial checkpoint restore failed (${rc})`);
      }
    } finally {
      exports.oc_checkpoint_free_sized(cpPtr, cpLen);
    }
  }

  const remoteSlots = activeSlots.filter((s) => s !== localSlot);
  const stepFn = fast ? exports.oc_step_frame_fast : exports.oc_step_frame;
  const freeSnap = paged ? exports.oc_free_pages : exports.oc_snapshot_free;
  const restoreSnap = paged ? exports.oc_restore_pages : exports.oc_restore;

  const ramSize = exports.oc_ram_bytes(handle);
  const parExports: ParallelRdpHostExports | null = hasParallelRdpExports(
    exports as unknown as Record<string, unknown>,
  )
    ? (exports as unknown as ParallelRdpHostExports)
    : null;
  let gpuRenderer: WebGl2RdpRenderer | null = null;
  if (
    format === 'cartridge' &&
    options.rdpGpuRenderer &&
    parExports &&
    typeof exports.oc_rdp_gpu_enable === 'function' &&
    typeof exports.oc_rdp_replay_on_host === 'function'
  ) {
    if (exports.oc_rdp_gpu_enable(handle, 1) === 1) {
      gpuRenderer = options.rdpGpuRenderer;
    }
  }
  const requestedRdpWorkers =
    format === 'cartridge' && !gpuRenderer
      ? (options.rdpWorkers ?? defaultRdpWorkerCount())
      : 0;
  let rdpPool: RustRdpPool | null = null;
  if (requestedRdpWorkers >= 2 && parExports) {
    const workerWasmBytes =
      options.wasmBytes ??
      (options.wasm instanceof Uint8Array || options.wasm instanceof ArrayBuffer
        ? options.wasm
        : undefined);
    if (workerWasmBytes || options.wasmUrl) {
      rdpPool = await openRustRdpPool({
        wasmBytes: workerWasmBytes,
        wasmUrl: options.wasmUrl,
        workerUrl: options.rdpWorkerUrl,
        ramBytes: ramSize,
        workers: requestedRdpWorkers,
      });
      if (rdpPool) {
        if (parExports.oc_rdp_parallel_enable(handle, 1) !== 1) {
          rdpPool.close();
          rdpPool = null;
        }
      }
    }
  }

  let ctx: Canvas2DContextLike | null = null;
  if (!gpuRenderer && !options.onPicture && options.canvas) {
    try {
      ctx = options.canvas.getContext('2d', { alpha: false }) ?? null;
    } catch (err) {
      rdpPool?.close();
      exports.oc_free(handle);
      throw err;
    }
  }
  let cachedImageData: ImageData | null = null;
  let closed = false;
  let frame = 0;
  let advancedCount = 0;
  let rollbacks = 0;
  let replayFrames = 0;
  let failedRollbacks = 0;
  let pendingRollback = -1;

  // Per-slot confirmed inputs keyed by *applyFrame* (sourceFrame + delay),
  // stored in fixed 4-slot arrays for O(1) indexing and zero wrapper-object churn.
  // Frame-number arrays use Float64Array so high imported frames (>= 2^31) never truncate.
  // `confirmedFloor` marks the first applyFrame that must be backed by post-checkpoint arrivals
  // (`0 + delay` at boot; `frame` on single-peer import, or `frame + delay` when `allPeersRewind`).
  let confirmedFloor = delay;
  const confirmedBySlot: (Map<number, PadInput> | null)[] = [null, null, null, null];
  const latestConfirmedFrame = new Float64Array(4).fill(-1);
  const latestConfirmedPad: (PadInput | null)[] = [null, null, null, null];
  const latestConfirmedWord = new Uint32Array(4);
  const confirmedWatermark = new Float64Array(4).fill(confirmedFloor);
  for (const s of activeSlots) confirmedBySlot[s] = new Map();
  const slotActive0 = confirmedBySlot[0] !== null;
  const slotActive1 = confirmedBySlot[1] !== null;
  const slotActive2 = confirmedBySlot[2] !== null;
  const slotActive3 = confirmedBySlot[3] !== null;

  // Fixed-size zero-GC ring buffer of executed 4-slot inputs for misprediction detection
  // (replaces per-frame 4-tuple allocations and Map churn). Capacity strictly exceeds the
  // retention pruning threshold (rollbackMax + 32) so entries never silently wrap before pruning.
  let execRingCap = 64;
  while (execRingCap <= rollbackMax + 32) execRingCap <<= 1;
  const execRingMask = execRingCap - 1;
  const execFrameTags = new Float64Array(execRingCap).fill(-1);
  const execPads = new Int32Array(execRingCap * 20);
  let execCount = 0;

  // Per-slot O(1) confirmed-input ring cache (avoids Map.get / Map.has & duplicate padInputToN64Word
  // on steady-state delay>0 frames and rollback replay loops; backed by `confirmedBySlot` Map).
  let confRingCap = 64;
  while (confRingCap <= rollbackMax + delay * 2 + 32) confRingCap <<= 1;
  const confRingMask = confRingCap - 1;
  const confFrameTags = new Float64Array(4 * confRingCap).fill(-1);
  const confPads: (PadInput | null)[] = new Array(4 * confRingCap).fill(null);
  const confWords = new Uint32Array(4 * confRingCap);

  // Track proven 1-VI/frame double-buffered GPU cadence (e.g. Super Smash Bros. 60 Hz) so 4-tick
  // rollbacks only replay GPU on the final 2 VIs (`frame - 1` + `frame`) instead of 5 full GPU frames,
  // while multi-VI games (MK64, DKR, GoldenEye) always keep the full 4-VI GPU replay window.
  let prevViOrigin = -1;
  let prevFrameDrawnColorBase = -1;
  let curFrameDrawnColorBase = -1;
  let curFrameMultiColorTarget = false;
  let curFrameHadReadback = false;
  let consecutive1ViFboFrames = 0;

  // The pre-step head and rollbackMax predecessors occupy distinct slots.
  // Full frame tags distinguish wrapped entries even after high-frame imports.
  const snapPtrs = new Uint32Array(rollbackMax + 1);
  const snapFrames = new Float64Array(snapPtrs.length).fill(-1);
  let lastSnapFrame = -1;

  // Hoisted Wasm export refs & cached memory views to minimize per-frame boundary & GC overhead.
  const hasRemoteSlots = remoteSlots.length > 0;
  const latchFourFn = exports.oc_latch_four;
  const digestFn = exports.oc_sync_digest ?? exports.oc_digest;
  const setSkipViFn = exports.oc_set_skip_vi ?? null;
  const viMetaFn = exports.oc_vi_meta ?? null;
  const viScanNowFn = exports.oc_vi_scan_now ?? null;
  const videoWidthFn = exports.oc_video_width;
  const videoHeightFn = exports.oc_video_height;
  const videoPictureFn = exports.oc_video_picture;
  const pollInvalidatedFn = exports.oc_rdp_gpu_poll_invalidated ?? null;
  const resetWorkerTmemFn = exports.oc_rdp_reset_worker_tmem ?? null;
  const replayOnHostFn = exports.oc_rdp_replay_on_host ?? null;
  const audioFramesFn = exports.oc_audio_frames ?? null;
  const audioRateFn = exports.oc_audio_rate ?? null;
  const audioPtrFn = exports.oc_audio_ptr ?? null;
  const builtinRenderer = gpuRenderer !== null && isBuiltinWebGl2RdpRenderer(gpuRenderer);
  let lastSkipVi = -1;
  let cachedWasmBuf: ArrayBuffer | null = null;
  let cachedWasmU8: Uint8Array | null = null;
  let cachedWasmI16: Int16Array | null = null;
  let cachedWasmI32: Int32Array | null = null;
  let cachedRamViewBuf: ArrayBuffer | null = null;
  let cachedRamViewBase = -1;
  let cachedRamView: DataView | null = null;
  const reusableViMeta: ViMeta = {
    origin: 0,
    width: 0,
    ctrl: 0,
    hVideo: 0,
    vVideo: 0,
    xScale: 0,
    yScale: 0,
  };
  const defaultGpuSurface = Object.freeze({ width: 640, height: 480 });
  const cachedGpuFboPicture: MachinePicture = Object.freeze({
    surface: options.canvas ?? defaultGpuSurface,
    width: 640,
    height: 480,
  });
  let cachedSwPicture: MachinePicture | null = null;

  function refreshWasmViews(): void {
    const buf = exports.memory.buffer;
    if (buf !== cachedWasmBuf) {
      cachedWasmBuf = buf;
      cachedWasmU8 = new Uint8Array(buf);
      cachedWasmI16 = new Int16Array(buf);
      cachedWasmI32 = new Int32Array(buf);
    }
  }

  function getWasmU8(): Uint8Array {
    refreshWasmViews();
    return cachedWasmU8!;
  }

  // Reuse recurring INIT/clear packet views only for the synchronous built-in
  // renderer. A memory growth replaces the buffer and detaches all old views.
  const packetViews = new Array<Uint8Array | undefined>(32);
  function packetView(ptr: number, len: number): Uint8Array {
    const bytes = getWasmU8();
    if (!builtinRenderer) return bytes.subarray(ptr, ptr + len);
    const slot = (len >>> 3) & 31;
    let view = packetViews[slot];
    if (!view || view.buffer !== bytes.buffer || view.byteOffset !== ptr || view.byteLength !== len) {
      view = bytes.subarray(ptr, ptr + len);
      packetViews[slot] = view;
    }
    return view;
  }

  function getCachedPicture(surface: PictureSurface | null, width: number, height: number): MachinePicture {
    if (
      cachedSwPicture !== null &&
      cachedSwPicture.width === width &&
      cachedSwPicture.height === height &&
      (surface === null || cachedSwPicture.surface === surface)
    ) {
      return cachedSwPicture;
    }
    cachedSwPicture = Object.freeze({
      surface: surface ?? Object.freeze({ width, height }),
      width,
      height,
    });
    return cachedSwPicture;
  }

  function ensureOpen(): void {
    if (closed) throw new Error('Rust N64 machine is closed');
  }

  function snapshotAt(f: number): number {
    const slot = f % snapPtrs.length;
    return snapFrames[slot] === f ? snapPtrs[slot] : 0;
  }

  function clearSnapRing(): void {
    for (let i = 0; i < snapPtrs.length; i++) {
      if (snapPtrs[i]) freeSnap(snapPtrs[i]);
    }
    snapPtrs.fill(0);
    snapFrames.fill(-1);
    lastSnapFrame = -1;
  }

  function saveSnapshotAt(f: number): void {
    const slot = f % snapPtrs.length;
    if (snapPtrs[slot]) {
      freeSnap(snapPtrs[slot]);
      snapPtrs[slot] = 0;
      snapFrames[slot] = -1;
    }
    const prevPtr = paged && lastSnapFrame >= 0 ? snapshotAt(lastSnapFrame) : 0;
    const ptr = paged ? exports.oc_save_pages(handle, prevPtr) : exports.oc_snapshot(handle);
    if (!ptr) throw new Error('Rust N64 snapshot allocation failed');
    snapPtrs[slot] = ptr;
    snapFrames[slot] = f;
    lastSnapFrame = f;
  }

  function resolvePad(slot: Slot, targetFrame: number): PadInput {
    const slotMap = confirmedBySlot[slot];
    if (!slotMap) return ZERO_INPUT;
    // O(1) ring hit (covers delay>0 and rollback replay with zero Map lookup).
    const rIdx = slot * confRingCap + (targetFrame & confRingMask);
    if (confFrameTags[rIdx] === targetFrame) {
      return confPads[rIdx] ?? ZERO_INPUT;
    }
    const latestF = latestConfirmedFrame[slot];
    if (latestF >= 0 && latestF < targetFrame) {
      return targetFrame < delay ? ZERO_INPUT : (latestConfirmedPad[slot] ?? ZERO_INPUT);
    }
    const exact = slotMap.get(targetFrame);
    if (exact !== undefined) return exact;
    if (targetFrame < delay) return ZERO_INPUT;
    // Predict remote input by repeating the newest confirmed sample < targetFrame.
    if (slotMap.size > 0) {
      let bestFrame = -1;
      let bestPad: PadInput = ZERO_INPUT;
      for (const [k, v] of slotMap) {
        if (k < targetFrame && k > bestFrame) {
          bestFrame = k;
          bestPad = v;
        }
      }
      if (bestFrame >= 0) return bestPad;
    }
    return ZERO_INPUT;
  }

  function resolvePadWord(slot: Slot, targetFrame: number, pad: PadInput): number {
    if (pad === ZERO_INPUT) return 0;
    const rIdx = slot * confRingCap + (targetFrame & confRingMask);
    if (confFrameTags[rIdx] === targetFrame) return confWords[rIdx];
    if (pad === latestConfirmedPad[slot]) return latestConfirmedWord[slot];
    return padInputToN64Word(pad);
  }

  function feedConfirmed(slot: Slot, sourceFrame: number, pad: PadInput): void {
    if (typeof slot !== 'number' || (slot | 0) !== slot || slot < 0 || slot > 3) return;
    if (!Number.isSafeInteger(sourceFrame) || sourceFrame < 0) return;
    const slotMap = confirmedBySlot[slot];
    if (!slotMap) return;
    const applyFrame = sourceFrame + delay;
    if (!Number.isSafeInteger(applyFrame)) return;
    const minRetain = Math.max(0, frame - rollbackMax - delay - 8);
    if (applyFrame < minRetain && latestConfirmedFrame[slot] >= applyFrame) return;
    const b = pad.buttons | 0;
    const lx = pad.lx | 0;
    const ly = pad.ly | 0;
    const cx = pad.cx | 0;
    const cy = pad.cy | 0;
    const prevPad = latestConfirmedPad[slot];
    let stored: PadInput;
    let word: number;
    if ((b | lx | ly | cx | cy) === 0) {
      stored = ZERO_INPUT;
      word = 0;
    } else if (
      prevPad !== null &&
      prevPad.buttons === b &&
      prevPad.lx === lx &&
      prevPad.ly === ly &&
      prevPad.cx === cx &&
      prevPad.cy === cy
    ) {
      stored = prevPad;
      word = latestConfirmedWord[slot];
    } else {
      stored = { buttons: b, lx, ly, cx, cy };
      word = padInputToN64Word(stored);
    }
    slotMap.set(applyFrame, stored);
    const rIdx = slot * confRingCap + (applyFrame & confRingMask);
    const prevTag = confFrameTags[rIdx];
    const prevIsActive = prevTag >= minRetain && prevTag <= frame + delay;
    const curIsActive = applyFrame >= minRetain && applyFrame <= frame + delay;
    if (!prevIsActive || curIsActive) {
      confFrameTags[rIdx] = applyFrame;
      confPads[rIdx] = stored;
      confWords[rIdx] = word;
    }
    if (applyFrame >= latestConfirmedFrame[slot]) {
      latestConfirmedFrame[slot] = applyFrame;
      latestConfirmedPad[slot] = stored;
      latestConfirmedWord[slot] = word;
    }
    if (applyFrame < frame) {
      const idx = applyFrame & execRingMask;
      if (execFrameTags[idx] === applyFrame) {
        const base = idx * 20 + slot * 5;
        if (
          execPads[base] !== b ||
          execPads[base + 1] !== lx ||
          execPads[base + 2] !== ly ||
          execPads[base + 3] !== cx ||
          execPads[base + 4] !== cy
        ) {
          pendingRollback = pendingRollback >= 0 ? Math.min(pendingRollback, applyFrame) : applyFrame;
        }
      }
    }
    // Prune very old input history well past the rollback window.
    if (slotMap.size > rollbackMax + delay + 32) {
      for (const k of slotMap.keys()) {
        if (k < minRetain) slotMap.delete(k);
      }
    }
  }

  function isLiveStateConfirmed(): boolean {
    const nRem = remoteSlots.length;
    if (nRem === 0 || frame <= confirmedFloor) return true;
    const start = Math.max(confirmedFloor, frame - rollbackMax);
    for (let i = 0; i < nRem; i++) {
      const slot = remoteSlots[i];
      const slotMap = confirmedBySlot[slot];
      if (!slotMap) return false;
      let w = confirmedWatermark[slot];
      if (w < start) w = start;
      const sBase = slot * confRingCap;
      while (w < frame && (confFrameTags[sBase + (w & confRingMask)] === w || slotMap.has(w))) w++;
      confirmedWatermark[slot] = w;
      if (w < frame) return false;
    }
    return true;
  }

  const rspJitCache = new Map<bigint, number>();
  const rspJitReady = new Map<bigint, WebAssembly.Module>();
  const rspJitInFlight = new Set<bigint>();
  const useAsyncRspJit =
    typeof window !== 'undefined' &&
    typeof WebAssembly.compile === 'function' &&
    options.rspJitAsync !== false;
  let rspJitDisabled =
    format !== 'cartridge' ||
    !(exports.__indirect_function_table instanceof WebAssembly.Table) ||
    typeof exports.oc_rsp_jit_pending_hash !== 'function' ||
    typeof exports.oc_rsp_jit_emit !== 'function' ||
    typeof exports.oc_rsp_jit_buf_ptr !== 'function' ||
    typeof exports.oc_rsp_jit_attach !== 'function' ||
    typeof exports.oc_rsp_jit_helper !== 'function';
  const MAX_RSP_JIT_MODULES = 96;
  const rspTable = exports.__indirect_function_table;
  const rspPendingHash = exports.oc_rsp_jit_pending_hash;
  const rspEmit = exports.oc_rsp_jit_emit;
  const rspBufPtr = exports.oc_rsp_jit_buf_ptr;
  const rspAttach = exports.oc_rsp_jit_attach;
  const rspHelper = exports.oc_rsp_jit_helper;

  function attachPendingRspJit(): void {
    if (rspJitDisabled || closed) return;
    if (!traceEnabled) {
      const h0 = rspPendingHash!(handle);
      if (h0 === 0n) return;
      attachPendingRspJitSlow(h0);
      return;
    }
    const tr0 = perfNow();
    try {
      const h0 = rspPendingHash!(handle);
      if (h0 !== 0n) attachPendingRspJitSlow(h0);
    } finally {
      trJitMs += perfNow() - tr0;
    }
  }

  function attachPendingRspJitSlow(firstHash: bigint): void {
    const table = rspTable!;
    const pendingHash = rspPendingHash!;
    const emit = rspEmit!;
    const bufPtr = rspBufPtr!;
    const attach = rspAttach!;
    const helper = rspHelper!;
    try {
      let hash = firstHash;
      for (let tries = 0; tries < 8; tries++) {
        if (tries > 0) {
          hash = pendingHash(handle);
          if (hash === 0n) break;
        }
        let idx = rspJitCache.get(hash);
        if (idx === undefined) {
          let mod = rspJitReady.get(hash) ?? sharedRspJitModules!.get(hash);
          if (mod === undefined) {
            if (rspJitInFlight.has(hash)) break;
            if (rspJitCache.size + rspJitInFlight.size >= MAX_RSP_JIT_MODULES) {
              rspJitDisabled = true;
              break;
            }
            const len = emit(handle) >>> 0;
            if (len === 0) break;
            const ptr = bufPtr(handle) >>> 0;
            const bytes = new Uint8Array(exports.memory.buffer, ptr, len).slice();
            if (useAsyncRspJit) {
              rspJitInFlight.add(hash);
              void WebAssembly.compile(bytes).then(
                (compiled) => {
                  rspJitInFlight.delete(hash);
                  if (sharedRspJitModules!.size < MAX_CACHED_RSP_JIT_MODULES) {
                    sharedRspJitModules!.set(hash, compiled);
                  }
                  if (!closed) {
                    rspJitReady.set(hash, compiled);
                  }
                },
                () => {
                  rspJitInFlight.delete(hash);
                  rspJitDisabled = true;
                },
              );
              break;
            }
            mod = new WebAssembly.Module(bytes);
            if (sharedRspJitModules!.size < MAX_CACHED_RSP_JIT_MODULES) {
              sharedRspJitModules!.set(hash, mod);
            }
          } else {
            rspJitReady.delete(hash);
          }
          const inst = new WebAssembly.Instance(mod, {
            e: { m: exports.memory, h: helper },
          });
          const run = inst.exports.run;
          if (typeof run !== 'function') {
            rspJitDisabled = true;
            break;
          }
          // Use 1-arg table.grow(1) + explicit table.set(idx, run) instead of the
          // 2-arg Reference Types form `table.grow(1, run)`: older iOS Safari / WebKit
          // ignores the second argument and leaves the slot `null`, causing
          // `call_indirect to a null table entry` on the first RSP JIT invocation.
          idx = table.grow(1);
          table.set(idx, run);
          if (table.get(idx) !== run) {
            rspJitDisabled = true;
            break;
          }
          rspJitCache.set(hash, idx);
          if (traceEnabled) trRspJitNew++;
        }
        if (typeof table.get(idx) !== 'function') {
          rspJitDisabled = true;
          break;
        }
        attach(handle, idx);
      }
    } catch {
      // Gracefully fall back to the bit-identical Rust interpreter (e.g. strict CSP or missing SIMD).
      rspJitDisabled = true;
    }
  }

  const cpuJitCache = new Map<bigint, number>();
  const cpuJitReady = new Map<bigint, WebAssembly.Module>();
  const cpuJitInFlight = new Set<bigint>();
  const useAsyncCpuJit =
    typeof window !== 'undefined' &&
    typeof WebAssembly.compile === 'function' &&
    options.cpuJitAsync !== false;
  let cpuJitDisabled =
    options.cpuJit === false ||
    format !== 'cartridge' ||
    !(exports.__indirect_function_table instanceof WebAssembly.Table) ||
    typeof exports.oc_cpu_jit_pending_hash !== 'function' ||
    typeof exports.oc_cpu_jit_emit !== 'function' ||
    typeof exports.oc_cpu_jit_buf_ptr !== 'function' ||
    typeof exports.oc_cpu_jit_attach !== 'function' ||
    typeof exports.oc_cpu_jit_fpu !== 'function' ||
    typeof exports.oc_cpu_jit_muldiv !== 'function' ||
    typeof exports.oc_cpu_jit_store_slow !== 'function' ||
    typeof exports.oc_cpu_jit_misc !== 'function' ||
    typeof exports.oc_cpu_jit_rsp_refill !== 'function';
  const MAX_CPU_JIT_MODULES = 16;
  const cpuPendingHash = exports.oc_cpu_jit_pending_hash;
  const cpuEmit = exports.oc_cpu_jit_emit;
  const cpuBufPtr = exports.oc_cpu_jit_buf_ptr;
  const cpuAttach = exports.oc_cpu_jit_attach;
  const cpuFpuHelper = exports.oc_cpu_jit_fpu;
  const cpuMuldivHelper = exports.oc_cpu_jit_muldiv;
  const cpuStoreHelper = exports.oc_cpu_jit_store_slow;
  const cpuMiscHelper = exports.oc_cpu_jit_misc;
  const cpuRspRefillHelper = exports.oc_cpu_jit_rsp_refill;

  function attachPendingCpuJit(): void {
    if (cpuJitDisabled || closed) return;
    if (!traceEnabled) {
      const hash = cpuPendingHash!(handle);
      if (hash === 0n) return;
      attachPendingCpuJitSlow(hash);
      return;
    }
    const tr0 = perfNow();
    try {
      const hash = cpuPendingHash!(handle);
      if (hash !== 0n) attachPendingCpuJitSlow(hash);
    } finally {
      trJitMs += perfNow() - tr0;
    }
  }

  function attachPendingCpuJitSlow(hash: bigint): void {
    const table = rspTable!;
    const emit = cpuEmit!;
    const bufPtr = cpuBufPtr!;
    const attach = cpuAttach!;
    try {
      let idx = cpuJitCache.get(hash);
      if (idx === undefined) {
        let mod = cpuJitReady.get(hash) ?? sharedCpuJitModules!.get(hash);
        if (mod === undefined) {
          if (cpuJitInFlight.has(hash)) return;
          if (cpuJitCache.size + cpuJitInFlight.size >= MAX_CPU_JIT_MODULES) {
            cpuJitDisabled = true;
            return;
          }
          const len = emit(handle) >>> 0;
          if (len === 0) return;
          const ptr = bufPtr(handle) >>> 0;
          const bytes = new Uint8Array(exports.memory.buffer, ptr, len).slice();
          if (useAsyncCpuJit) {
            cpuJitInFlight.add(hash);
            void WebAssembly.compile(bytes).then(
              (compiled) => {
                cpuJitInFlight.delete(hash);
                if (sharedCpuJitModules!.size < MAX_CACHED_CPU_JIT_MODULES) {
                  sharedCpuJitModules!.set(hash, compiled);
                }
                if (!closed) {
                  cpuJitReady.set(hash, compiled);
                }
              },
              () => {
                cpuJitInFlight.delete(hash);
                cpuJitDisabled = true;
              },
            );
            return;
          }
          mod = new WebAssembly.Module(bytes);
          if (sharedCpuJitModules!.size < MAX_CACHED_CPU_JIT_MODULES) {
            sharedCpuJitModules!.set(hash, mod);
          }
        } else {
          cpuJitReady.delete(hash);
        }
        const inst = new WebAssembly.Instance(mod, {
          e: {
            m: exports.memory,
            f: cpuFpuHelper!,
            d: cpuMuldivHelper!,
            s: cpuStoreHelper!,
            x: cpuMiscHelper!,
            r: cpuRspRefillHelper!,
          },
        });
        const run = inst.exports.run;
        if (typeof run !== 'function') {
          cpuJitDisabled = true;
          return;
        }
        // Safari-safe 1-arg table.grow(1) + explicit table.set(idx, run).
        idx = table.grow(1);
        table.set(idx, run);
        if (table.get(idx) !== run) {
          cpuJitDisabled = true;
          return;
        }
        cpuJitCache.set(hash, idx);
        if (traceEnabled) trCpuJitNew++;
      }
      if (typeof table.get(idx) !== 'function') {
        cpuJitDisabled = true;
        return;
      }
      attach(handle, idx);
    } catch {
      cpuJitDisabled = true;
    }
  }

  const perfNow =
    typeof performance !== 'undefined' && typeof performance.now === 'function'
      ? () => performance.now()
      : () => Date.now();
  const traceOpt = typeof options.stepTrace === 'object' && options.stepTrace !== null ? options.stepTrace : null;
  const traceEnabled = options.stepTrace === true || traceOpt !== null;
  const traceMaxSamples = Math.max(0, Math.trunc(traceOpt?.maxSamples ?? 600));
  const traceWorstCount = Math.max(1, Math.trunc(traceOpt?.worstCount ?? 24));
  const traceOnSample = traceOpt?.onSample ?? null;
  const traceSamples: RustN64StepTraceSample[] = [];
  let traceHead = 0;
  const traceWorst: RustN64StepTraceSample[] = [];
  const traceTierTransitions: RustN64StepTraceSample[] = [];
  let traceTotalSteps = 0;
  let traceDroppedSteps = 0;
  let tracePrevStepEnd = 0;
  let trChunkMs = 0;
  let trChunks = 0;
  let trHostReplayMs = 0;
  let trReadbacks = 0;
  let trGpuBatchMs = 0;
  let trBatches = 0;
  let trQueueBytes = 0;
  let trPresentMs = 0;
  let trFboHit = 0;
  let trViScanMs = 0;
  let trPresentRgbaMs = 0;
  let trJitMs = 0;
  let trRspJitNew = 0;
  let trCpuJitNew = 0;
  let trRollbackMs = 0;
  let trReplayedFrames = 0;
  let trAudioMs = 0;
  let trSnapMs = 0;
  let trTierChangeMs = 0;
  const round3 = (n: number): number => Math.round(n * 1000) / 1000;
  const PERF_RING_LEN = 60;
  const cpuRing = new Float32Array(PERF_RING_LEN);
  const gpuRing = new Float32Array(PERF_RING_LEN);
  const totRing = new Float32Array(PERF_RING_LEN);
  const sortScratch = new Float32Array(PERF_RING_LEN);
  let perfRingPos = 0;
  let perfRingCount = 0;
  let lastStepCpuMs = 0;
  let lastStepGpuMs = 0;

  const adaptiveGpuEnabled =
    gpuRenderer !== null &&
    typeof gpuRenderer.setQualityTier === 'function' &&
    (options.rdpAdaptiveQuality ?? (typeof window !== 'undefined'));
  if (gpuRenderer && options.rdpQualityTier !== undefined && typeof gpuRenderer.setQualityTier === 'function') {
    try {
      gpuRenderer.setQualityTier(options.rdpQualityTier);
    } catch (err) {
      rdpPool?.close();
      exports.oc_free(handle);
      throw err;
    }
  }
  let gpuTier: WebGl2RdpQualityTier = gpuRenderer?.getQualityTier?.() ?? 0;
  let gpuTierChanges = 0;
  let adaptiveDownStreak = 0;
  let adaptiveUpStreak = 0;
  let adaptiveCooldown = 90; // Warm up ~1.5s before first evaluation so boot shader/JIT never triggers downgrade
  let adaptiveFramesSinceEval = 0;
  const isDocHidden = (): boolean => typeof document !== 'undefined' && document.hidden === true;
  let wasDocHidden = isDocHidden();
  let resumeIgnoreFrames = 0;
  const onVisibilityChange = () => {
    if (isDocHidden()) {
      wasDocHidden = true;
      adaptiveDownStreak = 0;
      adaptiveUpStreak = 0;
      adaptiveFramesSinceEval = 0;
    }
  };
  if (
    adaptiveGpuEnabled &&
    typeof document !== 'undefined' &&
    typeof document.addEventListener === 'function'
  ) {
    document.addEventListener('visibilitychange', onVisibilityChange);
  }

  function ringStats(ring: Float32Array, count: number): { p50: number; p95: number; avg: number } {
    if (count <= 0) return { p50: 0, p95: 0, avg: 0 };
    let sum = 0;
    for (let i = 0; i < count; i++) {
      const v = ring[i];
      sortScratch[i] = v;
      sum += v;
    }
    const sub = sortScratch.subarray(0, count);
    sub.sort();
    const p50 = sub[Math.min(count - 1, Math.floor(count * 0.5))];
    const p95 = sub[Math.min(count - 1, Math.floor(count * 0.95))];
    return { p50, p95, avg: sum / count };
  }

  function round1(v: number): number {
    return Math.round(v * 10) / 10;
  }

  function recordLiveFramePerf(cpuMs: number, gpuMs: number): void {
    if (isDocHidden()) {
      wasDocHidden = true;
      adaptiveDownStreak = 0;
      adaptiveUpStreak = 0;
      adaptiveFramesSinceEval = 0;
      return;
    }
    if (wasDocHidden) {
      wasDocHidden = false;
      resumeIgnoreFrames = 15;
      perfRingPos = 0;
      perfRingCount = 0;
      adaptiveDownStreak = 0;
      adaptiveUpStreak = 0;
      adaptiveFramesSinceEval = 0;
      return;
    }
    if (resumeIgnoreFrames > 0) {
      resumeIgnoreFrames--;
      return;
    }
    const idx = perfRingPos;
    cpuRing[idx] = cpuMs;
    gpuRing[idx] = gpuMs;
    totRing[idx] = cpuMs + gpuMs;
    perfRingPos = (idx + 1) % PERF_RING_LEN;
    if (perfRingCount < PERF_RING_LEN) perfRingCount++;
    if (!adaptiveGpuEnabled || !gpuRenderer?.setQualityTier) return;
    if (adaptiveCooldown > 0) {
      adaptiveCooldown--;
      return;
    }
    adaptiveFramesSinceEval++;
    if (adaptiveFramesSinceEval < 30 || perfRingCount < PERF_RING_LEN) return;
    adaptiveFramesSinceEval = 0;
    const tot = ringStats(totRing, perfRingCount);
    const gpuS = ringStats(gpuRing, perfRingCount);
    const hot =
      gpuTier === 0
        ? tot.p95 > 21.0 || tot.avg > 15.0
        : gpuTier === 1
          ? // Round 97: Gate Tier 2 (fastTex nearest-neighbor textures) on actual GPU pressure.
            // Live mobile telemetry (Samsung Bond 2P) showed cpu95=25-50ms with gpu95=0.9-1.8ms:
            // downgrading textures when CPU-bound saved ~0.1ms while visibly roughening textures.
            (tot.p95 > 20.0 || tot.avg > 14.5) && (gpuS.p95 > 5.0 || gpuS.avg > 3.5)
          : false;
    const cool =
      gpuTier === 2
        ? (gpuS.p95 < 2.5 && gpuS.avg < 1.8) || (tot.p95 < 13.0 && tot.avg < 9.5)
        : gpuTier === 1
          ? tot.p95 < 13.0 && tot.avg < 9.5
          : false;
    if (hot) {
      adaptiveDownStreak++;
      adaptiveUpStreak = 0;
      const needStreak = gpuTier === 0 ? 2 : 3;
      if (adaptiveDownStreak >= needStreak) {
        const nextTier: WebGl2RdpQualityTier = gpuTier === 0 ? 1 : 2;
        const qt0 = traceEnabled ? perfNow() : 0;
        gpuRenderer.setQualityTier(nextTier);
        if (traceEnabled) trTierChangeMs += perfNow() - qt0;
        gpuTier = nextTier;
        gpuTierChanges++;
        adaptiveDownStreak = 0;
        adaptiveUpStreak = 0;
        adaptiveCooldown = nextTier === 1 ? 120 : 180;
        if (options.onGpuQualityChange) {
          const cpuS = ringStats(cpuRing, perfRingCount);
          options.onGpuQualityChange(nextTier, {
            cpuP95Ms: round1(cpuS.p95),
            gpuP95Ms: round1(gpuS.p95),
            totP95Ms: round1(tot.p95),
          });
        }
      }
    } else if (cool) {
      adaptiveUpStreak++;
      adaptiveDownStreak = 0;
      const needUpStreak = gpuTier === 2 ? 6 : 20;
      if (adaptiveUpStreak >= needUpStreak) {
        const nextTier: WebGl2RdpQualityTier = gpuTier === 2 ? 1 : 0;
        const qt0 = traceEnabled ? perfNow() : 0;
        gpuRenderer.setQualityTier(nextTier);
        if (traceEnabled) trTierChangeMs += perfNow() - qt0;
        gpuTier = nextTier;
        gpuTierChanges++;
        adaptiveDownStreak = 0;
        adaptiveUpStreak = 0;
        adaptiveCooldown = 180;
        if (options.onGpuQualityChange) {
          const cpuS = ringStats(cpuRing, perfRingCount);
          options.onGpuQualityChange(nextTier, {
            cpuP95Ms: round1(cpuS.p95),
            gpuP95Ms: round1(gpuS.p95),
            totP95Ms: round1(tot.p95),
          });
        }
      }
    } else {
      adaptiveDownStreak = 0;
      adaptiveUpStreak = 0;
    }
  }

  function stepGpuFrame(pad0: number, skipGpu: boolean, flushEnd: boolean, measureTiming: boolean): bigint {
    if (!parExports || !gpuRenderer) return -1n;
    const tFrame0 = measureTiming ? perfNow() : 0;
    let gpuAccMs = 0;
    if (parExports.oc_rdp_begin_frame(handle, pad0, stepBudget, fast ? 1 : 0) !== 0) {
      return -1n;
    }
    while (true) {
      const tC0 = traceEnabled ? perfNow() : 0;
      const status = parExports.oc_rdp_step_chunk(handle);
      if (traceEnabled) {
        trChunkMs += perfNow() - tC0;
        trChunks++;
      }
      if (status === 0) {
        const steps = parExports.oc_rdp_frame_steps(handle);
        if (!skipGpu) {
          if (flushEnd && gpuRenderer.flush) {
            const tF0 = measureTiming ? perfNow() : 0;
            gpuRenderer.flush();
            if (measureTiming) {
              const dtF = perfNow() - tF0;
              gpuAccMs += dtF;
              if (traceEnabled) trGpuBatchMs += dtF;
            }
          }
          if (measureTiming) {
            const totMs = perfNow() - tFrame0;
            lastStepGpuMs = gpuAccMs;
            lastStepCpuMs = Math.max(0, totMs - gpuAccMs);
          }
        }
        return steps;
      }
      if (status === 2) {
        const isReadback = parExports.oc_rdp_batch_meta(handle, 6) !== 0;
        if (isReadback) {
          // Execute the display-target batch on the GPU BEFORE `oc_rdp_replay_on_host` consumes
          // the queue, so if subsequent HUD draws target `cBase` they composite onto complete 3D
          // geometry instead of a stale FBO. Rust keeps `gpu_present_targets` registered without
          // marking the replay's own writes as `gpu_written`, so a subsequent full-span CPU
          // overwrite still invalidates this FBO cleanly via `oc_rdp_gpu_poll_invalidated`.
          if (!skipGpu) {
            const fbW = parExports.oc_rdp_batch_meta(handle, 3) >>> 0;
            if (fbW >= 256) {
              const len = parExports.oc_rdp_queue_len(handle) >>> 0;
              if (len > 0) {
                const cBase = parExports.oc_rdp_batch_meta(handle, 0) >>> 0;
                const zBase = parExports.oc_rdp_batch_meta(handle, 1) >>> 0;
                const hasZ = parExports.oc_rdp_batch_meta(handle, 2) !== 0;
                const batchRows = parExports.oc_rdp_batch_meta(handle, 4) >>> 0;
                const ptr = parExports.oc_rdp_queue_ptr(handle) >>> 0;
                const bytes = packetView(ptr, len);
                const tG0 = measureTiming ? perfNow() : 0;
                gpuRenderer.executeBatch(bytes, cBase, zBase, hasZ, fbW, batchRows);
                if (measureTiming) {
                  const dtG = perfNow() - tG0;
                  gpuAccMs += dtG;
                  if (traceEnabled) {
                    trGpuBatchMs += dtG;
                    trBatches++;
                    trQueueBytes += len;
                  }
                }
              }
            }
          }
          const tR0 = traceEnabled ? perfNow() : 0;
          const rrc = replayOnHostFn!(handle);
          curFrameHadReadback = true;
          if (traceEnabled) {
            trHostReplayMs += perfNow() - tR0;
            trReadbacks++;
          }
          if (rrc !== 0) return -1n;
        } else {
          if (!skipGpu) {
            const len = parExports.oc_rdp_queue_len(handle) >>> 0;
            if (len > 0) {
              const cBase = parExports.oc_rdp_batch_meta(handle, 0) >>> 0;
              const zBase = parExports.oc_rdp_batch_meta(handle, 1) >>> 0;
              const hasZ = parExports.oc_rdp_batch_meta(handle, 2) !== 0;
              const fbW = parExports.oc_rdp_batch_meta(handle, 3) >>> 0;
              const batchRows = parExports.oc_rdp_batch_meta(handle, 4) >>> 0;
              if (fbW >= 256 && (hasZ || cBase !== zBase)) {
                if (curFrameDrawnColorBase >= 0 && curFrameDrawnColorBase !== cBase) {
                  curFrameMultiColorTarget = true;
                }
                curFrameDrawnColorBase = cBase;
              } else if (fbW < 256) {
                curFrameMultiColorTarget = true;
              }
              const ptr = parExports.oc_rdp_queue_ptr(handle) >>> 0;
              const bytes = packetView(ptr, len);
              const tG0 = measureTiming ? perfNow() : 0;
              gpuRenderer.executeBatch(bytes, cBase, zBase, hasZ, fbW, batchRows);
              if (measureTiming) {
                const dtG = perfNow() - tG0;
                gpuAccMs += dtG;
                if (traceEnabled) {
                  trGpuBatchMs += dtG;
                  trBatches++;
                  trQueueBytes += len;
                }
              }
            }
          }
          parExports.oc_rdp_sync_done(handle, 0, 0, 0, 0);
        }
      } else if (status === 1) {
        parExports.oc_rdp_queue_clear(handle);
      } else {
        return -1n;
      }
    }
  }

  // The first halt's message, repeated for every later step until input latches again (after a restore).
  let haltMessage: string | null = null;
  const FAULT_KINDS = ['none', 'unimplemented', 'unmapped', 'unaligned', 'overflow', 'budget', 'rsp', 'halted'];
  const RSP_FAULT_KINDS = ['none', 'unimplemented', 'bad-register-write', 'dma-out-of-range'];

  /** Why the core is halted, from `oc_fault`: `fault=unmapped pc=0x… addr=0x…`. */
  function describeFault(): string {
    const read = exports.oc_fault;
    if (!read) return 'fault=unreported';
    const hex = (v: bigint): string => `0x${BigInt.asUintN(64, v).toString(16)}`;
    const kind = Number(read(handle, 0));
    const pc = read(handle, 1);
    const detail = read(handle, 2);
    const rsp = BigInt.asUintN(64, read(handle, 3));
    const name = FAULT_KINDS[kind] ?? `kind-${kind}`;
    let text = `fault=${name}`;
    // No core fault: the host side gave up (frame begin or host RDP replay refused).
    if (kind === 0) text += ' host-step-refused';
    else if (kind === 1) text += ` pc=${hex(pc)} word=${hex(detail)}`;
    else if (kind === 2 || kind === 3) text += ` pc=${hex(pc)} addr=${hex(detail)}`;
    else if (kind === 5) text += ` pc=${hex(pc)} steps=${detail}`;
    else text += ` pc=${hex(pc)}`;
    if (rsp !== 0n) {
      const rk = Number(rsp >> 56n);
      text +=
        ` rsp=${RSP_FAULT_KINDS[rk] ?? `kind-${rk}`}` +
        ` rsp_pc=0x${((rsp >> 32n) & 0xffffn).toString(16)}` +
        ` rsp_reg=${(rsp >> 48n) & 0xffn}` +
        ` rsp_word=0x${(rsp & 0xffffffffn).toString(16)}`;
    }
    return text;
  }

  let jitNeedsPrePoll = true;

  function executeSingleFrame(targetFrame: number, replay: boolean, skipGpu = replay): void {
    if (jitNeedsPrePoll || rspJitReady.size > 0) attachPendingRspJit();
    if (jitNeedsPrePoll || cpuJitReady.size > 0) attachPendingCpuJit();
    jitNeedsPrePoll = false;
    const p0 = slotActive0 ? resolvePad(0, targetFrame) : ZERO_INPUT;
    const p1 = slotActive1 ? resolvePad(1, targetFrame) : ZERO_INPUT;
    const p2 = slotActive2 ? resolvePad(2, targetFrame) : ZERO_INPUT;
    const p3 = slotActive3 ? resolvePad(3, targetFrame) : ZERO_INPUT;
    const w0 = slotActive0 ? resolvePadWord(0, targetFrame, p0) : 0;
    const w1 = slotActive1 ? resolvePadWord(1, targetFrame, p1) : 0;
    const w2 = slotActive2 ? resolvePadWord(2, targetFrame, p2) : 0;
    const w3 = slotActive3 ? resolvePadWord(3, targetFrame, p3) : 0;
    if (latchFourFn(handle, w0, w1, w2, w3) !== 0) {
      // A halted machine refuses new input. Keep saying why it halted, not that the latch failed.
      throw new Error(haltMessage ?? `Rust N64 oc_latch_four failed at frame ${targetFrame} (${describeFault()})`);
    }
    haltMessage = null;
    if (setSkipViFn) {
      const wantSkip = gpuRenderer || replay ? 1 : 0;
      if (wantSkip !== lastSkipVi) {
        setSkipViFn(handle, wantSkip);
        lastSkipVi = wantSkip;
      }
    }
    const measureTiming = !replay || traceEnabled;
    const tNonGpu0 = !gpuRenderer && measureTiming ? perfNow() : 0;
    const steps =
      gpuRenderer && parExports
        ? stepGpuFrame(w0, skipGpu, !replay, measureTiming)
        : rdpPool && parExports
          ? rdpPool.stepFrame(parExports, handle, w0, stepBudget, fast)
          : stepFn(handle, w0, stepBudget);
    if (!gpuRenderer) {
      const dtNonGpu = (!replay || traceEnabled) ? perfNow() - tNonGpu0 : 0;
      if (!replay) {
        lastStepCpuMs = dtNonGpu;
        lastStepGpuMs = 0;
      }
      if (traceEnabled) {
        trChunkMs += dtNonGpu;
        trChunks++;
      }
    }
    if (steps <= 0n) {
      const reason = exports.oc_unsupported ? exports.oc_unsupported(handle) : 0n;
      haltMessage =
        `Rust N64 core halted at frame ${targetFrame}${replay ? ' (replay)' : ''} ` +
        `(${describeFault()}, unsupported=0x${reason.toString(16)})`;
      throw new Error(haltMessage);
    }
    if (!replay) {
      attachPendingRspJit();
      attachPendingCpuJit();
    }
    if (hasRemoteSlots) {
      const idx = targetFrame & execRingMask;
      if (execFrameTags[idx] !== targetFrame) {
        if (execFrameTags[idx] < 0) execCount++;
        execFrameTags[idx] = targetFrame;
      }
      const base = idx * 20;
      execPads[base + 19] = p3.cy | 0;
      execPads[base] = p0.buttons | 0; execPads[base + 1] = p0.lx | 0; execPads[base + 2] = p0.ly | 0; execPads[base + 3] = p0.cx | 0; execPads[base + 4] = p0.cy | 0;
      execPads[base + 5] = p1.buttons | 0; execPads[base + 6] = p1.lx | 0; execPads[base + 7] = p1.ly | 0; execPads[base + 8] = p1.cx | 0; execPads[base + 9] = p1.cy | 0;
      execPads[base + 10] = p2.buttons | 0; execPads[base + 11] = p2.lx | 0; execPads[base + 12] = p2.ly | 0; execPads[base + 13] = p2.cx | 0; execPads[base + 14] = p2.cy | 0;
      execPads[base + 15] = p3.buttons | 0; execPads[base + 16] = p3.lx | 0; execPads[base + 17] = p3.ly | 0; execPads[base + 18] = p3.cx | 0;
      if (execCount > rollbackMax + 32) {
        const minKeep = Math.max(0, targetFrame - rollbackMax - 8);
        for (let k = 0; k < execRingCap; k++) {
          const tag = execFrameTags[k];
          if (tag >= 0 && tag < minKeep) {
            execFrameTags[k] = -1;
            execCount--;
          }
        }
      }
    }
    options.onBoundary?.({ frame: targetFrame + 1, replay });
  }

  function presentPicture(): MachinePicture | null {
    if (gpuRenderer && viMetaFn) {
      let vi: ViMeta;
      if (builtinRenderer) {
        reusableViMeta.origin = viMetaFn(handle, 0) >>> 0;
        reusableViMeta.width = viMetaFn(handle, 1) >>> 0;
        reusableViMeta.ctrl = viMetaFn(handle, 2) >>> 0;
        reusableViMeta.hVideo = viMetaFn(handle, 3) >>> 0;
        reusableViMeta.vVideo = viMetaFn(handle, 4) >>> 0;
        reusableViMeta.xScale = viMetaFn(handle, 5) >>> 0;
        reusableViMeta.yScale = viMetaFn(handle, 6) >>> 0;
        vi = reusableViMeta;
      } else {
        vi = {
          origin: viMetaFn(handle, 0) >>> 0,
          width: viMetaFn(handle, 1) >>> 0,
          ctrl: viMetaFn(handle, 2) >>> 0,
          hVideo: viMetaFn(handle, 3) >>> 0,
          vVideo: viMetaFn(handle, 4) >>> 0,
          xScale: viMetaFn(handle, 5) >>> 0,
          yScale: viMetaFn(handle, 6) >>> 0,
        };
      }
      const tP0 = perfNow();
      if (pollInvalidatedFn) {
        for (;;) {
          const invBase = pollInvalidatedFn(handle) >>> 0;
          if (invBase === 0xffff_ffff) break;
          gpuRenderer.invalidateSurface(invBase, 0, false);
        }
      }
      if (gpuRenderer.presentFboIfFresh(vi)) {
        const dtP = perfNow() - tP0;
        lastStepGpuMs += dtP;
        if (traceEnabled) {
          trPresentMs += dtP;
          trFboHit = 1;
        }
        // Track strict 1-VI/frame double-buffered GPU cadence (vi.origin changes every VI,
        // only one full-size color target is drawn per frame, and vi.origin matches the color
        // buffer drawn on the immediately preceding frame).
        const deltaPrev = prevFrameDrawnColorBase >= 0 ? vi.origin - prevFrameDrawnColorBase : -1;
        if (
          !curFrameHadReadback &&
          !curFrameMultiColorTarget &&
          prevViOrigin >= 0 &&
          vi.origin !== prevViOrigin &&
          deltaPrev >= 0 &&
          deltaPrev <= 8192 &&
          curFrameDrawnColorBase >= 0
        ) {
          if (consecutive1ViFboFrames < 32) consecutive1ViFboFrames++;
        } else {
          consecutive1ViFboFrames = 0;
        }
        prevViOrigin = vi.origin;
        prevFrameDrawnColorBase = curFrameDrawnColorBase;
        return cachedGpuFboPicture;
      }
      consecutive1ViFboFrames = 0;
      prevViOrigin = vi.origin;
      prevFrameDrawnColorBase = curFrameDrawnColorBase;
      const tV0 = traceEnabled ? perfNow() : 0;
      viScanNowFn?.(handle);
      if (traceEnabled) trViScanMs += perfNow() - tV0;
      const width = videoWidthFn(handle);
      const height = videoHeightFn(handle);
      const ptr = videoPictureFn(handle);
      if (!width || !height || !ptr) return null;
      const tR0 = traceEnabled ? perfNow() : 0;
      gpuRenderer.presentRgba(
        getWasmU8().subarray(ptr, ptr + width * height * 4),
        width,
        height,
      );
      if (traceEnabled) trPresentRgbaMs += perfNow() - tR0;
      const dtP = perfNow() - tP0;
      lastStepGpuMs += dtP;
      if (traceEnabled) trPresentMs += dtP;
      return getCachedPicture(options.canvas ?? null, width, height);
    }
    const width = videoWidthFn(handle);
    const height = videoHeightFn(handle);
    const ptr = videoPictureFn(handle);
    if (!width || !height || !ptr) return null;
    if (options.onPicture) {
      const byteLen = width * height * 4;
      options.onPicture(getWasmU8().subarray(ptr, ptr + byteLen), width, height);
      return getCachedPicture(options.canvas ?? null, width, height);
    }
    if (options.canvas && ctx) {
      if (options.canvas.width !== width) options.canvas.width = width;
      if (options.canvas.height !== height) options.canvas.height = height;
      const buf = exports.memory.buffer;
      const byteLen = width * height * 4;
      if (
        !cachedImageData ||
        cachedImageData.width !== width ||
        cachedImageData.height !== height ||
        cachedImageData.data.buffer !== buf ||
        cachedImageData.data.byteOffset !== ptr
      ) {
        if (typeof ImageData === 'function') {
          cachedImageData = new ImageData(new Uint8ClampedArray(buf, ptr, byteLen), width, height);
        }
      }
      if (cachedImageData) ctx.putImageData(cachedImageData, 0, 0);
      return getCachedPicture(options.canvas, width, height);
    }
    return getCachedPicture(null, width, height);
  }

  function presentAudio(): MachineAudio | null {
    if (!audioFramesFn || !audioRateFn || !audioPtrFn) return null;
    const frames = audioFramesFn(handle);
    if (frames <= 0) return null;
    const rate = audioRateFn(handle);
    if (rate <= 0) return null;
    const ptr = audioPtrFn(handle) >>> 0;
    if (!ptr) return null;
    const samples = frames * 2;
    refreshWasmViews();
    if ((ptr & 1) === 0) {
      // Skip allocating/copying PCM buffers on completely silent frames.
      let nonZero = false;
      if ((ptr & 3) === 0) {
        const i32 = cachedWasmI32!;
        const start32 = ptr >>> 2;
        const end32 = start32 + frames;
        for (let i = start32; i < end32; i++) {
          if (i32[i] !== 0) {
            nonZero = true;
            break;
          }
        }
      } else {
        const i16 = cachedWasmI16!;
        const start16 = ptr >>> 1;
        const end16 = start16 + samples;
        for (let i = start16; i < end16; i++) {
          if (i16[i] !== 0) {
            nonZero = true;
            break;
          }
        }
      }
      if (!nonZero) return null;
      const start16 = ptr >>> 1;
      return { pcm: cachedWasmI16!.slice(start16, start16 + samples), rate, channels: 2 };
    }
    const pcm = new Int16Array(exports.memory.buffer, ptr, samples).slice();
    return { pcm, rate, channels: 2 };
  }

  const read32: Read32 = (addr: number) => {
    if (closed) return null;
    const u = addr >>> 0;
    let phys: number;
    if (u >= 0x80000000 && u <= 0xbfffffff) {
      phys = u & 0x1fffffff;
    } else if (u < ramSize) {
      phys = u;
    } else {
      return null;
    }
    if ((phys & 3) !== 0 || phys + 4 > ramSize) return null;
    const base = exports.oc_ram_ptr(handle);
    if (!base) return null;
    const buf = exports.memory.buffer;
    if (cachedRamView === null || cachedRamViewBuf !== buf || cachedRamViewBase !== base) {
      cachedRamViewBuf = buf;
      cachedRamViewBase = base;
      cachedRamView = new DataView(buf, base, ramSize);
    }
    return cachedRamView.getUint32(phys, false);
  };

  const rdramRegion: MemoryRegion = {
    name: 'rdram',
    size: ramSize,
    read32,
    async sha256() {
      ensureOpen();
      // Web Crypto takes its copy before the next synchronous step can change RAM.
      const base = exports.oc_ram_ptr(handle);
      if (!base) throw new Error('RDRAM unavailable');
      return crypto.subtle.digest('SHA-256', new Uint8Array(exports.memory.buffer, base, ramSize));
    },
    readBytes() {
      if (closed) return null;
      const base = exports.oc_ram_ptr(handle);
      if (!base) return null;
      return new Uint8Array(exports.memory.buffer, base, ramSize).slice();
    },
  };

  const capabilities: MachineCapabilities = Object.freeze({
    memoryRegions: Object.freeze(['rdram'] as const),
    checkpoints: true,
    rollback: true,
    headlessReplay: true,
    diagnostics: true,
  });

  const info: MachineInfo = Object.freeze({
    system: N64_SYSTEM,
    build,
    gameId: options.gameId,
    contentId: options.contentId,
    tickRateHz: N64_TICK_RATE_HZ,
    ports: N64_PORTS,
    activeSlots: Object.freeze([...activeSlots]),
    inputDelay: delay,
    capabilities,
  });

  const saves = new WeakMap<MachineCheckpoint, SavedCheckpointData>();

  const captureCheckpoint = (): MachineCheckpoint => {
    ensureOpen();
    if (!isLiveStateConfirmed()) {
      throw new Error('Cannot capture checkpoint while state is unconfirmed');
    }
    const size = exports.oc_machine_checkpoint_size(handle);
    const ptr = exports.oc_checkpoint_alloc_sized(size);
    if (!ptr) throw new Error('Rust N64 checkpoint allocation failed');
    try {
      const rc = exports.oc_write_checkpoint_sized(handle, ptr, size);
      if (rc !== 0) throw new Error(`Rust N64 checkpoint write failed (${rc})`);
      const stateBytes = new Uint8Array(exports.memory.buffer, ptr, size).slice();
      const clonedInputs = new Map<Slot, Map<number, PadInput>>();
      const clonedLatest = new Map<Slot, { frame: number; pad: PadInput }>();
      for (const slot of activeSlots) {
        const m = confirmedBySlot[slot];
        if (m) {
          const inner = new Map<number, PadInput>();
          for (const [f, p] of m) inner.set(f, clonePad(p));
          clonedInputs.set(slot, inner);
        }
        const lf = latestConfirmedFrame[slot];
        const lp = latestConfirmedPad[slot];
        if (lf >= 0 && lp !== null) {
          clonedLatest.set(slot, { frame: lf, pad: clonePad(lp) });
        }
      }
      const checkpoint: MachineCheckpoint = Object.freeze({
        version: CHECKPOINT_VERSION,
        system: N64_SYSTEM,
        build,
        gameId: options.gameId,
        contentId: options.contentId,
        frame,
      });
      saves.set(checkpoint, {
        frame,
        confirmedFloor,
        stateBytes,
        confirmedInputs: clonedInputs,
        latestConfirmed: clonedLatest,
      });
      return checkpoint;
    } finally {
      exports.oc_checkpoint_free_sized(ptr, size);
    }
  };

  const restoreCheckpoint = (checkpoint: MachineCheckpoint): void => {
    ensureOpen();
    if (checkpoint.version !== CHECKPOINT_VERSION) {
      throw new Error(`Unsupported checkpoint version: ${checkpoint.version}`);
    }
    if (checkpoint.system !== N64_SYSTEM) {
      throw new Error(`Checkpoint system mismatch: ${checkpoint.system}`);
    }
    if (checkpoint.build !== build) {
      throw new Error(`Checkpoint build mismatch: ${checkpoint.build} !== ${build}`);
    }
    if (checkpoint.gameId !== options.gameId || checkpoint.contentId !== options.contentId) {
      throw new Error(`Checkpoint game mismatch: ${checkpoint.gameId} (${checkpoint.contentId})`);
    }
    if (!Number.isSafeInteger(checkpoint.frame) || checkpoint.frame < 0) {
      throw new Error(`Invalid checkpoint frame: ${checkpoint.frame}`);
    }
    const saved = saves.get(checkpoint);
    if (!saved) throw new Error('Unknown checkpoint for this machine');
    const ptr = exports.oc_checkpoint_alloc_sized(saved.stateBytes.byteLength);
    if (!ptr) throw new Error('Rust N64 checkpoint restore allocation failed');
    try {
      new Uint8Array(exports.memory.buffer, ptr, saved.stateBytes.byteLength).set(saved.stateBytes);
      const rc = exports.oc_restore_checkpoint_sized(handle, ptr, saved.stateBytes.byteLength);
      if (rc !== 0) throw new Error(`Rust N64 checkpoint restore failed (${rc})`);
    } finally {
      exports.oc_checkpoint_free_sized(ptr, saved.stateBytes.byteLength);
    }
    clearSnapRing();
    execFrameTags.fill(-1);
    execCount = 0;
    confFrameTags.fill(-1);
    confPads.fill(null);
    confWords.fill(0);
    consecutive1ViFboFrames = 0;
    prevViOrigin = -1;
    prevFrameDrawnColorBase = -1;
    confirmedFloor = saved.confirmedFloor;
    for (let s = 0; s < 4; s++) {
      confirmedBySlot[s]?.clear();
      latestConfirmedFrame[s] = -1;
      latestConfirmedPad[s] = null;
      latestConfirmedWord[s] = 0;
      confirmedWatermark[s] = confirmedFloor;
    }
    for (const s of activeSlots) {
      const inner = confirmedBySlot[s]!;
      const from = saved.confirmedInputs.get(s);
      if (from) {
        for (const [f, p] of from) {
          const cp = clonePad(p);
          inner.set(f, cp);
          if (f >= 0 && Number.isSafeInteger(f)) {
            const rIdx = s * confRingCap + (f & confRingMask);
            confFrameTags[rIdx] = f;
            confPads[rIdx] = cp;
            confWords[rIdx] = padInputToN64Word(cp);
          }
        }
      }
    }
    for (const [s, entry] of saved.latestConfirmed) {
      const p = clonePad(entry.pad);
      latestConfirmedFrame[s] = entry.frame;
      latestConfirmedPad[s] = p;
      latestConfirmedWord[s] = padInputToN64Word(p);
    }
    frame = saved.frame;
    pendingRollback = -1;
    haltMessage = null;
    lastSkipVi = -1;
    jitNeedsPrePoll = true;
    cachedImageData = null;
    gpuRenderer?.invalidateAll();
  };

  const step = (input: TickInput): MachineTickResult => {
    ensureOpen();
    let trStep0 = 0;
    let trGapMs = 0;
    let trTierBefore: WebGl2RdpQualityTier = gpuTier;
    let trGpuStats0: ReturnType<WebGl2RdpRenderer['getStats']> | null = null;
    if (traceEnabled) {
      trStep0 = perfNow();
      trGapMs = tracePrevStepEnd > 0 ? Math.max(0, trStep0 - tracePrevStepEnd) : 0;
      trTierBefore = gpuTier;
      trGpuStats0 = gpuRenderer?.getStats() ?? null;
      trChunkMs = 0;
      trChunks = 0;
      trHostReplayMs = 0;
      trReadbacks = 0;
      trGpuBatchMs = 0;
      trBatches = 0;
      trQueueBytes = 0;
      trPresentMs = 0;
      trFboHit = 0;
      trViScanMs = 0;
      trPresentRgbaMs = 0;
      trJitMs = 0;
      trRspJitNew = 0;
      trCpuJitNew = 0;
      trRollbackMs = 0;
      trReplayedFrames = 0;
      trAudioMs = 0;
      trSnapMs = 0;
      trTierChangeMs = 0;
    }
    const localPad = input.pads[localSlot] ?? ZERO_INPUT;
    feedConfirmed(localSlot, frame, localPad);
    const arrivals = input.arrivals;
    if (arrivals !== undefined) {
      for (let i = 0; i < arrivals.length; i++) {
        const arrival = arrivals[i];
        feedConfirmed(arrival.slot, arrival.frame, arrival.pad);
      }
    } else {
      for (let i = 0; i < remoteSlots.length; i++) {
        const slot = remoteSlots[i];
        const remotePad = input.pads[slot];
        if (remotePad) feedConfirmed(slot, frame, remotePad);
      }
    }

    if (pendingRollback >= 0) {
      const trRb0 = traceEnabled ? perfNow() : 0;
      const target = pendingRollback;
      pendingRollback = -1;
      const snapPtr = snapshotAt(target);
      if (!snapPtr) {
        failedRollbacks++;
        throw new Error(`Rollback target frame ${target} is outside retained window (head=${frame})`);
      }
      if (restoreSnap(handle, snapPtr) !== 0) {
        failedRollbacks++;
        throw new Error(`Rust N64 snapshot restore failed for frame ${target}`);
      }
      jitNeedsPrePoll = true;
      // Multi-VI games (MK64 2-VI: VI1=track, VI2=karts+?boxes; DKR 2-3 VI; GoldenEye 2-VI)
      // build one FBO across several VIs, so keep the 4-VI GPU replay window.
      // Proven 1-VI/frame double-buffered GPU games (e.g. Super Smash Bros. 60 Hz, where every VI
      // swaps vi.origin to the buffer just drawn on f-1) only need `frame - 1` + live `frame`
      // to keep both active FBOs 100% fresh and pixel-exact, cutting 4-tick rollback GPU work 60%.
      const gpuKeepVIs = consecutive1ViFboFrames >= 12 ? 1 : 4;
      const gpuReplayFrom = Math.max(target, frame - gpuKeepVIs);
      if (gpuReplayFrom > target) {
        gpuRenderer?.invalidateAll();
      }
      lastSnapFrame = target;
      rollbacks++;
      for (let f = target; f < frame; f++) {
        if (f > target) saveSnapshotAt(f);
        if (gpuRenderer && gpuReplayFrom > target && f === gpuReplayFrom) {
          // Force a full TMEM resync and drop stale host invalidations from skipped replay frames
          // when GPU submission resumes (gpuRenderer.invalidateAll() already cleared all FBOs).
          resetWorkerTmemFn?.(handle);
          if (pollInvalidatedFn) {
            while ((pollInvalidatedFn(handle) >>> 0) !== 0xffff_ffff) {}
          }
        }
        curFrameDrawnColorBase = -1;
        curFrameMultiColorTarget = false;
        curFrameHadReadback = false;
        executeSingleFrame(f, true, f < gpuReplayFrom);
        if (f >= gpuReplayFrom && curFrameDrawnColorBase >= 0) {
          prevFrameDrawnColorBase = curFrameDrawnColorBase;
        }
        replayFrames++;
        if (traceEnabled) trReplayedFrames++;
      }
      if (traceEnabled) trRollbackMs += perfNow() - trRb0;
    }

    if (remoteSlots.length > 0) {
      const trSn0 = traceEnabled ? perfNow() : 0;
      saveSnapshotAt(frame);
      if (traceEnabled) trSnapMs += perfNow() - trSn0;
    }
    curFrameDrawnColorBase = -1;
    curFrameMultiColorTarget = false;
    curFrameHadReadback = false;
    executeSingleFrame(frame, false, false);
    frame += 1;
    advancedCount += 1;

    const checkpointHash =
      frame % hashInterval === 0 ? Number(BigInt.asUintN(32, digestFn(handle))) >>> 0 : null;

    const trAu0 = traceEnabled ? perfNow() : 0;
    const audio = presentAudio();
    if (traceEnabled) trAudioMs += perfNow() - trAu0;
    const picture = presentPicture();
    recordLiveFramePerf(lastStepCpuMs, lastStepGpuMs);

    if (traceEnabled) {
      const trStepEnd = perfNow();
      tracePrevStepEnd = trStepEnd;
      const trGpuStats1 = gpuRenderer?.getStats() ?? null;
      const prof = exports.oc_profile_stat;
      const cpuSteps = prof ? Number(prof(handle, 0)) : 0;
      const idleSteps = prof ? Number(prof(handle, 1)) : 0;
      const rspSteps = prof ? Number(prof(handle, 2)) : 0;
      const rdpCmds = prof ? Number(prof(handle, 4)) : 0;
      const sample: RustN64StepTraceSample = {
        frame,
        stepMs: round3(trStepEnd - trStep0),
        gapMs: round3(trGapMs),
        chunkMs: round3(trChunkMs),
        chunks: trChunks,
        hostReplayMs: round3(trHostReplayMs),
        readbacks: trReadbacks,
        gpuBatchMs: round3(trGpuBatchMs),
        batches: trBatches,
        queueBytes: trQueueBytes,
        presentMs: round3(trPresentMs),
        fboHit: trFboHit,
        viScanMs: round3(trViScanMs),
        presentRgbaMs: round3(trPresentRgbaMs),
        jitMs: round3(trJitMs),
        rspJitNew: trRspJitNew,
        cpuJitNew: trCpuJitNew,
        rollbackMs: round3(trRollbackMs),
        replayedFrames: trReplayedFrames,
        audioMs: round3(trAudioMs),
        snapMs: round3(trSnapMs),
        tierChangeMs: round3(trTierChangeMs),
        tierBefore: trTierBefore,
        tierAfter: gpuTier,
        draws: trGpuStats0 && trGpuStats1 ? trGpuStats1.draws - trGpuStats0.draws : 0,
        glDrawCalls: trGpuStats0 && trGpuStats1 ? trGpuStats1.glDrawCalls - trGpuStats0.glDrawCalls : 0,
        flushes: trGpuStats0 && trGpuStats1 ? (trGpuStats1.flushes ?? 0) - (trGpuStats0.flushes ?? 0) : 0,
        fbAttaches: trGpuStats0 && trGpuStats1 ? (trGpuStats1.fbAttaches ?? 0) - (trGpuStats0.fbAttaches ?? 0) : 0,
        clears: trGpuStats0 && trGpuStats1 ? (trGpuStats1.clears ?? 0) - (trGpuStats0.clears ?? 0) : 0,
        cpuActive: Math.max(0, cpuSteps - idleSteps),
        idleSteps,
        rspSteps,
        rdpCmds,
      };
      traceTotalSteps++;
      if (traceMaxSamples > 0) {
        if (traceSamples.length >= traceMaxSamples) {
          traceSamples[traceHead] = sample;
          traceHead = (traceHead + 1) % traceMaxSamples;
          traceDroppedSteps++;
        } else {
          traceSamples.push(sample);
        }
      } else {
        traceDroppedSteps++;
      }
      if (
        traceWorst.length < traceWorstCount ||
        sample.stepMs > traceWorst[traceWorst.length - 1].stepMs
      ) {
        let pos = traceWorst.length;
        while (pos > 0 && sample.stepMs > traceWorst[pos - 1].stepMs) pos--;
        traceWorst.splice(pos, 0, sample);
        if (traceWorst.length > traceWorstCount) traceWorst.length = traceWorstCount;
      }
      if (sample.tierBefore !== sample.tierAfter && traceTierTransitions.length < 64) {
        traceTierTransitions.push(sample);
      }
      traceOnSample?.(sample);
    }

    return {
      advanced: true,
      replaying: false,
      frame,
      confirmed: isLiveStateConfirmed(),
      audio,
      picture,
      checkpointHash,
    };
  };

  const diagnostics = (): RustN64Diagnostics => {
    const cpuS = ringStats(cpuRing, perfRingCount);
    const gpuS = ringStats(gpuRing, perfRingCount);
    const gpuStats = gpuRenderer?.getStats();
    return {
      frame,
      advanced: advancedCount,
      rollbacks,
      replayFrames,
      stalls: 0,
      confirmed: isLiveStateConfirmed(),
      failedRollbacks,
      rdpWorkers: rdpPool ? rdpPool.workers : 0,
      rspJitActive: rspJitDisabled ? 0 : 1,
      rspJitModules: rspJitCache.size,
      cpuP50Ms: round1(cpuS.p50),
      cpuP95Ms: round1(cpuS.p95),
      gpuP50Ms: round1(gpuS.p50),
      gpuP95Ms: round1(gpuS.p95),
      gpuTier: gpuStats ? gpuStats.qualityTier : undefined,
      gpuScale: gpuStats ? gpuStats.scale : undefined,
      gpuFastTex: gpuStats ? (gpuStats.fastTex ? 1 : 0) : undefined,
      gpuTierChanges: gpuStats ? gpuTierChanges : undefined,
      ...(traceEnabled
        ? {
            stepTrace: {
              totalSteps: traceTotalSteps,
              droppedSteps: traceDroppedSteps,
              samples: traceSamples.slice(traceHead).concat(traceSamples.slice(0, traceHead)),
              worst: [...traceWorst],
              tierTransitions: [...traceTierTransitions],
            },
          }
        : {}),
    };
  };

  const exportCheckpointBytes = (): Uint8Array => {
    ensureOpen();
    const size = exports.oc_machine_checkpoint_size(handle);
    const ptr = exports.oc_checkpoint_alloc_sized(size);
    if (!ptr) throw new Error('Rust N64 checkpoint allocation failed');
    try {
      const rc = exports.oc_write_checkpoint_sized(handle, ptr, size);
      if (rc !== 0) throw new Error(`Rust N64 checkpoint write failed (${rc})`);
      return new Uint8Array(exports.memory.buffer, ptr, size).slice();
    } finally {
      exports.oc_checkpoint_free_sized(ptr, size);
    }
  };

  const importCheckpointBytes = (
    bytes: Uint8Array,
    targetFrame?: number,
    options?: { readonly allPeersRewind?: boolean },
  ): void => {
    ensureOpen();
    if (!(bytes instanceof Uint8Array) || bytes.byteLength === 0) {
      throw new Error('Invalid Rust N64 checkpoint bytes');
    }
    if (
      targetFrame !== undefined &&
      (!Number.isSafeInteger(targetFrame) ||
        targetFrame < 0 ||
        !Number.isSafeInteger(targetFrame + delay))
    ) {
      throw new Error(`Invalid checkpoint targetFrame: ${targetFrame}`);
    }
    const ptr = exports.oc_checkpoint_alloc_sized(bytes.byteLength);
    if (!ptr) throw new Error('Rust N64 checkpoint restore allocation failed');
    try {
      new Uint8Array(exports.memory.buffer, ptr, bytes.byteLength).set(bytes);
      const rc = exports.oc_restore_checkpoint_sized(handle, ptr, bytes.byteLength);
      if (rc !== 0) throw new Error(`Rust N64 checkpoint restore failed (${rc})`);
    } finally {
      exports.oc_checkpoint_free_sized(ptr, bytes.byteLength);
    }
    clearSnapRing();
    execFrameTags.fill(-1);
    execCount = 0;
    confFrameTags.fill(-1);
    confPads.fill(null);
    confWords.fill(0);
    consecutive1ViFboFrames = 0;
    prevViOrigin = -1;
    prevFrameDrawnColorBase = -1;
    if (targetFrame !== undefined) frame = targetFrame;
    // The imported checkpoint is a confirmed boundary at `frame`. Default to `confirmedFloor = frame`
    // so a single peer reconnecting mid-match with `delay > 0` does not falsely report `confirmed: true`
    // while in-flight inputs from `[frame - delay, frame)` are still missing (host must resend them).
    // Only advance the floor to `frame + delay` when the caller explicitly states that every peer
    // rewound to the same checkpoint (`allPeersRewind: true`).
    confirmedFloor = options?.allPeersRewind ? frame + delay : frame;
    for (let s = 0; s < 4; s++) {
      confirmedBySlot[s]?.clear();
      latestConfirmedFrame[s] = -1;
      latestConfirmedPad[s] = null;
      latestConfirmedWord[s] = 0;
      confirmedWatermark[s] = confirmedFloor;
    }
    pendingRollback = -1;
    haltMessage = null;
    lastSkipVi = -1;
    jitNeedsPrePoll = true;
    cachedImageData = null;
    gpuRenderer?.invalidateAll();
  };

  const wasmMemoryBytes = (): number => exports.memory.buffer.byteLength;

  const applyRamPatches = (patches: readonly { address: number; width: 1 | 2; value: number }[]): void => {
    if (closed || !patches.length) return;
    // @ref LLP 0006#d5 — Raw Wasm stores leave decoded instructions and page hashes stale.
    if (!exports.oc_patch_ram) throw new Error('RAM patches require an updated Long Couch 64 Wasm module');
    for (const p of patches) {
      if (Number.isInteger(p.address) && p.address >= 0 && p.address < ramSize) {
        exports.oc_patch_ram(handle, p.address, p.width, p.value);
      }
    }
  };

  const setRumblePakMask = (mask: number): void => {
    if (closed) return;
    exports.oc_set_rumble_pak_mask?.(handle, (mask | 0) & 0x0f);
  };

  const rumbleState = (): number => {
    if (closed || !exports.oc_rumble_state) return 0;
    return exports.oc_rumble_state(handle) & 0x0f;
  };

  return {
    info,
    get frame() {
      return frame;
    },
    step,
    memory(name: MemoryRegionName) {
      return name === 'rdram' ? rdramRegion : null;
    },
    captureCheckpoint,
    restoreCheckpoint,
    exportCheckpointBytes,
    async checkpointDigest() {
      const bytes = new Uint8Array(await rdramRegion.sha256!());
      return Array.from(bytes, b => b.toString(16).padStart(2, '0')).join('');
    },
    importCheckpointBytes,
    wasmMemoryBytes,
    applyRamPatches,
    setRumblePakMask,
    rumbleState,
    diagnostics,
    close() {
      if (closed) return;
      closed = true;
      if (
        adaptiveGpuEnabled &&
        typeof document !== 'undefined' &&
        typeof document.removeEventListener === 'function'
      ) {
        document.removeEventListener('visibilitychange', onVisibilityChange);
      }
      if (rdpPool) {
        rdpPool.close();
        rdpPool = null;
      }
      clearSnapRing();
      exports.oc_free(handle);
      handle = 0;
      rspJitReady.clear();
      cpuJitReady.clear();
      rspJitCache.clear();
      cpuJitCache.clear();
      confPads.fill(null);
      latestConfirmedPad.fill(null);
      for (let s = 0; s < 4; s++) confirmedBySlot[s]?.clear();
      cachedImageData = null;
      cachedSwPicture = null;
      cachedWasmBuf = null;
      cachedWasmU8 = null;
      cachedWasmI16 = null;
      cachedWasmI32 = null;
      cachedRamViewBuf = null;
      cachedRamView = null;
    },
  };
}
