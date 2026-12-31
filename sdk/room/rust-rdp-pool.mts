/**
 * SharedArrayBuffer Worker Pool for Long Couch 64's parallel scanline-band software RDP.
 *
 * Keeps CPU + RSP on Core 0 while `W` independent workers rasterize 8-row interleaved
 * scanline strips `(y >> 3) % W == workerId` concurrently on Cores `1..W`.
 * Produces 100% bit-exact RDRAM, hidden bits, and VI scanouts matching single-threaded execution.
 */

// SharedArrayBuffer layout (must match sdk/play/rust-rdp-worker.js).
const CTRL_WAKE_SEQ = 0;
const CTRL_CMD_WRITE = 1;
const CTRL_BATCH_ID = 2;
const CTRL_SYNC_GEN = 3;
const CTRL_DONE_COUNT = 4;
const CTRL_ERR_FLAG = 5;
const CTRL_SHUTDOWN = 6;
const CTRL_READY_COUNT = 7;
const CTRL_C_BASE = 8;
const CTRL_Z_BASE = 9;
const CTRL_HAS_Z = 10;
const CTRL_FB_W = 11;
const CTRL_BATCH_ROWS = 12;
const CTRL_H_FLAGS = 13; // bit 0 = hfb default 3s, bit 1 = hzb default 3s, bit 2 = fb uniform u32, bit 3 = zb uniform u32
const CTRL_FILL_C = 14;
const CTRL_FILL_Z = 15;
const CTRL_DIRTY_BASE = 16;

const CMD_OFFSET = 256;
const CMD_BYTES = 2 * 1024 * 1024;
const FB_OFFSET = CMD_OFFSET + CMD_BYTES;
const FB_BYTES = 640 * 512 * 2;
const ZB_OFFSET = FB_OFFSET + FB_BYTES;
const ZB_BYTES = 640 * 512 * 2;
const HFB_OFFSET = ZB_OFFSET + ZB_BYTES;
const HFB_BYTES = 640 * 512;
const HZB_OFFSET = HFB_OFFSET + HFB_BYTES;
const HZB_BYTES = 640 * 512;
const TOTAL_SAB_BYTES = HZB_OFFSET + HZB_BYTES;

const STRIP_ROWS = 8;
const MAX_WORKERS = 8;

const CHUNK_DONE = 0;
const CHUNK_PUSH = 1;
const CHUNK_SYNC = 2;

export interface ParallelRdpHostExports {
  readonly memory: WebAssembly.Memory;
  oc_ram_ptr(m: number): number;
  oc_ram_ptr_mut(m: number): number;
  oc_ram_bytes(m: number): number;
  oc_rdp_parallel_enable(m: number, enabled: number): number;
  oc_rdp_begin_frame(m: number, pad: number, budget: number, foldIdle: number): number;
  oc_rdp_step_chunk(m: number): number;
  oc_rdp_frame_steps(m: number): bigint;
  oc_rdp_queue_ptr(m: number): number;
  oc_rdp_queue_len(m: number): number;
  oc_rdp_queue_clear(m: number): void;
  oc_rdp_batch_meta(m: number, field: number): number;
  oc_rdp_hidden_tmp_ptr(m: number, minBytes: number): number;
  oc_rdp_hidden_is_default?(m: number, baseWord: number, count: number): number;
  oc_rdp_ram_is_uniform_u32?(m: number, byteBase: number, byteLen: number): number;
  oc_rdp_copy_hidden_out(m: number, baseWord: number, count: number): void;
  oc_rdp_copy_hidden_in(m: number, baseWord: number, count: number): void;
  oc_rdp_sync_done(m: number, cLo: number, cHi: number, zLo: number, zHi: number): void;
}

export function hasParallelRdpExports(raw: Record<string, unknown>): raw is Record<string, unknown> & ParallelRdpHostExports {
  return (
    typeof raw.oc_ram_ptr_mut === 'function' &&
    typeof raw.oc_rdp_parallel_enable === 'function' &&
    typeof raw.oc_rdp_begin_frame === 'function' &&
    typeof raw.oc_rdp_step_chunk === 'function' &&
    typeof raw.oc_rdp_frame_steps === 'function' &&
    typeof raw.oc_rdp_queue_ptr === 'function' &&
    typeof raw.oc_rdp_queue_len === 'function' &&
    typeof raw.oc_rdp_queue_clear === 'function' &&
    typeof raw.oc_rdp_batch_meta === 'function' &&
    typeof raw.oc_rdp_hidden_tmp_ptr === 'function' &&
    typeof raw.oc_rdp_copy_hidden_out === 'function' &&
    typeof raw.oc_rdp_copy_hidden_in === 'function' &&
    typeof raw.oc_rdp_sync_done === 'function'
  );
}

export function canUseParallelRdp(): boolean {
  if (typeof SharedArrayBuffer === 'undefined' || typeof Atomics === 'undefined') {
    return false;
  }
  // Browsers require crossOriginIsolated (COOP + COEP) for SharedArrayBuffer.
  if (typeof Worker !== 'undefined') {
    return Boolean((globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated);
  }
  // Node.js worker_threads always supports SharedArrayBuffer.
  const proc = (globalThis as { process?: { versions?: { node?: string } } }).process;
  return Boolean(proc?.versions?.node);
}

export function defaultRdpWorkerCount(): number {
  if (!canUseParallelRdp()) return 0;
  // In browsers, use `navigator.hardwareConcurrency` (leave Core 0 for CPU+RSP+audio).
  // 4-core iPad -> 3 workers; 8+ core desktop -> 3 workers (optimal balance).
  if (typeof navigator !== 'undefined' && typeof navigator.hardwareConcurrency === 'number') {
    const cores = navigator.hardwareConcurrency;
    if (cores < 3) return 0;
    return Math.min(3, cores - 1);
  }
  return 0;
}

export interface OpenRustRdpPoolOptions {
  readonly wasmBytes?: Uint8Array | ArrayBuffer;
  readonly wasmUrl?: string;
  readonly workerUrl?: string;
  readonly ramBytes: number;
  readonly workers: number;
}

export interface RustRdpPoolStats {
  readonly workers: number;
  readonly batches: number;
  readonly pushes: number;
  readonly syncs: number;
}

export interface RustRdpPool {
  readonly workers: number;
  stepFrame(
    ex: ParallelRdpHostExports,
    handle: number,
    pad0: number,
    budget: number,
    foldIdle: boolean,
  ): bigint;
  stats(): RustRdpPoolStats;
  close(): void;
}

interface WorkerHandle {
  terminate(): void;
}

export async function openRustRdpPool(options: OpenRustRdpPoolOptions): Promise<RustRdpPool | null> {
  const workers = Math.max(0, Math.min(MAX_WORKERS, Math.trunc(options.workers)));
  if (workers < 2 || !canUseParallelRdp()) return null;

  let sab: SharedArrayBuffer;
  try {
    sab = new SharedArrayBuffer(TOTAL_SAB_BYTES);
  } catch {
    return null;
  }

  const ctrl = new Int32Array(sab, 0, 64);
  const sabCmds = new Uint8Array(sab, CMD_OFFSET, CMD_BYTES);
  const sabFb = new Uint8Array(sab, FB_OFFSET, FB_BYTES);
  const sabZb = new Uint8Array(sab, ZB_OFFSET, ZB_BYTES);
  const sabHfb = new Uint8Array(sab, HFB_OFFSET, HFB_BYTES);
  const sabHzb = new Uint8Array(sab, HZB_OFFSET, HZB_BYTES);

  // Check whether Atomics.wait is permitted on this thread (true in Node / Worker, false on browser Window).
  let canAtomicsWait = false;
  try {
    Atomics.wait(ctrl, CTRL_ERR_FLAG, 999, 0);
    canAtomicsWait = true;
  } catch {
    canAtomicsWait = false;
  }

  const handles: WorkerHandle[] = [];
  const readyPromises: Promise<void>[] = [];
  let closed = false;
  let workerError: string | null = null;

  const failPool = (reason: string): void => {
    if (workerError === null) workerError = reason;
    Atomics.store(ctrl, CTRL_ERR_FLAG, 1);
    Atomics.notify(ctrl, CTRL_DONE_COUNT);
    Atomics.notify(ctrl, CTRL_READY_COUNT);
  };

  const wasmCopy =
    options.wasmBytes instanceof Uint8Array
      ? options.wasmBytes
      : options.wasmBytes instanceof ArrayBuffer
        ? new Uint8Array(options.wasmBytes)
        : undefined;

  try {
    if (typeof Worker !== 'undefined') {
      const workerUrl = options.workerUrl ?? new URL('../play/rust-rdp-worker.js', import.meta.url);
      for (let i = 0; i < workers; i++) {
        const w = new Worker(workerUrl);
        handles.push(w);
        readyPromises.push(
          new Promise<void>((resolve, reject) => {
            let settled = false;
            const onMsg = (ev: MessageEvent) => {
              const d = ev.data;
              if (!d) return;
              if (d.type === 'ready') {
                if (!settled) {
                  settled = true;
                  resolve();
                }
              } else if (d.type === 'error') {
                const msg = String(d.error || 'RDP worker error');
                failPool(msg);
                if (!settled) {
                  settled = true;
                  reject(new Error(msg));
                }
              }
            };
            w.addEventListener('message', onMsg);
            w.addEventListener('error', (err) => {
              const msg = err.message || String(err.error ?? 'RDP worker error');
              failPool(msg);
              if (!settled) {
                settled = true;
                reject(err.error ?? new Error(msg));
              }
            });
            w.addEventListener('messageerror', () => {
              const msg = `RDP worker ${i} message deserialization error`;
              failPool(msg);
              if (!settled) {
                settled = true;
                reject(new Error(msg));
              }
            });
            w.postMessage({
              type: 'init',
              sab,
              workerId: i,
              workers,
              ramBytes: options.ramBytes,
              wasmBytes: wasmCopy,
              wasmUrl: wasmCopy ? undefined : options.wasmUrl,
            });
          }),
        );
      }
    } else {
      // Node.js worker_threads path (hidden from browser esbuild static resolution).
      const wtName = 'node:worker_threads';
      const urlName = 'node:url';
      const wt = (await import(wtName)) as {
        Worker: new (
          filename: string | URL,
          opts?: { workerData?: unknown },
        ) => {
          on(ev: string, fn: (...args: unknown[]) => void): void;
          once(ev: string, fn: (...args: unknown[]) => void): void;
          terminate(): Promise<number>;
        };
      };
      const workerFile =
        options.workerUrl ??
        (() => {
          // Resolve sibling ../play/rust-rdp-worker.js relative to this module.
          return new URL('../play/rust-rdp-worker.js', import.meta.url);
        })();
      void urlName;
      for (let i = 0; i < workers; i++) {
        const w = new wt.Worker(workerFile, {
          workerData: {
            type: 'init',
            sab,
            workerId: i,
            workers,
            ramBytes: options.ramBytes,
            wasmBytes: wasmCopy,
          },
        });
        handles.push({
          terminate() {
            void w.terminate();
          },
        });
        readyPromises.push(
          new Promise<void>((resolve, reject) => {
            let settled = false;
            w.on('message', (d: unknown) => {
              const m = d as { type?: string; error?: string } | null;
              if (m?.type === 'ready') {
                if (!settled) {
                  settled = true;
                  resolve();
                }
              } else if (m?.type === 'error' || !settled) {
                const msg = String(m?.error || 'Node RDP worker error');
                failPool(msg);
                if (!settled) {
                  settled = true;
                  reject(new Error(msg));
                }
              }
            });
            w.on('error', (err: unknown) => {
              const e = err instanceof Error ? err : new Error(String(err));
              failPool(e.message);
              if (!settled) {
                settled = true;
                reject(e);
              }
            });
            w.on('messageerror', (err: unknown) => {
              const msg = `Node RDP worker ${i} message error: ${String(err)}`;
              failPool(msg);
              if (!settled) {
                settled = true;
                reject(new Error(msg));
              }
            });
            w.on('exit', (code: unknown) => {
              if (closed) return;
              const msg = `Node RDP worker ${i} exited unexpectedly (code ${String(code)})`;
              failPool(msg);
              if (!settled) {
                settled = true;
                reject(new Error(msg));
              }
            });
          }),
        );
      }
    }

    await Promise.all(readyPromises);
  } catch {
    closed = true;
    Atomics.store(ctrl, CTRL_SHUTDOWN, 1);
    Atomics.add(ctrl, CTRL_WAKE_SEQ, 1);
    Atomics.notify(ctrl, CTRL_WAKE_SEQ);
    Atomics.notify(ctrl, CTRL_DONE_COUNT);
    for (const h of handles) {
      try {
        h.terminate();
      } catch {}
    }
    return null;
  }

  let batchId = 0;
  let syncGen = 0;
  let cmdWrite = 0;
  let totalBatches = 0;
  let totalPushes = 0;
  let totalSyncs = 0;

  function pushStaged(ex: ParallelRdpHostExports, handle: number, wake: boolean): void {
    const needInitFb = ex.oc_rdp_batch_meta(handle, 5) !== 0;
    const len = ex.oc_rdp_queue_len(handle) >>> 0;

    if (needInitFb) {
      const cBase = ex.oc_rdp_batch_meta(handle, 0) >>> 0;
      const zBase = ex.oc_rdp_batch_meta(handle, 1) >>> 0;
      const hasZ = ex.oc_rdp_batch_meta(handle, 2) !== 0;
      const fbW = ex.oc_rdp_batch_meta(handle, 3) >>> 0;
      const batchRows = ex.oc_rdp_batch_meta(handle, 4) >>> 0;
      const fbPixels = fbW * batchRows;
      const fbBytes = fbPixels * 2;
      if (fbBytes > FB_BYTES || fbPixels > HFB_BYTES) {
        ex.oc_rdp_queue_clear(handle);
        throw new RangeError(`Parallel RDP batch framebuffer (${fbW}x${batchRows}) exceeds SAB capacity`);
      }
      if (len > CMD_BYTES) {
        ex.oc_rdp_queue_clear(handle);
        throw new RangeError(`Parallel RDP command batch (${len} bytes) exceeds SAB capacity (${CMD_BYTES})`);
      }

      // Copy Host hidden bits into SAB only when non-default (allocates hidden_tmp BEFORE reading hRam view).
      const checkDef = ex.oc_rdp_hidden_is_default;
      const hfbDefault = checkDef ? checkDef(handle, cBase >>> 1, fbPixels) !== 0 : false;
      if (!hfbDefault) {
        const hTmpPtr = ex.oc_rdp_hidden_tmp_ptr(handle, fbPixels);
        ex.oc_rdp_copy_hidden_out(handle, cBase >>> 1, fbPixels);
        sabHfb.set(new Uint8Array(ex.memory.buffer, hTmpPtr, fbPixels), 0);
      }

      let hzbDefault = false;
      if (hasZ) {
        hzbDefault = checkDef ? checkDef(handle, zBase >>> 1, fbPixels) !== 0 : false;
        if (!hzbDefault) {
          const hTmpPtrZ = ex.oc_rdp_hidden_tmp_ptr(handle, fbPixels);
          ex.oc_rdp_copy_hidden_out(handle, zBase >>> 1, fbPixels);
          sabHzb.set(new Uint8Array(ex.memory.buffer, hTmpPtrZ, fbPixels), 0);
        }
      }

      // Copy Host FB/ZB RDRAM into SAB unless uniform 32-bit fill (workers splat in place).
      const checkUniform = ex.oc_rdp_ram_is_uniform_u32;
      const fbUniform = checkUniform ? checkUniform(handle, cBase, fbBytes) !== 0 : false;
      const zbUniform = hasZ && checkUniform ? checkUniform(handle, zBase, fbBytes) !== 0 : false;
      const hRamPtr = ex.oc_ram_ptr(handle);
      const ramBytes = ex.oc_ram_bytes(handle);
      const hRam = new Uint8Array(ex.memory.buffer, hRamPtr, ramBytes);
      let fillC = 0;
      if (fbUniform) {
        fillC = new DataView(ex.memory.buffer, hRamPtr + cBase, 4).getUint32(0, true);
      } else {
        sabFb.set(hRam.subarray(cBase, cBase + fbBytes), 0);
      }
      let fillZ = 0;
      if (hasZ) {
        if (zbUniform) {
          fillZ = new DataView(ex.memory.buffer, hRamPtr + zBase, 4).getUint32(0, true);
        } else {
          sabZb.set(hRam.subarray(zBase, zBase + fbBytes), 0);
        }
      }

      // Copy first chunk of commands at offset 0 of sabCmds.
      cmdWrite = 0;
      if (len > 0) {
        const qPtr = ex.oc_rdp_queue_ptr(handle);
        sabCmds.set(new Uint8Array(ex.memory.buffer, qPtr, len), 0);
        cmdWrite = len;
      }
      ex.oc_rdp_queue_clear(handle);

      Atomics.store(ctrl, CTRL_C_BASE, cBase | 0);
      Atomics.store(ctrl, CTRL_Z_BASE, zBase | 0);
      Atomics.store(ctrl, CTRL_HAS_Z, hasZ ? 1 : 0);
      Atomics.store(ctrl, CTRL_FB_W, fbW | 0);
      Atomics.store(ctrl, CTRL_BATCH_ROWS, batchRows | 0);
      Atomics.store(ctrl, CTRL_FILL_C, fillC | 0);
      Atomics.store(ctrl, CTRL_FILL_Z, fillZ | 0);
      Atomics.store(
        ctrl,
        CTRL_H_FLAGS,
        (hfbDefault ? 1 : 0) | (hzbDefault ? 2 : 0) | (fbUniform ? 4 : 0) | (zbUniform ? 8 : 0),
      );
      Atomics.store(ctrl, CTRL_CMD_WRITE, cmdWrite | 0);
      batchId = (batchId + 1) | 0;
      if (batchId === 0) batchId = 1;
      Atomics.store(ctrl, CTRL_BATCH_ID, batchId);
      totalBatches++;
    } else {
      if (len > 0) {
        if (cmdWrite + len > CMD_BYTES) {
          ex.oc_rdp_queue_clear(handle);
          throw new RangeError(
            `Parallel RDP command stream (${cmdWrite + len} bytes) exceeds SAB capacity (${CMD_BYTES})`,
          );
        }
        const qPtr = ex.oc_rdp_queue_ptr(handle);
        sabCmds.set(new Uint8Array(ex.memory.buffer, qPtr, len), cmdWrite);
        cmdWrite += len;
        Atomics.store(ctrl, CTRL_CMD_WRITE, cmdWrite | 0);
      }
      ex.oc_rdp_queue_clear(handle);
    }

    if (wake) {
      Atomics.add(ctrl, CTRL_WAKE_SEQ, 1);
      Atomics.notify(ctrl, CTRL_WAKE_SEQ);
    }
  }

  function workerFailureError(): Error {
    return new Error(
      workerError
        ? `Parallel RDP worker failed: ${workerError}`
        : 'Parallel RDP worker reported an execution error',
    );
  }

  function waitForAllWorkers(): void {
    const deadline = Date.now() + 10_000;
    while (true) {
      if (closed) throw new Error('Parallel RDP pool is closed');
      const done = Atomics.load(ctrl, CTRL_DONE_COUNT);
      if (done >= workers) return;
      if (Atomics.load(ctrl, CTRL_ERR_FLAG) !== 0) {
        throw workerFailureError();
      }
      if (canAtomicsWait) {
        const res = Atomics.wait(ctrl, CTRL_DONE_COUNT, done, 5000);
        if (res === 'timed-out' && Date.now() > deadline) {
          throw new Error('Parallel RDP worker sync timed out');
        }
      } else if (Date.now() > deadline) {
        throw new Error('Parallel RDP worker sync timed out');
      }
    }
  }

  function syncBarrier(ex: ParallelRdpHostExports, handle: number): void {
    const cBase = ex.oc_rdp_batch_meta(handle, 0) >>> 0;
    const zBase = ex.oc_rdp_batch_meta(handle, 1) >>> 0;
    const hasZ = ex.oc_rdp_batch_meta(handle, 2) !== 0;
    const fbW = ex.oc_rdp_batch_meta(handle, 3) >>> 0;
    const batchRows = ex.oc_rdp_batch_meta(handle, 4) >>> 0;
    const rowBytes = fbW * 2;
    const numStrips = Math.ceil(batchRows / STRIP_ROWS);

    // Push remaining commands (and init FB if the batch hadn't pushed yet), without double-notifying.
    pushStaged(ex, handle, false);

    Atomics.store(ctrl, CTRL_DONE_COUNT, 0);
    syncGen = (syncGen + 1) | 0;
    if (syncGen === 0) syncGen = 1;
    Atomics.store(ctrl, CTRL_SYNC_GEN, syncGen);
    Atomics.add(ctrl, CTRL_WAKE_SEQ, 1);
    Atomics.notify(ctrl, CTRL_WAKE_SEQ);

    waitForAllWorkers();

    if (Atomics.load(ctrl, CTRL_ERR_FLAG) !== 0) {
      throw workerFailureError();
    }

    // Collect combined dirty strip masks across all workers.
    let allDcLo = 0;
    let allDcHi = 0;
    let allDzLo = 0;
    let allDzHi = 0;
    for (let i = 0; i < workers; i++) {
      const base = CTRL_DIRTY_BASE + i * 4;
      allDcLo |= Atomics.load(ctrl, base);
      allDcHi |= Atomics.load(ctrl, base + 1);
      allDzLo |= Atomics.load(ctrl, base + 2);
      allDzHi |= Atomics.load(ctrl, base + 3);
    }

    let cMin = 0xffffffff;
    let cMax = 0;
    let zMin = 0xffffffff;
    let zMax = 0;

    // 1. Merge dirty RDRAM strips from SAB back into Host RDRAM (zero Wasm calls inside loop).
    if (allDcLo !== 0 || allDcHi !== 0 || (hasZ && (allDzLo !== 0 || allDzHi !== 0))) {
      // 1. Merge dirty RDRAM strips from SAB back into Host RDRAM, coalescing contiguous runs.
      const hRamPtr = ex.oc_ram_ptr_mut(handle);
      const ramBytes = ex.oc_ram_bytes(handle);
      const hRam = new Uint8Array(ex.memory.buffer, hRamPtr, ramBytes);
      const mergeRamRuns = (loMask: number, hiMask: number, baseByte: number, src: Uint8Array): [number, number] => {
        let minA = 0xffffffff;
        let maxA = 0;
        let s = 0;
        while (s < numStrips) {
          const hit = s < 32 ? (loMask & (1 << s)) !== 0 : (hiMask & (1 << (s - 32))) !== 0;
          if (!hit) {
            s++;
            continue;
          }
          const s0 = s;
          while (
            s < numStrips &&
            (s < 32 ? (loMask & (1 << s)) !== 0 : (hiMask & (1 << (s - 32))) !== 0)
          ) {
            s++;
          }
          const r0 = s0 * STRIP_ROWS;
          const r1 = Math.min(s * STRIP_ROWS, batchRows);
          const offB = r0 * rowBytes;
          const lenB = (r1 - r0) * rowBytes;
          hRam.set(src.subarray(offB, offB + lenB), baseByte + offB);
          if (baseByte + offB < minA) minA = baseByte + offB;
          if (baseByte + offB + lenB > maxA) maxA = baseByte + offB + lenB;
        }
        return [minA, maxA];
      };
      if (allDcLo !== 0 || allDcHi !== 0) {
        [cMin, cMax] = mergeRamRuns(allDcLo, allDcHi, cBase, sabFb);
      }
      if (hasZ && (allDzLo !== 0 || allDzHi !== 0)) {
        [zMin, zMax] = mergeRamRuns(allDzLo, allDzHi, zBase, sabZb);
      }

      // 2. Merge dirty hidden-bit strips back into Host `rdp.hidden`, coalescing contiguous runs.
      const mergeHiddenRuns = (loMask: number, hiMask: number, baseWord: number, src: Uint8Array) => {
        let s = 0;
        while (s < numStrips) {
          const hit = s < 32 ? (loMask & (1 << s)) !== 0 : (hiMask & (1 << (s - 32))) !== 0;
          if (!hit) {
            s++;
            continue;
          }
          const s0 = s;
          while (
            s < numStrips &&
            (s < 32 ? (loMask & (1 << s)) !== 0 : (hiMask & (1 << (s - 32))) !== 0)
          ) {
            s++;
          }
          const r0 = s0 * STRIP_ROWS;
          const r1 = Math.min(s * STRIP_ROWS, batchRows);
          const offP = r0 * fbW;
          const lenP = (r1 - r0) * fbW;
          const hTmpPtr = ex.oc_rdp_hidden_tmp_ptr(handle, lenP);
          new Uint8Array(ex.memory.buffer, hTmpPtr, lenP).set(src.subarray(offP, offP + lenP));
          ex.oc_rdp_copy_hidden_in(handle, baseWord + offP, lenP);
        }
      };
      if (allDcLo !== 0 || allDcHi !== 0) {
        mergeHiddenRuns(allDcLo, allDcHi, cBase >>> 1, sabHfb);
      }
      if (hasZ && (allDzLo !== 0 || allDzHi !== 0)) {
        mergeHiddenRuns(allDzLo, allDzHi, zBase >>> 1, sabHzb);
      }
    }

    ex.oc_rdp_sync_done(handle, cMax > 0 ? cMin : 0, cMax, zMax > 0 ? zMin : 0, zMax);
    totalSyncs++;
  }

  return {
    workers,
    stepFrame(ex, handle, pad0, budget, foldIdle): bigint {
      if (closed) throw new Error('Parallel RDP pool is closed');
      if (Atomics.load(ctrl, CTRL_ERR_FLAG) !== 0) {
        throw workerFailureError();
      }
      if (ex.oc_rdp_begin_frame(handle, pad0, budget, foldIdle ? 1 : 0) !== 0) {
        return -1n;
      }
      while (true) {
        const st = ex.oc_rdp_step_chunk(handle);
        if (st === CHUNK_DONE) {
          return ex.oc_rdp_frame_steps(handle);
        }
        if (st === CHUNK_PUSH) {
          totalPushes++;
          pushStaged(ex, handle, true);
        } else if (st === CHUNK_SYNC) {
          syncBarrier(ex, handle);
        } else {
          return -1n;
        }
      }
    },
    stats(): RustRdpPoolStats {
      return {
        workers,
        batches: totalBatches,
        pushes: totalPushes,
        syncs: totalSyncs,
      };
    },
    close(): void {
      if (closed) return;
      closed = true;
      Atomics.store(ctrl, CTRL_SHUTDOWN, 1);
      Atomics.add(ctrl, CTRL_WAKE_SEQ, 1);
      Atomics.notify(ctrl, CTRL_WAKE_SEQ);
      Atomics.notify(ctrl, CTRL_DONE_COUNT);
      for (const h of handles) {
        try {
          h.terminate();
        } catch {}
      }
    },
  };
}
