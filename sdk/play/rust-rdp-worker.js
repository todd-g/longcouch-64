/**
 * rust-rdp-worker.js — Parallel scanline-band software RDP worker for Long Couch 64.
 *
 * Instantiates the same import-free +simd128 `longcouch_64.wasm` with its own
 * private linear memory and executes encoded RDP batches strictly for scanline strips
 * `(y >> 3) % workers === workerId`. Communicates with Host via SharedArrayBuffer + Atomics.
 *
 * Compatible with both Browser Web Workers (`new Worker(url)`) and Node `worker_threads`.
 */
'use strict';

// SharedArrayBuffer layout (must match sdk/room/rust-rdp-pool.mts).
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
const CTRL_DIRTY_BASE = 16; // 4 i32 slots per worker (cLo, cHi, zLo, zHi)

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

const STRIP_ROWS = 8;

async function startWorker(msg, reply) {
  const { sab, workerId, workers, ramBytes, wasmBytes, wasmUrl } = msg;
  const ctrl = new Int32Array(sab, 0, 64);
  const sabCmds = new Uint8Array(sab, CMD_OFFSET, CMD_BYTES);
  const sabFb = new Uint8Array(sab, FB_OFFSET, FB_BYTES);
  const sabZb = new Uint8Array(sab, ZB_OFFSET, ZB_BYTES);
  const sabHfb = new Uint8Array(sab, HFB_OFFSET, HFB_BYTES);
  const sabHzb = new Uint8Array(sab, HZB_OFFSET, HZB_BYTES);

  let rawWasm;
  if (wasmBytes) {
    rawWasm = wasmBytes instanceof Uint8Array ? wasmBytes : new Uint8Array(wasmBytes);
  } else if (wasmUrl) {
    const res = await fetch(wasmUrl);
    if (!res.ok) throw new Error('RDP worker failed to fetch Wasm (' + res.status + ')');
    rawWasm = new Uint8Array(await res.arrayBuffer());
  } else {
    throw new Error('RDP worker missing wasmBytes and wasmUrl');
  }

  const { instance } = await WebAssembly.instantiate(rawWasm, {});
  const ex = instance.exports;
  const wh = ex.oc_rdp_worker_new(ramBytes, workers, workerId);
  if (!wh) throw new Error('oc_rdp_worker_new failed');

  // Pre-warm worker staging buffers to reduce Wasm memory.grow during frames.
  ex.oc_rdp_worker_cmd_buf(wh, 65536);
  ex.oc_rdp_worker_hidden_buf(wh, 640 * STRIP_ROWS);

  Atomics.add(ctrl, CTRL_READY_COUNT, 1);
  Atomics.notify(ctrl, CTRL_READY_COUNT);
  reply({ type: 'ready', workerId });

  let myBatchId = 0;
  let mySyncGen = 0;
  let myCmdRead = 0;

  let cBase = 0;
  let zBase = 0;
  let hasZ = false;
  let fbW = 0;
  let batchRows = 0;

  const dirtySlot = CTRL_DIRTY_BASE + workerId * 4;

  try {
    while (true) {
      const seenWake = Atomics.load(ctrl, CTRL_WAKE_SEQ);
      if (Atomics.load(ctrl, CTRL_SHUTDOWN) !== 0) {
        break;
      }

      const batchId = Atomics.load(ctrl, CTRL_BATCH_ID);
      if (batchId !== myBatchId) {
        cBase = Atomics.load(ctrl, CTRL_C_BASE) >>> 0;
        zBase = Atomics.load(ctrl, CTRL_Z_BASE) >>> 0;
        hasZ = Atomics.load(ctrl, CTRL_HAS_Z) !== 0;
        fbW = Atomics.load(ctrl, CTRL_FB_W) >>> 0;
        batchRows = Atomics.load(ctrl, CTRL_BATCH_ROWS) >>> 0;
        const hFlags = Atomics.load(ctrl, CTRL_H_FLAGS);
        const hfbDefault = (hFlags & 1) !== 0 && typeof ex.oc_rdp_worker_clear_hidden === 'function';
        const hzbDefault = (hFlags & 2) !== 0 && typeof ex.oc_rdp_worker_clear_hidden === 'function';
        const fbUniform = (hFlags & 4) !== 0 && typeof ex.oc_rdp_worker_fill_ram === 'function';
        const zbUniform = (hFlags & 8) !== 0 && typeof ex.oc_rdp_worker_fill_ram === 'function';
        const fillC = fbUniform ? Atomics.load(ctrl, CTRL_FILL_C) >>> 0 : 0;
        const fillZ = zbUniform ? Atomics.load(ctrl, CTRL_FILL_Z) >>> 0 : 0;

        const rowBytes = fbW * 2;
        const numStrips = Math.ceil(batchRows / STRIP_ROWS);

        // 1. Initialize RAM strips: splat uniform fills in-place via SIMD, otherwise copy from SAB.
        if (fbUniform || (hasZ && zbUniform)) {
          for (let s = workerId; s < numStrips; s += workers) {
            const r0 = s * STRIP_ROWS;
            const r1 = r0 + STRIP_ROWS < batchRows ? r0 + STRIP_ROWS : batchRows;
            const offB = r0 * rowBytes;
            const lenB = (r1 - r0) * rowBytes;
            if (fbUniform) {
              ex.oc_rdp_worker_fill_ram(wh, cBase + offB, lenB, fillC);
            }
            if (hasZ && zbUniform) {
              ex.oc_rdp_worker_fill_ram(wh, zBase + offB, lenB, fillZ);
            }
          }
        }
        if (!fbUniform || (hasZ && !zbUniform)) {
          const wRamPtr = ex.oc_rdp_worker_ram_ptr(wh);
          const wRam = new Uint8Array(ex.memory.buffer, wRamPtr, ramBytes);
          for (let s = workerId; s < numStrips; s += workers) {
            const r0 = s * STRIP_ROWS;
            const r1 = r0 + STRIP_ROWS < batchRows ? r0 + STRIP_ROWS : batchRows;
            const offB = r0 * rowBytes;
            const lenB = (r1 - r0) * rowBytes;
            if (!fbUniform) {
              wRam.set(sabFb.subarray(offB, offB + lenB), cBase + offB);
            }
            if (hasZ && !zbUniform) {
              wRam.set(sabZb.subarray(offB, offB + lenB), zBase + offB);
            }
          }
        }

        // 2. Load hidden-bit strips (skip SAB copy when Host reports sparse-default all-3s).
        for (let s = workerId; s < numStrips; s += workers) {
          const r0 = s * STRIP_ROWS;
          const r1 = r0 + STRIP_ROWS < batchRows ? r0 + STRIP_ROWS : batchRows;
          const offP = r0 * fbW;
          const lenP = (r1 - r0) * fbW;
          if (hfbDefault) {
            ex.oc_rdp_worker_clear_hidden(wh, (cBase >>> 1) + offP, lenP);
          } else {
            const hPtr = ex.oc_rdp_worker_hidden_buf(wh, lenP);
            new Uint8Array(ex.memory.buffer, hPtr, lenP).set(sabHfb.subarray(offP, offP + lenP));
            ex.oc_rdp_worker_load_hidden(wh, (cBase >>> 1) + offP, lenP);
          }
          if (hasZ) {
            if (hzbDefault) {
              ex.oc_rdp_worker_clear_hidden(wh, (zBase >>> 1) + offP, lenP);
            } else {
              const hPtrZ = ex.oc_rdp_worker_hidden_buf(wh, lenP);
              new Uint8Array(ex.memory.buffer, hPtrZ, lenP).set(sabHzb.subarray(offP, offP + lenP));
              ex.oc_rdp_worker_load_hidden(wh, (zBase >>> 1) + offP, lenP);
            }
          }
        }

        myBatchId = batchId;
        myCmdRead = 0;
      }

      // Drain all newly pushed commands in the active batch.
      let cmdWrite = Atomics.load(ctrl, CTRL_CMD_WRITE) >>> 0;
      if (Atomics.load(ctrl, CTRL_BATCH_ID) !== myBatchId) {
        continue;
      }
      let didWork = false;
      while (myCmdRead < cmdWrite) {
        const len = cmdWrite - myCmdRead;
        const cPtr = ex.oc_rdp_worker_cmd_buf(wh, len);
        new Uint8Array(ex.memory.buffer, cPtr, len).set(sabCmds.subarray(myCmdRead, cmdWrite));
        const rc = ex.oc_rdp_worker_exec(wh, len);
        if (rc !== 0) {
          Atomics.store(ctrl, CTRL_ERR_FLAG, 1);
        }
        myCmdRead = cmdWrite;
        didWork = true;
        cmdWrite = Atomics.load(ctrl, CTRL_CMD_WRITE) >>> 0;
      }

      // If Host requested a sync barrier and we drained all commands for the current batch, publish dirty strips.
      const syncGen = Atomics.load(ctrl, CTRL_SYNC_GEN);
      if (
        syncGen !== mySyncGen &&
        Atomics.load(ctrl, CTRL_BATCH_ID) === myBatchId &&
        myCmdRead >= (Atomics.load(ctrl, CTRL_CMD_WRITE) >>> 0)
      ) {
        const dc = ex.oc_rdp_worker_take_dirty_c(wh);
        const dz = ex.oc_rdp_worker_take_dirty_z(wh);
        const rowBytes = fbW * 2;
        const numStrips = Math.ceil(batchRows / STRIP_ROWS);

        if (dc !== 0n || (hasZ && dz !== 0n)) {
          // 1. Copy dirty RAM strips back into SAB first (zero Wasm calls inside loop).
          {
            const wRamPtr = ex.oc_rdp_worker_ram_ptr(wh);
            const wRam = new Uint8Array(ex.memory.buffer, wRamPtr, ramBytes);
            for (let s = workerId; s < numStrips; s += workers) {
              const bit = 1n << BigInt(s < 63 ? s : 63);
              const r0 = s * STRIP_ROWS;
              const r1 = r0 + STRIP_ROWS < batchRows ? r0 + STRIP_ROWS : batchRows;
              const offB = r0 * rowBytes;
              const lenB = (r1 - r0) * rowBytes;
              if ((dc & bit) !== 0n) {
                sabFb.set(wRam.subarray(cBase + offB, cBase + offB + lenB), offB);
              }
              if (hasZ && (dz & bit) !== 0n) {
                sabZb.set(wRam.subarray(zBase + offB, zBase + offB + lenB), offB);
              }
            }
          }

          // 2. Copy dirty hidden strips back into SAB.
          for (let s = workerId; s < numStrips; s += workers) {
            const bit = 1n << BigInt(s < 63 ? s : 63);
            const r0 = s * STRIP_ROWS;
            const r1 = r0 + STRIP_ROWS < batchRows ? r0 + STRIP_ROWS : batchRows;
            const offP = r0 * fbW;
            const lenP = (r1 - r0) * fbW;
            if ((dc & bit) !== 0n) {
              const hPtr = ex.oc_rdp_worker_hidden_buf(wh, lenP);
              ex.oc_rdp_worker_store_hidden(wh, (cBase >>> 1) + offP, lenP);
              sabHfb.set(new Uint8Array(ex.memory.buffer, hPtr, lenP), offP);
            }
            if (hasZ && (dz & bit) !== 0n) {
              const hPtr = ex.oc_rdp_worker_hidden_buf(wh, lenP);
              ex.oc_rdp_worker_store_hidden(wh, (zBase >>> 1) + offP, lenP);
              sabHzb.set(new Uint8Array(ex.memory.buffer, hPtr, lenP), offP);
            }
          }
        }

        Atomics.store(ctrl, dirtySlot, Number(dc & 0xffffffffn) | 0);
        Atomics.store(ctrl, dirtySlot + 1, Number((dc >> 32n) & 0xffffffffn) | 0);
        Atomics.store(ctrl, dirtySlot + 2, Number(dz & 0xffffffffn) | 0);
        Atomics.store(ctrl, dirtySlot + 3, Number((dz >> 32n) & 0xffffffffn) | 0);
        mySyncGen = syncGen;
        Atomics.add(ctrl, CTRL_DONE_COUNT, 1);
        Atomics.notify(ctrl, CTRL_DONE_COUNT);
        didWork = true;
      }

      if (!didWork) {
        Atomics.wait(ctrl, CTRL_WAKE_SEQ, seenWake);
      }
    }
  } finally {
    ex.oc_rdp_worker_free(wh);
  }
}

// Bootstrap for both Browser Web Worker and Node worker_threads.
if (typeof self !== 'undefined' && typeof self.postMessage === 'function') {
  self.onmessage = (ev) => {
    const msg = ev.data;
    if (!msg || msg.type !== 'init') return;
    startWorker(msg, (m) => self.postMessage(m)).catch((err) => {
      try {
        if (msg.sab) {
          const ctrl = new Int32Array(msg.sab, 0, 64);
          Atomics.store(ctrl, CTRL_ERR_FLAG, 1);
          Atomics.notify(ctrl, CTRL_READY_COUNT);
          Atomics.notify(ctrl, CTRL_DONE_COUNT);
        }
      } catch {}
      self.postMessage({ type: 'error', workerId: msg.workerId, error: String(err) });
    });
  };
} else if (typeof process !== 'undefined' && process.versions && process.versions.node) {
  import('node:worker_threads').then(({ parentPort, workerData }) => {
    const boot = (msg) => {
      startWorker(msg, (m) => parentPort.postMessage(m)).catch((err) => {
        try {
          if (msg && msg.sab) {
            const ctrl = new Int32Array(msg.sab, 0, 64);
            Atomics.store(ctrl, CTRL_ERR_FLAG, 1);
            Atomics.notify(ctrl, CTRL_READY_COUNT);
            Atomics.notify(ctrl, CTRL_DONE_COUNT);
          }
        } catch {}
        parentPort.postMessage({ type: 'error', workerId: msg?.workerId, error: String(err) });
      });
    };
    if (workerData && workerData.type === 'init') {
      boot(workerData);
    } else if (parentPort) {
      parentPort.once('message', (msg) => {
        if (msg && msg.type === 'init') boot(msg);
      });
    }
  });
}
