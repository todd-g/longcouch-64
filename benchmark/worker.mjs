import { openRustN64Machine } from '@longcouch/n64';

let machine, local, picture;
function input(t) {
  return {
    buttons: Number((t + 7 * local) % 30 < 15),
    lx: (Math.floor(t / 12) + local) % 2 ? -64 : 64,
    ly: 0, cx: 0, cy: 0,
  };
}

self.onmessage = async ({ data }) => {
  try {
    if (data.wasm) {
      local = data.slot;
      machine = await openRustN64Machine({
        wasm: data.wasm, rom: data.rom, gameId: 'three-frames-late', contentId: 'four-player',
        activeSlots: [0, 1, 2, 3], localSlot: local, delay: 2, rollbackMax: 12, rdpWorkers: 0,
        onPicture: local === 0 ? (rgba, w, h) => {
          picture = new ImageData(new Uint8ClampedArray(rgba), w, h);
        } : undefined,
      });
      self.postMessage({ next: input(0) });
      return;
    }
    const { t, arrivals, last } = data;
    const before = performance.now();
    const { confirmed, checkpointHash, frame } = machine.step({ pads: { [local]: input(t) }, arrivals });
    const elapsed = performance.now() - before;
    const memory = machine.memory('rdram');
    const info = machine.diagnostics();
    const drivers = [0, 1, 2, 3].map(i => {
      const base = 0x8000f900 + i * 64;
      return [memory.read32(base), memory.read32(base + 8), memory.read32(base + 12) | 0];
    });
    const ram = last ? memory.readBytes().slice() : null;
    self.postMessage({
      next: input(t + 1), confirmed, checkpointHash, frame, elapsed, drivers, picture, ram,
      rollbacks: info.rollbacks, replayed: info.replayFrames, failed: info.failedRollbacks,
    }, ram ? [ram.buffer] : []);
    if (last) machine.close();
  } catch (e) {
    self.postMessage({ error: String(e) });
  }
};
