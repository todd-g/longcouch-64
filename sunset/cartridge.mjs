// Local test fixture for the two freestanding Sunset ELFs. No boot program,
// checksums or firmware. Never written to disk or offered as a hardware ROM.
import assert from 'node:assert/strict';

export function cartridgeImage(elf) {
  assert.equal(elf.readUInt32BE(0), 0x7f454c46);
  assert.equal(elf.readUInt16BE(4), 0x0102);
  const entry = elf.readUInt32BE(24);
  assert.equal(entry, 0x80000400);
  const image = Buffer.alloc(4096 + (1 << 20));
  image.writeUInt32BE(0x80371240);
  image.writeUInt32BE(entry, 8);
  const start = elf.readUInt32BE(28);
  const count = elf.readUInt16BE(44);
  assert.equal(elf.readUInt16BE(42), 32);
  let code = false;
  for (let i = 0; i < count; i++) {
    const ph = start + i * 32;
    if (elf.readUInt32BE(ph) !== 1) continue;
    const from = elf.readUInt32BE(ph + 4),
      addr = elf.readUInt32BE(ph + 8);
    const bytes = elf.readUInt32BE(ph + 16),
      capacity = elf.readUInt32BE(ph + 20);
    const to = 4096 + addr - entry;
    assert(to >= 4096 && to + capacity <= image.length && bytes <= capacity && from + bytes <= elf.length);
    if (addr === entry && bytes >= 4 && elf.readUInt32BE(ph + 24) & 1) code = true;
    elf.copy(image, to, from, from + bytes);
  }
  assert(code);
  return image;
}
