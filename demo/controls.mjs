// @ref LLP 0005#d4
export function controllerLayout(pad, override = '') {
  if (override) return override;
  if (pad.mapping === 'standard') return 'standard';
  // Chrome and Firefox format USB vendor and product IDs differently.
  if (/\b2dc8\b/i.test(pad.id) && /\b3019\b/.test(pad.id)) return '8bitdo64';
  return '';
}

// Raw 8BitDo 64 reports the eight D-pad directions clockwise from -1 to +1.
// The resting value is outside this interval, and some browsers omit the axis.
const hat = [0x10, 0x90, 0x80, 0xa0, 0x20, 0x60, 0x40, 0x50];
function dpad(value) {
  const position = (value + 1) * 3.5;
  const index = Math.round(position);
  // Zero-filled axes fall halfway between directions and must remain neutral.
  return Math.abs(position - index) < 0.1 ? hat[index] ?? 0 : 0;
}

// Button indices for the two browser layouts. The raw D-pad is read separately.
const standard = { start: 9, l: 4, r: 5, zLeft: 6, zRight: 6, up: 12, down: 13, left: 14, right: 15 };
const eightBitDo = { start: 11, l: 6, r: 7, zLeft: 8, zRight: 9 };

// Clip a ray against the four straight and four diagonal sides of the gate.
// A unit along either axis is full travel, in the browser's positive-down space.
export function gate(x, y) {
  const scale = Math.max(1, Math.abs(x), Math.abs(y), (Math.abs(x) + Math.abs(y)) / Math.SQRT2);
  return { lx: Math.round(80 * x / scale), ly: Math.round(80 * y / scale) };
}

export function playerPad(gamepad, down, override, pointer) {
  const raw = gamepad && controllerLayout(gamepad, override) === '8bitdo64';
  const axis = i => Math.round((gamepad?.axes[i] || 0) * 80);
  const map = raw ? eightBitDo : standard;
  const bit = (n, key, index) => down(key) || (index !== undefined && gamepad?.buttons[index]?.pressed) ? 1 << n : 0;
  const buttons = bit(0,'Space',0) | bit(0,'KeyX',0) | bit(1,'KeyZ',1) | bit(3,'Enter',map.start) |
    bit(12,'ShiftLeft',map.zLeft) | bit(12,'ShiftRight',map.zRight) |
    bit(10,'KeyQ',map.l) | bit(11,'KeyE',map.r) |
    bit(4,'KeyW',map.up) | bit(5,'KeyS',map.down) | bit(6,'KeyA',map.left) | bit(7,'KeyD',map.right) |
    (raw ? dpad(gamepad.axes[9]) : 0);
  const stick = (a,b,i) => (Number(down(a))-Number(down(b))) * 80 || axis(i);
  return { buttons, lx: pointer?.lx ?? stick('ArrowRight','ArrowLeft',0),
    ly: pointer?.ly ?? stick('ArrowDown','ArrowUp',1),
    // The adapter uses positive C-X for C-Left, opposite the browser axis.
    cx: -stick('KeyL','KeyJ',2), cy: stick('KeyK','KeyI',raw ? 5 : 3) };
}
