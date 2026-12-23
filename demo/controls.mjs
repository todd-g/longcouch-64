// @ref LLP 0005#d4
export function playerPad(gamepad, down) {
  const axis = i => Math.round((gamepad?.axes[i] || 0) * 80);
  const bit = (n, key, index) => down(key) || gamepad?.buttons[index]?.pressed ? 1 << n : 0;
  const buttons = bit(0,'Space',0) | bit(0,'KeyX',0) | bit(1,'KeyZ',1) | bit(3,'Enter',9) |
    bit(12,'ShiftLeft',6) | bit(12,'ShiftRight',6) | bit(10,'KeyQ',4) | bit(11,'KeyE',5) |
    bit(4,'KeyW',12) | bit(5,'KeyS',13) | bit(6,'KeyA',14) | bit(7,'KeyD',15);
  const stick = (a,b,i) => (Number(down(a))-Number(down(b))) * 80 || axis(i);
  return { buttons, lx: stick('ArrowRight','ArrowLeft',0), ly: stick('ArrowDown','ArrowUp',1),
    // The adapter uses positive C-X for C-Left, opposite the browser axis.
    cx: -stick('KeyL','KeyJ',2), cy: stick('KeyK','KeyI',3) };
}
