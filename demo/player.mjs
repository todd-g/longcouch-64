import { openRustN64Machine } from '@longcouch/n64';

const $ = id => document.getElementById(id);
const bytes = text => Uint8Array.from(atob(text), c => c.charCodeAt(0));
const wasm = WebAssembly.compile(bytes(CORE_BYTES));
const demo = { data: bytes(RACE_BYTES), name: 'Three Frames Late', format: 'elf' };
const canvas = document.querySelector('canvas');
let machine, current, paused = false, busy = false, audio, nextSound = 0, last = 0, debt = 0;
const keys = new Set(), touches = new Map(), taps = new Set();
function clear() { keys.clear(); touches.clear(); taps.clear(); }
function pause(value) {
  paused = value;
  last = debt = 0;
  clear();
  $('pause').textContent = paused ? 'Resume' : 'Pause';
  if (paused) audio?.suspend();
  else audio?.resume();
}
function error(e) {
  $('error').hidden = false;
  $('error').textContent = e.message || String(e);
}
function soundOff() {
  audio?.close();
  audio = undefined;
  nextSound = 0;
  $('audio').textContent = 'Sound off';
}
$('audio').onclick = async () => {
  if (audio) return soundOff();
  try {
    audio = new AudioContext();
    await audio.resume();
    if (paused) await audio.suspend();
    $('audio').textContent = 'Sound on';
  } catch (e) { soundOff(); error(e); }
};
function play(chunk) {
  if (!audio || !chunk || audio.state !== 'running' || nextSound > audio.currentTime + 0.12) return;
  const { pcm, channels, rate } = chunk;
  const buffer = audio.createBuffer(channels, pcm.length / channels, rate);
  for (let c = 0; c < channels; c++) {
    const out = buffer.getChannelData(c);
    for (let i = 0; i < out.length; i++) out[i] = pcm[i * channels + c] / 32768;
  }
  const source = audio.createBufferSource();
  source.buffer = buffer;
  source.connect(audio.destination);
  const start = Math.max(audio.currentTime, nextSound);
  source.start(start);
  nextSound = start + buffer.duration;
}
async function load(image) {
  if (busy) return;
  busy = true;
  $('error').hidden = true;
  try {
    const next = await openRustN64Machine({
      wasm: await wasm, rom: image.data, format: image.format, ramMiB: image === demo ? 0 : 8,
      activeSlots: [0], delay: 0, rdpWorkers: 0, stepBudget: 32000000, hashInterval: 60,
      gameId: 'local', contentId: image.name, canvas,
    });
    machine?.close();
    machine = next;
    current = image;
    soundOff();
    pause(false);
    $('hint').textContent = image === demo ? 'Press Space to race. Steer with ← and →. Hold Space to boost.' : 'Local cartridge · Enter starts. Open Controls for all bindings.';
    document.querySelector('#pad button:last-child').textContent = image === demo ? 'A · Boost' : 'A';
  } catch (e) { error(e); }
  finally { busy = false; }
}
$('load').onclick = () => $('file').click();
$('file').onchange = async event => {
  const file = event.target.files[0];
  event.target.value = '';
  if (!file || busy) return;
  try {
    if (file.size < 0x101000 || file.size > 64 * 1024 * 1024 || file.size % 4) throw Error('Invalid cartridge size. Choose a complete, uncompressed ROM.');
    const data = new Uint8Array(await file.arrayBuffer());
    const magic = new DataView(data.buffer).getUint32(0);
    const mask = { 0x80371240: 0, 0x37804012: 1, 0x40123780: 3 }[magic];
    if (mask === undefined) throw Error('Unrecognized cartridge header.');
    if (mask) for (let i = 0; i < data.length; i++) {
      const j = i ^ mask;
      if (j > i) [data[i], data[j]] = [data[j], data[i]];
    }
    await load({ name: file.name, format: 'cartridge', data });
  } catch (e) { error(e); }
};
$('pause').onclick = () => pause(!paused);
$('reset').onclick = () => load(current ?? demo);
$('demo').onclick = () => load(demo);
for (const button of document.querySelectorAll('button')) button.addEventListener('click', e => {
  if (e.detail) button.blur();
});
for (const button of document.querySelectorAll('[data-code]')) {
  button.onpointerdown = e => {
    e.preventDefault();
    button.setPointerCapture(e.pointerId);
    touches.set(e.pointerId, button.dataset.code);
    taps.add(button.dataset.code);
  };
  button.onlostpointercapture = e => touches.delete(e.pointerId);
  button.onclick = e => { if (!e.detail) taps.add(button.dataset.code); };
}
const bindings = ['Space','KeyX','KeyZ','ShiftLeft','ShiftRight','Enter','KeyW','KeyS','KeyA','KeyD','KeyQ','KeyE','KeyI','KeyK','KeyJ','KeyL','ArrowLeft','ArrowRight','ArrowUp','ArrowDown'];
window.onkeydown = e => {
  if (e.ctrlKey || e.metaKey || e.altKey || (['Enter','Space'].includes(e.code) && e.target.matches('button,summary,a'))) return;
  if (e.code === 'KeyP' && !e.repeat) pause(!paused);
  if (!bindings.includes(e.code)) return;
  e.preventDefault();
  keys.add(e.code);
  if (!e.repeat) taps.add(e.code);
};
window.onkeyup = e => keys.delete(e.code);
window.onblur = clear;
document.onvisibilitychange = () => { if (document.hidden) pause(true); };
function input() {
  let gamepad;
  try { gamepad = Array.from(navigator.getGamepads?.() ?? []).find(p => p?.mapping === 'standard'); } catch {}
  const down = k => keys.has(k) || taps.has(k) || [...touches.values()].includes(k);
  const axis = i => Math.round((gamepad?.axes[i] || 0) * 80);
  const bit = (n, key, index) => down(key) || gamepad?.buttons[index]?.pressed ? 1 << n : 0;
  const buttons = bit(0,'Space',0) | bit(0,'KeyX',0) | bit(1,'KeyZ',1) | bit(3,'Enter',9) |
    bit(12,'ShiftLeft',6) | bit(12,'ShiftRight',6) | bit(10,'KeyQ',4) | bit(11,'KeyE',5) |
    bit(4,'KeyW',12) | bit(5,'KeyS',13) | bit(6,'KeyA',14) | bit(7,'KeyD',15);
  const stick = (a,b,i) => (Number(down(a))-Number(down(b))) * 80 || axis(i);
  const pad = { buttons, lx: stick('ArrowRight','ArrowLeft',0), ly: stick('ArrowDown','ArrowUp',1),
    cx: stick('KeyL','KeyJ',2), cy: stick('KeyK','KeyI',3) };
  for (const button of document.querySelectorAll('[data-code]')) button.classList.toggle('held', down(button.dataset.code));
  taps.clear();
  return pad;
}
function tick(now) {
  if (machine && !paused && !busy) {
    debt = Math.min(3, debt + (last ? (now - last) * 0.06 : 1));
    last = now;
    try {
      while (debt >= 1) {
        play(machine.step({ pads: { 0: input() } }).audio);
        debt--;
      }
    } catch (e) { pause(true); error(e); }
  }
  if (machine) $('status').textContent = (current === demo ? demo.name : 'Local ROM') + ' · ' + (paused ? 'Paused' : 'Frame ' + machine.frame);
  requestAnimationFrame(tick);
}
load(demo);
requestAnimationFrame(tick);
