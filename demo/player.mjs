import { createWebGl2RdpRenderer, openRustN64Machine, padInputToN64Word } from '@longcouch/n64';
import { controllerLayout, gate, playerPad } from './controls.mjs';

const $ = id => document.getElementById(id);
const bytes = text => Uint8Array.from(atob(text), c => c.charCodeAt(0));
const gpuParam = new URLSearchParams(location.search).get('gpu');
let wantGpu = gpuParam === '1' || gpuParam === 'true' || gpuParam === 'webgl2';
let wasm;
let canvas = document.querySelector('canvas');
let canvasKind = null;
let gpuRenderer = null;
let machine, current, paused = false, busy = false, audio, nextSound = 0, last = 0, debt = 0;
const keys = new Set(), touches = new Map(), taps = new Set();
const stick = $('stick'), cap = $('cap');
const travel = .25; // Full deflection moves the cap a quarter of the well width.
let stickId, deflection, stickTap;
// Use the same button bits as the guest, including C thresholds and alternate bindings.
const padButtons = Array.from(document.querySelectorAll('#pad [data-code]'), button => {
  const code = button.dataset.code;
  const mask = padInputToN64Word(playerPad(null, key => key === code));
  return { button, code, mask };
});
function displayPad(pad) {
  const word = padInputToN64Word(pad);
  for (const { button, mask } of padButtons) button.classList.toggle('held', Boolean(word & mask));
  // Keep the cap inside the octagon even when two arrow keys give full X and Y.
  const { lx, ly } = gate(pad.lx / 80, pad.ly / 80);
  cap.style.translate = `${lx / 80 * travel * 100}cqw ${ly / 80 * travel * 100}cqw`;
}
function clear() {
  keys.clear(); touches.clear(); taps.clear();
  stickId = deflection = stickTap = undefined;
  displayPad(playerPad(null, () => false));
}
function pause(value) {
  paused = value;
  last = debt = 0;
  clear();
  $('pause').textContent = paused ? 'Resume' : 'Pause';
  $('pad').classList.toggle('paused', paused);
  $('pad').setAttribute('aria-disabled', String(paused));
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
function makeCanvas() {
  const next = document.createElement('canvas');
  next.width = 160;
  next.height = 120;
  next.setAttribute('aria-label', canvas.getAttribute('aria-label') || 'Emulator video');
  return next;
}
function syncRendererUi() {
  const active = Boolean(gpuRenderer);
  $('renderer').textContent = active ? 'WebGL2 2x' : 'Software';
  $('renderer').setAttribute('aria-pressed', String(active));
}
async function fallbackToSoftware(reason) {
  if (!machine || !gpuRenderer || busy) return;
  wantGpu = false;
  busy = true;
  $('load').disabled = $('change').disabled = $('renderer').disabled = true;
  const wasPaused = paused;
  const savedFrame = machine.frame;
  let cp = null;
  try { cp = machine.exportCheckpointBytes(); } catch {}
  try {
    machine.close();
    machine = null;
    const prevCanvas = canvas;
    const nextCanvas = makeCanvas();
    prevCanvas.replaceWith(nextCanvas);
    canvas = nextCanvas;
    gpuRenderer.close({ loseContext: true });
    gpuRenderer = null;
    canvasKind = '2d';
    const next = await openRustN64Machine({
      wasm, rom: current.data, format: 'cartridge', ramMiB: 8,
      activeSlots: [0], delay: 0, rdpWorkers: 0, stepBudget: 48000000, hashInterval: 60,
      gameId: 'local', contentId: current.name, canvas,
    });
    if (cp) next.importCheckpointBytes(cp, savedFrame);
    machine = next;
    syncRendererUi();
    $('announcement').textContent = reason;
    pause(wasPaused || document.hidden);
  } catch (e) {
    pause(true);
    error(e);
  } finally {
    busy = false;
    $('load').disabled = $('change').disabled = $('renderer').disabled = false;
  }
}
async function load(file, { preserveState = false } = {}) {
  if (busy) return;
  busy = true;
  $('error').hidden = true;
  $('load').disabled = $('change').disabled = $('renderer').disabled = true;
  $('status').textContent = 'Loading…';
  const wasPaused = paused;
  let nextGpu = null;
  let swappedCanvas = false;
  const prevCanvas = canvas;
  const prevKind = canvasKind;
  try {
    const image = file ? await cartridge(file) : current;
    wasm ??= await WebAssembly.compile(bytes(CORE_BYTES));
    const savedFrame = preserveState && machine ? machine.frame : 0;
    const savedCp = preserveState && machine ? machine.exportCheckpointBytes() : null;
    let targetCanvas = canvas;
    let targetKind = '2d';
    if (wantGpu) {
      if (canvasKind !== null) {
        targetCanvas = makeCanvas();
        prevCanvas.replaceWith(targetCanvas);
        canvas = targetCanvas;
        swappedCanvas = true;
      }
      nextGpu = createWebGl2RdpRenderer(targetCanvas, { qualityTier: 0 });
      if (nextGpu) {
        targetKind = 'webgl2';
      } else {
        // Graceful fallback to Software RDP if WebGL2 is unavailable or shader init failed.
        wantGpu = false;
        const swCanvas = makeCanvas();
        targetCanvas.replaceWith(swCanvas);
        targetCanvas = swCanvas;
        canvas = swCanvas;
        swappedCanvas = true;
        targetKind = '2d';
        $('announcement').textContent = 'WebGL2 unavailable · Using Software RDP';
      }
    } else if (canvasKind === 'webgl2') {
      targetCanvas = makeCanvas();
      prevCanvas.replaceWith(targetCanvas);
      canvas = targetCanvas;
      swappedCanvas = true;
      targetKind = '2d';
    }
    const next = await openRustN64Machine({
      wasm, rom: image.data, format: 'cartridge', ramMiB: 8,
      activeSlots: [0], delay: 0, rdpWorkers: 0, stepBudget: 48000000, hashInterval: 60,
      gameId: 'local', contentId: image.name, canvas: targetCanvas,
      ...(nextGpu ? { rdpGpuRenderer: nextGpu, rdpQualityTier: 0 } : {}),
    });
    if (savedCp) next.importCheckpointBytes(savedCp, savedFrame);
    const oldGpu = gpuRenderer;
    machine?.close();
    oldGpu?.close({ loseContext: swappedCanvas });
    machine = next;
    gpuRenderer = nextGpu;
    canvasKind = targetKind;
    current = image;
    if (nextGpu) {
      const boundGpu = nextGpu;
      targetCanvas.addEventListener('webglcontextlost', ev => {
        ev.preventDefault();
        if (gpuRenderer === boundGpu) {
          void fallbackToSoftware('WebGL2 context lost · Switched to Software');
        }
      }, { once: true });
    }
    syncRendererUi();
    if (!preserveState) soundOff();
    $('welcome').hidden = true;
    $('change').hidden = $('pad').hidden = document.querySelector('nav').hidden = false;
    pause(preserveState ? (wasPaused || document.hidden) : document.hidden);
    updateHint();
  } catch (e) {
    nextGpu?.close({ loseContext: true });
    if (swappedCanvas && canvas !== prevCanvas) {
      canvas.replaceWith(prevCanvas);
      canvas = prevCanvas;
      canvasKind = prevKind;
    } else if (nextGpu) {
      const fresh = makeCanvas();
      canvas.replaceWith(fresh);
      canvas = fresh;
      canvasKind = null;
    }
    error(e);
    if (!machine) $('status').textContent = 'Local player';
  } finally {
    busy = false;
    $('load').disabled = $('change').disabled = $('renderer').disabled = false;
  }
}
$('load').onclick = $('change').onclick = () => $('file').click();
$('file').onchange = event => {
  const file = event.target.files[0];
  event.target.value = '';
  if (file) load(file);
};
async function cartridge(file) {
  if (file.size < 0x101000 || file.size > 64 * 1024 * 1024 || file.size % 4) throw Error('Invalid cartridge size. Choose a complete, uncompressed ROM.');
  const data = new Uint8Array(await file.arrayBuffer());
  const magic = new DataView(data.buffer).getUint32(0);
  const mask = { 0x80371240: 0, 0x37804012: 1, 0x40123780: 3 }[magic];
  if (mask === undefined) throw Error('Unrecognized cartridge header.');
  if (mask) for (let i = 0; i < data.length; i++) {
    const j = i ^ mask;
    if (j > i) [data[i], data[j]] = [data[j], data[i]];
  }
  return { name: file.name, data };
}
$('pause').onclick = () => pause(!paused);
$('reset').onclick = () => load();
$('renderer').onclick = () => {
  if (!current || busy) return;
  wantGpu = !gpuRenderer;
  void load(undefined, { preserveState: true });
};
for (const button of document.querySelectorAll('button,summary')) button.addEventListener('click', e => {
  if (e.detail) button.blur();
});
// A captured pointer suppresses the browser's usual focus change.
$('pad').onpointerdown = () => {
  if (document.activeElement?.matches?.('button,summary,a,select')) document.activeElement.blur();
};
for (const { button, code } of padButtons) {
  button.onpointerdown = e => {
    if (e.button !== 0 || paused) return;
    e.preventDefault();
    button.setPointerCapture(e.pointerId);
    touches.set(e.pointerId, code);
    taps.add(code);
  };
  button.onpointerup = button.onpointercancel = button.onlostpointercapture = e => touches.delete(e.pointerId);
  button.onclick = e => { if (!e.detail && !paused) taps.add(code); };
}
function moveStick(e) {
  if (e.pointerId !== stickId) return;
  const { left, top, width, height } = stick.getBoundingClientRect();
  const radius = width * travel;
  deflection = gate((e.clientX - left - width / 2) / radius, (e.clientY - top - height / 2) / radius);
  stickTap = deflection;
}
stick.onpointerdown = e => {
  if (e.button !== 0 || stickId !== undefined || paused) return;
  e.preventDefault();
  stick.setPointerCapture(e.pointerId);
  stickId = e.pointerId;
  moveStick(e);
};
stick.onpointermove = moveStick;
stick.onpointerup = stick.onpointercancel = stick.onlostpointercapture = e => {
  if (e.pointerId !== stickId) return;
  stickId = deflection = undefined;
  if (e.type !== 'pointerup') stickTap = undefined;
};
const bindings = [...padButtons.map(b => b.code), 'KeyX', 'ShiftRight', 'ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'];
window.onkeydown = e => {
  if (!machine || e.target.matches('select') || e.ctrlKey || e.metaKey || e.altKey || (['Enter','Space'].includes(e.code) && e.target.matches('button,summary,a'))) return;
  if (e.code === 'KeyP' && !e.repeat) pause(!paused);
  if (paused || !bindings.includes(e.code)) return;
  e.preventDefault();
  keys.add(e.code);
  if (!e.repeat) taps.add(e.code);
};
window.onkeyup = e => keys.delete(e.code);
window.onblur = clear;
document.onvisibilitychange = () => { if (machine && document.hidden) pause(true); };
const controller = $('controller');
const layout = $('layout');
// Return pointer users to gameplay without taking focus from keyboard navigation.
let pointerSelection = false;
layout.onpointerdown = () => { pointerSelection = true; };
layout.onkeydown = () => { pointerSelection = false; };
layout.onchange = () => { if (pointerSelection) layout.blur(); };
let connected = false;
function updateHint() {
  if (machine) $('hint').textContent = connected ? 'Local cartridge · Press Start or Menu to begin.' : 'Local cartridge · Press Enter or tap Start.';
}

// Poll while paused too. Browsers may hide a paired controller until its first input.
function readController() {
  let gamepad;
  let label = 'Controller access unavailable';
  try {
    if (navigator.getGamepads) {
      const pads = Array.from(navigator.getGamepads()).filter(p => p?.connected);
      gamepad = layout.value
        ? pads.find(p => controllerLayout(p) === layout.value) ?? pads.find(p => !controllerLayout(p)) ?? pads[0]
        : pads.find(p => controllerLayout(p));
      if (gamepad) {
        label = controllerLayout(gamepad, layout.value) === '8bitdo64'
          ? '8BitDo 64 · Player 1' : 'Controller connected · Player 1';
      } else {
        label = pads.length ? 'Choose a controller layout' : 'Connect a controller';
      }
    }
  } catch { /* A browser policy may disallow gamepad access. */ }
  if (controller.textContent !== label) {
    controller.textContent = label;
    $('announcement').textContent = connected && label === 'Connect a controller' ? 'Controller disconnected' : label;
  }
  if (connected !== Boolean(gamepad)) {
    connected = Boolean(gamepad);
    updateHint();
  }
  return gamepad;
}
function input(gamepad) {
  const pressed = new Set([...keys, ...taps, ...touches.values()]);
  const pad = playerPad(gamepad, key => pressed.has(key), layout.value, deflection ?? stickTap);
  displayPad(pad);
  taps.clear();
  stickTap = undefined;
  return pad;
}
function tick(now) {
  const gamepad = readController();
  if (machine && !paused && !busy) {
    debt = Math.min(3, debt + (last ? (now - last) * 0.06 : 1));
    last = now;
    try {
      while (debt >= 1) {
        play(machine.step({ pads: { 0: input(gamepad) } }).audio);
        debt--;
      }
    } catch (e) { pause(true); error(e); }
  }
  if (machine && !busy) {
    $('status').textContent =
      (gpuRenderer ? 'Local ROM · WebGL2 · ' : 'Local ROM · ') +
      (paused ? 'Paused' : 'Frame ' + machine.frame);
  }
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);
