const $ = id => document.getElementById(id);
const slots = [0, 1, 2, 3];
const decode = bytes => Uint8Array.from(atob(bytes), c => c.charCodeAt(0));
const check = (ok, message) => { if (!ok) throw Error(message); };
const p95 = times => +times.toSorted((a, b) => a - b)[Math.ceil(times.length * .95) - 1].toFixed(3);

function exchange(worker, message) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(Error('Worker timed out')), 15000);
    worker.onmessage = ({ data }) => {
      clearTimeout(timer);
      if (data.error) reject(Error(data.error));
      else resolve(data);
    };
    worker.onerror = e => { clearTimeout(timer); reject(Error(e.message)); };
    worker.postMessage(message);
  });
}

async function benchmark(late) {
  const url = URL.createObjectURL(new Blob([WORKER_CODE], { type: 'text/javascript' }));
  const workers = [];
  try {
    const wasm = decode(WASM_BYTES), rom = decode(ROM_BYTES);
    for (const slot of slots) workers.push(new Worker(url));
    let peers = await Promise.all(workers.map((worker, slot) => exchange(worker, { wasm, rom, slot })));
    const pending = slots.map(() => []), steady = [], corrected = [], batches = [];
    const ticks = 240, warmup = 36;
    const expected = slots.map(() => ({ x: 0, distance: 0 }));
    let confirmedTicks = 0, corrections = 0, lastTotal = 0;
    const ctx = $('race').getContext('2d');
    const start = performance.now();
    for (let t = 0; t < ticks; t++) {
      // Each worker supplies its own pad. Rotate the late sender every 24 ticks.
      const event = Math.floor((t - 12) / 24);
      const delayed = late && event >= 0 && (t - 12) % 24 < 6 ? event % 4 : -1;
      const wait = start + t * 1000 / 60 - performance.now();
      if (wait > 0) await new Promise(resolve => setTimeout(resolve, wait));
      const begin = performance.now();
      const prev = peers;
      peers = await Promise.all(workers.map((worker, local) => {
        const arrivals = [];
        for (const slot of slots) {
          if (slot === local) continue;
          const row = { slot, frame: t, pad: prev[slot].next };
          if (slot === delayed) pending[local].push(row);
          else arrivals.push(row);
        }
        if (delayed === -1) arrivals.unshift(...pending[local].splice(0));
        return exchange(worker, { t, arrivals, last: t === ticks - 1 });
      }));
      const batch = performance.now() - begin;
      if (t >= warmup) batches.push(batch);
      for (const i of slots) {
        const r = peers[i];
        check(r.frame === t + 1 && !r.failed, 'Step failed on tick ' + t);
        if (t >= warmup) (r.rollbacks > prev[i].rollbacks ? corrected : steady).push(r.elapsed);
      }
      if (t >= 2) {
        for (const slot of slots) {
          expected[slot].x += (Math.floor((t - 2) / 12) + slot) % 2 ? -64 : 64;
          expected[slot].distance += (t - 2 + 7 * slot) % 30 < 15 ? 7 : 3;
        }
      }
      if (peers.every(p => p.confirmed)) {
        for (const p of peers) {
          for (const i of slots) {
            const [, distance, x] = p.drivers[i];
            check(distance === expected[i].distance && x === expected[i].x,
              'Player ' + (i + 1) + ' took the wrong line at tick ' + t);
          }
        }
        const first = peers[0];
        check(first.checkpointHash !== null && peers.every(p => p.checkpointHash === first.checkpointHash),
          'State mismatch on tick ' + t);
        confirmedTicks++;
      }
      const total = peers.reduce((n, p) => n + p.rollbacks, 0);
      corrections += Number(total > lastTotal);
      lastTotal = total;
      if (peers[0].picture) ctx.putImageData(peers[0].picture, 0, 0);
      $('progress').value = t + 1;
      $('status').textContent = 'Tick ' + (t + 1) + ' / 240 · ' + total + ' corrections';
    }
    const duration = performance.now() - start;
    const { ram, drivers } = peers[0];
    check(ram.length === 4194304 && peers.every(p => p.ram.length === ram.length &&
      p.ram.every((byte, i) => byte === ram[i])), 'Final memory mismatch');
    check(drivers.every(([mode, distance]) => mode === 1 && distance > 0), 'A driver did not race');
    check(confirmedTicks === (late ? 200 : 240), 'Unexpected confirmation count ' + confirmedTicks);
    check(corrections === (late ? 10 : 0) && lastTotal === (late ? 30 : 0) &&
      peers.every(p => p.replayed === 4 * p.rollbacks), 'Unexpected replay length');
    return {
      ticks, warmup, confirmedTicks, corrections, peerRollbacks: lastTotal,
      replayed: peers.reduce((n, p) => n + p.replayed, 0), matchingBytes: ram.length,
      steadyP95Ms: p95(steady), correctionP95Ms: corrected.length ? p95(corrected) : null,
      fourPeerP95Ms: p95(batches), batchesOverBudget: batches.filter(t => t > 1000 / 60).length,
      elapsedMs: +duration.toFixed(2),
      ramSha256: Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', ram)),
        n => n.toString(16).padStart(2, '0')).join(''),
    };
  } finally {
    for (const w of workers) w.terminate();
    URL.revokeObjectURL(url);
  }
}

$('go').onclick = async () => {
  $('go').disabled = true;
  $('status').removeAttribute('role');
  $('status').textContent = 'Starting four emulators…';
  $('result').textContent = '';
  $('progress').value = 0;
  $('grid').hidden = true;
  $('copy').hidden = $('manual').hidden = true;
  $('manual').value = '';
  $('copy').textContent = 'Copy summary';
  window.report = null;
  try {
    const context = $('race').getContext('2d');
    check(context, 'Canvas unavailable');
    context.clearRect(0, 0, 160, 120);
    $('phase').textContent = '1 / 2 · On-time inputs';
    const control = await benchmark(false);
    $('phase').textContent = '2 / 2 · Late turns';
    const delayed = await benchmark(true);
    check(control.ramSha256 === delayed.ramSha256, 'The delayed race diverged from the control');
    window.report = { control, delayed };
    $('status').setAttribute('role', 'status');
    $('phase').textContent = 'Both races complete';
    $('status').textContent = 'All four copies match the on-time race · 4 MiB checked per copy';
    $('result').textContent = delayed.peerRollbacks + ' rollbacks · ' + delayed.replayed +
      ' ticks replayed. Four-worker p95 was ' +
      control.fourPeerP95Ms + ' ms on time and ' + delayed.fourPeerP95Ms + ' ms with late turns. ' +
      delayed.batchesOverBudget + ' of 204 measured ticks exceeded 16.67 ms in the delayed race.';
    $('manual').value = 'LC64 v' + LC64_VERSION + ' · Four local copies · Scripted inputs\n' +
      $('status').textContent + '\n' + $('result').textContent;
    $('copy').hidden = false;
  } catch (e) {
    $('status').setAttribute('role', 'alert');
    $('phase').textContent = 'Test incomplete';
    $('grid').hidden = false;
    window.report = { error: String(e) };
    $('status').textContent = String(e);
  } finally {
    $('go').disabled = false;
    $('go').textContent = 'Run again';
  }
};

$('copy').onclick = async () => {
  const summary = $('manual').value;
  try {
    await navigator.clipboard.writeText(summary);
    if ($('manual').value === summary) $('copy').textContent = 'Copied';
  } catch {
    if ($('manual').value !== summary) return;
    $('manual').hidden = false;
    $('manual').focus();
    $('manual').select();
  }
};
