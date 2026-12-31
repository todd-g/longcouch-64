import type { WebGl2RdpQualityTier } from './rust-rdp-webgl2.mts';

/**
 * Opt-in adaptive frame-budget governor for local WebGL2 GPU-RDP visual quality tiers.
 *
 * Purely local presentation control: never drops guest work and never influences RDRAM,
 * checkpoint hashes, or simulated timing — @ref LLP 0001#d2
 * Tier transitions flush queued WebGL2 batches cleanly inside `setQualityTier` — @ref LLP 0004#d9
 *
 * Design summary (O(1) time and O(1) memory per step, zero allocations on steady-state holds):
 * - Budget-normalized Winsorized one-sided CUSUM for sustained/periodic (2-VI/3-VI/4-VI)
 *   overruns while rejecting isolated GC/JIT/network bursts.
 * - O(1) Robbins-Monro 85th-percentile upper-envelope trackers (`totQ85`, `gpuQ85`) so
 *   multi-VI alternating cadences neither under-estimate heavy-VI GPU pressure nor bounce
 *   on light-VI averages.
 * - CPU-vs-GPU pressure attribution with slow shared-SoC thermal-drift detection and
 *   post-switch effectiveness verification (avoids useless 2x -> 1x downgrades when purely
 *   CPU-bound with zero relief).
 * - Dual-loop blind async-GPU pacing detector with 2-stage causal A/B probe verification
 *   (`0 -> 1 -> 2` or immediate revert + exponential lockout when external lockstep stalls
 *   or 30 Hz Low Power Mode cap rAF).
 * - Learned tier-delta predictive recovery (`delta01Ms`, `delta12Ms`), measured `0 <-> 1`
 *   FBO/depth switch-cost tracking, asymmetric directional cooldowns, and per-boundary
 *   bounce damping.
 * - Explicit fixed-quality bypass, user quality floor/ceiling (`minQualityTier` /
 *   `maxQualityTier`), refresh-rate (`50`/`60`/`120` Hz) and spare headroom (`headroomMs`)
 *   support, and full sample/lifecycle hygiene.
 */

export type AdaptiveQualityMode = 'adaptive' | 'fixed';

export type AdaptiveLifecycleEvent = 'reconnect' | 'checkpoint_restore' | 'visibility_wake';

export type AdaptiveDecisionReason =
  | 'fixed'
  | 'bounds_clamp'
  | 'reset'
  | 'hidden'
  | 'wake'
  | 'reconnect'
  | 'checkpoint_restore'
  | 'idle_resume'
  | 'invalid_sample'
  | 'zero_sample'
  | 'grace'
  | 'rollback_ignore'
  | 'probing'
  | 'pacing_probe_t1_confirmed'
  | 'pacing_probe_escalate_t2'
  | 'pacing_probe_t2_confirmed'
  | 'pacing_probe_revert'
  | 'pacing2_probe_revert'
  | 'thermal_probe_revert'
  | 'cusum_gpu_down'
  | 'cusum_thermal_probe'
  | 'cusum_fasttex_down'
  | 'cusum_pacing_probe'
  | 'cusum_up'
  | 'hold';

export interface AdaptiveFrameBudgetOptions {
  /** Target display/emulation refresh rate in Hz (default `60`; use `50` for PAL). */
  readonly targetHz?: number;
  /** Optional explicit frame budget in ms (overrides `1000 / targetHz` when positive). */
  readonly targetFrameMs?: number;
  /** Spare main-thread/compositor headroom in ms reserved for video chat, recording, or UI (default `0`). */
  readonly headroomMs?: number;
  /** `'adaptive'` (default) adjusts local visual detail; `'fixed'` locks strictly to `fixedTier`. */
  readonly mode?: AdaptiveQualityMode;
  /** Tier used when `mode === 'fixed'` (default `minQualityTier`). */
  readonly fixedTier?: WebGl2RdpQualityTier;
  /** Initial tier when `mode === 'adaptive'` (clamped to `[minQualityTier, maxQualityTier]`, default `minQualityTier`). */
  readonly initialTier?: WebGl2RdpQualityTier;
  /** Highest visual quality allowed (`0` = 2x HD, `1` = 1x native, `2` = 1x + fastTex; default `0`). */
  readonly minQualityTier?: WebGl2RdpQualityTier;
  /** User quality floor / lowest visual quality allowed (e.g. `1` forbids `fastTex`; default `2`). */
  readonly maxQualityTier?: WebGl2RdpQualityTier;
  /** Warmup frames before first downgrade evaluation (default `75`). */
  readonly warmupFrames?: number;
  /** Initial document visibility state (default `false`). */
  readonly initialHidden?: boolean;
}

export interface AdaptiveFrameSample {
  /** Optional guest frame counter (informational; internal bounce windows use a monotonic step counter). */
  readonly frame?: number;
  /** Main-thread CPU/RSP/host work time for this step (ms). */
  readonly cpuMs?: number;
  /** Main-thread WebGL2 submission + present time for this step (ms). */
  readonly gpuMs?: number;
  /**
   * Optional true start-to-start wall pacing interval between consecutive steps (`stepStartMs - prevStepStartMs`, ms).
   * Must NOT be inter-step gap (`stepStartMs - prevStepEndMs`). Omit when unknown or when the previous
   * step overran synchronously / replayed a rollback / woke from hidden.
   */
  readonly frameIntervalMs?: number;
  /**
   * Optional inter-step idle gap (`stepStartMs - prevStepEndMs`, ms), used specifically to detect long
   * pauses without `document.hidden`. Falls back to `frameIntervalMs` when omitted.
   */
  readonly idleGapMs?: number;
  /** Optional rollback replay wall time on this step (ms). */
  readonly rollbackMs?: number;
  /** Optional count of rollback-replayed frames on this step. */
  readonly replayedFrames?: number;
  /** Optional WebGL2 draw count for this step (per-step delta from renderer stats). */
  readonly draws?: number;
  /** Optional FBO-hit indicator (`1` = WebGL2 FBO presented, `0` = software VI scanout fallback). */
  readonly fboHit?: 0 | 1;
  /** Whether the tab/document is currently hidden. */
  readonly hidden?: boolean;
  /** Optional lifecycle boundary event (reconnect / checkpoint restore / visibility wake). */
  readonly event?: AdaptiveLifecycleEvent | null;
}

export interface AdaptiveStepTimestampInput {
  /** Monotonic wall timestamp (`performance.now()`, ms) at the start of `step()`. */
  readonly stepStartMs: number;
  /** Monotonic wall timestamp (`performance.now()`, ms) at the end of `step()`. */
  readonly stepEndMs: number;
  /** Live-frame CPU/RSP/host work time (ms). */
  readonly cpuMs?: number;
  /** Live-frame WebGL2 submission + present time (ms). */
  readonly gpuMs?: number;
  /** Optional guest frame counter. */
  readonly frame?: number;
  /** Optional rollback replay wall time on this step (ms). */
  readonly rollbackMs?: number;
  /** Optional count of rollback-replayed frames on this step. */
  readonly replayedFrames?: number;
  /** Optional cumulative WebGL2 `stats.draws` counter (converted to per-step delta). */
  readonly drawsTotal?: number;
  /** Optional per-step WebGL2 draw delta (used directly when `drawsTotal` is omitted). */
  readonly draws?: number;
  /** Optional FBO-hit indicator (`1` = WebGL2 FBO presented, `0` = software VI scanout fallback). */
  readonly fboHit?: 0 | 1;
  /** Whether the tab/document is currently hidden. */
  readonly hidden?: boolean;
  /** Optional lifecycle boundary event (reconnect / checkpoint restore / visibility wake). */
  readonly event?: AdaptiveLifecycleEvent | null;
  /**
   * Optional hint indicating whether host pacing reflects display/GPU cadence (`true`, default)
   * or an intentional host/network lockstep wait (`false`, suppresses `frameIntervalMs`).
   */
  readonly pacingValid?: boolean;
}

export interface AdaptiveStepTimingMapperOptions {
  /** Target display/emulation refresh rate in Hz (default `60`). */
  readonly targetHz?: number;
  /** Optional explicit frame budget in ms (overrides `1000 / targetHz` when positive). */
  readonly targetFrameMs?: number;
}

export interface AdaptiveFrameDecision {
  readonly tier: WebGl2RdpQualityTier;
  readonly previousTier: WebGl2RdpQualityTier;
  readonly changed: boolean;
  readonly reason: AdaptiveDecisionReason;
}

export interface AdaptiveFrameDiagnostics {
  readonly mode: AdaptiveQualityMode;
  readonly tier: WebGl2RdpQualityTier;
  readonly appliedTier: WebGl2RdpQualityTier;
  readonly minQualityTier: WebGl2RdpQualityTier;
  readonly maxQualityTier: WebGl2RdpQualityTier;
  readonly targetHz: number;
  readonly frameBudgetMs: number;
  readonly headroomMs: number;
  readonly effectiveBudgetMs: number;
  readonly tierChanges: number;
  readonly validSamples: number;
  readonly cpuEmaMs: number;
  readonly gpuEmaMs: number;
  readonly totEmaMs: number;
  readonly totQ85Ms: number;
  readonly gpuQ85Ms: number;
  readonly intervalEmaMs: number;
  readonly delta01Ms: number;
  readonly delta12Ms: number;
  readonly observedSwitchCost01Ms: number;
  readonly bounce01: number;
  readonly bounce12: number;
  readonly pacingLockoutFrames: number;
  readonly cpuOnlyLockoutFrames: number;
  readonly blindConfirmedTier: WebGl2RdpQualityTier;
}

interface SwitchRecord {
  readonly stepSeq: number;
  readonly from: WebGl2RdpQualityTier;
  readonly to: WebGl2RdpQualityTier;
}

interface ActiveProbe {
  readonly kind: 'pacing1' | 'pacing2' | 'thermal';
  readonly originTier: WebGl2RdpQualityTier;
  readonly preTot: number;
  readonly preGpu: number;
  readonly preInterval: number;
  readonly preDraws: number;
  readonly evalLen: number;
  frames: number;
  totalSteps: number;
  skippedFrames: number;
  totSum: number;
  gpuSum: number;
  intSum: number;
  slipFrames: number;
  badBeatFrames: number;
  minInt: number;
  maxInt: number;
}

interface DeltaMeasurement {
  readonly boundary: '01' | '12';
  readonly preTot: number;
  frames: number;
  totSum: number;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function clampTier(v: number | undefined, lo: WebGl2RdpQualityTier = 0, hi: WebGl2RdpQualityTier = 2): WebGl2RdpQualityTier {
  const n = Number.isFinite(v) ? Math.trunc(v as number) : lo;
  const c = clamp(n, lo, hi);
  return c === 2 ? 2 : c === 1 ? 1 : 0;
}

function round2(v: number): number {
  return Math.round(v * 100) / 100;
}

const HOLD_DECISIONS: readonly [
  AdaptiveFrameDecision,
  AdaptiveFrameDecision,
  AdaptiveFrameDecision,
] = [
  Object.freeze({ tier: 0, previousTier: 0, changed: false, reason: 'hold' }),
  Object.freeze({ tier: 1, previousTier: 1, changed: false, reason: 'hold' }),
  Object.freeze({ tier: 2, previousTier: 2, changed: false, reason: 'hold' }),
];

/**
 * Stateless-per-output adapter helper that converts monotonic `(stepStartMs, stepEndMs)`
 * timestamps and cumulative renderer counters into clean `AdaptiveFrameSample` records.
 *
 * Separates true start-to-start cadence (`frameIntervalMs = stepStartMs - prevStepStartMs`)
 * from inter-step idle gap (`idleGapMs = stepStartMs - prevStepEndMs`) and suppresses
 * `frameIntervalMs` whenever the *previous* step's own synchronous work (rollback, overrun,
 * visibility hide/wake, reconnect, or non-monotonic clock) would bleed into the next frame's
 * start-to-start delta.
 */
export class AdaptiveStepTimingMapper {
  private frameBudgetMs: number;
  private prevStepStartMs: number | null = null;
  private prevStepEndMs: number | null = null;
  private prevContaminatedNextStart = false;
  private prevDrawsTotal: number | null = null;

  constructor(options: AdaptiveStepTimingMapperOptions = {}) {
    const rawHz = options.targetHz;
    const hz = Number.isFinite(rawHz) && (rawHz as number) > 0 ? clamp(rawHz as number, 20, 240) : 60;
    const rawFrameMs = options.targetFrameMs;
    this.frameBudgetMs =
      Number.isFinite(rawFrameMs) && (rawFrameMs as number) > 0
        ? clamp(rawFrameMs as number, 4, 100)
        : 1000 / hz;
  }

  setTargetHz(hz: number): void {
    if (!Number.isFinite(hz) || hz <= 0) return;
    this.frameBudgetMs = 1000 / clamp(hz, 20, 240);
  }

  reset(): void {
    this.prevStepStartMs = null;
    this.prevStepEndMs = null;
    this.prevContaminatedNextStart = false;
    this.prevDrawsTotal = null;
  }

  mapStep(input: AdaptiveStepTimestampInput): AdaptiveFrameSample {
    const startOk = Number.isFinite(input.stepStartMs);
    const endOk = Number.isFinite(input.stepEndMs);
    const hidden = Boolean(input.hidden);
    const event = input.event ?? null;
    const isLifecycleReset =
      hidden || event === 'reconnect' || event === 'checkpoint_restore' || event === 'visibility_wake';

    let draws: number | undefined = input.draws;
    if (Number.isFinite(input.drawsTotal) && (input.drawsTotal as number) >= 0) {
      const cur = input.drawsTotal as number;
      if (this.prevDrawsTotal !== null && cur >= this.prevDrawsTotal) {
        draws = cur - this.prevDrawsTotal;
      } else {
        draws = undefined;
      }
      this.prevDrawsTotal = cur;
    }

    let idleGapMs: number | undefined;
    let frameIntervalMs: number | undefined;

    if (startOk && endOk) {
      const startMs = input.stepStartMs;
      const endMs = input.stepEndMs;
      const stepDurationMs = endMs - startMs;
      const clockValid = stepDurationMs >= 0;

      if (clockValid && this.prevStepStartMs !== null && this.prevStepEndMs !== null) {
        const rawGap = startMs - this.prevStepEndMs;
        const rawStartToStart = startMs - this.prevStepStartMs;
        if (rawGap >= 0 && rawStartToStart > 0) {
          idleGapMs = rawGap;
          if (!isLifecycleReset && !this.prevContaminatedNextStart && input.pacingValid !== false) {
            frameIntervalMs = rawStartToStart;
          }
        }
      }

      if (clockValid && !hidden) {
        this.prevStepStartMs = startMs;
        this.prevStepEndMs = endMs;
        const hasRollback = (input.replayedFrames ?? 0) > 0 || (input.rollbackMs ?? 0) > 1.0;
        const prevSyncOverrun = stepDurationMs > this.frameBudgetMs * 0.95;
        this.prevContaminatedNextStart = isLifecycleReset || hasRollback || prevSyncOverrun;
      } else {
        this.prevStepStartMs = null;
        this.prevStepEndMs = null;
        this.prevContaminatedNextStart = true;
      }
    } else {
      this.prevStepStartMs = null;
      this.prevStepEndMs = null;
      this.prevContaminatedNextStart = true;
    }

    return {
      frame: input.frame,
      cpuMs: input.cpuMs,
      gpuMs: input.gpuMs,
      frameIntervalMs,
      idleGapMs,
      rollbackMs: input.rollbackMs,
      replayedFrames: input.replayedFrames,
      draws,
      fboHit: input.fboHit,
      hidden,
      event,
    };
  }
}

export function createAdaptiveStepTimingMapper(
  options?: AdaptiveStepTimingMapperOptions,
): AdaptiveStepTimingMapper {
  return new AdaptiveStepTimingMapper(options);
}

export class AdaptiveFrameBudgetGovernor {
  private hz = 60;
  private frameBudgetMs = 1000 / 60;
  private headroomMs = 0;
  private effectiveBudgetMs = 1000 / 60;
  private mode: AdaptiveQualityMode = 'adaptive';
  private minTier: WebGl2RdpQualityTier = 0;
  private maxTier: WebGl2RdpQualityTier = 2;
  private fixedTier: WebGl2RdpQualityTier = 0;
  private warmupFrames = 75;

  private currentTier: WebGl2RdpQualityTier = 0;
  private appliedTier: WebGl2RdpQualityTier = 0;
  private pendingReason: AdaptiveDecisionReason | null = null;
  private downCooldown = 75;
  private upCooldown = 75;
  private ignoreFrames = 0;
  private wasHidden = false;
  private stepSeq = 0;
  private validSamples = 0;
  private tierSamples = 0;

  private cpuEma = 0;
  private gpuEma = 0;
  private totEma = 0;
  private totQ85 = 0;
  private gpuQ85 = 0;
  private drawsEma = 0;
  private hasDrawsSignal = false;
  private intervalEma = 1000 / 60;
  private prevIntervalMs = 0;
  private consecLongIntervals = 0;
  private cpuSlowEma = 0;
  private cpuFloorEma = 0;

  private sDown = 0;
  private sPace = 0;
  private sUp = 0;
  private tierChanges = 0;

  private observedSwitchCost01 = 6.0;
  private pendingReallocMeasure = false;
  private preSwitchGpuEma = 0;
  private recentSwitches: SwitchRecord[] = [];
  private bounce01 = 0;
  private bounce12 = 0;

  private delta01Ms = 0;
  private delta12Ms = 0;
  private pendingDeltaMeasure: DeltaMeasurement | null = null;

  private probe: ActiveProbe | null = null;
  private cpuOnlyLockout = 0;
  private cpuProbeFails = 0;
  private pacingLockout = 0;
  private pacingProbeFails = 0;
  private normalPacingStreak = 0;
  private blindConfirmedTier: WebGl2RdpQualityTier = 0;
  private blindFailDraws = 0;

  constructor(options: AdaptiveFrameBudgetOptions = {}) {
    this.applyConfig(options);
    const targetTier = this.computeTargetTier(options.initialTier);
    const initialApplied = options.initialTier !== undefined ? clampTier(options.initialTier, 0, 2) : targetTier;
    this.resetState(targetTier, initialApplied, options.initialHidden);
  }

  get tier(): WebGl2RdpQualityTier {
    return this.currentTier;
  }

  private computeTargetTier(candidate?: WebGl2RdpQualityTier): WebGl2RdpQualityTier {
    return this.mode === 'fixed'
      ? this.fixedTier
      : clampTier(candidate ?? this.minTier, this.minTier, this.maxTier);
  }

  private applyConfig(options: AdaptiveFrameBudgetOptions): void {
    const rawHz = options.targetHz;
    this.hz = Number.isFinite(rawHz) && (rawHz as number) > 0 ? clamp(rawHz as number, 20, 240) : 60;
    const rawFrameMs = options.targetFrameMs;
    this.frameBudgetMs =
      Number.isFinite(rawFrameMs) && (rawFrameMs as number) > 0
        ? clamp(rawFrameMs as number, 4, 100)
        : 1000 / this.hz;
    if (Number.isFinite(rawFrameMs) && (rawFrameMs as number) > 0 && !Number.isFinite(rawHz)) {
      this.hz = clamp(1000 / this.frameBudgetMs, 20, 240);
    }
    const rawHeadroom = options.headroomMs;
    this.headroomMs = Number.isFinite(rawHeadroom)
      ? clamp(rawHeadroom as number, 0, Math.max(0, this.frameBudgetMs - 4))
      : 0;
    this.effectiveBudgetMs = Math.max(4, this.frameBudgetMs - this.headroomMs);

    this.mode = options.mode === 'fixed' ? 'fixed' : 'adaptive';
    this.minTier = clampTier(options.minQualityTier, 0, 2);
    this.maxTier = clampTier(options.maxQualityTier ?? 2, this.minTier, 2);
    this.fixedTier = clampTier(options.fixedTier ?? this.minTier, 0, 2);
    this.warmupFrames = Number.isFinite(options.warmupFrames)
      ? clamp(Math.trunc(options.warmupFrames as number), 0, 600)
      : 75;
  }

  private resetState(
    targetTier: WebGl2RdpQualityTier,
    appliedTier: WebGl2RdpQualityTier,
    initialHidden?: boolean,
    pendingReason: AdaptiveDecisionReason | null = null,
  ): void {
    this.currentTier = targetTier;
    this.appliedTier = appliedTier;
    this.pendingReason =
      targetTier !== appliedTier
        ? (pendingReason ?? (this.mode === 'fixed' ? 'fixed' : 'bounds_clamp'))
        : null;
    this.downCooldown = this.warmupFrames;
    this.upCooldown = this.warmupFrames;
    this.ignoreFrames = 0;
    this.wasHidden = Boolean(initialHidden);
    this.stepSeq = 0;
    this.validSamples = 0;
    this.tierSamples = 0;

    this.cpuEma = 0;
    this.gpuEma = 0;
    this.totEma = 0;
    this.totQ85 = 0;
    this.gpuQ85 = 0;
    this.drawsEma = 0;
    this.hasDrawsSignal = false;
    this.intervalEma = this.frameBudgetMs;
    this.prevIntervalMs = 0;
    this.consecLongIntervals = 0;
    this.cpuSlowEma = 0;
    this.cpuFloorEma = 0;

    this.sDown = 0;
    this.sPace = 0;
    this.sUp = 0;
    this.tierChanges = 0;

    this.observedSwitchCost01 = 6.0;
    this.pendingReallocMeasure = false;
    this.preSwitchGpuEma = 0;
    this.recentSwitches = [];
    this.bounce01 = 0;
    this.bounce12 = 0;

    this.delta01Ms = 0;
    this.delta12Ms = 0;
    this.pendingDeltaMeasure = null;

    this.probe = null;
    this.cpuOnlyLockout = 0;
    this.cpuProbeFails = 0;
    this.pacingLockout = 0;
    this.pacingProbeFails = 0;
    this.normalPacingStreak = 0;
    this.blindConfirmedTier = 0;
    this.blindFailDraws = 0;
  }

  /** Cancel any in-flight probe, delta, or FBO realloc measurement invalidated by a lifecycle/config change. */
  private cancelInFlight(): void {
    this.probe = null;
    this.pendingDeltaMeasure = null;
    this.pendingReallocMeasure = false;
    this.prevIntervalMs = 0;
    this.consecLongIntervals = 0;
  }

  /** Account for an unmeasured step (rollback/invalid/zero) against active probe lifetime & consecutive-skip cap. */
  private noteProbeUnmeasuredStep(): void {
    if (!this.probe) return;
    this.probe.totalSteps++;
    this.probe.skippedFrames++;
    if (this.probe.skippedFrames >= 8 || this.probe.totalSteps > this.probe.evalLen * 3) {
      this.cancelInFlight();
    }
  }

  private handleHidden(): void {
    this.wasHidden = true;
    this.cancelInFlight();
    this.sDown = 0;
    this.sPace = 0;
    this.sUp = 0;
  }

  /** Reset learned telemetry and counters (e.g. on ROM reload or new match). */
  reset(options?: AdaptiveFrameBudgetOptions): void {
    const prevApplied = this.appliedTier;
    if (options) {
      this.applyConfig({
        targetHz: options.targetHz ?? this.hz,
        targetFrameMs: options.targetFrameMs,
        headroomMs: options.headroomMs ?? this.headroomMs,
        mode: options.mode ?? this.mode,
        fixedTier: options.fixedTier ?? this.fixedTier,
        minQualityTier: options.minQualityTier ?? this.minTier,
        maxQualityTier: options.maxQualityTier ?? this.maxTier,
        warmupFrames: options.warmupFrames ?? this.warmupFrames,
      });
    }
    const targetTier = this.computeTargetTier(options?.initialTier ?? this.currentTier);
    this.resetState(targetTier, prevApplied, options?.initialHidden ?? false, 'reset');
  }

  /** Update target refresh rate at runtime (e.g. 50 Hz PAL <-> 60 Hz NTSC). No-op when unchanged. */
  setTargetHz(hz: number): void {
    if (!Number.isFinite(hz) || hz <= 0) return;
    const nextHz = clamp(hz, 20, 240);
    const nextBudget = 1000 / nextHz;
    if (Math.abs(nextHz - this.hz) < 1e-9 && Math.abs(nextBudget - this.frameBudgetMs) < 1e-9) {
      return;
    }
    this.hz = nextHz;
    this.frameBudgetMs = nextBudget;
    this.headroomMs = Math.min(this.headroomMs, Math.max(0, this.frameBudgetMs - 4));
    this.effectiveBudgetMs = Math.max(4, this.frameBudgetMs - this.headroomMs);
    this.cancelInFlight();
    this.intervalEma = this.frameBudgetMs;
    this.normalPacingStreak = 0;
    this.sDown *= 0.5;
    this.sUp *= 0.5;
    this.sPace = 0;
  }

  /** Update spare headroom reserve at runtime (e.g. video chat / MediaRecorder toggled on/off). No-op when unchanged. */
  setHeadroomMs(headroomMs: number): void {
    if (!Number.isFinite(headroomMs)) return;
    const nextHeadroom = clamp(headroomMs, 0, Math.max(0, this.frameBudgetMs - 4));
    if (Math.abs(nextHeadroom - this.headroomMs) < 1e-9) {
      return;
    }
    this.headroomMs = nextHeadroom;
    this.effectiveBudgetMs = Math.max(4, this.frameBudgetMs - this.headroomMs);
    this.cancelInFlight();
    this.sDown *= 0.5;
    this.sUp *= 0.5;
  }

  /** Switch between `'adaptive'` and `'fixed'` quality bypass at runtime. No-op when unchanged. */
  setMode(mode: AdaptiveQualityMode, fixedTier?: WebGl2RdpQualityTier): void {
    const nextMode: AdaptiveQualityMode = mode === 'fixed' ? 'fixed' : 'adaptive';
    const nextFixedTier = fixedTier !== undefined ? clampTier(fixedTier, 0, 2) : this.fixedTier;
    const nextTargetTier =
      nextMode === 'fixed'
        ? nextFixedTier
        : clampTier(this.currentTier, this.minTier, this.maxTier);
    if (
      nextMode === this.mode &&
      nextFixedTier === this.fixedTier &&
      nextTargetTier === this.currentTier
    ) {
      return;
    }
    this.mode = nextMode;
    this.fixedTier = nextFixedTier;
    this.currentTier = nextTargetTier;
    this.cancelInFlight();
    if (this.mode === 'fixed') {
      this.sDown = 0;
      this.sUp = 0;
      this.sPace = 0;
      this.pendingReason = this.currentTier !== this.appliedTier ? 'fixed' : null;
    } else {
      this.pendingReason = this.currentTier !== this.appliedTier ? 'bounds_clamp' : null;
    }
  }

  /** Update quality ceiling (`minQualityTier`) and user quality floor (`maxQualityTier`) at runtime. No-op when unchanged. */
  setQualityBounds(minQualityTier: WebGl2RdpQualityTier, maxQualityTier: WebGl2RdpQualityTier): void {
    const nextMin = clampTier(minQualityTier, 0, 2);
    const nextMax = clampTier(maxQualityTier, nextMin, 2);
    if (nextMin === this.minTier && nextMax === this.maxTier) {
      return;
    }
    this.minTier = nextMin;
    this.maxTier = nextMax;
    this.cancelInFlight();
    if (this.blindConfirmedTier > this.maxTier || this.blindConfirmedTier < this.minTier) {
      this.blindConfirmedTier = 0;
      this.blindFailDraws = 0;
    }
    if (this.mode !== 'fixed') {
      const clamped = clampTier(this.currentTier, this.minTier, this.maxTier);
      if (clamped !== this.currentTier) {
        this.currentTier = clamped;
        this.tierSamples = 0;
      }
      this.pendingReason = this.currentTier !== this.appliedTier ? 'bounds_clamp' : null;
    }
  }

  /** Notify the governor of a browser `visibilitychange` event. */
  onVisibilityChange(hidden: boolean): void {
    if (hidden) {
      this.handleHidden();
    }
  }

  /** Report measured immediate `setQualityTier()` wall time (ms) after a `0 <-> 1` scale switch. */
  reportSwitchCost(costMs: number): void {
    if (Number.isFinite(costMs) && costMs > 0.5) {
      this.observedSwitchCost01 = clamp(this.observedSwitchCost01 * 0.5 + costMs * 0.5, 1, 50);
    }
  }

  private resetTransient(graceFrames: number, clearSceneMemory = false): void {
    this.cancelInFlight();
    this.ignoreFrames = Math.max(this.ignoreFrames, graceFrames);
    this.sDown = 0;
    this.sPace = 0;
    this.sUp *= 0.3;
    if (clearSceneMemory) {
      this.tierSamples = 0;
      this.recentSwitches = [];
      this.blindConfirmedTier = 0;
      this.blindFailDraws = 0;
    }
  }

  private recordTransition(
    fromTier: WebGl2RdpQualityTier,
    toTier: WebGl2RdpQualityTier,
    isProbe = false,
  ): void {
    this.tierChanges++;
    this.tierSamples = 0;
    const scaleChanged = (fromTier === 0) !== (toTier === 0);
    const is01 = (fromTier === 0 && toTier === 1) || (fromTier === 1 && toTier === 0);
    const is12 = (fromTier === 1 && toTier === 2) || (fromTier === 2 && toTier === 1);
    if (!isProbe) {
      const prev = this.recentSwitches[this.recentSwitches.length - 1];
      if (prev && prev.from === toTier && prev.to === fromTier && this.stepSeq - prev.stepSeq <= 540) {
        if (is01) this.bounce01 = Math.min(4.0, this.bounce01 + 1.25);
        if (is12) this.bounce12 = Math.min(4.0, this.bounce12 + 1.5);
      }
      this.recentSwitches.push({ stepSeq: this.stepSeq, from: fromTier, to: toTier });
      if (this.recentSwitches.length > 8) this.recentSwitches.shift();
    }
    if (scaleChanged) {
      this.pendingReallocMeasure = true;
      this.preSwitchGpuEma = this.gpuEma;
    }
    if (!isProbe && toTier > fromTier) {
      this.pendingDeltaMeasure = {
        boundary: toTier === 1 ? '01' : '12',
        preTot: Math.max(this.totEma, this.totQ85),
        frames: 0,
        totSum: 0,
      };
    } else {
      this.pendingDeltaMeasure = null;
    }
  }

  private hold(reason: AdaptiveDecisionReason): AdaptiveFrameDecision {
    if (reason === 'hold') return HOLD_DECISIONS[this.appliedTier];
    return {
      tier: this.appliedTier,
      previousTier: this.appliedTier,
      changed: false,
      reason,
    };
  }

  private transition(
    previousTier: WebGl2RdpQualityTier,
    nextTier: WebGl2RdpQualityTier,
    reason: AdaptiveDecisionReason,
  ): AdaptiveFrameDecision {
    this.currentTier = nextTier;
    this.appliedTier = nextTier;
    this.pendingReason = null;
    return {
      tier: nextTier,
      previousTier,
      changed: nextTier !== previousTier,
      reason,
    };
  }

  /** Advance one live frame sample and return the target local visual quality tier. */
  step(sample: AdaptiveFrameSample): AdaptiveFrameDecision {
    // Never emit renderer tier changes while hidden (avoids background-tab GL FBO reallocations);
    // any pending setter/reset change will be emitted on the first visible step.
    if (sample.hidden) {
      this.handleHidden();
      return this.hold('hidden');
    }

    this.stepSeq++;

    let lifecycleReason: AdaptiveDecisionReason | null = null;
    if (this.wasHidden || sample.event === 'visibility_wake') {
      this.wasHidden = false;
      this.resetTransient(15, false);
      lifecycleReason = 'wake';
    } else if (sample.event === 'checkpoint_restore' || sample.event === 'reconnect') {
      this.resetTransient(12, true);
      lifecycleReason = sample.event;
    } else {
      const idleThreshold = Math.max(250, this.frameBudgetMs * 8);
      const gapForIdle = Number.isFinite(sample.idleGapMs) ? sample.idleGapMs : sample.frameIntervalMs;
      if (Number.isFinite(gapForIdle) && (gapForIdle as number) > idleThreshold) {
        this.resetTransient(10, false);
        lifecycleReason = 'idle_resume';
      }
    }

    // Emit any pending tier change from constructor initialTier mismatch, setMode, setQualityBounds, or reset
    // exactly once with the true renderer `previousTier` so adapter `if (decision.changed)` stays in lockstep.
    if (this.currentTier !== this.appliedTier) {
      const prev = this.appliedTier;
      const next = this.currentTier;
      const reason = this.pendingReason ?? (this.mode === 'fixed' ? 'fixed' : 'bounds_clamp');
      this.tierChanges++;
      this.tierSamples = 0;
      this.cancelInFlight();
      if (this.mode !== 'fixed') {
        const scaleChanged = (prev === 0) !== (next === 0);
        if (scaleChanged) {
          this.ignoreFrames = Math.max(this.ignoreFrames, 6);
          if (lifecycleReason === null) {
            this.pendingReallocMeasure = true;
            this.preSwitchGpuEma = this.gpuEma;
          }
        } else {
          this.ignoreFrames = Math.max(this.ignoreFrames, 2);
        }
      }
      return this.transition(prev, next, reason);
    }

    if (this.mode === 'fixed') {
      return this.hold('fixed');
    }

    if (lifecycleReason !== null) {
      return this.hold(lifecycleReason);
    }

    const cpuMs = sample.cpuMs;
    const gpuMs = sample.gpuMs;
    if (
      !Number.isFinite(cpuMs) ||
      !Number.isFinite(gpuMs) ||
      (cpuMs as number) < 0 ||
      (gpuMs as number) < 0
    ) {
      this.pendingReallocMeasure = false;
      this.prevIntervalMs = 0;
      this.consecLongIntervals = 0;
      this.noteProbeUnmeasuredStep();
      return this.hold('invalid_sample');
    }
    const cMs = cpuMs as number;
    const gMs = gpuMs as number;
    if (cMs === 0 && gMs === 0) {
      this.pendingReallocMeasure = false;
      this.prevIntervalMs = 0;
      this.consecLongIntervals = 0;
      this.noteProbeUnmeasuredStep();
      return this.hold('zero_sample');
    }

    // Check rollback BEFORE measuring post-switch FBO realloc so rollback GPU flush spikes
    // on frame t+1 after a 0 <-> 1 switch never poison `observedSwitchCost01`.
    if ((sample.replayedFrames ?? 0) > 0 || (sample.rollbackMs ?? 0) > 1.0) {
      this.pendingReallocMeasure = false;
      this.prevIntervalMs = 0;
      this.consecLongIntervals = 0;
      this.noteProbeUnmeasuredStep();
      return this.hold('rollback_ignore');
    }

    // Measure next-frame WebGL2 FBO/depth reallocation spike immediately after a 0 <-> 1 switch.
    if (this.pendingReallocMeasure) {
      this.pendingReallocMeasure = false;
      const reallocSpike = Math.max(0, gMs - this.preSwitchGpuEma);
      if (reallocSpike > 1.0) {
        this.observedSwitchCost01 = clamp(this.observedSwitchCost01 * 0.6 + (reallocSpike + 3.0) * 0.4, 1, 50);
      }
    }

    if (this.ignoreFrames > 0) {
      this.ignoreFrames--;
      this.prevIntervalMs = 0;
      this.consecLongIntervals = 0;
      return this.hold('grace');
    }

    const B = this.effectiveBudgetMs;
    const F = this.frameBudgetMs;
    const totMs = cMs + gMs;
    const hasInterval = Number.isFinite(sample.frameIntervalMs) && (sample.frameIntervalMs as number) > 0;
    const intervalMs = hasInterval ? (sample.frameIntervalMs as number) : F;

    this.validSamples++;
    this.tierSamples++;

    // Fast re-seeding after entering a tier clears stale pre-switch averages quickly.
    const alpha = this.tierSamples <= 10 ? 1 / this.tierSamples : 0.08;
    const slowAlpha = this.validSamples <= 30 ? 1 / this.validSamples : 0.012;
    this.cpuEma = this.tierSamples === 1 ? cMs : this.cpuEma + alpha * (cMs - this.cpuEma);
    this.gpuEma = this.tierSamples === 1 ? gMs : this.gpuEma + alpha * (gMs - this.gpuEma);
    this.totEma = this.tierSamples === 1 ? totMs : this.totEma + alpha * (totMs - this.totEma);

    const qStep = (this.tierSamples <= 12 ? 0.14 : 0.045) * B;
    if (this.tierSamples === 1) {
      this.totQ85 = totMs;
      this.gpuQ85 = gMs;
    } else {
      this.totQ85 = clamp(this.totQ85 + (totMs > this.totQ85 ? 0.85 : -0.15) * qStep, 0, B * 4);
      this.gpuQ85 = clamp(this.gpuQ85 + (gMs > this.gpuQ85 ? 0.85 : -0.15) * (qStep * 0.7), 0, B * 4);
    }

    if (Number.isFinite(sample.draws) && (sample.draws as number) >= 0) {
      const draws = sample.draws as number;
      this.drawsEma = !this.hasDrawsSignal ? draws : this.drawsEma + 0.06 * (draws - this.drawsEma);
      this.hasDrawsSignal = true;
    }
    const prevInt = this.prevIntervalMs;
    if (hasInterval) {
      this.intervalEma =
        this.tierSamples === 1 ? intervalMs : this.intervalEma + 0.14 * (intervalMs - this.intervalEma);
      this.consecLongIntervals = intervalMs > F * 1.25 ? this.consecLongIntervals + 1 : 0;
      this.prevIntervalMs = intervalMs;
    } else {
      this.consecLongIntervals = 0;
      this.prevIntervalMs = 0;
    }
    // Bounded fractional-cadence beat geometry (general for any displayHz > guestHz, e.g. 60-on-90, 50-on-60, 60-on-75):
    // single isolated long beat <= 1.75*F following a non-catch-up short beat in [0.55*F, 1.12*F] with ratio <= 2.35.
    const boundedBeatLocal =
      hasInterval &&
      intervalMs > F * 1.25 &&
      intervalMs <= F * 1.75 &&
      this.consecLongIntervals === 1 &&
      prevInt >= F * 0.55 &&
      prevInt <= F * 1.12 &&
      intervalMs <= prevInt * 2.35;
    const boundedCadenceBeat = boundedBeatLocal && this.intervalEma <= F * 1.12;
    // First interval after a missing/suppressed interval (prevInt === 0) cannot verify beat pairing;
    // treat a single bounded long beat under healthy mean pacing as neutral (neither penalize nor reward),
    // while any second consecutive long beat (consecLongIntervals >= 2), >1.75*F freeze, or slow EMA still flags immediately.
    const orphanBoundedBeat =
      hasInterval &&
      prevInt === 0 &&
      intervalMs > F * 1.25 &&
      intervalMs <= F * 1.75 &&
      this.consecLongIntervals === 1 &&
      this.intervalEma <= F * 1.12;

    this.cpuSlowEma = this.validSamples === 1 ? cMs : this.cpuSlowEma + slowAlpha * (cMs - this.cpuSlowEma);
    if (this.validSamples <= 60) {
      this.cpuFloorEma = this.cpuSlowEma;
    } else if (cMs < this.cpuFloorEma) {
      this.cpuFloorEma = this.cpuFloorEma * 0.98 + cMs * 0.02;
    } else {
      this.cpuFloorEma = this.cpuFloorEma * 0.9995 + cMs * 0.0005;
    }

    if (this.pendingDeltaMeasure) {
      const m = this.pendingDeltaMeasure;
      m.frames++;
      m.totSum += totMs;
      if (m.frames >= 18) {
        const postEnv = Math.max(m.totSum / m.frames, this.totQ85);
        const saved = clamp(m.preTot - postEnv, 0, B * 1.5);
        if (m.boundary === '01') {
          this.delta01Ms = this.delta01Ms === 0 ? saved : this.delta01Ms * 0.4 + saved * 0.6;
        } else {
          this.delta12Ms = this.delta12Ms === 0 ? saved : this.delta12Ms * 0.4 + saved * 0.6;
        }
        this.pendingDeltaMeasure = null;
      }
    }

    this.bounce01 = Math.max(0, this.bounce01 - 0.001);
    this.bounce12 = Math.max(0, this.bounce12 - 0.001);
    this.delta01Ms *= 0.99985;
    this.delta12Ms *= 0.99985;

    if (this.cpuOnlyLockout > 0) this.cpuOnlyLockout--;
    if (this.totEma < B * 0.85) this.cpuProbeFails = 0;

    if (hasInterval && (intervalMs <= F * 1.12 || boundedCadenceBeat)) {
      this.normalPacingStreak++;
      // Require sustained clean pacing (~20s at 60 Hz) before decaying failed-probe backoff,
      // so recurrent/intermittent network bursts (every few seconds) don't reset backoff and thrash.
      if (this.normalPacingStreak >= 1200) {
        this.normalPacingStreak = 0;
        if (this.pacingProbeFails > 0) this.pacingProbeFails--;
      }
    } else if (hasInterval && intervalMs > F * 1.25 && !orphanBoundedBeat) {
      this.normalPacingStreak = 0;
    }
    if (this.pacingLockout > 0) this.pacingLockout--;

    // Active causal probe verification (thermal or 2-stage blind async-GPU pacing).
    if (this.probe) {
      const p = this.probe;
      p.totalSteps++;
      if (p.totalSteps > p.evalLen * 3) {
        this.cancelInFlight();
        return this.hold('hold');
      }
      // For pacing probes, skip intermittent missing/suppressed intervals (e.g. post-rollback or marked waits),
      // cancelling only on >=8 consecutive missing intervals or exceeding bounded probe lifetime (3x evalLen).
      if ((p.kind === 'pacing1' || p.kind === 'pacing2') && !hasInterval) {
        p.skippedFrames++;
        if (p.skippedFrames >= 8) {
          this.cancelInFlight();
          return this.hold('hold');
        }
        return this.hold('probing');
      }
      p.skippedFrames = 0;
      p.frames++;
      // For pacing probes, score only the settled trailing half of the window so delayed
      // swapchain drain (or a stall that already cleared during the first half) doesn't trigger
      // false Tier-2 escalations or reject true relief.
      const isPacingProbe = p.kind === 'pacing1' || p.kind === 'pacing2';
      const evalStart = isPacingProbe ? Math.floor(p.evalLen / 2) : 0;
      if (p.frames > evalStart) {
        p.totSum += totMs;
        p.gpuSum += gMs;
        p.intSum += intervalMs;
        if (hasInterval) {
          if (intervalMs < p.minInt) p.minInt = intervalMs;
          if (intervalMs > p.maxInt) p.maxInt = intervalMs;
          if (intervalMs > F * 1.25) {
            p.slipFrames++;
            if (!boundedBeatLocal && !orphanBoundedBeat) p.badBeatFrames++;
          }
        }
      }
      if (p.frames >= p.evalLen) {
        const evalCount = Math.max(1, p.frames - evalStart);
        const postTot = p.totSum / evalCount;
        const postGpu = p.gpuSum / evalCount;
        const postInt = p.intSum / evalCount;
        const postSlipRate = p.slipFrames / evalCount;
        const postBadBeatRate = p.badBeatFrames / evalCount;
        const smoothHealed =
          postSlipRate < 0.15 && (postInt < p.preInterval * 0.88 || postInt <= F * 1.15);
        const boundedCadenceHealed =
          postInt <= F * 1.12 &&
          postBadBeatRate < 0.10 &&
          p.maxInt <= F * 1.75 &&
          p.minInt >= F * 0.55 &&
          p.maxInt <= p.minInt * 2.35;
        const pacingHealed = smoothHealed || boundedCadenceHealed;

        if (p.kind === 'pacing1') {
          if (pacingHealed) {
            this.probe = null;
            this.pacingProbeFails = 0;
            this.blindConfirmedTier = 1;
            this.blindFailDraws = p.preDraws;
            // Record A-B-A bounce if we recently recovered 1 -> 0 and immediately re-confirmed Tier 1.
            const prevSw = this.recentSwitches[this.recentSwitches.length - 1];
            if (prevSw && prevSw.from === 1 && prevSw.to === 0 && this.stepSeq - prevSw.stepSeq <= 540) {
              this.bounce01 = Math.min(4.0, this.bounce01 + 1.25);
            }
            this.recentSwitches.push({ stepSeq: this.stepSeq, from: 0, to: 1 });
            if (this.recentSwitches.length > 8) this.recentSwitches.shift();
            return this.hold('pacing_probe_t1_confirmed');
          }
          if (this.currentTier === 1 && this.maxTier >= 2) {
            this.recordTransition(1, 2, true);
            this.ignoreFrames = 3;
            this.probe = {
              kind: 'pacing2',
              originTier: p.originTier,
              preTot: p.preTot,
              preGpu: p.preGpu,
              preInterval: p.preInterval,
              preDraws: p.preDraws,
              evalLen: 25,
              frames: 0,
              totalSteps: 0,
              skippedFrames: 0,
              totSum: 0,
              gpuSum: 0,
              intSum: 0,
              slipFrames: 0,
              badBeatFrames: 0,
              minInt: Infinity,
              maxInt: 0,
            };
            return this.transition(1, 2, 'pacing_probe_escalate_t2');
          }
          this.probe = null;
          this.pacingProbeFails = Math.min(6, this.pacingProbeFails + 1);
          const prev = this.currentTier;
          const origin = clampTier(p.originTier, this.minTier, this.maxTier);
          this.recordTransition(prev, origin, true);
          this.sDown = 0;
          this.sPace = 0;
          this.sUp = 0;
          this.downCooldown = 90;
          this.upCooldown = 120;
          this.ignoreFrames = 6;
          this.pacingLockout = Math.min(18000, 480 * Math.pow(4, this.pacingProbeFails - 1));
          return this.transition(prev, origin, 'pacing_probe_revert');
        }

        if (p.kind === 'pacing2') {
          this.probe = null;
          if (pacingHealed) {
            this.pacingProbeFails = 0;
            this.blindConfirmedTier = 2;
            this.blindFailDraws = p.preDraws;
            const prevSw = this.recentSwitches[this.recentSwitches.length - 1];
            if (prevSw && prevSw.from === 2 && prevSw.to === 1 && this.stepSeq - prevSw.stepSeq <= 540) {
              this.bounce12 = Math.min(4.0, this.bounce12 + 1.5);
            }
            this.recentSwitches.push({ stepSeq: this.stepSeq, from: 1, to: 2 });
            if (this.recentSwitches.length > 8) this.recentSwitches.shift();
            return this.hold('pacing_probe_t2_confirmed');
          }
          this.pacingProbeFails = Math.min(6, this.pacingProbeFails + 1);
          const prev = this.currentTier;
          const origin = clampTier(p.originTier, this.minTier, this.maxTier);
          this.recordTransition(prev, origin, true);
          this.sDown = 0;
          this.sPace = 0;
          this.sUp = 0;
          this.downCooldown = 90;
          this.upCooldown = 120;
          this.ignoreFrames = 6;
          this.pacingLockout = Math.min(18000, 480 * Math.pow(4, this.pacingProbeFails - 1));
          return this.transition(prev, origin, 'pacing2_probe_revert');
        }

        const effective = p.preTot - postTot >= 1.2 || p.preGpu - postGpu >= 0.8 || postTot < B * 0.96;
        this.probe = null;
        if (!effective && this.currentTier === 1 && this.minTier === 0) {
          this.cpuProbeFails = Math.min(5, this.cpuProbeFails + 1);
          this.recordTransition(1, 0, true);
          this.sDown = 0;
          this.sPace = 0;
          this.sUp = 0;
          this.downCooldown = 90;
          this.upCooldown = 120;
          this.ignoreFrames = 6;
          this.cpuOnlyLockout = Math.min(10800, 600 * Math.pow(3, this.cpuProbeFails - 1));
          return this.transition(1, 0, 'thermal_probe_revert');
        }
        this.cpuProbeFails = 0;
      }
      return this.hold('probing');
    }

    if (this.downCooldown > 0) this.downCooldown--;
    if (this.upCooldown > 0) this.upCooldown--;

    const u = totMs / B;
    const isOver = u > 1.015;
    const nearCliff = this.currentTier === 0 && !isOver && this.totEma / B > 0.94 && u > 0.92;

    if (this.downCooldown === 0) {
      if (isOver) {
        const inc = clamp((u - 0.96) * 0.9 + 0.14, 0.14, 0.42);
        this.sDown = Math.min(30, this.sDown + inc);
      } else if (nearCliff) {
        const cliffInc = clamp((this.totEma / B - 0.93) * 0.7 + 0.05, 0.05, 0.18);
        this.sDown = Math.min(30, this.sDown + cliffInc);
      } else {
        const drain = u < 0.85 ? 0.09 : 0.04;
        this.sDown = Math.max(0, this.sDown - drain);
      }
    }

    const activeGpuScene = (sample.fboHit ?? 1) !== 0 && (!this.hasDrawsSignal || this.drawsEma >= 40);
    const pacingStall =
      hasInterval && intervalMs > F * 1.25 && !boundedCadenceBeat && !orphanBoundedBeat;
    const pacingSlip =
      pacingStall && intervalMs < F * 4.5 && totMs + this.headroomMs < F * 0.92 && activeGpuScene;

    if (this.downCooldown === 0 && pacingSlip && this.pacingLockout === 0) {
      this.sPace = Math.min(30, this.sPace + 0.5);
    } else if (!orphanBoundedBeat) {
      this.sPace = Math.max(0, this.sPace - (hasInterval ? 0.25 : 0.1));
    }

    // Recovery headroom CUSUM
    if (isOver || pacingStall) {
      const uPen = isOver ? clamp((u - 1.0) * 14 + 3, 3, 10) : 0;
      const pPen = pacingStall ? clamp((intervalMs / F - 1.0) * 10 + 3, 3, 12) : 0;
      this.sUp = Math.max(0, this.sUp - Math.max(uPen, pPen));
    } else if (orphanBoundedBeat) {
      // Un-paired boundary beat after missing interval: neutral (neither penalize nor credit recovery).
    } else if (this.upCooldown === 0 && this.currentTier > this.minTier) {
      const switchFactor = clamp(this.observedSwitchCost01 / 10.0, 1.0, 2.5);
      const bPen = this.currentTier === 2 ? this.bounce12 : this.bounce01;
      const recTarget =
        this.currentTier === 2
          ? B * clamp(0.74 - 0.04 * bPen, 0.54, 0.74)
          : B * clamp(0.68 - 0.04 * bPen - 0.03 * (switchFactor - 1), 0.50, 0.68);
      const envLimit =
        this.currentTier === 2
          ? B * clamp(0.82 - 0.04 * bPen, 0.60, 0.82)
          : B * clamp(0.75 - 0.03 * bPen, 0.58, 0.75);

      let predictedFits = true;
      const expectedAddMs = this.currentTier === 2 ? this.delta12Ms : this.delta01Ms;
      if (expectedAddMs > 0.5) {
        predictedFits = this.totQ85 + expectedAddMs * 0.85 < B * 0.93;
      }

      let blindRate = 1.0;
      if (this.blindConfirmedTier > 0 && this.currentTier === this.blindConfirmedTier) {
        const baseBlindRate = this.currentTier === 2 ? 0.14 : 0.24;
        const backoffDiv = 1 + bPen * 2.5;
        if (this.hasDrawsSignal && this.blindFailDraws > 0) {
          blindRate = this.drawsEma < this.blindFailDraws * 0.72 ? 1.0 : baseBlindRate / backoffDiv;
        } else {
          blindRate = (baseBlindRate + 0.04) / backoffDiv;
        }
      }

      if (
        totMs < envLimit &&
        this.totEma < recTarget &&
        this.totQ85 < envLimit &&
        predictedFits &&
        this.intervalEma <= F * 1.12 &&
        blindRate > 0
      ) {
        this.sUp = Math.min(900, this.sUp + blindRate);
      } else {
        this.sUp = Math.max(0, this.sUp - 0.6);
      }
    }

    // CPU-vs-GPU pressure attribution (uses upper-envelope GPU pressure for multi-VI games).
    // Strong direct GPU pressure downgrades immediately; borderline/thermal probe candidates
    // (`0.16..0.22 * B` or thermal drift) respect `cpuOnlyLockout` so failed probes never loop.
    const effGpuMs = Math.max(this.gpuEma, this.gpuQ85 * 0.85);
    const effTotMs = Math.max(this.totEma, this.totQ85 * 0.85);
    const gpuShare = effGpuMs / Math.max(1, effTotMs);
    const strongGpuPressure0 = effGpuMs >= B * 0.22 || gpuShare >= 0.22;
    const borderlineGpuPressure0 = effGpuMs >= B * 0.16 || gpuShare >= 0.18;
    const thermalDrift =
      this.validSamples > 150 &&
      this.cpuSlowEma > this.cpuFloorEma * 1.2 &&
      effGpuMs >= B * 0.12;
    const canRelieveTier0 =
      strongGpuPressure0 || ((borderlineGpuPressure0 || thermalDrift) && this.cpuOnlyLockout === 0);
    const canRelieveTier1 = effGpuMs >= B * 0.21;

    const hDown =
      this.currentTier === 0
        ? 5.5 + this.bounce01 * 2.0 + Math.max(0, this.observedSwitchCost01 - 10) * 0.15
        : 5.8 + this.bounce12 * 1.5;

    if (this.downCooldown === 0 && this.currentTier < this.maxTier) {
      if (this.sDown >= hDown) {
        if (this.currentTier === 0 && canRelieveTier0) {
          this.recordTransition(0, 1);
          this.blindConfirmedTier = 0;
          this.sDown = 0;
          this.sPace = 0;
          this.sUp = 0;
          this.downCooldown = 20;
          this.upCooldown = Math.round(110 + this.observedSwitchCost01 * 2.5 + this.bounce01 * 50);
          this.ignoreFrames = 6;
          if (!strongGpuPressure0) {
            this.probe = {
              kind: 'thermal',
              originTier: 0,
              preTot: this.totEma,
              preGpu: this.gpuEma,
              preInterval: this.intervalEma,
              preDraws: this.drawsEma,
              evalLen: 120,
              frames: 0,
              totalSteps: 0,
              skippedFrames: 0,
              totSum: 0,
              gpuSum: 0,
              intSum: 0,
              slipFrames: 0,
              badBeatFrames: 0,
              minInt: Infinity,
              maxInt: 0,
            };
          }
          return this.transition(0, 1, strongGpuPressure0 ? 'cusum_gpu_down' : 'cusum_thermal_probe');
        }
        if (this.currentTier === 1 && canRelieveTier1) {
          this.recordTransition(1, 2);
          this.sDown = 0;
          this.sPace = 0;
          this.sUp = 0;
          this.downCooldown = 30;
          this.upCooldown = Math.round(90 + this.bounce12 * 45);
          this.ignoreFrames = 2;
          return this.transition(1, 2, 'cusum_fasttex_down');
        }
      } else if (this.sPace >= 10.0 && this.intervalEma > F * 1.14 && this.pacingLockout === 0) {
        const from = this.currentTier;
        const to = clampTier(from + 1, this.minTier, this.maxTier);
        this.recordTransition(from, to, true);
        this.sDown = 0;
        this.sPace = 0;
        this.sUp = 0;
        this.ignoreFrames = from === 0 ? 8 : 3;
        this.downCooldown = 25;
        this.upCooldown = from === 0 ? 120 : 90;
        this.probe = {
          kind: from === 0 ? 'pacing1' : 'pacing2',
          originTier: from,
          preTot: this.totEma,
          preGpu: this.gpuEma,
          preInterval: this.intervalEma,
          preDraws: this.drawsEma,
          evalLen: from === 0 ? 30 : 25,
          frames: 0,
          totalSteps: 0,
          skippedFrames: 0,
          totSum: 0,
          gpuSum: 0,
          intSum: 0,
          slipFrames: 0,
          badBeatFrames: 0,
          minInt: Infinity,
          maxInt: 0,
        };
        return this.transition(from, to, 'cusum_pacing_probe');
      }
    }

    // Quality recovery
    const switchScale = this.currentTier === 1 ? clamp(this.observedSwitchCost01 / 8.0, 1.0, 2.8) : 1.0;
    const hUp =
      this.currentTier === 2
        ? Math.round(110 * (1 + 0.75 * this.bounce12))
        : Math.round(240 * switchScale * (1 + 0.65 * this.bounce01));

    if (
      this.upCooldown === 0 &&
      this.currentTier > this.minTier &&
      this.sUp >= hUp &&
      this.sDown < 0.25 &&
      this.sPace < 0.5
    ) {
      const from = this.currentTier;
      const to = clampTier(from - 1, this.minTier, this.maxTier);
      this.recordTransition(from, to);
      if (to < this.blindConfirmedTier) {
        this.blindConfirmedTier = 0;
        this.blindFailDraws = 0;
      }
      this.sDown = 0;
      this.sPace = 0;
      this.sUp = 0;
      this.downCooldown = to === 0 ? 30 : 20;
      this.upCooldown =
        to === 0
          ? Math.round(140 + this.observedSwitchCost01 * 3 + this.bounce01 * 60)
          : 100;
      this.ignoreFrames = to === 0 ? 6 : 2;
      return this.transition(from, to, 'cusum_up');
    }

    return this.hold('hold');
  }

  diagnostics(): AdaptiveFrameDiagnostics {
    return {
      mode: this.mode,
      tier: this.currentTier,
      appliedTier: this.appliedTier,
      minQualityTier: this.minTier,
      maxQualityTier: this.maxTier,
      targetHz: round2(this.hz),
      frameBudgetMs: round2(this.frameBudgetMs),
      headroomMs: round2(this.headroomMs),
      effectiveBudgetMs: round2(this.effectiveBudgetMs),
      tierChanges: this.tierChanges,
      validSamples: this.validSamples,
      cpuEmaMs: round2(this.cpuEma),
      gpuEmaMs: round2(this.gpuEma),
      totEmaMs: round2(this.totEma),
      totQ85Ms: round2(this.totQ85),
      gpuQ85Ms: round2(this.gpuQ85),
      intervalEmaMs: round2(this.intervalEma),
      delta01Ms: round2(this.delta01Ms),
      delta12Ms: round2(this.delta12Ms),
      observedSwitchCost01Ms: round2(this.observedSwitchCost01),
      bounce01: round2(this.bounce01),
      bounce12: round2(this.bounce12),
      pacingLockoutFrames: this.pacingLockout,
      cpuOnlyLockoutFrames: this.cpuOnlyLockout,
      blindConfirmedTier: this.blindConfirmedTier,
    };
  }
}

export function createAdaptiveFrameBudgetGovernor(
  options?: AdaptiveFrameBudgetOptions,
): AdaptiveFrameBudgetGovernor {
  return new AdaptiveFrameBudgetGovernor(options);
}
