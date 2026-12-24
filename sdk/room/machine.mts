import type { Slot } from '../pad.ts';
type Read32 = (address: number) => number | null;
import type { PadInput } from '../pad.ts';

export type MemoryRegionName = 'rdram' | 'wram' | 'sram';

export interface MachineCapabilities {
  readonly memoryRegions: readonly MemoryRegionName[];
  readonly checkpoints: boolean;
  readonly rollback: boolean;
  readonly headlessReplay: boolean;
  readonly diagnostics: boolean;
}

export interface MachineInfo {
  readonly system: string;
  readonly build: string;
  readonly gameId: string;
  readonly contentId: string;
  readonly tickRateHz: number;
  readonly ports: number;
  readonly activeSlots: readonly Slot[];
  readonly inputDelay: number;
  readonly capabilities: MachineCapabilities;
}

export interface MachineAudio {
  /** Interleaved 16-bit signed PCM copied out of emulator memory. */
  readonly pcm: Int16Array;
  readonly rate: number;
  readonly channels: number;
}

export interface PictureSurface {
  readonly width: number;
  readonly height: number;
  captureStream?(frameRate?: number): MediaStream;
}

export interface MachinePicture {
  readonly surface: PictureSurface;
  readonly width: number;
  readonly height: number;
}

export interface MemoryRegion {
  readonly name: MemoryRegionName;
  readonly size: number;
  readonly read32: Read32;
  /** Copy the entire region out of core memory, or null when unavailable. */
  readBytes(): Uint8Array | null;
  /** Capture this boundary synchronously, then finish SHA-256 asynchronously. */
  sha256?(): Promise<ArrayBuffer>;
}

export interface RemotePadArrival {
  readonly slot: Slot;
  readonly frame: number;
  readonly pad: PadInput;
  readonly ackFrame?: number;
}

export interface TickInput {
  /** Complete pad set for this tick, keyed by controller slot. */
  readonly pads: Readonly<Partial<Record<Slot, PadInput>>>;
  /** Newly arrived remote pads when transport timing is driven separately. */
  readonly arrivals?: readonly RemotePadArrival[];
}

export interface SimulationBoundary {
  /** Emulated frame boundary *after* the step just executed. */
  readonly frame: number;
  readonly replay: boolean;
}

export interface MachineTickResult {
  readonly advanced: boolean;
  readonly replaying: boolean;
  readonly frame: number;
  readonly confirmed: boolean;
  readonly audio: MachineAudio | null;
  readonly picture: MachinePicture | null;
  readonly checkpointHash: number | null;
}

/** Opaque handle valid only on the issuing machine. */
export interface MachineCheckpoint {
  readonly version: number;
  readonly system: string;
  readonly build: string;
  readonly gameId: string;
  readonly contentId: string;
  readonly frame: number;
}

export interface MachineDiagnostics {
  readonly frame: number;
  readonly advanced: number;
  readonly rollbacks: number;
  readonly replayFrames: number;
  readonly stalls: number;
  readonly confirmed: boolean;
  readonly failedRollbacks: number;
}

export interface SystemMachine {
  readonly info: MachineInfo;
  readonly frame: number;
  step(input: TickInput): MachineTickResult;
  memory?(name: MemoryRegionName): MemoryRegion | null;
  captureCheckpoint?(): MachineCheckpoint;
  restoreCheckpoint?(checkpoint: MachineCheckpoint): void;
  diagnostics?(): MachineDiagnostics;
  setRumblePakMask?(mask: number): void;
  rumbleState?(): number;
  close(): void;
}
