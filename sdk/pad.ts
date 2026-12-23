export type Slot = 0 | 1 | 2 | 3;
export interface PadInput {
  buttons: number;
  lx: number;
  ly: number;
  cx: number;
  cy: number;
}

export const ZERO_INPUT: PadInput = Object.freeze({ buttons: 0, lx: 0, ly: 0, cx: 0, cy: 0 });
