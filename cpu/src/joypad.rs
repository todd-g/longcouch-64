//! Guest-side four-controller diagnostic. Assemble a packet in RAM, issue
//! two transfers, wait on the interrupt handler and draw from the returned
//! word for a different port each frame. No synthetic guest input register.
use crate::{asm::*, pattern, si, Machine};

pub const REQUEST: u32 = 0x8000_1100;
pub const RESPONSE: u32 = 0x8000_1140;
pub const IRQS: u32 = pattern::STATE + 16;
pub const fn reply(port: usize) -> u32 {
    RESPONSE + 4 + 8 * port as u32
}

fn poll() -> Vec<u32> {
    // S0 points to STATE, S6 to MI. Preserve T0/T1 for the existing
    // diagnostic's frame counter and use T2 as its pad word.
    let mut code = vec![
        lui(S1, 0xa480),
        ori(T3, ZERO, si::MI_MASK_SET_SI as u16),
        sw(T3, 12, S6),
        lui(T3, 0xff01),
        ori(T3, T3, 0x0401),
    ];
    for port in 0..4 {
        code.push(sw(T3, 0x100 + 8 * port, S0));
    }
    code.extend([
        lui(T3, 0xfe00),
        sw(T3, 0x120, S0),
        ori(T3, ZERO, 1),
        sw(T3, 0x13c, S0),
        lui(T4, 0x1fc0),
        ori(T4, T4, 0x07c0),
    ]);
    for (dram, trigger) in [(REQUEST, 0x10), (RESPONSE, 4)] {
        code.extend([
            ori(T3, ZERO, dram as u16),
            sw(T3, 0, S1),
            lw(T5, 16, S0),
            sw(T4, trigger, S1),
            lw(T6, 16, S0),
            // Step 32 retires this branch. The IRQ interrupts its slot.
            // ERET retries the branch. The last fall-through annuls the add.
            beql(T6, T5, -2),
            addiu(T8, T8, 1),
        ]);
    }
    code.extend([
        andi(T3, T1, 3),
        sll(T3, T3, 3),
        addu(T3, S0, T3),
        lw(T2, 0x144, T3),
    ]);
    code
}

pub const PRODUCT: u32 = pattern::STATE + 0x188;
pub const MARKER: u32 = pattern::STATE + 0x18c;
pub const FACTOR: u32 = 0x3f9e_0652;

pub fn image() -> Vec<u32> {
    build(&poll())
}

/// The selected controller supplies a sign and fraction. Build an input
/// in [1,2) or (-2,-1], multiply it, then signal the test host immediately
/// before the result leaves the FPU. The usual VI picture remains a control.
pub fn float_machine() -> Machine {
    let mut code = poll();
    code.extend([
        sll(T3, T2, 9),
        srl(T3, T3, 9),
        srl(T4, T2, 31),
        sll(T4, T4, 31),
        or(T3, T3, T4),
        lui(T4, 0x3f80),
        or(T3, T3, T4),
        sw(T3, 0x180, S0),
        lui(T4, (FACTOR >> 16) as u16),
        ori(T4, T4, FACTOR as u16),
        sw(T4, 0x184, S0),
        lwc1(0, 0x180, S0),
        lwc1(2, 0x184, S0),
        NOP,
        mul_s(4, 0, 2),
        sw(T2, 0x18c, S0),
        swc1(4, 0x188, S0),
    ]);
    Machine::new_float(&build(&code), pattern::LOAD, pattern::ENTRY)
}

fn build(poll_code: &[u32]) -> Vec<u32> {
    let mut code = vec![
        lui(K1, 0xa430),
        lw(K0, 8, K1),
        andi(K0, K0, si::MI_SI as u16),
        beq(K0, ZERO, 8),
        NOP, // No SI: fall through to the VI handler.
        lui(K1, 0xa480),
        sw(ZERO, 0x18, K1),
        lui(K1, 0x8000),
        lw(K0, IRQS as i16, K1),
        addiu(K0, K0, 1),
        sw(K0, IRQS as i16, K1),
        ERET,
    ];
    code.extend(pattern::handler());
    let at = ((pattern::ENTRY - pattern::LOAD) / 4) as usize;
    assert!(code.len() <= at);
    code.resize(at, NOP);
    code.extend(pattern::main_program(Some(poll_code)));
    code
}

pub fn machine() -> Machine {
    Machine::new_controller(&image(), pattern::LOAD, pattern::ENTRY)
}
