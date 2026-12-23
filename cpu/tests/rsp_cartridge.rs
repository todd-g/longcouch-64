//! End-to-end cartridge integration tests for the RSP: CPU-driven SP DMA,
//! RSP execution, MI_SP interrupt delivery to COP0 Cause.IP2, SP_SEMAPHORE
//! guest vs host read semantics, Version 9 checkpoints mid-RSP/SP-DMA, and
//! dirty-page tracking of RSP-to-RDRAM DMA writes.

use longcouch_64::{asm::*, cartridge, cop0, rsp, vi, Pad};

const START: usize = 0x1000;

fn cart_image(words: &[u32], load_addr: u32, extra: &[(usize, &[u8])]) -> Vec<u8> {
    let mut rom = vec![0u8; START + (1 << 20)];
    rom[..4].copy_from_slice(&0x8037_1240u32.to_be_bytes());
    rom[8..12].copy_from_slice(&load_addr.to_be_bytes());
    for (i, word) in words.iter().enumerate() {
        rom[START + i * 4..START + i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    for &(off, data) in extra {
        rom[START + off..START + off + data.len()].copy_from_slice(data);
    }
    rom
}

fn mtc0(rt: u32, rd: u32) -> u32 {
    (16 << 26) | (4 << 21) | (rt << 16) | (rd << 11)
}

fn eret() -> u32 {
    (16 << 26) | (16 << 21) | 24
}

fn break_op() -> u32 {
    13
}

#[test]
fn rsp_dma_break_interrupt_and_mid_flight_checkpoint_restore() {
    // RSP microcode (placed at payload offset 0x1000 -> RDRAM 0x0000_2000):
    // Loads 0xDEAD_BEEF from DMEM[0], writes 0xCAFE_BABE to DMEM[0..4],
    // initiates SP DMA write of 8 bytes from DMEM[0] to RDRAM 0x0000_3000,
    // and executes BREAK (triggering MI_SP because INT_ON_BREAK is set).
    let rsp_code: [u32; 12] = [
        lui(T0, 0xCAFE),
        ori(T0, T0, 0xBABE),
        sw(T0, 0, ZERO),
        ori(T1, ZERO, 0),      // DMEM 0
        ori(T2, ZERO, 0x3000), // DRAM 0x3000
        ori(T3, ZERO, 7),      // 8 bytes (len=7)
        mtc0(T1, 0),           // SP_MEM_ADDR
        mtc0(T2, 1),           // SP_DRAM_ADDR
        mtc0(T3, 3),           // SP_WR_LEN (DMEM -> RDRAM)
        break_op(),
        0,
        0,
    ];
    let mut rsp_bytes = Vec::new();
    for w in rsp_code {
        rsp_bytes.extend_from_slice(&w.to_be_bytes());
    }

    // Exception handler at 0x8000_0180 (payload offset 0x0000):
    // Clears SP interrupt via SP_STATUS = CLR_INTR, writes 0x77 to 0x8000_4000, ERET.
    let handler: [u32; 8] = [
        lui(K0, 0xA404),
        ori(K1, ZERO, rsp::CLR_INTR as u16),
        sw(K1, 0x10, K0),
        lui(K0, 0x8000),
        ori(K1, ZERO, 0x77),
        sw(K1, 0x4000, K0),
        eret(),
        0,
    ];

    // Main CPU code placed at 0x8000_0400 (payload offset 0x0280) with entry 0x8000_0180 jumping there?
    // Even simpler: entry at 0x8000_0180 isn't needed if entry = 0x8000_1000 and we copy handler to 0x8000_0180!
    // Put main program at 0x8000_1000 (entry) and copy handler to 0x8000_0180 first.
    let mut cpu_code = Vec::new();
    // Copy 8 handler words to 0x8000_0180
    cpu_code.push(lui(T0, 0x8000));
    for (i, &w) in handler.iter().enumerate() {
        cpu_code.push(lui(T1, (w >> 16) as u16));
        cpu_code.push(ori(T1, T1, w as u16));
        cpu_code.push(sw(T1, (0x180 + i * 4) as i16, T0));
    }
    // Enable MI_MASK SP interrupt (bit 1 = set SP mask) and COP0 Status = IM2 | IE
    cpu_code.push(lui(T0, 0xA430));
    cpu_code.push(ori(T1, ZERO, 2)); // SET_SP_MASK
    cpu_code.push(sw(T1, 0x0C, T0));
    cpu_code.push(ori(T1, ZERO, (vi::IP2 | cop0::IE) as u16));
    cpu_code.push(mtc0(T1, cop0::STATUS));

    // SP DMA read: copy 48 bytes from RDRAM 0x0000_2000 -> IMEM (0x1000)
    cpu_code.push(lui(T0, 0xA404));
    cpu_code.push(ori(T1, ZERO, 0x1000)); // IMEM
    cpu_code.push(sw(T1, 0x00, T0));
    cpu_code.push(ori(T1, ZERO, 0x2000)); // DRAM
    cpu_code.push(sw(T1, 0x04, T0));
    cpu_code.push(ori(T1, ZERO, 47)); // 48 bytes
    cpu_code.push(sw(T1, 0x08, T0)); // SP_RD_LEN
    // Wait for SP DMA busy to clear
    let wait_dma = cpu_code.len();
    cpu_code.push(lw(T2, 0x10, T0)); // SP_STATUS
    cpu_code.push(andi(T2, T2, (rsp::DMA_BUSY | rsp::DMA_FULL) as u16));
    cpu_code.push(bne(T2, ZERO, (wait_dma as isize - cpu_code.len() as isize - 1) as i16));
    cpu_code.push(0);

    // Set SP_PC = 0, start RSP with INT_ON_BREAK set
    cpu_code.push(lui(T3, 0xA408));
    cpu_code.push(sw(ZERO, 0, T3));
    cpu_code.push(ori(
        T1,
        ZERO,
        (rsp::CLR_HALT | rsp::CLR_BROKE | rsp::CLR_INTR | rsp::SET_INTBREAK) as u16,
    ));
    cpu_code.push(sw(T1, 0x10, T0));

    // Spin until handler sets 0x8000_4000 == 0x77 and SP DMA finishes
    let wait_done = cpu_code.len();
    cpu_code.push(lui(T4, 0x8000));
    cpu_code.push(lw(T5, 0x4000, T4));
    cpu_code.push(beq(T5, ZERO, (wait_done as isize - cpu_code.len() as isize - 1) as i16));
    cpu_code.push(0);
    let wait_dma2 = cpu_code.len();
    cpu_code.push(lw(T2, 0x10, T0));
    cpu_code.push(andi(T2, T2, rsp::DMA_BUSY as u16));
    cpu_code.push(bne(T2, ZERO, (wait_dma2 as isize - cpu_code.len() as isize - 1) as i16));
    cpu_code.push(0);

    // Test SP_SEMAPHORE guest test-and-set (reads 0, then reads 1, write clears, reads 0)
    cpu_code.push(lw(S0, 0x1C, T0));
    cpu_code.push(lw(S1, 0x1C, T0));
    cpu_code.push(sw(ZERO, 0x1C, T0));
    cpu_code.push(lw(S2, 0x1C, T0));

    // Halt loop
    let end_loop = cpu_code.len();
    cpu_code.push(beq(ZERO, ZERO, (end_loop as isize - cpu_code.len() as isize - 1) as i16));
    cpu_code.push(0);

    let rom = cart_image(&cpu_code, 0x8000_1000, &[(0x1000, &rsp_bytes)]);
    let mut m = cartridge::load(&rom, 4).unwrap();
    let base_pages = m.save_pages(None);

    // Step until SP DMA read into IMEM is actively busy, take portable checkpoint + page save
    let mut mid_dma_cp = None;
    for _ in 0..80 {
        m.step().unwrap();
        if mid_dma_cp.is_none()
            && (m.device_peek(rsp::SP_STATUS).unwrap() & rsp::DMA_BUSY) != 0
        {
            let mut buf = vec![0u8; m.checkpoint_size()];
            m.write_checkpoint(&mut buf).unwrap();
            mid_dma_cp = Some(buf);
        }
    }
    let mid_dma_cp = mid_dma_cp.expect("expected to observe SP DMA busy");

    // Host device_peek(SP_SEMAPHORE) must not mutate the semaphore
    assert_eq!(m.device_peek(rsp::SP_SEMAPHORE), Some(0));
    assert_eq!(m.device_peek(rsp::SP_SEMAPHORE), Some(0));

    // Run remaining steps to completion
    for _ in 0..120 {
        m.step().unwrap();
    }

    assert_eq!(m.peek(0x8000_4000), Some(0x77), "MI_SP handler did not run");
    assert_eq!(
        m.peek(0x8000_3000),
        Some(0xCAFE_BABE),
        "RSP-to-RDRAM DMA did not land"
    );
    assert_eq!(m.peek(0xA400_0000), Some(0xCAFE_BABE), "DMEM direct readback");
    assert_eq!(m.cpu().gpr[S0 as usize], 0);
    assert_eq!(m.cpu().gpr[S1 as usize], 1);
    assert_eq!(m.cpu().gpr[S2 as usize], 0);
    assert_eq!(m.device_peek(rsp::SP_SEMAPHORE), Some(1));
    assert_eq!(
        m.device_peek(rsp::SP_STATUS).unwrap() & (rsp::HALT | rsp::BROKE),
        rsp::HALT | rsp::BROKE
    );

    // Verify dirty-page tracking captured the RSP-to-RDRAM DMA write at 0x0000_3000
    let after_pages = m.save_pages(Some(&base_pages));
    let mut restored_pages = cartridge::load(&rom, 4).unwrap();
    restored_pages.restore_pages(&after_pages).unwrap();
    assert_eq!(restored_pages.peek(0x8000_3000), Some(0xCAFE_BABE));
    assert_eq!(restored_pages.digest(), m.digest());

    // Resume the mid-SP-DMA portable checkpoint in a fresh machine and verify identical final digest
    let mut fresh = cartridge::load(&rom, 4).unwrap();
    fresh.restore_checkpoint(&mid_dma_cp).unwrap();
    let remaining_steps = m.cpu().steps - fresh.cpu().steps;
    for _ in 0..remaining_steps + 2 {
        if fresh.cpu().steps == m.cpu().steps && fresh.cpu().pc == m.cpu().pc {
            break;
        }
        fresh.step().unwrap();
    }
    assert_eq!(fresh.digest(), m.digest());
    let _ = Pad::default();
}
