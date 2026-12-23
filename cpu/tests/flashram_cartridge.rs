// Synthetic FlashRAM cartridge tests (no game files or external fixtures).
use longcouch_64::{
    asm::*,
    cartridge,
    flashram::{self, ERASE_STEPS, PAGE_BYTES, PROGRAM_STEPS},
    Machine, RestoreError,
};

const START: usize = 0x1000;

fn flash_image(words: &[u32], word_indexed: bool) -> Vec<u8> {
    let mut bytes = vec![0; START + (1 << 20) + 4];
    bytes[..4].copy_from_slice(&0x8037_1240_u32.to_be_bytes());
    bytes[8..12].copy_from_slice(&0x8000_1000_u32.to_be_bytes());
    if word_indexed {
        // Commercial MX29L1100 3-byte code with zero IPL3 (synthetic test cartridge).
        bytes[0x3B..0x3E].copy_from_slice(b"NZS");
    } else {
        // N64brew Advanced Homebrew ROM Header: "ED" + save type 5 (1 Mbit FlashRAM).
        bytes[0x3C..0x3E].copy_from_slice(b"ED");
        bytes[0x3F] = 0x50;
    }
    for (i, word) in words.iter().enumerate() {
        bytes[START + i * 4..START + i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    bytes
}

fn checkpoint(m: &Machine) -> Vec<u8> {
    let mut bytes = vec![0; m.checkpoint_size()];
    m.write_checkpoint(&mut bytes).unwrap();
    bytes
}

fn sh(rt: u32, off: i16, base: u32) -> u32 {
    (41 << 26) | (base << 21) | (rt << 16) | (off as u16 as u32)
}

fn flash_program(page: u32, word_indexed: bool) -> Vec<u32> {
    let read_off = if word_indexed { page * 64 } else { page * 128 };
    let prog_cmd_lo = (page & 0x3FF) as u16;
    let sector_lo = (page & 0x3FF) as u16;
    let mut p = Vec::new();
    // $1 = PI_BASE (0xA460_0000), $2 = Flash BASE (0xA800_0000), $3 = Flash CIR (0xA801_0000)
    p.push(lui(1, 0xA460));
    p.push(lui(2, 0xA800));
    p.push(lui(3, 0xA801));

    // Seed 128-byte source buffer in RDRAM at 0x2000..0x2080 (words 0xCAFE_0000 + i)
    p.push(lui(4, 0xA000));
    p.push(ori(4, 4, 0x2000));
    p.push(lui(5, 0xCAFE));
    for i in 0..32u16 {
        p.push(ori(6, 5, i));
        p.push(sw(6, (i * 4) as i16, 4));
    }

    // 1) Silicon ID (0xE100_0000) -> PI DMA 8 bytes from 0x0800_0000 to RDRAM 0x3000
    p.push(lui(6, 0xE100));
    p.push(sw(6, 0, 3));
    p.push(ori(6, 0, 0x3000));
    p.push(sw(6, 0, 1)); // PI_DRAM = 0x3000
    p.push(lui(6, 0x0800));
    p.push(sw(6, 4, 1)); // PI_CART = 0x0800_0000
    p.push(ori(6, 0, 7));
    p.push(sw(6, 12, 1)); // PI_WR_LEN = 7 (8 bytes)
    for _ in 0..4 {
        p.push(0); // wait for PI DMA (1 + 1 = 2 steps)
    }
    p.push(ori(6, 0, 2));
    p.push(sw(6, 16, 1)); // clear PI IRQ

    // 2) LoadBytePage (0xB400_0000) via two 16-bit halfword writes (CIR latch)
    p.push(ori(6, 0, 0xB400));
    p.push(sh(6, 0, 3));
    p.push(sh(0, 2, 3));

    // PI DMA 128 bytes from RDRAM 0x2000 to FlashRAM 0x0800_0000 (PI_RD_LEN = 127)
    p.push(ori(6, 0, 0x2000));
    p.push(sw(6, 0, 1));
    p.push(lui(6, 0x0800));
    p.push(sw(6, 4, 1));
    p.push(ori(6, 0, (PAGE_BYTES - 1) as u16));
    p.push(sw(6, 8, 1)); // PI_RD_LEN = 127 (RDRAM -> cart)
    for _ in 0..20 {
        p.push(0); // wait for PI DMA (1 + 16 = 17 steps)
    }
    p.push(ori(6, 0, 2));
    p.push(sw(6, 16, 1));

    // 3) ProgramPage (0xA500_0000 | page)
    p.push(lui(6, 0xA500));
    p.push(ori(6, 6, prog_cmd_lo));
    p.push(sw(6, 0, 3));
    // Read busy status into $10
    p.push(lw(10, 0, 2));
    // Spin past PROGRAM_STEPS
    for _ in 0..(PROGRAM_STEPS + 4) {
        p.push(0);
    }
    // Read ready status into $11
    p.push(lw(11, 0, 2));

    // 4) ReadArray (0xF000_0000) -> PI DMA 128 bytes from page into RDRAM 0x4000
    p.push(lui(6, 0xF000));
    p.push(sw(6, 0, 3));
    p.push(ori(6, 0, 0x4000));
    p.push(sw(6, 0, 1));
    p.push(lui(6, 0x0800));
    p.push(ori(6, 6, read_off as u16));
    p.push(sw(6, 4, 1));
    p.push(ori(6, 0, (PAGE_BYTES - 1) as u16));
    p.push(sw(6, 12, 1)); // PI_WR_LEN = 127 (Flash -> RDRAM)
    for _ in 0..20 {
        p.push(0);
    }
    p.push(ori(6, 0, 2));
    p.push(sw(6, 16, 1));

    // 5) SectorEraseSetup (0x4B00_0000 | page) + Erase (0x7800_0000)
    p.push(lui(6, 0x4B00));
    p.push(ori(6, 6, sector_lo));
    p.push(sw(6, 0, 3));
    p.push(lui(6, 0x7800));
    p.push(sw(6, 0, 3));
    // Read erase-busy status into $12
    p.push(lw(12, 0, 2));
    for _ in 0..(ERASE_STEPS + 4) {
        p.push(0);
    }
    // Read erase-done status into $13
    p.push(lw(13, 0, 2));

    // 6) ReadArray back into RDRAM 0x5000 (should be 0xFFFF_FFFF)
    p.push(lui(6, 0xF000));
    p.push(sw(6, 0, 3));
    p.push(ori(6, 0, 0x5000));
    p.push(sw(6, 0, 1));
    p.push(lui(6, 0x0800));
    p.push(ori(6, 6, read_off as u16));
    p.push(sw(6, 4, 1));
    p.push(ori(6, 0, (PAGE_BYTES - 1) as u16));
    p.push(sw(6, 12, 1));
    for _ in 0..20 {
        p.push(0);
    }
    p.push(ori(6, 0, 2));
    p.push(sw(6, 16, 1));
    p
}

#[test]
fn flashram_end_to_end_checkpoint_and_dirty_pages() {
    for (word_indexed, expected_dev_id) in [(false, 0x00C2_001Du32), (true, 0x00C2_001Eu32)] {
        let prog = flash_program(7, word_indexed);
        let rom = flash_image(&prog, word_indexed);
        let mut m = cartridge::load(&rom, 4).unwrap();
        let total = prog.len();
        // Run partway into ProgramPage (busy_steps > 0), then checkpoint & page-snapshot.
        let mid = 125;
        for _ in 0..mid {
            m.step().unwrap();
        }
        let cp = checkpoint(&m);
        let page_snap = m.save_pages(None);
        let mut restored = cartridge::load(&rom, 4).unwrap();
        restored.restore_checkpoint(&cp).unwrap();

        // Finish both original and checkpoint-restored machines.
        for _ in mid..total {
            m.step().unwrap();
            restored.step().unwrap();
        }
        assert_eq!(m.digest(), restored.digest());

        // Check Silicon ID at 0x3000..0x3008.
        assert_eq!(m.peek(0x8000_3000), Some(0x1111_8001));
        assert_eq!(m.peek(0x8000_3004), Some(expected_dev_id));

        // Check busy/ready status reads.
        assert_eq!(m.cpu().gpr[10] & 0xFF, 0x0D); // programBusy + ok
        assert_eq!(m.cpu().gpr[11] & 0xFF, 0x8C); // wsmReady + ok
        assert_eq!(m.cpu().gpr[12] & 0xFF, 0x0E); // eraseBusy + ok
        assert_eq!(m.cpu().gpr[13] & 0xFF, 0x8C); // wsmReady + ok

        // Check ReadArray readback of programmed page 7 at 0x4000..0x4080.
        for i in 0..32u32 {
            assert_eq!(m.peek(0x8000_4000 + i * 4), Some(0xCAFE_0000 | i));
        }
        // Check ReadArray after sector erase at 0x5000..0x5080.
        for i in 0..32u32 {
            assert_eq!(m.peek(0x8000_5000 + i * 4), Some(0xFFFF_FFFF));
        }

        // Verify PageSnapshot restore + replay (proves dirty_pages covered FlashRAM->RDRAM DMA).
        let final_digest = m.digest();
        m.restore_pages(&page_snap).unwrap();
        assert_eq!(m.peek(0x8000_4000), Some(0));
        assert_eq!(m.peek(0x8000_5000), Some(0));
        for _ in mid..total {
            m.step().unwrap();
        }
        assert_eq!(m.digest(), final_digest);
    }
}

#[test]
fn flashram_checkpoint_rejects_tampering() {
    let prog = flash_program(1, false);
    let rom = flash_image(&prog, false);
    let mut m = cartridge::load(&rom, 4).unwrap();
    let cp = checkpoint(&m);
    let before = m.digest();

    // Corrupt FlashRAM kind byte inside V14 checkpoint (mismatch with loaded ROM).
    let mut bad = cp.clone();
    let sum = bad.len() - 8;
    let flash_at = sum - m.ram_bytes() - flashram::STATE_BYTES;
    bad[flash_at] = 0; // FlashKind::None on a FlashKind::Mx1101 cart
    let hash = bad[..sum].iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    });
    bad[sum..].copy_from_slice(&hash.to_be_bytes());
    assert_eq!(m.restore_checkpoint(&bad), Err(RestoreError::Cop0));
    assert_eq!(m.digest(), before);
}
