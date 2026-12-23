//! Limited static ELF32 loader for freestanding game and test programs.
//! Load into blank RAM and jump to e_entry. No firmware or cartridge boot.
use crate::{Machine, EXPANDED_RDRAM_SIZE, RAM_SIZE, RDRAM_SIZE};

#[derive(Debug, PartialEq)]
pub enum LoadError {
    Header,
    Segments,
    Range,
    Overlap,
    Entry,
}

const BASE: u32 = 0x8000_0000;

fn u16be(b: &[u8], i: usize) -> usize {
    u16::from_be_bytes([b[i], b[i + 1]]) as usize
}
fn word(b: &[u8], i: usize) -> u32 {
    u32::from_be_bytes(b[i..i + 4].try_into().unwrap())
}

pub fn load(bytes: &[u8]) -> Result<Machine, LoadError> {
    load_into(bytes, RAM_SIZE)
}

/// Load the same machine with either 4 or 8 MiB of RDRAM.
pub fn load_ram(bytes: &[u8], ram_mib: u32) -> Result<Machine, LoadError> {
    let capacity = match ram_mib {
        4 => RDRAM_SIZE,
        8 => EXPANDED_RDRAM_SIZE,
        _ => return Err(LoadError::Range),
    };
    load_into(bytes, capacity)
}

fn load_into(bytes: &[u8], capacity: usize) -> Result<Machine, LoadError> {
    use LoadError::*;
    if bytes.len() < 52
        || &bytes[..7] != b"\x7fELF\x01\x02\x01"
        || u16be(bytes, 16) != 2
        || u16be(bytes, 18) != 8
        || word(bytes, 20) != 1
        || u16be(bytes, 40) != 52
        || u16be(bytes, 42) != 32
    {
        return Err(Header);
    }
    let entry = word(bytes, 24);
    let n = u16be(bytes, 44);
    if !(1..=32).contains(&n) {
        return Err(Segments);
    }
    let table = bytes
        .get(word(bytes, 28) as usize..)
        .and_then(|b| b.get(..32 * n))
        .ok_or(Segments)?;
    let mut ram = vec![0u8; capacity];
    let mut ranges = Vec::new();
    let mut executable = false;
    for p in table.chunks_exact(32) {
        match word(p, 0) {
            1 => (),
            2 | 3 => return Err(Segments), // dynamic linking or interpreter
            _ => continue,
        }
        let addr = word(p, 8);
        let filesz = word(p, 16) as usize;
        let memsz = word(p, 20) as usize;
        let start = addr.checked_sub(BASE).ok_or(Range)? as usize;
        if filesz > memsz || start >= capacity || memsz > capacity - start {
            return Err(Range);
        }
        if memsz == 0 {
            continue;
        }
        let end = start + memsz;
        if ranges.iter().any(|&(a, b)| a < end && start < b) {
            return Err(Overlap);
        }
        ranges.push((start, end));
        let src = bytes
            .get(word(p, 4) as usize..)
            .and_then(|b| b.get(..filesz))
            .ok_or(Range)?;
        ram[start..start + filesz].copy_from_slice(src);
        executable |=
            word(p, 24) & 1 != 0 && entry >= addr && (entry - addr) as u64 + 4 <= filesz as u64;
    }
    if entry & 3 != 0 || !executable {
        return Err(Entry);
    }
    Ok(Machine::from_ram(ram, 0..capacity, BASE, Some(entry), true)
        .with_controller()
        .with_float())
}
