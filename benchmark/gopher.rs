use crate::device::{self, Device, cache};
include!("shared.rs");
type Save = Box<Device>;
struct Core(Box<Device>);

impl Core {
    fn step(&mut self, wrong: bool) {
        self.0.rdram.mem[0x20000] = u8::from(wrong);
        device::cpu::run(&mut self.0);
    }
    fn word(&self, addr: usize) -> u32 {
        // Read dirty lines without flushing or changing the guest's cache.
        let line = cache::dcache_line(addr as u64);
        if cache::dcache_hit(&self.0, line, addr as u64) {
            return self.0.memory.dcache[line].words[addr >> 2 & 3];
        }
        u32::from_le_bytes(self.0.rdram.mem[addr..addr + 4].try_into().unwrap())
    }
    fn save(&self, ring: &mut [Option<Save>; 5], t: usize) {
        ring[t % 5]
            .get_or_insert_with(|| Device::new(false))
            .clone_state(&self.0);
    }
    fn restore(&mut self, save: &Save) {
        self.0.clone_state(save);
    }
}

pub fn start() {
    let rom = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let mut d = Device::new(false);
    d.rdram.size = 8 << 20;
    d.rdram.mem = vec![0; d.rdram.size as usize];
    for (i, word) in rom[4096..].chunks_exact(4).enumerate() {
        let pos = 0x400 + i * 4;
        d.rdram.mem[pos..pos + 4]
            .copy_from_slice(&u32::from_be_bytes(word.try_into().unwrap()).to_ne_bytes());
    }
    device::mi::init(&mut d);
    device::memory::init(&mut d);
    cache::init(&mut d);
    device::cpu::init(&mut d);
    d.cpu.pc = 0xffffffff80000400;
    d.memory.memory_map_write[0x440] = |d, address, _, _| {
        assert_eq!(address, 0x04400010);
        d.cpu.running = false;
    };
    run(Core(d));
}
