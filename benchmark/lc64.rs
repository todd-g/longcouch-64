use longcouch_64::{Machine, Pad, PageSnapshot, cartridge};
include!("shared.rs");
type Save = PageSnapshot;
struct Core(Machine);

impl Core {
    fn step(&mut self, wrong: bool) {
        // This uncached test-only flag is overwritten before every step.
        unsafe {
            *self.0.ram_ptr_mut().add(0x20003) = u8::from(wrong);
        }
        self.0.step_frame_fast(Pad::default(), 1_000_000).unwrap();
    }
    fn word(&self, address: usize) -> u32 {
        self.0.peek(0x80000000 | address as u32).unwrap()
    }
    fn save(&self, ring: &mut [Option<Save>; 5], t: usize) {
        ring[t % 5] = Some(self.0.save_pages(ring[(t + 4) % 5].as_ref()));
    }
    fn restore(&mut self, save: &Save) {
        self.0.restore_pages(save).unwrap();
    }
}

fn main() {
    let rom = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    run(Core(cartridge::load(&rom, 8).unwrap()));
}
