//! Local post-IPL3 smoke test. Only emit diagnostics and checksums.
use longcouch_64::{cartridge, Pad};
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (files, fields) = match args.as_slice() {
        [_file, count] if count.parse::<usize>().is_ok() => {
            (&args[..1], count.parse::<usize>().unwrap())
        }
        _ => (args.as_slice(), 4),
    };
    for file in files {
        let mut m = cartridge::load(&std::fs::read(file).unwrap(), 4).unwrap();
        let name = std::path::Path::new(file)
            .file_name()
            .unwrap()
            .to_string_lossy();
        for i in 0..fields {
            match m.step_frame(Pad::default(), 2_000_000) {
                Ok(n) => println!(
                    "{name} {i} {n} {:x} {:x}",
                    m.digest(),
                    m.picture().unwrap().hash()
                ),
                Err(f) => {
                    println!(
                        "{name} {i} {f:x?} {:?} steps {} pc {:x}",
                        m.unsupported(),
                        m.cpu().steps,
                        m.cpu().pc
                    );
                    std::process::exit(1);
                }
            }
        }
    }
}
