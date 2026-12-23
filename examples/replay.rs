use longcouch_64::program::{machine, script, BUDGET};

fn main() {
    let mut core = machine();
    let pads = script(60);
    let start = core.save_pages(None);
    for &pad in &pads {
        core.step_frame(pad, BUDGET).unwrap();
    }
    let expected = core.digest();
    core.restore_pages(&start).unwrap();
    for &pad in &pads {
        core.step_frame(pad, BUDGET).unwrap();
    }
    assert_eq!(core.digest(), expected);
    println!("60 frames replayed identically ({expected:016x})");
}
