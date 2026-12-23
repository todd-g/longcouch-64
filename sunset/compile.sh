#!/bin/sh
# Keep guest objects and the executable together in the requested output folder.
set -eu
cd "$(dirname "$0")"
zig=${ZIG:-zig}
out=${1:?Output directory required}
mkdir -p "$out"
for src in start.S race.c four.c; do
  "$zig" cc -target mips-freestanding-none -mno-abicalls -mcpu=mips3+soft_float-fp64+noabicalls \
    -ffreestanding -fno-strict-aliasing -fno-pic -G0 -fno-stack-protector -fno-sanitize=all -fno-builtin \
    -Os -g0 -Wall -Werror -c "$src" -o "$out/$src.o"
done
link_game() {
  "$zig" ld.lld -m elf32btsmip -T layout.ld -s --nmagic "$out/start.S.o" "$out/$1.c.o" -o "$out/$2.elf"
}
link_game race sunset
link_game four four
