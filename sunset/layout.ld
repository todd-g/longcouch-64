/* A static MIPS executable, loaded directly into the little lab machine. */
ENTRY(_start)
PHDRS { rom PT_LOAD FLAGS(5); data PT_LOAD FLAGS(6); }
SECTIONS {
    . = 0x80000400;
    .text : { KEEP(*(.start)) *(.text*) *(.rodata*) } :rom
    .data : { *(.data*) *(.sdata*) *(.got*) } :data
    .bss : { *(.bss*) *(.sbss*) *(COMMON) } :data
    ASSERT(. < 0x80005000, "program reached reserved stack")
    /DISCARD/ : { *(.MIPS.abiflags) *(.reginfo) *(.pdr) *(.comment) *(.note*) }
}
