    .section .start,"ax"
    .set noreorder
    .globl _start
_start:
    lui $sp, 0x8000
    ori $sp, $sp, 0x5fe0
    jal race
    nop
    break
