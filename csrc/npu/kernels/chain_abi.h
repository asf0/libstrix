/* SPDX-License-Identifier: GPL-3.0-only */
/*
 * chain_abi.h - the compute-tile side of the whole-array GEMM ("chain"
 * design, csrc/npu/gemm): what gemm_chain_*.S expects from the array
 * configuration and from the host packing code. Plain #defines only: the
 * assembly generator (gen_gemm_chain.py), the linker script and the C++
 * design builder and model all read this file.
 *
 * One worker tile computes, for ever, steps of
 *     C[slot][8 x 80] (+)= A[slot][8 x 64] * B[64 x 80]     for 12 slots
 * with one K chunk (64 values of k) per step. A slot holds one group of 8
 * rows for kc steps, then its int32 sums are shifted, rounded and saturated
 * to int16 and leave through the tile's DMA, and the slot starts the next
 * group. The slots start at different steps (CHAIN_SLOT_OFFSET), so a tile
 * hands out 8 rows every 2 to 4 steps instead of 96 rows at once, and the
 * accumulators never wait for the output to drain.
 *
 * Operands:
 *   B  through the tile's two S2MM channels into two buffers used in turn
 *      (step n reads buffer n % 2). Each buffer lies in a 16 KiB window of
 *      its own: the DMA never writes the window the core reads.
 *   A  8 blocks of 64 B per slot and step, the same for every worker of a
 *      chain: the first worker loads them from the data memory of the
 *      neighbouring A store tile, every other worker takes them from the
 *      512-bit cascade (west), and all but the last pass them on (east).
 *
 * Data memory of a worker (offsets in its own memory; the core adds
 * CHAIN_DM_BASE, a buffer descriptor uses the bare offset):
 *
 * offset   bytes   what
 * 0x0000    1024   parameters and the two step tables (below); in window 0,
 *                  which holds no slot the core touches while it reads them
 * 0x0400   30720   12 C slots of 2560 B (slots 0..5 in window 0, 6..11 in
 *                  window 1): 10 blocks of 8x8 int32, block nb at 256 * nb,
 *                  c[8 * i + j] = C[row 8*g + i][8 * nb + j]
 * 0x8000    5120   B buffer 0 (window 2)
 * 0xc000    5120   B buffer 1 (window 3)
 * 0xe000    1280   output staging: 10 blocks of 8x8 int16, block nb at
 *                  128 * nb, row-major (window 3; drained during even steps,
 *                  when the core reads window 2)
 *
 * B buffer: block (pair, kb, s) at ((pair * 8 + kb) * 2 + s) * 64, 64 int8:
 *   b[8 * k + j] = B[k0 + 8 * kb + k][16 * pair + 8 * s + j]
 * A blocks of a slot, in the order they are loaded or received: kb = 0..7,
 *   a[8 * i + k] = A[row 8*g + i][k0 + 8 * kb + k]
 *
 * Data memory of an A store tile: three buffers of 6144 B (12 slots x 512 B)
 * at 0x0000, 0x4000 and 0x8000, one window each; step n of the first chain
 * reads buffer n % 3 while the second chain reads the one before it and the
 * DMA fills the one after it.
 */
#ifndef LIBSTRIX_NPU_CHAIN_ABI_H
#define LIBSTRIX_NPU_CHAIN_ABI_H

#define CHAIN_TN 80                 /* output columns of a worker */
#define CHAIN_SLOTS 12              /* row groups in flight per worker */
#define CHAIN_GROUP_ROWS 8
#define CHAIN_CHUNK_K 64
#define CHAIN_KC_DEFAULT 40         /* K = 2560 */
#define CHAIN_KC_MIN 8              /* K >= 512 (up to 3 slots/phase) */
#define CHAIN_KC_MAX 124            /* table space: K <= 7936 */

#define CHAIN_DM_BASE 0x70000       /* own data memory as the core sees it */
#define CHAIN_DM_SOUTH 0x40000      /* the south, west and north tiles' */
#define CHAIN_DM_WEST 0x50000
#define CHAIN_DM_NORTH 0x60000

#define CHAIN_SLOT_BYTES 2560
#define CHAIN_C_OFFSET 0x0400
#define CHAIN_C_BYTES (CHAIN_SLOTS * CHAIN_SLOT_BYTES)      /* 30720 */
#define CHAIN_PARAM_OFFSET 0x0000
#define CHAIN_B_BYTES (CHAIN_CHUNK_K * CHAIN_TN)            /*  5120 */
#define CHAIN_B0_OFFSET 0x8000
#define CHAIN_B1_OFFSET 0xc000
#define CHAIN_OUT_OFFSET 0xe000
#define CHAIN_OUT_BYTES (CHAIN_GROUP_ROWS * CHAIN_TN * 2)   /*  1280 */
#define CHAIN_OUT_RING 3                                    /* 0xe000, 0xe800, 0xf000 in window 3 */
#define CHAIN_OUT_STRIDE 0x800                              /*  2048 B stride (1 << 11) */

#define CHAIN_A_SLOT_BYTES 512
#define CHAIN_A_STEP_BYTES (CHAIN_SLOTS * CHAIN_A_SLOT_BYTES) /* 6144 */
#define CHAIN_A_RING 3
#define CHAIN_A_RING_STRIDE 0x4000

/*
 * Parameters, written by the array configuration before the cores start
 * (words at CHAIN_PARAM_OFFSET + 4 * index):
 *   0  steps    steps of one command; even (written per command)
 *   1  shift    right shift of the int32 sums before rounding (half up)
 *               and saturation to int16 (written per command)
 *   2  kc       steps per row group (K / 64); even, CHAIN_KC_MIN..MAX
 *   3  groups   row groups per worker (rows / 16; written per command)
 *   CHAIN_TAB_CONV + p  (p = 0..kc-1): (core address of first slot converted
 *               before a step with n % kc == p (n >= kc)) | count (1..3), or 0
 *   CHAIN_TAB_INIT + p: 12-bit bitmask of slots that start a new row group
 *               in step phase p (bit j = 1 iff CHAIN_SLOT_OFFSET(j, kc) == p)
 * Slot j starts groups at steps n with n % kc == CHAIN_SLOT_OFFSET(j, kc).
 */
#define CHAIN_PARAM_STEPS 0
#define CHAIN_PARAM_SHIFT 1
#define CHAIN_PARAM_KC 2
#define CHAIN_PARAM_GROUPS 3
#define CHAIN_TAB_CONV 4
#define CHAIN_TAB_INIT (4 + CHAIN_KC_MAX)
#define CHAIN_PARAM_WORDS (4 + 2 * CHAIN_KC_MAX)            /* 1008 B */
#define CHAIN_SLOT_OFFSET(j, kc) (2 * ((j) * (kc) / 24))

/*
 * Locks. A lock value is a count; an acquire waits for it to be >= 1 and
 * takes 1, a release adds 1. Every lock is a counting semaphore over a ring
 * that producer and consumer walk in the same order (a DMA channel's BD chain,
 * the core's steps), so the ids are constants and the core uses immediate
 * lock ids.
 *
 * Worker, own ids (the core adds CHAIN_LOCK_OWN):
 *   2*c      B_EMPTY(c)  initial 2   B buffers channel c may fill (two buffers)
 *   2*c + 1  B_FULL(c)   initial 0   B buffers channel c has filled
 *   8        OUT_READY   initial 0   the staging area holds a group
 *   9        OUT_DONE    initial 1   it has been sent
 * A store tile, own ids (the first chain's head sees them at + CHAIN_LOCK_WEST,
 * the second chain's head at + CHAIN_LOCK_NORTH):
 *   2*c      A_EMPTY(c)  initial 3   ring buffers channel c may fill
 *   2*c + 1  A_FULL(c)   initial 0   ring buffers channel c has filled
 *   4        A_PASS      initial 0   buffers the first head is done with
 *
 * Channel c of a buffer carries the 16-byte groups with (offset / 16) % 2
 * == c: the two physical banks of a window, so the two DMA channels never
 * ask for the same bank.
 *
 * Silicon rules for the core programs (gen_gemm_chain.py checks them): lock
 * requests at least 4 cycles apart (they hold the LCKREQ resource 4 cycles);
 * no memory access issued in the 4 cycles before a lock request (6 for
 * vst.srs) or the 4 after it (2 for vst.srs); no lock request or branch in
 * the 5 delay slots of a branch; no hardware zero-overhead loop.
 */
#define CHAIN_LOCK_SOUTH 0
#define CHAIN_LOCK_WEST 16
#define CHAIN_LOCK_NORTH 32
#define CHAIN_LOCK_OWN 48
#define CHAIN_LOCK_B_EMPTY(c) (2 * (c))
#define CHAIN_LOCK_B_FULL(c) (2 * (c) + 1)
#define CHAIN_LOCK_B_EMPTY_INIT 2
#define CHAIN_LOCK_OUT_READY 8
#define CHAIN_LOCK_OUT_DONE 9
#define CHAIN_LOCK_OUT_DONE_INIT CHAIN_OUT_RING
#define CHAIN_LOCK_A_EMPTY(c) (2 * (c))
#define CHAIN_LOCK_A_FULL(c) (2 * (c) + 1)
#define CHAIN_LOCK_A_PASS 4
#define CHAIN_LOCK_A_EMPTY_INIT 3

/* VMUL/VMAC control word: X signed, Y signed, 8x8 int8 * 8x8 int8; bit 0
 * makes the instruction ignore the accumulator input. */
#define CHAIN_CONF_S8S8 0x308
#define CHAIN_CONF_ZERO_ACC 1

#endif /* LIBSTRIX_NPU_CHAIN_ABI_H */
