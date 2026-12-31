#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Generate and check gemm_chain_<variant>.S, the worker cores of the chain GEMM.

A worker runs steps for ever. One step is 960 VMACs (8x8 int8 times 8x8 int8,
512 multiply-accumulates each), one per cycle: 12 slots of 8 rows by 80
columns against one K chunk of 64. chain_abi.h has the buffers, the locks and
the protocol; csrc/npu/gemm has the array around the cores.

Variants (the code differs only in how the A blocks arrive and leave):
  headw   loads A from the west neighbour's data memory, sends it east
  headn   loads A from the north neighbour's data memory, sends it east
  member  takes A from the cascade, sends it east
  tail    takes A from the cascade

The program is one loop with no calls. With g the cycle counted from a
step's first VMAC, P = g // 16 the pair of output blocks, w = g % 16:

  vec   g = 0..959: block X of the pair on even w, Y on odd w, k = w // 2;
        the first VMAC of each accumulator takes its control word from r2,
        which has the zero-accumulator bit set in the slot that starts a new
        row group, so that slot needs no other code
  ldb   the B block of the VMAC at g + 7
  lda   w 0..3, 8..11: the four quarters of X and Y of pair P + 1;
        w 4..7, 12..15 of the last pair of a slot: the 8 A blocks of the next
        slot (a load, or a cascade read)
  st    w 4..7, 12..15: the quarters of X and Y of pair P - 1; in free
        cycles the cascade writes of the A blocks just received

Blocks of code, in memory order:
  E   set-up after reset
  F   the cycles before the first step: its lock window, then its first LEAD cycles of loads
  S   a step boundary: the step's last OLD = 20 cycles (its last VMACs), the lock window, the next step's
      first LEAD = 16 cycles of loads
  P   g = 0..15
  Z   g = 16..95, a software loop run 11 times (g = 16..895): JNZ on r1, decremented in the body
  T   g = 896..939, and the scalar work of a step: counters, the two table look-ups, the A ring
  K   instead of S when a slot is finished: the releases and OUT_DONE, its 40 quarters through
      shift-round-saturate into the staging area as int16, OUT_READY, the acquires of the next step (after
      OUT_READY: else the last group of a command waits for the next command), the next step's loads

Silicon rules (chain_abi.h; the model below asserts them on every executed bundle): the locks are counting
semaphores with constant ids; all lock requests of a step boundary sit in one window, LOCK_GAP = 4 cycles
apart (they hold the LCKREQ resource 4 cycles, AIE2PGenSchedule.td), with no memory access issued in the 4
cycles before a request (6 for vst.srs) or the 4 after it (2 for vst.srs) (llvm-aie's lock ordering for
AIE2P); no lock request or branch in the 5 delay slots of a branch; no hardware zero-overhead loop (on this
silicon a ZOL body runs once, a measurement first published in hipfire's NPU notes). On the device the earlier schedule (locks 1-2 cycles
apart, loads in flight across them, locks in delay slots, a ZOL) returned stale B buffers, mixed B blocks
and zeroed conversion quarters.

So a step period is 960 cycles plus the lock window (step_period(): 1003 for the heads, 991 for members and
tails), and a finished row group adds k_extra() more. The script runs the emitted bundles through a model of
the registers, pointers, memories, locks and the cascade with the stage timing of AIE2PGenSchedule.td, over
two commands, and compares every int16 group with a plain GEMM, for all four variants and with scalar results
landing one cycle later than assumed. It also checks that no two accesses of a cycle hit the same 16 KiB
window, the lock-to-load distances and the rules above.

Stage facts used (issue-to-issue distances):
  vector load -> VMAC operand 7        VMAC -> VMAC same accumulator 2
  quarter load -> VMAC accumulator 4   VMAC -> store 6
  cascade read -> register 7 (the same stage as a load); cascade write and
  stores read their source in stage 1
  scalar ALU / move result: next cycle (the code leaves 2); scalar load 7
  (the code leaves 8); jumps take effect after 5 more bundles
Assumed, not in the schedule file: a blocked cascade access or a bank conflict stalls the whole pipeline
(device runs agree); `vst.srs.2x` rounds as crRnd says (9 = half up; the device agrees).
"""
import argparse
import os
import re
import sys

import numpy as np

SLOTS, NPAIR, KB = 12, 5, 8
ROW = NPAIR * 16                  # cycles per slot
STEP = SLOTS * ROW                # 960
PAIRS = SLOTS * NPAIR             # 60
LEAD = 16                         # a step's loads start this many cycles before its first VMAC
OLD = 20                          # cycles of a step's end that a seam (block S / K) holds
T0 = STEP - ROW + 16              # 896: first cycle of block T
T1 = STEP - OLD                   # 940: first cycle of block S / K
LOCK_GAP = 4                      # lock requests hold the LCKREQ resource 4 cycles (AIE2PGenSchedule.td)
MEM_LOCK, MEM_LOCK_SRS = 4, 6     # no memory access issued this many cycles before a lock request (llvm-aie
LOCK_MEM, LOCK_MEM_SRS = 4, 2     # AIEBaseInstrInfo lock ordering, AIE2P), nor this many after it
FIRST_LOCK = STEP - 5 + MEM_LOCK - T1  # seam cycle of the first lock: 4 after the step's last store (955)
TRIPS = SLOTS - 1                 # Z runs g = 16 .. 895
ROT = [(0, 1), (2, 3), (4, 0), (1, 2), (3, 4)]
QUARTER = ["ll", "lh", "hl", "hh"]
C_LOAD_W = [0, 1, 2, 3, 8, 9, 10, 11]
STORE_W = [4, 5, 6, 7, 12, 13, 14, 15]
PUSH_AT = [11, 16, 17, 18, 19, 24, 25, 26]   # after the first A read of a slot
VARIANTS = ("headw", "headn", "member", "tail")
JUMP_DELAY = 5
# Block Z is a software loop: on this silicon a hardware zero-overhead loop body runs once and never loops
# back (measured; first published in hipfire's NPU notes), so ls/le/lc are never written. The trip
# counter r1 is set in block P, decremented at body cycle LOOP_DEC and tested by a JNZ at body cycle LOOP_JNZ,
# whose five delay slots are the body's last five bundles.
LOOP_DEC, LOOP_JNZ = 60, ROW - 1 - 5
LD_X, LD_BM, LD_S, MAC_ACC, MAC_DST = 7, 7, 7, 4, 6
SCALAR_GAP, LOAD_GAP = 2, 8       # cycles the code leaves after a scalar result / a scalar load


def abi():
    text = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "chain_abi.h")).read()
    out = {}
    for name, value in re.findall(r"#define CHAIN_(\w+) (0x[0-9a-f]+|-?\d+)\s", text):
        out[name] = int(value, 0)
    return out


ABI = abi()
ABI["TAB_INIT"] = ABI["TAB_CONV"] + ABI["KC_MAX"]
ABI["PARAM_WORDS"] = ABI["TAB_CONV"] + 2 * ABI["KC_MAX"]
ABI["A_STEP_BYTES"] = ABI["SLOTS"] * ABI["A_SLOT_BYTES"]
ABI["OUT_BYTES"] = ABI["GROUP_ROWS"] * ABI["TN"] * 2
DM = ABI["DM_BASE"]
C_BASE = DM + ABI["C_OFFSET"]
PARAM = DM + ABI["PARAM_OFFSET"]
B_BASE = [DM + ABI["B0_OFFSET"], DM + ABI["B1_OFFSET"]]
OUT_BASE = DM + ABI["OUT_OFFSET"]
B_BYTES = 64 * ABI["TN"]
SLOT_BYTES = ABI["SLOT_BYTES"]
C_BYTES = ABI["SLOTS"] * SLOT_BYTES
OWN = ABI["LOCK_OWN"]
A_VIEW = {"headw": ABI["DM_WEST"], "headn": ABI["DM_NORTH"]}
A_LOCK = {"headw": ABI["LOCK_WEST"], "headn": ABI["LOCK_NORTH"]}
CONF = ABI["CONF_S8S8"]
B_SWAP = [B_BASE[1] - B_BASE[0] + 64 - B_BYTES, B_BASE[0] - B_BASE[1] + 64 - B_BYTES]
assert SLOTS == ABI["SLOTS"] and ABI["TN"] == NPAIR * 16 and PAIRS % NPAIR == 0
assert ABI["PARAM_OFFSET"] + 4 * ABI["PARAM_WORDS"] <= ABI["C_OFFSET"] and ABI["C_OFFSET"] + C_BYTES <= ABI["B0_OFFSET"]


def slot_offset(j, kc):
    return 2 * (j * kc // 24)


# Counting locks (chain_abi.h): own ids of the worker and of the A store tile.
LOCK_OWN_IDS = {"B_EMPTY0": 0, "B_FULL0": 1, "B_EMPTY1": 2, "B_FULL1": 3, "OUT_READY": 8, "OUT_DONE": 9}
LOCK_A_IDS = {"A_EMPTY0": 0, "A_FULL0": 1, "A_EMPTY1": 2, "A_FULL1": 3, "A_PASS": 4}


def lock_id(variant, name):
    if name in LOCK_OWN_IDS:
        return OWN + LOCK_OWN_IDS[name]
    return A_LOCK[variant] + LOCK_A_IDS[name]


def step_locks(variant, first=False):
    """The lock requests at a step boundary, in order: releases of the step that ended, acquires of the next."""
    rel = [] if first else ["B_EMPTY0", "B_EMPTY1"] + {"headw": ["A_PASS"], "headn": ["A_EMPTY0", "A_EMPTY1"]}.get(variant, [])
    acq = {"headw": ["A_FULL0", "A_FULL1"], "headn": ["A_PASS"]}.get(variant, []) + ["B_FULL0", "B_FULL1"]
    return [("rel", n) for n in rel] + [("acq", n) for n in acq]


# ---- the schedule -----------------------------------------------------------

def put(b, slot, op):
    assert slot not in b, f"slot {slot} used twice: {b[slot]} and {op}"
    b[slot] = op


def reads_writes(slot, op):
    """Scalar registers an operation of block T reads and writes."""
    if slot == "lda":
        return [op[2]] + ([op[3]] if isinstance(op[3], str) else []), [op[1]]
    if slot == "m":
        return [op[2]], [op[1]]
    if op[0] == "movx":
        return [], [op[1]]
    if op[0] in ("acq", "rel"):
        return [r for r in op[1:] if isinstance(r, str)], []
    return [r for r in op[2:] if isinstance(r, str)], [op[1]]


def tail_program(variant):
    """Scalar work of a step, in program order: (slot, operation)."""
    x = lambda *op: ("x", op)
    ops = [
        # Per-command steps, shift and groups are written into PARAM[0,1,3] by
        # txn_lean before shim DMAs wake the core from the previous command's
        # barrier, so reloading them here lets one PDI serve any row count and
        # any shift with zero resets.
        ("lda", ("lds", "r17", "p6", 4 * (ABI["PARAM_STEPS"] - ABI["TAB_CONV"]))),
        ("lda", ("lds", "r10", "p6", 4 * (ABI["PARAM_SHIFT"] - ABI["TAB_CONV"]))),
        ("m", ("mov", "s0", "r10")),
        ("lda", ("lds", "r1", "p6", 4 * (ABI["PARAM_GROUPS"] - ABI["TAB_CONV"]))),
        x("eq", "r27", "r15", "r20"),
        x("sel.nez", "r12", "r1", "r12", "r27"),
        # phase p = (p + 1) % kc, and TAB_CONV[p] = (slot_ptr | count) (0: none)
        x("add", "r16", "r16", 1), x("eq", "r4", "r16", "r18"), x("add", "r4", "r4", -1), x("and", "r16", "r16", "r4"),
        x("lshl", "r5", "r16", "r21"), ("m", ("mov", "dj0", "r5")), ("lda", ("lds", "r6", "p6", "dj0")),
        x("and", "r1", "r6", "r3"), x("sub", "r6", "r6", "r1"), ("m", ("mov", "p4", "r6")),
        # n = n + 1; convert min(count, rem_groups) slots only from the second pass on
        x("add", "r15", "r15", 1), x("geu", "r19", "r15", "r18"),
        x("ltu", "r27", "r12", "r1"), x("sel.nez", "r1", "r12", "r1", "r27"),
        x("sub", "r4", "r20", "r19"), x("and", "r19", "r1", "r4"),
        x("sub", "r12", "r12", "r19"),
        # the command is over after `steps` steps: n = p = 0
        x("eq", "r26", "r15", "r17"), x("add", "r26", "r26", -1), x("and", "r15", "r15", "r26"),
        x("and", "r16", "r16", "r26"),
        # 12-bit bitmask of slots that start a row group in the next step
        x("lshl", "r5", "r16", "r21"), ("m", ("mov", "dj0", "r5")), ("lda", ("lds", "r7", "p7", "dj0")),
        # B: the last load of this step moves p1 to the other buffer
        ("m", ("mov", "m3", "r22")), x("sub", "r22", "r24", "r22"),
    ]
    if variant in A_VIEW:       # the next step's A buffer: k + 1 (mod 3), p0 at its start (the locks are counting
        ops += [x("add", "r25", "r25", 1), x("eq", "r23", "r25", "r28"), x("add", "r23", "r23", -1),
                x("and", "r25", "r25", "r23"), x("lshl", "r27", "r25", "r21"), x("lshl", "r23", "r27", "r29"),
                x("add", "r23", "r23", "r30"), ("m", ("mov", "p0", "r23"))]   # semaphores: no ids to compute)
    return ops


def tail_schedule(variant):
    """Places tail_program in the free slots of block T: {cycle offset from T0: {slot: op}}."""
    limit = T1 - T0 - JUMP_DELAY - 1                       # the jump out of T reads r19 here
    used = {}
    ready, last_read = {}, {}                              # register -> first cycle a reader may run / last reader
    for slot, op in tail_program(variant):
        reads, writes = reads_writes(slot, op)
        c = max([ready.get(r, 0) for r in reads] + [last_read.get(w, 0) for w in writes] + [0])
        # A scalar load needs a cycle without a C load; a release of an A lock comes 6 cycles after the last A load.
        while slot in used.get(c, {}) or (slot == "lda" and (T0 + c) % 16 not in STORE_W):
            c += 1
        used.setdefault(c, {})[slot] = op
        for r in reads:
            last_read[r] = max(last_read.get(r, 0), c)
        for w in writes:
            ready[w] = c + (LOAD_GAP if slot == "lda" else SCALAR_GAP)
    assert max(used) < limit and ready["r19"] <= limit, f"{variant}: block T is too short for its scalar code"
    assert ready["r7"] <= T1 - T0 + LEAD - 12 and ready["p4"] <= T1 - T0
    return used


TAIL = {v: tail_schedule(v) for v in VARIANTS}


def step_ops(g, variant):
    """Operations of cycle g of a step, g in [-LEAD, STEP). The lock requests are not here (step_locks)."""
    b = {}
    head = variant in A_VIEW
    pair, w = divmod(g, 16)
    if 0 <= g < STEP:
        put(b, "vec", ("mac", ROT[pair % NPAIR][w % 2], w // 2, "r2" if w < 2 else "r0"))
    if 0 <= g + 7 < STEP:               # the step's last load leaves p1 at the other buffer
        put(b, "ldb", ("b", "m3" if g + 7 == STEP - 1 else "m1" if (g + 7) % ROW == ROW - 1 else 64))
    if 0 <= pair + 1 < PAIRS and w in C_LOAD_W:
        i = C_LOAD_W.index(w)
        last = pair + 1 == PAIRS - 1 and i == 7
        put(b, "lda", ("vldbm", ROT[(pair + 1) % NPAIR][i // 4], i % 4, "p2", "m2" if last else 64))
    if (pair + 1) % NPAIR == 0 and 0 <= (pair + 1) // NPAIR < SLOTS and w in STORE_W:
        k = STORE_W.index(w)
        put(b, "lda", ("vldx", k) if head else ("scd", k))
    # Pair 0 stores the last pair of the step before; pair 59 stores pair 58 four cycles earlier than the others
    # (w 4..11), so that the step's last memory access is 4 cycles before the seam's first lock request.
    store_w = STORE_W if pair < PAIRS - 1 else [4, 5, 6, 7, 8, 9, 10, 11]
    if 0 <= pair < PAIRS and w in store_w:
        i = store_w.index(w)
        put(b, "st", ("vst", ROT[(pair - 1) % NPAIR][i // 4], i % 4, "m2" if pair == 0 and i == 7 else 64))
    if variant != "tail":
        for t in range(SLOTS):
            first_read = 16 * (NPAIR * t - 1)
            if g - first_read in PUSH_AT:
                put(b, "st", ("mcd", PUSH_AT.index(g - first_read)))
    # r2: the control word of the first VMACs of slot t, zero-accumulator when bit t of r7 is set.
    for t in range(SLOTS):
        if g == ROW * t - 14:
            put(b, "x", ("and", "r4", "r7", "r9"))
        if g == ROW * t - 12:
            put(b, "x", ("or", "r2", "r4", "r0"))
        if g == ROW * t - 9:
            put(b, "x", ("lshl", "r7", "r7", "r8"))
    if g == 5:
        put(b, "x", ("movx", "r1", TRIPS))
    # Multi-K single-context reload on step 0 (r15 == 0): reload PARAM_KC into r18
    # and refresh r7 with the new command's TAB_INIT[0] >> 1 (slot 0 always starts
    # on step 0, and slot 1 does not read r7 until g = 66).
    if g == 4:
        put(b, "lda", ("lds", "r4", "p7", 0))
    if g == 6:
        put(b, "x", ("eq", "r27", "r15", "r20"))
    if g == 7:
        put(b, "lda", ("lds", "r18", "p6", 4 * (ABI["PARAM_KC"] - ABI["TAB_CONV"])))
    if g == 12:
        put(b, "x", ("lshl", "r4", "r4", "r8"))
    if g == 14:
        put(b, "x", ("sel.nez", "r7", "r4", "r7", "r27"))
    if 16 <= g < T0 and (g - 16) % ROW == LOOP_DEC:
        put(b, "x", ("add", "r1", "r1", -1))
    if 16 <= g < T0 and (g - 16) % ROW == LOOP_JNZ:
        put(b, "x", ("jnz", "r1", "body"))
    for slot, op in TAIL[variant].get(g - T0, {}).items():
        put(b, slot, op)
    return b


def merge(*bundles):
    out = {}
    for b in bundles:
        for slot, op in b.items():
            put(out, slot, op)
    return out


def conv_parts(variant):
    """Split block K into (pre, slot_loop, post) so 1..3 consecutive slots can
    convert in a single seam via `jnz r19, conv_loop` using the 3-buffer output
    staging ring (0xe000, 0xe800, 0xf000) in window 3."""
    locks = step_locks(variant, False)
    rel = [op for op in locks if op[0] == "rel"]
    after = [op for op in locks if op[0] == "acq"]

    def make_at(buf):
        def at(c):
            while len(buf) <= c:
                buf.append({})
            return buf[c]
        return at

    # K_PRE: old step tail + releases + pair 59 store + MEM_LOCK gap before acq OUT_DONE.
    pre = [dict(step_ops(T1 + c, variant)) for c in range(OLD)]
    at_pre = make_at(pre)
    for j, op in enumerate(rel):
        put(at_pre(FIRST_LOCK + LOCK_GAP * j), "x", op)
    st0 = FIRST_LOCK + LOCK_GAP * (len(rel) - 1) + LOCK_MEM
    x59, y59 = ROT[(PAIRS - 1) % NPAIR]
    for i in range(8):
        put(at_pre(st0 + i), "st", ("vst", x59 if i < 4 else y59, i % 4, ("idx", 64 * i)))
    at_pre(st0 + 7 + MEM_LOCK - 1)

    # K_SLOT (conv_loop): acq OUT_DONE -> 40 quarters SRS into OUT ring slot ->
    # rel OUT_READY -> jnz r19, conv_loop (+ 5 delay slots).
    slot = []
    at_slot = make_at(slot)
    put(at_slot(0), "x", ("acq", "OUT_DONE"))
    put(at_slot(1), "x", ("lshl", "r4", "r11", "r14"))
    put(at_slot(3), "x", ("add", "r4", "r4", "r31"))
    put(at_slot(5), "m", ("mov", "p5", "r4"))
    ready = {(d, q): LOCK_MEM for d in range(3) for q in range(4)}
    load, store = LOCK_MEM - 1, LOCK_MEM - 1
    for i in range(40):
        reg = min(ready, key=lambda r: (ready[r], r))
        load = max(load + 1, ready[reg])
        store = max(store + 1, load + LD_BM)
        ready[reg] = store - 6
        put(at_slot(load), "lda", ("vldbm", reg[0], reg[1], "p4", 64))
        put(at_slot(store), "st", ("srs", reg[0], reg[1]))
    # Advance output ring index r11 = (r11 + 1) % 3 and decrement r19 in free x slots.
    put(at_slot(10), "x", ("add", "r11", "r11", 1))
    put(at_slot(12), "x", ("eq", "r4", "r11", "r13"))
    put(at_slot(14), "x", ("add", "r4", "r4", -1))
    put(at_slot(16), "x", ("and", "r11", "r11", "r4"))
    put(at_slot(18), "x", ("add", "r19", "r19", -1))
    release = store + MEM_LOCK_SRS
    put(at_slot(release), "x", ("rel", "OUT_READY"))
    put(at_slot(release + 1), "x", ("jnz", "r19", "conv_loop"))
    at_slot(release + 1 + JUMP_DELAY)

    # K_POST: acquires for next step + LEAD loads.
    post = []
    at_post = make_at(post)
    for j, op in enumerate(after):
        put(at_post(LOCK_GAP * j), "x", op)
    start = LOCK_GAP * (len(after) - 1) + LOCK_MEM
    for i in range(LEAD):
        at_post(start + i)
        post[start + i] = merge(post[start + i], step_ops(i - LEAD, variant))
    return pre, slot, post


def seam_block(variant, conv, first=False):
    """Block S (`conv` False), K (`conv` True, single-slot concatenation of
    conv_parts) or F (`first`: the cycles before the first step)."""
    if conv:
        pre, slot, post = conv_parts(variant)
        return pre + slot + post
    k = [] if first else [dict(step_ops(T1 + c, variant)) for c in range(OLD)]

    def at(c):
        while len(k) <= c:
            k.append({})
        return k[c]

    locks = step_locks(variant, first)
    pos = [(0 if first else FIRST_LOCK) + LOCK_GAP * j for j in range(len(locks))]
    for c, op in zip(pos, locks):
        put(at(c), "x", op)
    start = pos[-1] + LOCK_MEM                           # first memory access after the window
    for i in range(LEAD):
        at(start + i)
        k[start + i] = merge(k[start + i], step_ops(i - LEAD, variant))
    return k


def setup(variant):
    """Block E, one scalar or one long instruction per bundle."""
    x = lambda *op: ("x", op)
    ops = [x("movxm", "p4", PARAM), x("movxm", "p6", PARAM + 4 * ABI["TAB_CONV"]),
           x("movxm", "p7", PARAM + 4 * ABI["TAB_INIT"]), x("movxm", "p2", C_BASE),
           x("movxm", "p3", C_BASE + C_BYTES - 512), x("movxm", "p1", B_BASE[0]),
           x("movxm", "m1", 64 - B_BYTES), x("movxm", "m2", 64 - C_BYTES),
           x("movxm", "r22", B_SWAP[0]),
           x("movxm", "r24", B_SWAP[0] + B_SWAP[1]),
           x("movxm", "r31", OUT_BASE),
           ("lda", ("lds", "r18", "p4", 4 * ABI["PARAM_KC"])), x("movx", "r7", 1),
           x("movx", "r0", CONF), x("movx", "r3", 3), x("movx", "r8", -1), x("movx", "r9", 1),
           x("movx", "r11", 0), x("movx", "r12", 0), x("movx", "r13", ABI["OUT_RING"]), x("movx", "r14", 11),
           x("movx", "r15", 0), x("movx", "r16", 0), x("movx", "r19", 0), x("movx", "r20", 0), x("movx", "r21", 2),
           x("movx", "r6", 9),
           ("m", ("mov", "crsat", "r9")), ("m", ("mov", "crrnd", "r6")),
           ("m", ("mov", "crscden", "r9")), ("m", ("mov", "crmcden", "r9"))]
    if variant in A_VIEW:
        ops += [x("movx", "r25", 0), x("movx", "r28", ABI["A_RING"]), x("movx", "r29", 12),
                x("movxm", "r30", A_VIEW[variant]), x("movxm", "p0", A_VIEW[variant])]
    return [{slot: op} for slot, op in ops] + [{}] * 2


def program(variant):
    """Flat list of bundles and the labels (name -> index)."""
    labels, code = {}, []

    def block(name, bundles, jump=None):
        labels[name] = len(code)
        bundles = [dict(b) for b in bundles]
        if jump:
            put(bundles[len(bundles) - 1 - JUMP_DELAY], "x", jump)
        code.extend(bundles)

    block("entry", setup(variant))
    block("first", seam_block(variant, False, first=True), ("j", "peel"))
    block("seam", seam_block(variant, False))
    labels["peel"] = len(code)
    labels["peel_first"] = len(code)
    block("peel", [step_ops(g, variant) for g in range(16)])
    trips = [[step_ops(g, variant) for g in range(16 + ROW * t, 16 + ROW * (t + 1))] for t in range(TRIPS)]
    assert all(t == trips[0] for t in trips), "the loop body is not the same in every trip"
    block("body", trips[0])
    block("tail", [step_ops(g, variant) for g in range(T0, T1)], ("jz", "r19", "seam"))
    pre, slot, post = conv_parts(variant)
    block("conv", pre)
    block("conv_loop", slot)
    block("conv_post", post, ("j", "peel"))
    del labels["peel_first"]
    return code, labels


def k_extra(variant):
    """Cycles a single-slot conversion adds to a step boundary."""
    return len(seam_block(variant, True)) - len(seam_block(variant, False))


def k_slot_cycles(variant):
    """Cycles added by each extra slot converted in the same seam (K < 1536)."""
    return len(conv_parts(variant)[1])


def step_period(variant):
    """Cycles from one step's first VMAC to the next one's without a conversion."""
    return STEP - OLD + len(seam_block(variant, False))


# ---- printing ---------------------------------------------------------------

def fmt_id(v):
    return v if isinstance(v, str) else f"#{v}"


def text_x(op, labels, name):
    kind = op[0]
    if kind == "movxm":
        value = f".L{name}_{op[2]}" if isinstance(op[2], str) else str(op[2] if op[2] < 2**31 else op[2] - 2**32)
        return f"movxm {op[1]}, #{value}", True
    if kind in ("jz", "jnz"):
        return f"{kind} {op[1]}, #.L{name}_{op[2]}", True
    if kind == "j":
        return f"j #.L{name}_{op[1]}", True
    if kind == "movx":
        return f"movx {op[1]}, #{op[2]}", False
    if kind in ("acq", "rel"):
        return f"{kind} {fmt_id(op[1])}, {op[2]}", False
    if kind == "sel.nez":
        return f"sel.nez {op[1]}, {op[2]}, {op[3]}, {op[4]}", False
    return f"{kind} {op[1]}, {op[2]}, {fmt_id(op[3])}", False


def text(b, labels, name, variant):
    step = lambda v: v if isinstance(v, str) else f"#{v}"
    lda = b.get("lda")
    if lda is None:
        a = "nopa"
    elif lda[0] == "vldx":
        a = f"vlda x{lda[1]}, [p0], #64"
    elif lda[0] == "scd":
        a = f"vmov x{lda[1]}, scd"
    elif lda[0] == "vldbm":
        a = f"vlda bm{QUARTER[lda[2]]}{lda[1]}, [{lda[3]}], {step(lda[4])}"
    else:
        a = f"lda {lda[1]}, [{lda[2]}, {fmt_id(lda[3])}]"
    ldb = b.get("ldb")
    bb = "nopb" if ldb is None else f"vldb x8, [p1], {step(ldb[1])}"
    st = b.get("st")
    if st is None:
        s = "nops"
    elif st[0] == "vst":
        where = f"[p3, #{st[3][1]}]" if isinstance(st[3], tuple) else f"[p3], {step(st[3])}"
        s = f"vst bm{QUARTER[st[2]]}{st[1]}, {where}"
    elif st[0] == "mcd":
        s = f"vmov mcd, x{st[1]}"
    else:
        s = f"vst.srs.2x bm{QUARTER[st[2]]}{st[1]}, s0, srssign1, [p5], #32"
    x, m = b.get("x"), b.get("m")
    if x and x[0] in ("acq", "rel"):
        x = (x[0], lock_id(variant, x[1]), "r8" if x[0] == "acq" else "r9")
    if x is None and m is None:
        xm = "nopxm"
    else:
        xt, long = text_x(x, labels, name) if x else ("nopx", False)
        assert not (long and m), "a long instruction leaves no move slot"
        if long:
            xm = xt
        else:
            mt = "nopm" if m is None else (f"add.nc lc, {m[1]}, #0" if m[0] == "lc" else f"mov {m[1]}, {m[2]}")
            xm = f"{xt};\t{mt}"
    vec = b.get("vec")
    v = "nopv" if vec is None else f"vmac dm{vec[1]}, dm{vec[1]}, x{vec[2]}, x8, {vec[3]}"
    return "\t" + ";\t".join([a, bb, s, xm, v])


def emit(variant):
    name = f"gemm_chain_{variant}"
    code, labels = program(variant)
    at = {i: n for n, i in labels.items()}
    out = [f"// SPDX-License-Identifier: GPL-3.0-only",
           f"// Generated by gen_gemm_chain.py; do not edit. Regenerate with",
           f"//   python3 gen_gemm_chain.py -o .",
           f"//",
           f"// The '{variant}' worker of the chain GEMM (chain_abi.h): the whole core program,",
           f"// entered at address 0 after reset. One line is one bundle, one cycle and",
           f"// 16 bytes: {len(code)} bundles. A step is {STEP} cycles; a finished row group adds",
           f"// {k_extra(variant)}.",
           "",
           "\t.text",
           "\t.globl\t__start",
           "\t.p2align\t4",
           "\t.type\t__start,@function",
           "__start:"]
    for i, b in enumerate(code):
        if i in at:
            out.append(f".L{name}_{at[i]}:")
        out.append(text(b, labels, name, variant))
    out += [f".L{name}_size:", f"\t.size\t__start, .L{name}_size-__start", ""]
    return "\n".join(out)


# ---- the model --------------------------------------------------------------

def wrap32(v):
    return (int(v) + 2**31) % 2**32 - 2**31


class Stop(Exception):
    pass


class Core:
    """Runs the bundles with the stage timing; `env` plays the rest of the array."""

    def __init__(self, variant, env, alu_latency=1, load_latency=LD_S):
        self.code, self.labels = program(variant)
        self.env = env
        self.alu_latency, self.load_latency = alu_latency, load_latency
        self.reg = {}                     # name -> [(readable from cycle, value)]
        self.vx = {}
        # (dm, quarter) -> [(cycle, value, from vmac)]; the first step stores what reset left in them
        self.vbm = {(d, q): [(-1, np.full(16, 0x5a5a5a5a, np.int32), False)] for d in range(5) for q in range(4)}
        self.t = 0
        self.pc = 0
        self.redirect = None              # (after index, target)
        self.same_window = 0
        self.steps = 0
        self.last_lock = self.last_mem = self.last_srs = self.last_branch = -100

    def get(self, name):
        if name not in self.reg:
            raise AssertionError(f"read of {name} before any write (cycle {self.t})")
        ready = [e for e in self.reg[name] if e[0] <= self.t]
        assert ready, f"read of {name} before its first write lands (cycle {self.t})"
        best = max(ready, key=lambda e: e[0])
        self.reg[name] = [e for e in self.reg[name] if e[0] >= best[0]]
        return best[1]

    def set(self, name, value, latency):
        self.reg.setdefault(name, []).append((self.t + latency, value))

    def value(self, v):
        return self.get(v) if isinstance(v, str) else v

    @staticmethod
    def latest(events, when):
        ready = [e for e in events if e[0] <= when]
        assert ready, "read of a vector register nothing has written"
        best = max(ready, key=lambda e: e[0])
        assert sum(e[0] == best[0] for e in ready) == 1, "two writes land in one cycle"
        return best

    def trim(self, table, key):
        old = [e for e in table[key] if e[0] <= self.t - 16]
        if len(old) > 1:
            keep = max(old, key=lambda e: e[0])
            table[key] = [e for e in table[key] if e[0] > self.t - 16] + [keep]

    def post(self, ptr, step):
        address = self.get(ptr)
        self.set(ptr, address + step, 1)
        return address

    def step(self):
        b = self.code[self.pc]
        t, env = self.t, self.env
        windows = []
        lda, ldb, st, x, m, vec = (b.get(s) for s in ("lda", "ldb", "st", "x", "m", "vec"))
        # Silicon rules (chain_abi.h): lock spacing, memory accesses around lock requests, delay slots.
        mems = []
        if lda and lda[0] in ("vldx", "vldbm", "lds"):
            mems.append("ld")
        if ldb:
            mems.append("ld")
        if st and st[0] in ("vst", "srs"):
            mems.append(st[0])
        if x and x[0] in ("acq", "rel"):
            assert t - self.last_lock >= LOCK_GAP, f"lock requests {t - self.last_lock} cycles apart (pc {self.pc})"
            assert t - self.last_mem >= MEM_LOCK and t - self.last_srs >= MEM_LOCK_SRS, \
                f"memory access {min(t - self.last_mem, t - self.last_srs)} cycles before a lock request (pc {self.pc})"
            assert t - self.last_branch > JUMP_DELAY, f"lock request in a branch delay slot (pc {self.pc})"
            self.last_lock = t
        for kind in mems:
            assert t - self.last_lock >= (LOCK_MEM_SRS if kind == "srs" else LOCK_MEM), \
                f"memory access {t - self.last_lock} cycles after a lock request (pc {self.pc})"
            if kind == "srs":
                self.last_srs = t
            else:
                self.last_mem = t
        if x and x[0] in ("j", "jz", "jnz"):
            assert t - self.last_branch > JUMP_DELAY, f"branch in a branch delay slot (pc {self.pc})"
            self.last_branch = t
        if x and x[0] in ("acq", "rel"):                    # may raise Stop before anything else happened
            (env.acquire if x[0] == "acq" else env.release)(lock_id(env.variant, x[1]), t)
        if lda:
            if lda[0] == "vldx":
                address = self.post("p0", 64)
                self.vx.setdefault(lda[1], []).append((t + LD_X, env.read(address, 64, t, "a")))
            elif lda[0] == "scd":
                self.vx.setdefault(lda[1], []).append((t + LD_X, env.pop(t)))
            elif lda[0] == "vldbm":
                address = self.post(lda[3], self.value(lda[4]))
                windows.append(address >> 14)
                value = env.read(address, 64, t, "c").view("<i4").copy()
                self.vbm.setdefault((lda[1], lda[2]), []).append((t + LD_BM, value, False))
            else:
                address = self.get(lda[2]) + self.value(lda[3])
                windows.append(address >> 14)
                value = int(env.read(address, 4, t, "s").view("<i4")[0])
                self.set(lda[1], value, self.load_latency)
        if ldb:
            address = self.post("p1", self.value(ldb[1]))
            windows.append(address >> 14)
            self.vx.setdefault(8, []).append((t + LD_X, env.read(address, 64, t, "b")))
        if st:
            if st[0] == "mcd":
                env.push(self.latest(self.vx[st[1]], t)[1], t)
            else:
                quarter = self.latest(self.vbm[st[1], st[2]], t)[1]
                if st[0] == "vst":
                    address = self.get("p3") + st[3][1] if isinstance(st[3], tuple) else self.post("p3", self.value(st[3]))
                    data = quarter.astype("<i4").view(np.uint8)
                else:
                    address = self.post("p5", 32)
                    shift = self.get("s0")
                    assert self.get("crrnd") == 9 and self.get("crsat") == 1
                    rounded = (quarter.astype(np.int64) + ((1 << shift) >> 1)) >> shift
                    data = np.clip(rounded, -32768, 32767).astype("<i2").view(np.uint8)
                windows.append(address >> 14)
                env.write(address, data, t)
        if vec:
            _, d, k, conf = vec
            conf = self.get(conf)
            assert conf & ~1 == CONF, f"VMAC control word {conf:#x}"
            a = self.latest(self.vx[k], t)[1].view(np.int8).astype(np.int64).reshape(8, 8)
            bv = self.latest(self.vx[8], t)[1].view(np.int8).astype(np.int64).reshape(8, 8)
            if conf & 1:
                acc = np.zeros(64, np.int64)
            else:
                acc = np.concatenate([self.latest([(r - 1 if mac else r, v) for r, v, mac in self.vbm[d, q]],
                                                  t + MAC_ACC - 1)[1] for q in range(4)]).astype(np.int64)
            out = (acc.reshape(8, 8) + a @ bv).reshape(64)
            out = ((out + 2**31) % 2**32 - 2**31).astype(np.int32)
            for q in range(4):
                self.vbm.setdefault((d, q), []).append((t + MAC_DST, out[16 * q:16 * q + 16], True))
                self.trim(self.vbm, (d, q))
            self.trim(self.vx, k)
            self.trim(self.vx, 8)
        jump = None
        if x and x[0] not in ("acq", "rel"):
            kind = x[0]
            if kind == "movxm":
                self.set(x[1], self.labels[x[2]] if isinstance(x[2], str) else x[2], self.alu_latency)
            elif kind == "movx":
                self.set(x[1], x[2], self.alu_latency)
            elif kind == "j":
                jump = self.labels[x[1]]
            elif kind == "jz":
                jump = self.labels[x[2]] if self.get(x[1]) == 0 else None
            elif kind == "jnz":
                jump = self.labels[x[2]] if self.get(x[1]) != 0 else None
            elif kind == "sel.nez":
                self.set(x[1], self.get(x[2]) if self.get(x[4]) != 0 else self.get(x[3]), self.alu_latency)
            else:
                p, q = self.get(x[2]), self.value(x[3])
                r = {"add": lambda: wrap32(p + q), "eq": lambda: int(p == q), "ne": lambda: int(p != q),
                     "geu": lambda: int(p % 2**32 >= q % 2**32), "ltu": lambda: int(p % 2**32 < q % 2**32),
                     "and": lambda: p & q, "or": lambda: p | q, "xor": lambda: p ^ q,
                     "lshl": lambda: wrap32((p << q) if q >= 0 else ((p % 2**32) >> (-q))),
                     "sub": lambda: wrap32(p - q)}[kind]()
                self.set(x[1], r, self.alu_latency)
        if m:
            self.set("lc" if m[0] == "lc" else m[1], self.get(m[1] if m[0] == "lc" else m[2]), self.alu_latency)
        self.same_window += len(windows) != len(set(windows))
        if jump is not None:
            assert self.redirect is None, "a jump in the delay slots of another"
            self.redirect = (self.pc + JUMP_DELAY, jump)
        if self.pc == self.labels["peel"]:
            self.steps += 1
        nxt = self.pc + 1
        assert "lc" not in self.reg and "ls" not in self.reg and "le" not in self.reg, "hardware loop registers written"
        if self.redirect and self.redirect[0] == self.pc:
            nxt, self.redirect = self.redirect[1], None
        self.pc = nxt
        self.t += 1


class Env:
    """One worker's surroundings for the check: memories, the DMAs as lock-driven refills, the cascade."""

    def __init__(self, variant, commands, rng):
        self.variant = variant
        self.mem = {DM: rng.integers(0, 256, 0x10000, dtype=np.uint8)}
        if variant in A_VIEW:
            self.mem[A_VIEW[variant]] = rng.integers(0, 256, 0x10000, dtype=np.uint8)
        self.commands = commands                              # list of (steps, shift, kc, ngroups, a, b)
        # PDI writes all-zero PARAM (steps, shift, kc, groups, TAB_CONV, TAB_INIT);
        # each command's txn_lean writes them right before shim DMAs deliver that
        # command's first B chunk.
        words = np.zeros(ABI["PARAM_WORDS"], "<i4")
        self.mem[DM][ABI["PARAM_OFFSET"]:ABI["PARAM_OFFSET"] + 4 * len(words)] = words.view(np.uint8)
        self.lock = {OWN + LOCK_OWN_IDS["OUT_DONE"]: ABI["OUT_RING"]}
        self.out_idx = 0
        self.b_held, self.a_held, self.b_new, self.a_new = [], [], None, None
        self.b_fills = self.a_fills = 0                       # steps handed to the core so far
        self.b_owner = [None, None]                           # cycle of the second acquire while the core holds it
        self.b_last = [-100, -100]
        self.a_owner, self.a_last = [None] * 3, [-100] * 3
        self.total = sum(c[0] for c in commands)
        self.stream_a = np.concatenate([c[4].reshape(-1, 64) for c in commands])
        self.popped = self.pushed = 0
        self.groups = []

    def _write_cmd_params(self, steps, shift, kc, ngroups):
        words = np.zeros(ABI["PARAM_WORDS"], "<i4")
        words[ABI["PARAM_STEPS"]] = steps
        words[ABI["PARAM_SHIFT"]] = shift
        words[ABI["PARAM_KC"]] = kc
        words[ABI["PARAM_GROUPS"]] = ngroups
        for j in range(SLOTS):
            p = slot_offset(j, kc)
            words[ABI["TAB_INIT"] + p] |= 1 << j
            if words[ABI["TAB_CONV"] + p] == 0:
                words[ABI["TAB_CONV"] + p] = (C_BASE + j * SLOT_BYTES) | 1
            else:
                words[ABI["TAB_CONV"] + p] += 1
        self.mem[DM][ABI["PARAM_OFFSET"]:ABI["PARAM_OFFSET"] + 4 * len(words)] = words.view(np.uint8)

    def data(self, index, which):
        for steps, shift, kc, ngroups, a, b in self.commands:
            if index < steps:
                if index == 0 and which == 1:
                    self._write_cmd_params(steps, shift, kc, ngroups)
                return (a, b)[which][index]
            index -= steps
        raise Stop()

    def base(self, address):
        return address & ~0xFFFF

    def acquire(self, lock, t):
        if lock >= OWN:
            own = lock - OWN
            if own in (LOCK_OWN_IDS["B_FULL0"], LOCK_OWN_IDS["B_FULL1"]):
                if own == LOCK_OWN_IDS["B_FULL0"]:                    # the DMA has filled the next buffer
                    b = self.b_fills % 2
                    assert self.b_owner[b] is None and self.b_last[b] <= t - 6, "B buffers out of turn"
                    self.mem[DM][B_BASE[b] - DM:B_BASE[b] - DM + B_BYTES] = self.data(self.b_fills, 1)
                    self.b_fills += 1
                    self.b_new = b
                else:
                    self.b_owner[self.b_new] = t
                    self.b_held.append(self.b_new)
                return
            if own == LOCK_OWN_IDS["OUT_DONE"]:
                assert self.lock[lock] >= 1, "conversion before the previous group left"
                self.lock[lock] -= 1
                return
            raise AssertionError(f"acquire of own lock {own}")
        a = lock - A_LOCK[self.variant]
        if self.variant == "headw" and a in (LOCK_A_IDS["A_FULL0"], LOCK_A_IDS["A_FULL1"]) or \
                self.variant == "headn" and a == LOCK_A_IDS["A_PASS"]:
            if a != LOCK_A_IDS["A_FULL1"]:                            # the buffer is filled (and passed)
                k = self.a_fills % 3
                assert self.a_owner[k] is None and self.a_last[k] <= t - 6, "A buffers out of turn"
                m = self.mem[A_VIEW[self.variant]]
                m[k * ABI["A_RING_STRIDE"]:k * ABI["A_RING_STRIDE"] + ABI["A_STEP_BYTES"]] = self.data(self.a_fills, 0)
                self.a_fills += 1
                self.a_new = k
            if a != LOCK_A_IDS["A_FULL0"]:
                self.a_owner[self.a_new] = t
                self.a_held.append(self.a_new)
            return
        raise AssertionError(f"{self.variant}: acquire of A lock {a}")

    def release(self, lock, t):
        if lock >= OWN:
            own = lock - OWN
            if own in (LOCK_OWN_IDS["B_EMPTY0"], LOCK_OWN_IDS["B_EMPTY1"]):
                b = self.b_held[0]
                assert self.b_owner[b] is not None and self.b_last[b] <= t - 6, "B buffer released less than 6 cycles after a load"
                if own == LOCK_OWN_IDS["B_EMPTY1"]:
                    self.b_held.pop(0)
                    self.b_owner[b] = None
                return
            if own == LOCK_OWN_IDS["OUT_READY"]:
                off = OUT_BASE - DM + self.out_idx * ABI["OUT_STRIDE"]
                out = self.mem[DM][off:off + ABI["OUT_BYTES"]]
                self.groups.append(out.view("<i2").copy())
                self.out_idx = (self.out_idx + 1) % ABI["OUT_RING"]
                self.lock[OWN + LOCK_OWN_IDS["OUT_DONE"]] += 1
                return
            raise AssertionError(f"release of own lock {own}")
        a = lock - A_LOCK[self.variant]
        if self.variant == "headw" and a == LOCK_A_IDS["A_PASS"] or \
                self.variant == "headn" and a in (LOCK_A_IDS["A_EMPTY0"], LOCK_A_IDS["A_EMPTY1"]):
            k = self.a_held[0]
            assert self.a_owner[k] is not None and self.a_last[k] <= t - 6
            if a != LOCK_A_IDS["A_EMPTY0"]:
                self.a_held.pop(0)
                self.a_owner[k] = None
            return
        raise AssertionError(f"{self.variant}: release of A lock {a}")

    def read(self, address, n, t, what):
        if what == "b":
            b = B_BASE.index(address & ~0x3FFF)
            assert self.b_owner[b] is not None and self.b_owner[b] <= t - 4, "B load without the buffer's locks"
            self.b_last[b] = t
        if what == "a":
            k = (address & 0xFFFF) // ABI["A_RING_STRIDE"]
            assert self.a_owner[k] is not None and self.a_owner[k] <= t - 4, "A load without the buffer's locks"
            self.a_last[k] = t
        if what == "c":
            assert C_BASE <= address < C_BASE + SLOTS * SLOT_BYTES, "C load outside the slots"
        m = self.mem[self.base(address)]
        return m[address & 0xFFFF:(address & 0xFFFF) + n].copy()

    def write(self, address, data, t):
        off = address - DM
        c0 = C_BASE - DM
        out0 = OUT_BASE - DM
        out_end = out0 + (ABI["OUT_RING"] - 1) * ABI["OUT_STRIDE"] + ABI["OUT_BYTES"]
        assert c0 <= off < c0 + SLOTS * SLOT_BYTES or out0 <= off < out_end, \
            f"store outside the C slots and the staging area ({address:#x})"
        self.mem[DM][off:off + len(data)] = data

    def pop(self, t):
        if self.popped >= len(self.stream_a):
            raise Stop()
        self.popped += 1
        return self.stream_a[self.popped - 1].copy()

    def push(self, block, t):
        assert np.array_equal(block, self.stream_a[self.pushed]), "cascade output differs from the A stream"
        self.pushed += 1


def command_steps(groups, kc):
    """Steps of a command that finishes `groups` row groups per worker (chain_abi.h)."""
    last = groups - 1
    return kc * (last // SLOTS) + slot_offset(last % SLOTS, kc) + kc


def reference(commands):
    """The int16 groups in the order a worker hands them out."""
    out = []
    for steps, shift, kc, ngroups, a, b in commands:
        acc = np.zeros((SLOTS, 8, ABI["TN"]), np.int64)
        emitted = 0
        for n in range(steps + 1):
            for j in range(SLOTS):
                if n % kc == slot_offset(j, kc):
                    if n >= kc and emitted < ngroups:
                        v = np.clip((acc[j] + ((1 << shift) >> 1)) >> shift, -32768, 32767)
                        out.append(v.reshape(8, NPAIR * 2, 8).transpose(1, 0, 2).reshape(-1).astype(np.int16))
                        emitted += 1
                    acc[j] = 0
            if n == steps:
                break
            am = a[n].view(np.int8).astype(np.int64).reshape(SLOTS, KB, 8, 8)           # slot, kb, i, k
            bm = b[n].view(np.int8).astype(np.int64).reshape(NPAIR, KB, 2, 8, 8)        # pair, kb, s, k, j
            bm = bm.transpose(1, 3, 0, 2, 4).reshape(KB, 8, ABI["TN"])                  # kb, k, column
            acc += np.einsum("skir,krn->sin", am, bm)
    return out


def check(variant, alu_latency=1, load_latency=LD_S, kcs=(24, 24, 24), groups=(17, 1, 25), shifts=(3, 5, 2), seed=0):
    if isinstance(kcs, int):
        kcs = (kcs,) * len(groups)
    rng = np.random.default_rng(seed)
    commands = []
    for kc, g, sh in zip(kcs, groups, shifts):
        steps = command_steps(g, kc)
        commands.append((steps, sh, kc, g, rng.integers(0, 256, (steps, ABI["A_STEP_BYTES"]), dtype=np.uint8),
                         rng.integers(0, 256, (steps, B_BYTES), dtype=np.uint8)))
    env = Env(variant, commands, rng)
    core = Core(variant, env, alu_latency, load_latency)
    try:
        while True:
            core.step()
    except Stop:
        pass
    want = reference(commands)
    assert len(env.groups) == len(want) == sum(groups), f"{variant} kcs={kcs}: {len(env.groups)} groups, {len(want)} expected"
    for i, (got, ref) in enumerate(zip(env.groups, want)):
        assert np.array_equal(got, ref), f"{variant} kcs={kcs}: group {i} differs from the reference"
    assert core.steps == env.total, (core.steps, env.total)
    if variant != "tail":
        assert env.pushed == env.total * SLOTS * KB, f"{variant}: {env.pushed} blocks passed on"
    assert core.same_window == 0, f"{variant}: {core.same_window} cycles with two accesses to one window"
    # Ideal cycles: each step boundary with >=1 conversion adds k_extra(v) for the
    # first slot and k_slot_cycles(v) for each additional slot converted in that seam.
    conv_seams = 0
    for steps, _sh, kc, ngroups, _a, _b in commands:
        rem = ngroups
        for n in range(kc, steps + 1):
            p = n % kc
            cnt = sum(1 for j in range(SLOTS) if slot_offset(j, kc) == p)
            take = min(cnt, rem)
            if take > 0:
                conv_seams += 1
                rem -= take
    extra_slots = sum(groups) - conv_seams
    ideal = env.total * step_period(variant) + conv_seams * k_extra(variant) + extra_slots * k_slot_cycles(variant)
    return core.t, ideal, len(core.code)


def sched_header():
    def where(bundles, pred):
        return [c for c, b in enumerate(bundles) if any(pred(slot, op) for slot, op in b.items())]

    lines = ["/* SPDX-License-Identifier: GPL-3.0-only */",
             "/* Generated by gen_gemm_chain.py; do not edit. The cycle facts of the worker",
             " * programs, read off the generated bundles, for the array model",
             " * (csrc/npu/gemm/model). Step cycles count from the step's first VMAC. */",
             "#ifndef LIBSTRIX_NPU_CHAIN_SCHED_H", "#define LIBSTRIX_NPU_CHAIN_SCHED_H", "",
             f"#define CHAIN_STEP_CYCLES {STEP}          /* VMACs of a step */",
             f"#define CHAIN_LEAD_CYCLES {LEAD}           /* the loads of a step start this early */",
             f"#define CHAIN_SEAM_OLD_CYCLES {OLD}       /* a seam block starts with the step's last cycles (VMACs) */",
             f"#define CHAIN_SLOT_CYCLES {ROW}"]
    for v in VARIANTS:
        sb, kb = seam_block(v, False), seam_block(v, True)
        up = v.upper()
        lock = lambda kind, name: lambda slot, op: slot == "x" and op == (kind, name)
        lines += [f"/* {v} */",
                  f"#define CHAIN_PROGRAM_BYTES_{up} {16 * len(program(v)[0])}",
                  f"#define CHAIN_STEP_PERIOD_{up} {step_period(v)}    /* first VMAC to first VMAC, no conversion */",
                  f"#define CHAIN_SEAM_CYCLES_{up} {len(sb)}",
                  f"#define CHAIN_CONV_CYCLES_{up} {k_extra(v)}       /* added to a step boundary by a finished row group */",
                  f"#define CHAIN_CONV_SLOT_CYCLES_{up} {k_slot_cycles(v)}  /* added by each extra slot in the same seam */",
                  f"#define CHAIN_CONV_ACQUIRE_{up} {where(kb, lock('acq', 'OUT_DONE'))[0] - len(kb) + LEAD}"
                  "      /* OUT_DONE, relative to the next step's first VMAC minus the conversion */",
                  f"#define CHAIN_CONV_RELEASE_{up} {where(kb, lock('rel', 'OUT_READY'))[0] - len(kb) + LEAD}     /* OUT_READY */"]
    lines += ["/* all variants */",
              f"#define CHAIN_B_LAST_LOAD {STEP - 8}",
              f"#define CHAIN_FIRST_LOCK {T1 + FIRST_LOCK}            /* in the old step's cycles: the step boundary's lock window */",
              f"#define CHAIN_LOCK_GAP {LOCK_GAP}",
              "#define CHAIN_A_FIRST_READ -12            /* slot t: 80 * t - 12 .. -9 and - 4 .. -1 (a load or a cascade read) */",
              f"#define CHAIN_A_FIRST_WRITE {-16 + PUSH_AT[0]}            /* slot t's first cascade write: 80 * t - 5; the last 15 cycles later */",
              f"#define CHAIN_A_LAST_WRITE {-16 + PUSH_AT[-1]}",
              "/* No cycle has two accesses of the core to one 16 KiB window (checked by the generator). */",
              "", "#endif", ""]
    return "\n".join(lines)


# Events of the array model (csrc/npu/gemm/model): what a worker does to the rest of the array in each cycle
# of each block of its program. Blocks: E set-up, F the cycles before the first step, B a step's cycles
# 0..939, S the seam (cycles 940..959 of one step, the lock window, the first cycles of the next), K the seam
# with a conversion.
MODEL_KINDS = [
    ("ACQ_A0", "A lock of the new step's buffer: headw A_FULL(0) (west), headn A_PASS (north)"),
    ("ACQ_A1", "headw: A_FULL(1)"),
    ("REL_A0", "the ended step's A buffer: headw A_PASS (west), headn A_EMPTY(0) (north)"),
    ("REL_A1", "headn: A_EMPTY(1)"),
    ("ACQ_B0", "B_FULL(0): the new step's buffer, channel 0"),
    ("ACQ_B1", "B_FULL(1)"),
    ("REL_B0", "B_EMPTY(0): the ended step's buffer, channel 0"),
    ("REL_B1", "B_EMPTY(1)"),
    ("AREAD", "A block arg (0..95) of the new step (S, K, F) or the current one (B): neighbour load or cascade read"),
    ("PUSH", "cascade write of A block arg, same step rule as AREAD"),
    ("BLOAD", "arg cycles of 64 B B loads from the buffer of the new step (S, K, F) or the current one (B)"),
    ("BLOAD_OLD", "arg cycles of B loads from the buffer of the step that just ended"),
    ("STEP_END", "last VMAC of the step that just ended"),
    ("ACQ_OUT", "OUT_DONE (conversion)"),
    ("REL_OUT", "OUT_READY (conversion)"),
    ("SRS", "staging store arg (0..39, 32 B each) of the conversion"),
]
LOCK_KIND = {("acq", "B_FULL0"): "ACQ_B0", ("acq", "B_FULL1"): "ACQ_B1", ("rel", "B_EMPTY0"): "REL_B0",
             ("rel", "B_EMPTY1"): "REL_B1", ("acq", "OUT_DONE"): "ACQ_OUT", ("rel", "OUT_READY"): "REL_OUT",
             ("acq", "A_FULL0"): "ACQ_A0", ("acq", "A_FULL1"): "ACQ_A1", ("acq", "A_PASS"): "ACQ_A0",
             ("rel", "A_PASS"): "REL_A0", ("rel", "A_EMPTY0"): "REL_A0", ("rel", "A_EMPTY1"): "REL_A1"}


def model_events(variant):
    """{block: (length, [(cycle, kind, arg)])} in program order of cycles."""
    kind = {name: i + 1 for i, (name, _) in enumerate(MODEL_KINDS)}

    def of(g, ops, frame):
        """Events of the step ops of cycle g; frame 'new' (a seam's next step), 'old' (its step before) or 'cur'."""
        ev = []
        pair, w = divmod(g, 16)
        lda = ops.get("lda")
        if lda and lda[0] in ("vldx", "scd"):
            ev.append(("AREAD", 8 * ((pair + 1) // NPAIR) + lda[1]))
        st = ops.get("st")
        if st and st[0] == "mcd":
            t = next(t for t in range(SLOTS) if g - 16 * (NPAIR * t - 1) in PUSH_AT)
            ev.append(("PUSH", 8 * t + st[1]))
        if "ldb" in ops:
            ev.append("BLOAD_OLD" if frame == "old" else "BLOAD")
        if g == STEP - 1:
            ev.append("STEP_END")
        return [(e, 0) if isinstance(e, str) else e for e in ev]

    def seam_events(bundles, first):
        """Events of a seam block, from its bundles: the old step's OLD cycles, locks, SRS, the new step."""
        out, srs = [], 0
        new0 = len(bundles) - LEAD                           # cycle of the new step's g = -LEAD
        for c, b in enumerate(bundles):
            if not first and c < OLD:
                out += [(c, e, a) for e, a in of(T1 + c, step_ops(T1 + c, variant), "old")]
            if c >= new0:
                out += [(c, e, a) for e, a in of(c - new0 - LEAD, step_ops(c - new0 - LEAD, variant), "new")]
            x = b.get("x")
            if x and (x[0], x[1]) in LOCK_KIND:
                out.append((c, LOCK_KIND[(x[0], x[1])], 0))
            if b.get("st", ("",))[0] == "srs":
                out.append((c, "SRS", srs))
                srs += 1
        return out

    def part_events(bundles, old_prefix=False, new_suffix=False):
        out, srs = [], 0
        new0 = len(bundles) - LEAD if new_suffix else len(bundles)
        for c, b in enumerate(bundles):
            if old_prefix and c < OLD:
                out += [(c, e, a) for e, a in of(T1 + c, step_ops(T1 + c, variant), "old")]
            if c >= new0:
                out += [(c, e, a) for e, a in of(c - new0 - LEAD, step_ops(c - new0 - LEAD, variant), "new")]
            x = b.get("x")
            if x and (x[0], x[1]) in LOCK_KIND:
                out.append((c, LOCK_KIND[(x[0], x[1])], 0))
            if b.get("st", ("",))[0] == "srs":
                out.append((c, "SRS", srs))
                srs += 1
        return out

    blocks = {"E": (len(setup(variant)), [])}
    f = seam_block(variant, False, first=True)
    blocks["F"] = (len(f), seam_events(f, True))
    body = []
    for g in range(T1):
        body += [(g, e, a) for e, a in of(g, step_ops(g, variant), "cur")]
    blocks["B"] = (T1, body)
    sb = seam_block(variant, False)
    blocks["S"] = (len(sb), seam_events(sb, False))
    kb = seam_block(variant, True)
    blocks["K"] = (len(kb), seam_events(kb, False))
    kpre, kslot, kpost = conv_parts(variant)
    blocks["K_PRE"] = (len(kpre), part_events(kpre, old_prefix=True))
    blocks["K_SLOT"] = (len(kslot), part_events(kslot))
    blocks["K_POST"] = (len(kpost), part_events(kpost, new_suffix=True))
    # Runs of B loads become one event with the run length.
    for name, (length, evs) in blocks.items():
        out = []
        for c, e, a in sorted(evs, key=lambda r: r[0]):
            if e in ("BLOAD", "BLOAD_OLD") and out and out[-1][1] == e and out[-1][0] + out[-1][2] == c:
                out[-1] = (out[-1][0], e, out[-1][2] + 1)
            elif e in ("BLOAD", "BLOAD_OLD"):
                out.append((c, e, 1))
            else:
                out.append((c, e, a))
        blocks[name] = (length, sorted(out, key=lambda r: r[0]))
    for name, (length, evs) in blocks.items():
        assert all(0 <= c < length for c, _, _ in evs)
        assert all(e in kind for _, e, _ in evs)
    return blocks


def model_header():
    lines = ["/* SPDX-License-Identifier: GPL-3.0-only */",
             "/* Generated by gen_gemm_chain.py; do not edit. Per-cycle events of the four worker programs for the",
             " * array model (csrc/npu/gemm/model), read off the same schedule as the emitted bundles. A row is",
             " * {cycle in the block, kind, argument}. Blocks: E set-up after reset, F the 20 cycles before the",
             " * first step, B cycles 0..939 of a step, S the seam between two steps (940..959 of one, -20..-1 of",
             " * the next), K the seam with a conversion. After B the program runs K when a row group finishes",
             " * before the next step, else S; then B again. Only lock, cascade, neighbour-memory, B-buffer and",
             " * staging events are listed: the C slots are touched by the core alone. */",
             "#ifndef LIBSTRIX_NPU_CHAIN_MODEL_H", "#define LIBSTRIX_NPU_CHAIN_MODEL_H", ""]
    for i, (name, text) in enumerate(MODEL_KINDS):
        lines.append(f"#define CHAIN_EV_{name} {i + 1}  /* {text} */")
    lines += ["", "typedef struct { short cycle; unsigned char kind, arg; } chain_event;", ""]
    for v in VARIANTS:
        blocks = model_events(v)
        up = v.upper()
        for name, (length, evs) in blocks.items():
            lines.append(f"#define CHAIN_{up}_{name}_CYCLES {length}")
            lines.append(f"#define CHAIN_{up}_{name}_EVENTS {len(evs)}")
            body = ", ".join(f"{{{c}, CHAIN_EV_{e}, {a}}}" for c, e, a in evs) or "{0, 0, 0}"
            lines.append(f"static const chain_event CHAIN_{up}_{name}[] = {{{body}}};")
        lines.append("")
    lines += ["#endif", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--output", help="directory for gemm_chain_<variant>.S and chain_sched.h")
    parser.add_argument("--check", action="store_true", help="check only")
    parser.add_argument("--quick", action="store_true", help="one latency setting per variant")
    args = parser.parse_args()
    for v in VARIANTS:
        for alu, load in ((1, LD_S),) if args.quick else ((1, LD_S), (2, LD_S + 1)):
            for kcs in ((24, 12, 8),) if args.quick else (8, 10, 12, 14, 16, 24, (40, 12, 8), (8, 44, 16)):
                cycles, ideal, bundles = check(v, alu, load, kcs=kcs)
                if kcs in (24, (24, 12, 8)):
                    print(f"{v:6}: {bundles} bundles; {cycles} cycles for {ideal} of steps and conversions "
                          f"(scalar latency {alu}, scalar load {load}); step {STEP} cycles = 512.0 multiply-accumulates "
                          f"per cycle, conversion {k_extra(v)} cycles (+{k_slot_cycles(v)}/extra slot)", file=sys.stderr)
    if args.output and not args.check:
        for v in VARIANTS:
            with open(os.path.join(args.output, f"gemm_chain_{v}.S"), "w") as f:
                f.write(emit(v))
        with open(os.path.join(args.output, "chain_sched.h"), "w") as f:
            f.write(sched_header())
        with open(os.path.join(args.output, "chain_model.h"), "w") as f:
            f.write(model_header())


if __name__ == "__main__":
    main()
