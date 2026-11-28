# SPDX-License-Identifier: GPL-3.0-only
# The AIE2P core programs of the chain GEMM (csrc/npu/gemm), assembled and
# linked with llvm-aie ("Peano").
#
#   make PEANO=/path/to/llvm-aie      the four ELFs into $(OUT) (what
#                                     libstrix_npu embeds, STRIX_NPU_CHAIN_ELF_DIR)
#   make check-chain                  timing-model check of the generated
#                                     programs (needs numpy, not Peano)
#
# PEANO is the directory holding bin/clang of the llvm-aie wheel. The version
# is pinned in docker/Dockerfile (stage `aie`, LLVM_AIE_VERSION):
#   pip install llvm-aie==<version> \
#       -f https://github.com/Xilinx/llvm-aie/releases/expanded_assets/nightly
#   PEANO=$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/llvm-aie

PEANO ?= /opt/llvm-aie
OUT ?= build
PYTHON ?= python3

TARGET := --target=aie2p-none-unknown-elf
CC := $(PEANO)/bin/clang
# A .S file would go through the C preprocessor, and Peano pre-includes its
# C intrinsics header there too, so assembly is assembled as plain assembler.
ASFLAGS := $(TARGET) -x assembler

CHAIN := headw headn member tail
CHAIN_ELFS := $(CHAIN:%=$(OUT)/gemm_chain_%.elf)
CHAIN_GEN := $(CHAIN:%=gemm_chain_%.S) chain_sched.h chain_model.h

all: chain
chain: $(CHAIN_ELFS)

$(OUT):
	mkdir -p $@

# The host preprocessor of the same clang turns chain_abi.h into numbers.
$(OUT)/chain.ld: chain.ld.in chain_abi.h | $(OUT)
	$(CC) -E -P -x c -nostdinc $< -o $@

$(OUT)/gemm_chain_%.o: gemm_chain_%.S | $(OUT)
	$(CC) $(ASFLAGS) -c $< -o $@

# No C runtime: the program is entered at address 0 after reset.
$(OUT)/gemm_chain_%.elf: $(OUT)/gemm_chain_%.o $(OUT)/chain.ld
	$(CC) $(TARGET) -nostdlib -nostartfiles -Wl,--orphan-handling=error -Wl,--threads=1 -Wl,-T,$(OUT)/chain.ld $< -o $@
	$(PEANO)/bin/llvm-size -A $@

# The checked-in gemm_chain_*.S, chain_sched.h and chain_model.h are the generator's output (needs numpy).
$(CHAIN_GEN) &: gen_gemm_chain.py chain_abi.h
	$(PYTHON) $< --quick -o .

check: check-chain

# Runs all four worker programs through the timing model (two commands each, two scalar latencies) and checks
# that the checked-in files are what the generator writes.
check-chain: | $(OUT)
	mkdir -p $(OUT)/chain.check
	$(PYTHON) gen_gemm_chain.py -o $(OUT)/chain.check
	for f in $(CHAIN_GEN); do cmp $(OUT)/chain.check/$$f $$f || exit 1; done

clean:
	rm -rf $(OUT)

.PHONY: all chain check check-chain clean
