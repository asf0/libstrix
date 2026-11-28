// SPDX-License-Identifier: GPL-3.0-only
// Readable listings of a PDI and of a transaction stream, with an account of
// how much of the input the device model explains.
#pragma once

#include <cstdint>
#include <span>
#include <string>

namespace strix::npu::aie {

struct ListStats {
  size_t commands = 0;
  size_t words = 0;            // 32-bit words in the input
  size_t words_decoded = 0;    // words covered by a parsed header, command or op
  size_t unknown_commands = 0; // CDO command ids outside write / mask write / block write / NOP
  size_t unknown_registers = 0;  // writes to an offset the device model has no register for
  size_t undefined_fields = 0;   // writes setting bits no field of the register defines
  size_t patches = 0;          // DDR_PATCH ops
  bool complete() const {
    return words == words_decoded && !unknown_commands && !unknown_registers && !undefined_fields;
  }
};

// Both return false with `err` when the container itself does not parse.
// `max_data_words` caps how many words of a program/data block are printed.
bool list_pdi(std::span<const uint8_t> pdi, std::string* text, ListStats* stats, std::string* err,
              size_t max_data_words = 8);
bool list_txn(std::span<const uint8_t> txn, std::string* text, ListStats* stats, std::string* err,
              size_t max_data_words = 8);

}  // namespace strix::npu::aie
