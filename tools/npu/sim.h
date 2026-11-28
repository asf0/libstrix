// SPDX-License-Identifier: GPL-3.0-only
// The driver the tools run against with --fake: csrc/npu/tests/fake.h (FakeSys)
// plus what a bring-up run needs from a device and the unit-test fake leaves
// out: the remaining GET_INFO queries, GET_ARRAY, a model that executes the
// submitted commands on host memory, and faults to exercise the failure paths.
//
// Nothing here opens a file: open() returns FakeSys's constant descriptor.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <string>

#include "tests/fake.h"
#include "xdna.h"

namespace npu_tools {

class SimSys final : public strix::npu::Sys {
 public:
  // One START_CU as the firmware would see it. In the fake, SHMEM and userptr
  // BOs have no NPU address, so the arguments are host addresses.
  struct Cmd {
    const std::uint8_t* stream = nullptr;
    std::uint32_t stream_bytes = 0;
    std::array<std::uint64_t, 5> args{};
  };
  using Model = std::function<void(const Cmd&)>;

  // `fault`: "" or one of
  //   hang-wait      commands never complete
  //   hang-config    CONFIG_HWCTX never returns
  //   cmd-error      commands end in ERT state ERROR
  //   exec-eio       EXEC_CMD fails with EIO
  //   no-write       commands complete without touching the output
  //   corrupt        one output byte of every command is flipped
  //   other-context  the context list shows a context of another process
  explicit SimSys(std::string fault);

  strix::npu::test::FakeSys fake;
  Model model;               // what a command does to its buffers
  unsigned corrupt_arg = 1;  // the output argument `corrupt` damages
  std::string opened_path;   // what Device asked to open

  int open(const char* path, int flags) override;
  int close(int fd) override { return fake.close(fd); }
  int ioctl(int fd, unsigned long request, void* arg) override;
  void* mmap(void* addr, std::size_t len, int prot, int flags, int fd, off_t off) override {
    return fake.mmap(addr, len, prot, flags, fd, off);
  }
  int munmap(void* addr, std::size_t len) override { return fake.munmap(addr, len); }
  int madvise(void* addr, std::size_t len, int advice) override {
    return fake.madvise(addr, len, advice);
  }
  bool process_status(std::string* text) override { return fake.process_status(text); }
  int get_memlock(std::uint64_t* soft, std::uint64_t* hard) override {
    return fake.get_memlock(soft, hard);
  }
  int set_memlock(std::uint64_t soft, std::uint64_t hard) override {
    return fake.set_memlock(soft, hard);
  }

 private:
  int get_info(void* arg);
  int get_array(void* arg);
  int exec(void* arg);
  std::string fault_;
};

// Executes a loopback stream: for every column, the i-th shim transfer out of
// argument 0 is copied to the i-th shim transfer into argument 1, with the
// offsets and lengths the stream's own BD writes and DDR patches carry.
SimSys::Model loopback_model();

}  // namespace npu_tools
