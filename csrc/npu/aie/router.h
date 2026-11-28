// SPDX-License-Identifier: GPL-3.0-only
// Circuit-switched stream routing over the AIE2P switch boxes: finds a
// shortest legal path of switch connections from a source (a slave port: a
// DMA MM2S channel, a core output, a shim south input) to a sink (a master
// port) and keeps the masters it used, so later routes cannot take them.
#pragma once

#include <map>
#include <string>
#include <utility>
#include <vector>

#include "device.h"

namespace strix::npu::aie {

struct Hop {
  Tile tile;
  Port slave, master;  // switch connection: master is driven by slave
};

class Router {
 public:
  explicit Router(unsigned cols = kCols) : cols_(cols) {}

  // Routes `src_slave` on `src` to `dst_master` on `dst`. On success appends
  // the new connections to `hops` (connections an earlier route from the same
  // source already made are reused, not repeated). On failure returns false
  // and says in `err` which port is taken, by which source, or that no free
  // path exists.
  bool route(Tile src, Port src_slave, Tile dst, Port dst_master, std::vector<Hop>* hops, std::string* err);

  // Every connection made so far, in the order made.
  const std::vector<Hop>& connections() const { return made_; }

 private:
  struct Net {
    Tile tile;
    Port slave;
  };
  using Key = std::pair<Tile, int>;  // tile, physical port index
  struct Use {
    Port slave;  // the slave driving this master
    int net;
  };
  unsigned cols_;
  std::vector<Net> nets_;
  std::map<Key, Use> masters_;  // master port -> driver
  std::map<Key, int> slaves_;   // slave port -> net carrying data into it
  std::vector<Hop> made_;
};

std::string tile_name(Tile t);

}  // namespace strix::npu::aie
