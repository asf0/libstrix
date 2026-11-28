// SPDX-License-Identifier: GPL-3.0-only
#include "router.h"

#include <algorithm>
#include <deque>

namespace strix::npu::aie {

std::string tile_name(Tile t) { return "c" + std::to_string(t.col) + "r" + std::to_string(t.row); }

bool Router::route(Tile src, Port src_slave, Tile dst, Port dst_master, std::vector<Hop>* hops, std::string* err) {
  auto fail = [&](const std::string& m) {
    if (err) *err = "route " + tile_name(src) + "." + port_name(src_slave) + " -> " + tile_name(dst) + "." +
                    port_name(dst_master) + ": " + m;
    return false;
  };
  auto net_name = [&](int n) { return tile_name(nets_[n].tile) + "." + port_name(nets_[n].slave); };
  if (!tile_valid(src) || !tile_valid(dst) || src.col >= cols_ || dst.col >= cols_) return fail("tile outside the array");
  int si = port_index(tile_kind(src), src_slave, false), di = port_index(tile_kind(dst), dst_master, true);
  if (si < 0) return fail("source tile has no such slave port");
  if (di < 0) return fail("sink tile has no such master port");

  // The net is identified by its source port; a second route from the same
  // source fans out from the connections already made.
  int net = -1;
  for (size_t i = 0; i < nets_.size(); i++)
    if (nets_[i].tile == src && nets_[i].slave == src_slave) net = int(i);
  if (auto it = slaves_.find({src, si}); it != slaves_.end() && it->second != net)
    return fail("source port already carries " + net_name(it->second));
  if (auto it = masters_.find({dst, di}); it != masters_.end()) {
    if (it->second.net == net) return fail("already connected");
    return fail("sink port is driven by " + net_name(it->second.net));
  }
  bool new_net = net < 0;
  if (new_net) {
    net = int(nets_.size());
    nets_.push_back({src, src_slave});
  }

  // Breadth-first search over (tile, slave port the data arrives on).
  struct Node {
    Tile tile;
    Port slave;
    int parent;
    Port via;  // master taken on the parent tile
  };
  std::vector<Node> nodes{{src, src_slave, -1, {}}};
  std::map<Key, bool> seen{{{src, si}, true}};
  std::deque<int> queue{0};
  int found = -1;
  static const PortKind kOrder[] = {PortKind::North, PortKind::South, PortKind::East, PortKind::West};
  while (!queue.empty() && found < 0) {
    int ni = queue.front();
    queue.pop_front();
    Node n = nodes[ni];
    TileKind kind = tile_kind(n.tile);
    if (n.tile == dst && connection_legal(kind, n.slave, dst_master)) {
      found = ni;
      break;
    }
    for (PortKind pk : kOrder)
      for (unsigned i = 0; i < port_count(kind, pk, true); i++) {
        Port m{pk, uint8_t(i)};
        Tile nt;
        Port ns;
        if (!connection_legal(kind, n.slave, m) || !neighbour(n.tile, m, &nt, &ns) || nt.col >= cols_) continue;
        auto use = masters_.find({n.tile, port_index(kind, m, true)});
        // A taken master is usable only as the connection this net already made.
        if (use != masters_.end() && !(use->second.net == net && use->second.slave == n.slave)) continue;
        Key k{nt, port_index(tile_kind(nt), ns, false)};
        if (seen[k]) continue;
        seen[k] = true;
        nodes.push_back({nt, ns, ni, m});
        queue.push_back(int(nodes.size()) - 1);
      }
  }
  if (found < 0) {
    if (new_net) nets_.pop_back();
    // Say whether the sink tile was reached at all: if it was, only the last
    // connection is illegal; otherwise the masters on the way are taken.
    bool reached = false;
    for (const Node& n : nodes) reached |= n.tile == dst;
    return fail(reached ? "the sink tile is reached, but no arriving port may connect to " + port_name(dst_master)
                        : "no free path (masters on every way are taken)");
  }
  std::vector<Hop> path;
  path.push_back({dst, nodes[found].slave, dst_master});
  for (int i = found; nodes[i].parent >= 0; i = nodes[i].parent)
    path.push_back({nodes[nodes[i].parent].tile, nodes[nodes[i].parent].slave, nodes[i].via});
  std::reverse(path.begin(), path.end());
  for (const Hop& h : path) {
    TileKind kind = tile_kind(h.tile);
    Key mk{h.tile, port_index(kind, h.master, true)};
    slaves_[{h.tile, port_index(kind, h.slave, false)}] = net;
    if (masters_.count(mk)) continue;  // reused connection of this net
    masters_[mk] = {h.slave, net};
    made_.push_back(h);
    if (hops) hops->push_back(h);
  }
  return true;
}

}  // namespace strix::npu::aie
