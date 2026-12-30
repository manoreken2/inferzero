// .basalt (basalt model file, versions 2 and 3) reader for inferzero: the 64 KiB header and section table, the meta
// JSON (gguf_kv, the dense/Engram tensor list, geometry), the experts.layout v8 table and reads of the routed experts'
// STQ-Trellis PAIR1 blobs.  It is not a GGUF: the dense tensors live raw in the `gguf` section (each at a 4096-byte
// boundary), the Engram table in `engram`, and the routed experts in `experts` as per-expert STQ blobs
// (see src/stq_pair.h).  The container layout is basalt's include/basalt/core/model_format.hpp (MIT).
//
// The reader maps nothing of the huge pack: sections are read through the file on demand (read_at / read_expert),
// so opening a 334 GB pack touches only the header, the meta JSON (8 MB here) and the layout text.  A pack in parts
// (version 3, NAME-01.basalt ...) is opened from part 1; the other parts are found beside it by their two-digit names.
#pragma once
#include "gguf.h"
#include "json.h"
#include "stq_pair.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

struct BasaltSection {
  std::string name;
  uint64_t offset = 0;  // inside its part's file
  uint64_t bytes = 0;
  uint8_t part = 0;
  std::array<uint8_t, 32> sha256{};
};

struct BasaltLayerLayout {
  int layer = 0;
  int gu_type = 0, d_type = 0, up_type = 0;
  uint64_t offset = 0;       // relative to the experts section
  uint64_t slot_bytes = 0;   // the widest blob of the layer
};

struct BasaltExpertLayout {
  int expert = 0;
  int gu_type = 0, d_type = 0, up_type = 0;
  uint64_t offset = 0;       // relative to the layer's offset
  uint64_t bytes = 0;
};

inline bool basalt_is_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  char m[8] = {};
  f.read(m, 8);
  return f.gcount() == 8 && std::memcmp(m, "BASALTMF", 8) == 0;
}

class BasaltFile {
 public:
  std::string path;
  uint32_t version = 0, n_sections = 0, extra_parts = 0;
  uint64_t file_bytes = 0;
  std::vector<BasaltSection> section_list;
  std::unordered_map<std::string, BasaltSection> sections;
  Json meta;
  std::unordered_map<std::string, GgufValue> kv;
  std::vector<std::string> kv_order;
  std::vector<GgufTensor> tensors;  // dense tensors of `gguf` + the Engram table of `engram`
  std::unordered_map<std::string, size_t> tensor_index;
  // where each tensor's bytes live (section name and offset in that section)
  std::unordered_map<std::string, std::string> tensor_section;
  std::unordered_map<std::string, uint64_t> tensor_offset;

  int64_t n_layer = 0, n_expert = 0, n_embd = 0, n_ff = 0;
  std::vector<BasaltLayerLayout> layers;
  std::vector<std::vector<BasaltExpertLayout>> experts;  // [layer][expert]
  uint64_t experts_total = 0;

  void open(const std::string& p) {
    path = p;
    std::vector<std::string> part_paths = {p};
    {
      std::ifstream f(p, std::ios::binary);
      if (!f) throw std::runtime_error("basalt: cannot open " + p);
      char hdr[64];
      f.read(hdr, 64);
      if (f.gcount() != 64 || std::memcmp(hdr, "BASALTMF", 8) != 0)
        throw std::runtime_error("basalt: not a .basalt file: " + p);
      version = rd32(hdr + 8);
      n_sections = rd32(hdr + 12);
      file_bytes = rd64(hdr + 16);
      const uint8_t part = (uint8_t)hdr[24];
      extra_parts = (uint8_t)hdr[25];
      if (version != 2 && version != 3) throw std::runtime_error("basalt: unsupported version " + std::to_string(version));
      if (version == 2 && extra_parts != 0) throw std::runtime_error("basalt: version 2 with parts");
      if (part != 0) throw std::runtime_error("basalt: " + p + " is not part 1");
      if (n_sections == 0 || 64ull + (uint64_t)n_sections * 128ull > (64ull << 10))
        throw std::runtime_error("basalt: bad section count");
      std::error_code ec;
      const uint64_t actual = std::filesystem::file_size(std::filesystem::path(p), ec);
      if (ec) throw std::runtime_error("basalt: cannot read the size of " + p);
      if (version == 2 && actual != file_bytes)
        throw std::runtime_error("basalt: " + p + " is truncated or has trailing bytes");
      section_list.resize(n_sections);
      sections.reserve(n_sections);
      for (uint32_t i = 0; i < n_sections; ++i) {
        char e[128];
        f.read(e, 128);
        if (f.gcount() != 128) throw std::runtime_error("basalt: short section table");
        BasaltSection s;
        const size_t nlen = strnlen(e, 64);
        s.name.assign(e, nlen);
        s.offset = rd64(e + 64);
        s.bytes = rd64(e + 72);
        std::memcpy(s.sha256.data(), e + 80, 32);
        s.part = (uint8_t)e[112];
        if (s.part > extra_parts) throw std::runtime_error("basalt: bad part in section " + s.name);
        if (s.part == 0 && (s.offset % (2ull << 20)))
          throw std::runtime_error("basalt: section " + s.name + " is not 2 MiB aligned");
        if (sections.count(s.name)) throw std::runtime_error("basalt: duplicate section " + s.name);
        section_list[i] = s;
        sections[s.name] = s;
      }
      if (extra_parts > 0) {
        if (version != 3) throw std::runtime_error("basalt: parts in a version 2 file");
        if (extra_parts > 99) throw std::runtime_error("basalt: too many parts");
        if (!ends_with(p, "-01.basalt")) throw std::runtime_error("basalt: a pack in parts is opened from NAME-01.basalt");
        const std::string base = p.substr(0, p.size() - std::string("-01.basalt").size());
        for (uint32_t k = 1; k <= extra_parts; ++k) {
          char suf[16];
          snprintf(suf, sizeof suf, "-%02u.basalt", k + 1);
          const std::string pp = base + suf;
          char pe[40];
          f.read(pe, 40);
          if (f.gcount() != 40) throw std::runtime_error("basalt: short part table");
          const uint64_t psz = rd64(pe);
          const uint64_t act = std::filesystem::file_size(std::filesystem::path(pp), ec);
          if (ec) throw std::runtime_error("basalt: " + pp + ": missing");
          if (act != psz) throw std::runtime_error("basalt: " + pp + ": truncated or wrong size");
          // its own header must name the same pack (pack id) and its own index
          std::ifstream pf(pp, std::ios::binary);
          char ph[64];
          pf.read(ph, 64);
          if (pf.gcount() != 64 || std::memcmp(ph, "BASALTMF", 8) != 0 || rd32(ph + 8) != 3 ||
              (uint8_t)ph[24] != k || std::memcmp(ph + 32, hdr + 32, 32) != 0)
            throw std::runtime_error("basalt: " + pp + ": not this pack");
          part_paths.push_back(pp);
        }
      }
    }
    part_paths_ = part_paths;
    // meta JSON
    const BasaltSection& ms = section("meta");
    if (ms.bytes > (256ull << 20)) throw std::runtime_error("basalt: meta section too large");
    std::string text((size_t)ms.bytes, '\0');
    read_at("meta", 0, text.data(), (size_t)ms.bytes);
    meta = Json::parse(text);
    text.clear();
    text.shrink_to_fit();
    fill_kv();
    fill_tensors();
    fill_geometry();
    parse_layout();
  }

  const BasaltSection& section(const std::string& name) const {
    auto it = sections.find(name);
    if (it == sections.end()) throw std::runtime_error("basalt: missing section " + name);
    return it->second;
  }

  bool has_section(const std::string& name) const { return sections.count(name) > 0; }

  // Bytes of a section at a relative offset.  Thread-safe (one read at a time per part).
  void read_at(const std::string& sec, uint64_t rel_off, void* dst, size_t n) const {
    const BasaltSection& s = section(sec);
    if (rel_off > s.bytes || n > s.bytes - rel_off) throw std::runtime_error("basalt: read past section " + sec);
    std::lock_guard<std::mutex> lk(io_mu_);
    std::ifstream& f = part_file((int)s.part);
    f.clear();
    f.seekg((std::streamoff)(s.offset + rel_off), std::ios::beg);
    if (!f) throw std::runtime_error("basalt: seek failed in " + sec);
    f.read((char*)dst, (std::streamsize)n);
    if ((size_t)f.gcount() != n) throw std::runtime_error("basalt: short read in " + sec);
  }

  // The absolute file offset of (layer, expert)'s blob in the `experts` section's part.
  uint64_t expert_offset(int layer, int expert) const {
    check_layer_expert(layer, expert);
    return section("experts").offset + layers[(size_t)layer].offset + experts[(size_t)layer][(size_t)expert].offset;
  }

  // Reads one expert's whole STQ blob; returns its size.
  size_t read_expert(int layer, int expert, std::vector<uint8_t>& out) const {
    check_layer_expert(layer, expert);
    const BasaltExpertLayout& e = experts[(size_t)layer][(size_t)expert];
    const BasaltSection& s = section("experts");
    const uint64_t rel = layers[(size_t)layer].offset + e.offset;
    if (rel > s.bytes || e.bytes > s.bytes - rel) throw std::runtime_error("basalt: expert blob past the experts section");
    out.resize((size_t)e.bytes);
    read_at("experts", rel, out.data(), (size_t)e.bytes);
    return (size_t)e.bytes;
  }

  // Reads bytes of a tensor (dense gguf section or Engram), at element-byte offset `byte_off`.
  void read_tensor(const std::string& name, uint64_t byte_off, void* dst, size_t n) const {
    auto it = tensor_section.find(name);
    if (it == tensor_section.end()) throw std::runtime_error("basalt: missing tensor " + name);
    read_at(it->second, tensor_offset.at(name) + byte_off, dst, n);
  }

  const GgufTensor* find(const std::string& name) const {
    auto it = tensor_index.find(name);
    return it == tensor_index.end() ? nullptr : &tensors[it->second];
  }

  const BasaltLayerLayout& layer(int l) const {
    if (l < 0 || l >= n_layer) throw std::runtime_error("basalt: layer out of range");
    return layers[(size_t)l];
  }
  const BasaltExpertLayout& expert(int l, int e) const {
    check_layer_expert(l, e);
    return experts[(size_t)l][(size_t)e];
  }

 private:
  mutable std::mutex io_mu_;
  mutable std::vector<std::ifstream> part_files_;
  mutable std::vector<std::string> part_paths_;

  static bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
  }
  static uint32_t rd32(const void* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
  static uint64_t rd64(const void* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

  std::ifstream& part_file(int part) const {
    if (part < 0 || part >= (int)part_paths_.size()) throw std::runtime_error("basalt: bad part index");
    if ((int)part_files_.size() < (int)part_paths_.size()) part_files_.resize(part_paths_.size());
    std::ifstream& f = part_files_[(size_t)part];
    if (!f.is_open()) {
      f.open(part_paths_[(size_t)part], std::ios::binary);
      if (!f) throw std::runtime_error("basalt: cannot reopen " + part_paths_[(size_t)part]);
    }
    return f;
  }

  void check_layer_expert(int l, int e) const {
    if (l < 0 || l >= (int)experts.size() || e < 0 || e >= (int)experts[(size_t)l].size())
      throw std::runtime_error("basalt: expert out of range");
  }

  void fill_kv() {
    const Json& g = meta["gguf_kv"];
    if (!g.is_object()) throw std::runtime_error("basalt: meta.gguf_kv missing");
    for (const auto& [k, v] : g.entries()) {
      kv_order.push_back(k);
      kv[k] = to_gguf_value(v);
    }
  }

  static GgufValue to_gguf_value(const Json& v) {
    if (v.is_bool()) return v.as_bool();
    if (v.is_string()) return v.as_string();
    if (v.is_number()) {
      const double d = v.as_number();
      if (std::isfinite(d) && std::floor(d) == d && std::fabs(d) <= 9.0e15) return (int64_t)d;
      return d;
    }
    if (v.is_array()) {
      const size_t n = v.size();
      if (n == 0) return std::vector<int64_t>{};
      const Json& first = v[0];
      if (first.is_string()) {
        std::vector<std::string> a;
        a.reserve(n);
        for (size_t i = 0; i < n; ++i) a.push_back(v[i].as_string());
        return a;
      }
      bool all_int = true;
      for (size_t i = 0; i < n; ++i) {
        const Json& x = v[i];
        if (!x.is_number()) { all_int = false; break; }
        const double d = x.as_number();
        if (!(std::isfinite(d) && std::floor(d) == d && std::fabs(d) <= 9.0e15)) { all_int = false; break; }
      }
      if (all_int) {
        std::vector<int64_t> a;
        a.reserve(n);
        for (size_t i = 0; i < n; ++i) a.push_back((int64_t)v[i].as_number());
        return a;
      }
      std::vector<double> a;
      a.reserve(n);
      for (size_t i = 0; i < n; ++i) a.push_back(v[i].as_number());
      return a;
    }
    throw std::runtime_error("basalt: gguf_kv value is not a scalar or array");
  }

  void fill_tensors() {
    const Json& ts = meta["tensors"];
    if (!ts.is_object()) throw std::runtime_error("basalt: meta.tensors missing");
    tensors.clear();
    tensor_index.clear();
    tensor_section.clear();
    tensor_offset.clear();
    tensors.reserve(ts.size());
    for (const auto& [name, t] : ts.entries()) {
      GgufTensor gt;
      gt.name = name;
      const uint32_t tid = (uint32_t)t["type_id"].as_int(-1);
      // basalt's type 46 is its MXFP8: 128 values in four 32-value sub-blocks, 4 UE8M0 scales + 128 E4M3 codes (132
      // bytes), unlike inferzero's GGML_MXFP8 (43: 32 values, 1 scale + 32 codes).  Its own type id 46 stays.
      gt.type = tid;
      const Json& sh = t["shape"];
      for (size_t i = 0; i < sh.size(); ++i) gt.dims.push_back((uint64_t)sh[i].as_int(-1));
      gt.nbytes = (uint64_t)t["bytes"].as_int(-1);
      const std::string sec = t.has("section") ? t["section"].as_string() : std::string("gguf");
      const uint64_t off = (uint64_t)t["offset"].as_int(0);
      gt.data = nullptr;  // (the reader reads bytes on demand; no mapping of the 334 GB pack)
      if (!sections.count(sec)) throw std::runtime_error("basalt: tensor " + name + " in missing section " + sec);
      const BasaltSection& s = sections[sec];
      if (off > s.bytes || gt.nbytes > s.bytes - off)
        throw std::runtime_error("basalt: tensor " + name + " past its section");
      tensor_index[name] = tensors.size();
      tensor_section[name] = sec;
      tensor_offset[name] = off;
      tensors.push_back(std::move(gt));
    }
  }

  void fill_geometry() {
    const Json& g = meta["geometry"];
    n_layer = g["block_count"].as_int(0);
    n_expert = g["expert_count"].as_int(0);
    n_embd = g["embedding_length"].as_int(0);
    n_ff = g["expert_feed_forward_length"].as_int(0);
    if (n_layer <= 0 || n_expert <= 0 || n_embd <= 0 || n_ff <= 0)
      throw std::runtime_error("basalt: geometry missing");
  }

  static int parse_int(const std::string& s) {
    try { return std::stoi(s); } catch (...) { throw std::runtime_error("basalt: bad layout integer '" + s + "'"); }
  }
  static uint64_t parse_u64(const std::string& s) {
    try { return std::stoull(s); } catch (...) { throw std::runtime_error("basalt: bad layout integer '" + s + "'"); }
  }

  void parse_layout() {
    const BasaltSection& ls = section("experts.layout");
    std::string text((size_t)ls.bytes, '\0');
    read_at("experts.layout", 0, text.data(), (size_t)ls.bytes);
    layers.assign((size_t)n_layer, BasaltLayerLayout{});
    experts.assign((size_t)n_layer, std::vector<BasaltExpertLayout>((size_t)n_expert));
    std::vector<uint8_t> layer_seen((size_t)n_layer, 0), expert_seen((size_t)n_layer * (size_t)n_expert, 0);
    experts_total = 0;
    int layout_version = 0;
    size_t pos = 0;
    int line_no = 0;
    while (pos < text.size()) {
      size_t eol = text.find('\n', pos);
      if (eol == std::string::npos) eol = text.size();
      std::string line = text.substr(pos, eol - pos);
      pos = eol + 1;
      ++line_no;
      while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) line.pop_back();
      if (line.empty()) continue;
      if (line[0] == '#') {
        if (line_no == 1) {
          const size_t v = line.find("experts v");
          if (v == std::string::npos) throw std::runtime_error("basalt: experts.layout has no version");
          layout_version = parse_int(line.substr(v + 9, 2));
        }
        continue;
      }
      std::vector<std::string> tok;
      size_t p = 0;
      while (p < line.size()) {
        while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
        if (p >= line.size()) break;
        size_t q = p;
        while (q < line.size() && line[q] != ' ' && line[q] != '\t') ++q;
        tok.push_back(line.substr(p, q - p));
        p = q;
      }
      if (tok.empty()) continue;
      if (tok[0] == "e") {
        if (layout_version < 8 || tok.size() < 7) throw std::runtime_error("basalt: bad expert line in experts.layout");
        const int l = parse_int(tok[1]), e = parse_int(tok[2]);
        if (l < 0 || l >= n_layer || e < 0 || e >= n_expert) throw std::runtime_error("basalt: expert line out of range");
        BasaltExpertLayout& x = experts[(size_t)l][(size_t)e];
        x.expert = e;
        x.gu_type = parse_int(tok[3]);
        x.d_type = parse_int(tok[4]);
        x.up_type = parse_int(tok[5]);
        x.bytes = parse_u64(tok[6]);
        if (expert_seen[(size_t)l * (size_t)n_expert + (size_t)e])
          throw std::runtime_error("basalt: duplicate expert line in experts.layout");
        expert_seen[(size_t)l * (size_t)n_expert + (size_t)e] = 1;
      } else {
        if (tok.size() < 5) throw std::runtime_error("basalt: bad layer line in experts.layout");
        const int l = parse_int(tok[0]);
        if (l < 0 || l >= n_layer) throw std::runtime_error("basalt: layer line out of range");
        BasaltLayerLayout& x = layers[(size_t)l];
        x.layer = l;
        x.gu_type = parse_int(tok[1]);
        x.d_type = parse_int(tok[2]);
        x.offset = parse_u64(tok[3]);
        x.slot_bytes = parse_u64(tok[4]);
        x.up_type = tok.size() >= 6 ? parse_int(tok[5]) : x.gu_type;
        layer_seen[(size_t)l] = 1;
      }
    }
    // v8: offsets are cumulative over expert index 0..n_expert-1 (not over the order of the e lines); slot_bytes is
    // the widest blob.  A layer without e lines is uniform: every expert takes slot_bytes at e * slot_bytes.
    uint64_t at = 0;
    for (int l = 0; l < n_layer; ++l) {
      if (!layer_seen[(size_t)l]) throw std::runtime_error("basalt: experts.layout lacks layer " + std::to_string(l));
      BasaltLayerLayout& x = layers[(size_t)l];
      if (x.offset != at) throw std::runtime_error("basalt: experts.layout layer " + std::to_string(l) + " is not contiguous");
      bool any_e = false;
      for (int e = 0; e < n_expert; ++e)
        if (expert_seen[(size_t)l * (size_t)n_expert + (size_t)e]) { any_e = true; break; }
      auto check_blob = [&](int e, int gu, int up, int d, uint64_t bytes) {
        if (!stq::pair_supported(gu) || !stq::pair_supported(up) || !stq::pair_supported(d)) return;
        const stq::ExpertRef f = stq::expert_ref_layout((int)n_embd, (int)n_ff, gu, up, d);
        if (f.total != bytes)
          throw std::runtime_error("basalt: layer " + std::to_string(l) + " expert " + std::to_string(e) + " blob is " +
                                   std::to_string(bytes) + " B, its PAIR1 types make " + std::to_string(f.total));
      };
      if (!any_e) {
        for (int e = 0; e < n_expert; ++e) {
          BasaltExpertLayout& ex = experts[(size_t)l][(size_t)e];
          ex.expert = e;
          ex.gu_type = x.gu_type;
          ex.d_type = x.d_type;
          ex.up_type = x.up_type;
          ex.offset = (uint64_t)e * x.slot_bytes;
          ex.bytes = x.slot_bytes;
          check_blob(e, ex.gu_type, ex.up_type, ex.d_type, ex.bytes);
        }
        at += x.slot_bytes * (uint64_t)n_expert;
      } else {
        uint64_t sum = 0, widest = 0;
        for (int e = 0; e < n_expert; ++e) {
          if (!expert_seen[(size_t)l * (size_t)n_expert + (size_t)e])
            throw std::runtime_error("basalt: experts.layout lacks layer " + std::to_string(l) + " expert " + std::to_string(e));
          BasaltExpertLayout& ex = experts[(size_t)l][(size_t)e];
          ex.offset = sum;
          sum += ex.bytes;
          if (ex.bytes > widest) widest = ex.bytes;
          check_blob(e, ex.gu_type, ex.up_type, ex.d_type, ex.bytes);
        }
        if (widest != x.slot_bytes)
          throw std::runtime_error("basalt: experts.layout layer " + std::to_string(l) + " slot is " +
                                   std::to_string(x.slot_bytes) + " B, its widest expert is " + std::to_string(widest));
        at += sum;
      }
    }
    experts_total = at;
    if (experts_total != section("experts").bytes)
      throw std::runtime_error("basalt: experts.layout sums to " + std::to_string(experts_total) + " bytes, the section has " +
                               std::to_string(section("experts").bytes));
  }
};

// Fills a GgufFile from a .basalt pack whose whole file is mapped at `base` (size bytes): kv from meta.gguf_kv, tensors
// from meta.tensors as views of the mapping (the `gguf` section and the Engram table of the `engram` section; basalt's
// MXFP8 type 46 keeps its id and layout, GGML_MXFP8_BASALT).  Routed experts are not GGUF tensors: src/basalt.h's
// BasaltFile reads them by layer/expert.
inline void basalt_parse_into(GgufFile& f, const uint8_t* base, uint64_t size) {
  BasaltFile b;
  b.open(f.path);
  if (b.file_bytes != size) throw std::runtime_error("basalt: mapped size differs from the header's file_bytes");
  f.kv = b.kv;
  f.kv_order = b.kv_order;
  f.tensors.clear();
  f.tensor_index.clear();
  f.tensors.reserve(b.tensors.size());
  for (const GgufTensor& t : b.tensors) {
    const std::string& sec = b.tensor_section.at(t.name);
    const BasaltSection& s = b.section(sec);
    if (s.part != 0) throw std::runtime_error("basalt: tensor " + t.name + " lives in a later part");
    GgufTensor gt = t;
    gt.data = base + s.offset + b.tensor_offset.at(t.name);
    f.tensor_index[gt.name] = f.tensors.size();
    f.tensors.push_back(std::move(gt));
  }
  f.mark_basalt();
}
