/*
 * Copyright (c) 2026 Chonglang Wang
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 */

#include "ocraw_pack.h"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iterator>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <unistd.h>

#include "cli_output_integrity.h"
#include "nlohmann/json.hpp"
#define XXH_INLINE_ALL
#include "xxhash/xxhash.h"

namespace opencorr_pack {
namespace {

using Json = nlohmann::json;

void writeLe32(uint8_t* p, uint32_t v) {
  p[0] = static_cast<uint8_t>(v & 0xffU);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xffU);
  p[2] = static_cast<uint8_t>((v >> 16) & 0xffU);
  p[3] = static_cast<uint8_t>((v >> 24) & 0xffU);
}

void writeLe64(uint8_t* p, uint64_t v) {
  for (int i = 0; i < 8; ++i) {
    p[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xffULL);
  }
}

uint32_t readLe32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0])
       | (static_cast<uint32_t>(p[1]) << 8)
       | (static_cast<uint32_t>(p[2]) << 16)
       | (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t readLe64(const uint8_t* p) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) {
    v |= static_cast<uint64_t>(p[i]) << (i * 8);
  }
  return v;
}

bool decodeHex16(const std::string& hex, std::array<uint8_t, 16>& out) {
  out.fill(0);
  if (hex.empty()) return true;
  if (hex.size() != 32) return false;
  auto nibble = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
  };
  for (size_t i = 0; i < 16; ++i) {
    int hi = nibble(hex[i * 2]);
    int lo = nibble(hex[i * 2 + 1]);
    if (hi < 0 || lo < 0) return false;
    out[i] = static_cast<uint8_t>((hi << 4) | lo);
  }
  return true;
}

std::string encodeHex16(const std::array<uint8_t, 16>& bytes) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(32);
  for (uint8_t b : bytes) {
    out.push_back(kHex[b >> 4]);
    out.push_back(kHex[b & 0xfU]);
  }
  return out;
}

std::string xxh128ToHex(XXH128_hash_t value) {
  XXH128_canonical_t canonical;
  XXH128_canonicalFromHash(&canonical, value);
  std::array<uint8_t, 16> bytes{};
  std::memcpy(bytes.data(), canonical.digest, 16);
  return encodeHex16(bytes);
}

void pwriteAll(int fd, const void* buf, size_t len, uint64_t offset, const fs::path& path) {
  const uint8_t* ptr = static_cast<const uint8_t*>(buf);
  size_t done = 0;
  while (done < len) {
    ssize_t written = ::pwrite(fd, ptr + done, len - done, static_cast<off_t>(offset + done));
    if (written < 0) {
      if (errno == EINTR) continue;
      throw std::system_error(errno, std::generic_category(), "pwrite: " + path.string());
    }
    if (written == 0) {
      throw std::runtime_error("short pwrite returned 0: " + path.string());
    }
    done += static_cast<size_t>(written);
  }
}

void preadAll(int fd, void* buf, size_t len, uint64_t offset, const fs::path& path) {
  uint8_t* ptr = static_cast<uint8_t*>(buf);
  size_t done = 0;
  while (done < len) {
    ssize_t got = ::pread(fd, ptr + done, len - done, static_cast<off_t>(offset + done));
    if (got < 0) {
      if (errno == EINTR) continue;
      throw std::system_error(errno, std::generic_category(), "pread: " + path.string());
    }
    if (got == 0) {
      throw std::runtime_error("unexpected EOF reading pack container: " + path.string());
    }
    done += static_cast<size_t>(got);
  }
}

struct ScopedFd {
  int fd = -1;
  ~ScopedFd() {
    if (fd >= 0) ::close(fd);
  }
};

} // namespace

void encodePackHeader(const PackHeader& hdr, uint8_t out[kPackHeaderBytes]) {
  std::memset(out, 0, kPackHeaderBytes);
  std::memcpy(out + 0, hdr.magic, 4);
  writeLe32(out + 4, hdr.version);
  writeLe32(out + 8, hdr.flags);
  writeLe32(out + 12, hdr.record_bytes);
  writeLe32(out + 16, hdr.frame_count);
  writeLe32(out + 20, hdr.poi_count);
  writeLe32(out + 24, hdr.header_bytes);
  writeLe32(out + 28, hdr.schema);
  writeLe64(out + 32, hdr.grid_offset);
  writeLe64(out + 40, hdr.data_offset);
  writeLe64(out + 48, hdr.frame_stride);
  writeLe64(out + 56, hdr.frame_bytes);
  std::memcpy(out + 64, hdr.contract_digest.data(), 16);
  std::memcpy(out + 80, hdr.grid_digest.data(), 16);
}

bool decodePackHeader(const uint8_t in[kPackHeaderBytes], PackHeader& hdr, std::string& error) {
  hdr = PackHeader{};
  std::memcpy(hdr.magic, in + 0, 4);
  if (std::memcmp(hdr.magic, kPackMagic, 4) != 0) {
    error = "invalid ocraw magic (expected OCRP)";
    return false;
  }
  hdr.version = readLe32(in + 4);
  hdr.flags = readLe32(in + 8);
  hdr.record_bytes = readLe32(in + 12);
  hdr.frame_count = readLe32(in + 16);
  hdr.poi_count = readLe32(in + 20);
  hdr.header_bytes = readLe32(in + 24);
  hdr.schema = readLe32(in + 28);
  hdr.grid_offset = readLe64(in + 32);
  hdr.data_offset = readLe64(in + 40);
  hdr.frame_stride = readLe64(in + 48);
  hdr.frame_bytes = readLe64(in + 56);
  std::memcpy(hdr.contract_digest.data(), in + 64, 16);
  std::memcpy(hdr.grid_digest.data(), in + 80, 16);

  if (hdr.version != kPackVersion) {
    error = "unsupported ocraw version: " + std::to_string(hdr.version);
    return false;
  }
  if (hdr.flags != 0) {
    error = "unsupported ocraw flags: " + std::to_string(hdr.flags);
    return false;
  }
  if (!packSchemaValid(hdr.schema, hdr.record_bytes)) {
    error = "unsupported ocraw schema/record_bytes: schema=" + std::to_string(hdr.schema)
            + ", record_bytes=" + std::to_string(hdr.record_bytes);
    return false;
  }
  if (hdr.header_bytes != kPackHeaderBytes || hdr.grid_offset != kPackHeaderBytes) {
    error = "invalid ocraw header/grid offset";
    return false;
  }
  const uint64_t expected_grid_bytes = static_cast<uint64_t>(hdr.poi_count) * kPackGridEntryBytes;
  const uint64_t expected_data_offset = align4096(hdr.grid_offset + expected_grid_bytes);
  const uint64_t expected_frame_bytes = static_cast<uint64_t>(hdr.poi_count) * hdr.record_bytes;
  const uint64_t expected_frame_stride = align4096(expected_frame_bytes);
  if (hdr.data_offset != expected_data_offset
      || hdr.frame_bytes != expected_frame_bytes
      || hdr.frame_stride != expected_frame_stride) {
    error = "inconsistent ocraw layout offsets/strides";
    return false;
  }
  return true;
}

PackHeader makePackHeader(uint32_t frame_count,
                          uint32_t poi_count,
                          const std::string& contract_digest_hex,
                          const std::string& grid_digest_hex,
                          PackSchema schema) {
  PackHeader hdr{};
  hdr.schema = static_cast<uint32_t>(schema);
  hdr.record_bytes = packSchemaRecordBytes(schema);
  hdr.frame_count = frame_count;
  hdr.poi_count = poi_count;
  hdr.grid_offset = kPackHeaderBytes;
  hdr.data_offset = align4096(kPackHeaderBytes + static_cast<uint64_t>(poi_count) * kPackGridEntryBytes);
  hdr.frame_bytes = static_cast<uint64_t>(poi_count) * hdr.record_bytes;
  hdr.frame_stride = align4096(hdr.frame_bytes);
  if (!decodeHex16(contract_digest_hex, hdr.contract_digest)) {
    throw std::invalid_argument("invalid contract digest hex for ocraw header");
  }
  if (!decodeHex16(grid_digest_hex, hdr.grid_digest)) {
    throw std::invalid_argument("invalid grid digest hex for ocraw header");
  }
  return hdr;
}

std::string digestFdRange(int fd, uint64_t offset, uint64_t length) {
  std::unique_ptr<XXH3_state_t, decltype(&XXH3_freeState)> state(XXH3_createState(), &XXH3_freeState);
  if (!state || XXH3_128bits_reset(state.get()) != XXH_OK) {
    throw std::runtime_error("cannot initialize XXH3 state");
  }
  std::vector<uint8_t> buf(256 * 1024);
  uint64_t remaining = length;
  uint64_t pos = offset;
  while (remaining > 0) {
    const size_t chunk = static_cast<size_t>(std::min<uint64_t>(remaining, buf.size()));
    ssize_t got = ::pread(fd, buf.data(), chunk, static_cast<off_t>(pos));
    if (got < 0) {
      if (errno == EINTR) continue;
      throw std::system_error(errno, std::generic_category(), "pread digestFdRange");
    }
    if (got == 0) {
      throw std::runtime_error("unexpected EOF while digesting ocraw range");
    }
    if (XXH3_128bits_update(state.get(), buf.data(), static_cast<size_t>(got)) != XXH_OK) {
      throw std::runtime_error("XXH3 update failed");
    }
    pos += static_cast<uint64_t>(got);
    remaining -= static_cast<uint64_t>(got);
  }
  return xxh128ToHex(XXH3_128bits_digest(state.get()));
}

bool loadPackCommits(const fs::path& commits_path,
                     std::map<uint32_t, PackCommitRecord>& out,
                     bool& torn_tail,
                     std::string& error) {
  out.clear();
  torn_tail = false;
  if (!fs::exists(fs::symlink_status(commits_path))) {
    return true;
  }
  std::ifstream in(commits_path);
  if (!in) {
    error = "cannot open pack commits ledger: " + commits_path.string();
    return false;
  }
  std::string line;
  size_t line_no = 0;
  while (std::getline(in, line)) {
    ++line_no;
    if (line.empty()) continue;
    Json j;
    try {
      j = opencorr_cli_io::parseJson(line, commits_path.string() + ":" + std::to_string(line_no));
    } catch (const std::exception& ex) {
      if (in.eof()) { // getline() found no newline: the last line
        torn_tail = true;
        return true;
      }
      error = std::string("malformed pack commit record: ") + ex.what();
      return false;
    }
    try {
      if (!j.is_object() || j.value("schema_version", 0) != 1) {
        error = "invalid pack commit schema at line " + std::to_string(line_no);
        return false;
      }
      PackCommitRecord rec;
      rec.frame_index = j.at("frame_index").get<uint32_t>();
      rec.key = j.at("key").get<std::string>();
      rec.offset = j.at("offset").get<uint64_t>();
      rec.bytes = j.at("bytes").get<uint64_t>();
      rec.rows = j.at("rows").get<uint64_t>();
      rec.digest = j.at("digest").get<std::string>();
      if (rec.digest.size() != 32) {
        error = "invalid pack commit digest at line " + std::to_string(line_no);
        return false;
      }
      auto it = out.find(rec.frame_index);
      if (it != out.end()) {
        if (it->second.digest != rec.digest || it->second.offset != rec.offset
            || it->second.bytes != rec.bytes || it->second.rows != rec.rows) {
          error = "conflicting duplicate pack commit for frame " + std::to_string(rec.frame_index);
          return false;
        }
      } else {
        out.emplace(rec.frame_index, std::move(rec));
      }
    } catch (const std::exception& ex) {
      error = std::string("malformed pack commit record: ") + ex.what();
      return false;
    }
  }
  return true;
}

uint64_t closePackCommitsTail(int fd, const fs::path& commits_path) {
  std::ifstream in(commits_path, std::ios::binary);
  const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  const size_t start = text.rfind('\n') + 1; // 0 without a newline
  if (start == text.size()) return 0;
  try {
    (void)opencorr_cli_io::parseJson(text.substr(start), commits_path.string());
  } catch (const std::exception&) {
    if (::ftruncate(fd, static_cast<off_t>(start)) != 0)
      throw std::system_error(errno, std::generic_category(), "truncate " + commits_path.string());
    return text.size() - start;
  }
  if (::write(fd, "\n", 1) != 1)
    throw std::system_error(errno, std::generic_category(), "write " + commits_path.string());
  return 0;
}

PackVerifyResult verifyPackContainer(const fs::path& pack_path,
                                     const fs::path& commits_path,
                                     const PackContractDigestFn& contract_digest,
                                     uint32_t expected_frames,
                                     uint64_t expected_rows_per_frame,
                                     uint32_t expected_schema) {
  PackVerifyResult res;
  std::string commit_err;
  if (!loadPackCommits(commits_path, res.commits, res.torn_tail, commit_err)) {
    res.error = commit_err;
    return res;
  }
  if (!fs::exists(fs::symlink_status(pack_path))) {
    for (uint32_t i = 0; i < expected_frames; ++i) res.missing_frames.push_back(i);
    res.error = "pack container missing: " + pack_path.string();
    return res;
  }
  if (!fs::is_regular_file(fs::symlink_status(pack_path))) {
    res.error = "pack container is not a regular file: " + pack_path.string();
    return res;
  }
  const uint64_t file_size = fs::file_size(pack_path);
  if (file_size < kPackHeaderBytes) {
    res.error = "pack container truncated below header size";
    return res;
  }

  ScopedFd sfd;
  sfd.fd = ::open(pack_path.c_str(), O_RDONLY | O_CLOEXEC);
  if (sfd.fd < 0) {
    res.error = "cannot open pack container: " + pack_path.string();
    return res;
  }
  uint8_t raw_hdr[kPackHeaderBytes];
  try {
    preadAll(sfd.fd, raw_hdr, kPackHeaderBytes, 0, pack_path);
  } catch (const std::exception& ex) {
    res.error = ex.what();
    return res;
  }
  if (!decodePackHeader(raw_hdr, res.header, res.error)) {
    return res;
  }
  res.header_valid = true;

  if (encodeHex16(res.header.contract_digest) != contract_digest(res.header.frame_count)) {
    res.error = "pack header contract_digest mismatch: it is not the digest of this run's first "
                + std::to_string(res.header.frame_count) + " target(s)";
    return res;
  }
  if (res.header.schema != expected_schema) {
    res.error = "pack header schema mismatch";
    return res;
  }
  if (expected_rows_per_frame != UINT64_MAX && res.header.poi_count != expected_rows_per_frame) {
    res.error = "pack header poi_count mismatch";
    return res;
  }

  const uint64_t expected_min_size =
      res.header.data_offset + static_cast<uint64_t>(res.header.frame_count) * res.header.frame_stride;
  if (file_size < expected_min_size) {
    res.error = "pack container file size smaller than header declares";
    return res;
  }

  // Verify GridXYTable digest.
  const uint64_t grid_bytes = static_cast<uint64_t>(res.header.poi_count) * kPackGridEntryBytes;
  try {
    const std::string grid_observed = digestFdRange(sfd.fd, res.header.grid_offset, grid_bytes);
    if (grid_observed != encodeHex16(res.header.grid_digest)) {
      res.error = "pack GridXYTable digest mismatch";
      return res;
    }
  } catch (const std::exception& ex) {
    res.error = ex.what();
    return res;
  }
  res.grid_valid = true;

  for (uint32_t i = 0; i < expected_frames; ++i) {
    auto it = res.commits.find(i);
    if (it == res.commits.end()) {
      res.missing_frames.push_back(i);
      continue;
    }
    const auto& rec = it->second;
    const uint64_t expected_off = res.header.data_offset + static_cast<uint64_t>(i) * res.header.frame_stride;
    if (rec.offset != expected_off || rec.bytes != res.header.frame_bytes
        || rec.rows != res.header.poi_count || expected_off + rec.bytes > file_size) {
      res.corrupt_frames.push_back(i);
      continue;
    }
    try {
      const std::string observed = digestFdRange(sfd.fd, rec.offset, rec.bytes);
      if (observed != rec.digest) {
        res.corrupt_frames.push_back(i);
        continue;
      }
    } catch (const std::exception&) {
      res.corrupt_frames.push_back(i);
      continue;
    }
    res.verified_frames.insert(i);
    res.verified_bytes += rec.bytes;
  }

  res.ok = res.header_valid && res.grid_valid && res.corrupt_frames.empty()
           && res.missing_frames.empty();
  return res;
}

void setPackHeaderContract(const fs::path& pack_path,
                           uint32_t frame_count,
                           const std::string& contract_digest_hex,
                           bool sync) {
  ScopedFd sfd;
  sfd.fd = ::open(pack_path.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW);
  if (sfd.fd < 0) {
    throw std::system_error(errno, std::generic_category(), "open pack header: " + pack_path.string());
  }
  uint8_t raw_hdr[kPackHeaderBytes];
  preadAll(sfd.fd, raw_hdr, kPackHeaderBytes, 0, pack_path);
  PackHeader hdr{};
  std::string decode_err;
  if (!decodePackHeader(raw_hdr, hdr, decode_err)) {
    throw std::runtime_error("existing pack header invalid: " + decode_err);
  }
  std::array<uint8_t, 16> digest{};
  if (!decodeHex16(contract_digest_hex, digest)) {
    throw std::invalid_argument("invalid contract digest hex for ocraw header");
  }
  if (hdr.frame_count == frame_count && hdr.contract_digest == digest) return;
  hdr.frame_count = frame_count;
  hdr.contract_digest = digest;
  encodePackHeader(hdr, raw_hdr);
  pwriteAll(sfd.fd, raw_hdr, kPackHeaderBytes, 0, pack_path);
  if (sync && ::fsync(sfd.fd) != 0) {
    throw std::system_error(errno, std::generic_category(), "fsync pack header: " + pack_path.string());
  }
}

PackFileWriter::~PackFileWriter() {
  close();
}

void PackFileWriter::open(const fs::path& pack_path,
                          uint32_t frame_count,
                          const std::vector<GridPoint>& grid,
                          const std::string& contract_digest_hex,
                          bool resume_existing,
                          PackSchema schema) {
  close();
  path_ = pack_path;
  const uint32_t poi_count = static_cast<uint32_t>(grid.size());
  const size_t grid_bytes = grid.size() * kPackGridEntryBytes;
  const std::string grid_digest_hex = opencorr_cli_io::digest(
      reinterpret_cast<const char*>(grid.data()), grid_bytes);
  PackHeader target_hdr = makePackHeader(frame_count, poi_count, contract_digest_hex, grid_digest_hex, schema);
  const uint64_t total_size =
      target_hdr.data_offset + static_cast<uint64_t>(target_hdr.frame_count) * target_hdr.frame_stride;

  const bool exists = fs::exists(fs::symlink_status(pack_path));
  if (resume_existing && exists) {
    if (!fs::is_regular_file(fs::symlink_status(pack_path))) {
      throw std::runtime_error("existing pack container is not a regular file: " + pack_path.string());
    }
    fd_ = ::open(pack_path.c_str(), O_RDWR | O_CLOEXEC);
    if (fd_ < 0) {
      throw std::system_error(errno, std::generic_category(), "open existing pack: " + pack_path.string());
    }
    uint8_t raw_hdr[kPackHeaderBytes];
    preadAll(fd_, raw_hdr, kPackHeaderBytes, 0, pack_path);
    PackHeader existing_hdr{};
    std::string decode_err;
    if (!decodePackHeader(raw_hdr, existing_hdr, decode_err)) {
      close();
      throw std::runtime_error("existing pack header invalid: " + decode_err);
    }
    if (existing_hdr.poi_count != target_hdr.poi_count
        || existing_hdr.schema != target_hdr.schema
        || existing_hdr.record_bytes != target_hdr.record_bytes
        || existing_hdr.grid_digest != target_hdr.grid_digest
        || existing_hdr.data_offset != target_hdr.data_offset
        || existing_hdr.frame_stride != target_hdr.frame_stride
        || existing_hdr.frame_count > target_hdr.frame_count) {
      close();
      throw std::runtime_error("existing pack container layout incompatible with resumed run");
    }
    const int falloc_rc = ::posix_fallocate(fd_, 0, static_cast<off_t>(total_size));
    if (falloc_rc != 0) {
      if (::ftruncate(fd_, static_cast<off_t>(total_size)) != 0) {
        int err = errno;
        close();
        throw std::system_error(err, std::generic_category(), "ftruncate pack: " + pack_path.string());
      }
    }
    header_ = target_hdr;
    return;
  }

  fd_ = ::open(pack_path.c_str(), O_CREAT | O_RDWR | O_TRUNC | O_CLOEXEC, 0666);
  if (fd_ < 0) {
    throw std::system_error(errno, std::generic_category(), "create pack: " + pack_path.string());
  }
  const int falloc_rc = ::posix_fallocate(fd_, 0, static_cast<off_t>(total_size));
  if (falloc_rc != 0) {
    if (::ftruncate(fd_, static_cast<off_t>(total_size)) != 0) {
      int err = errno;
      close();
      throw std::system_error(err, std::generic_category(), "ftruncate new pack: " + pack_path.string());
    }
  }
  uint8_t raw_hdr[kPackHeaderBytes];
  encodePackHeader(target_hdr, raw_hdr);
  pwriteAll(fd_, raw_hdr, kPackHeaderBytes, 0, pack_path);
  if (grid_bytes > 0) {
    pwriteAll(fd_, grid.data(), grid_bytes, target_hdr.grid_offset, pack_path);
  }
  header_ = target_hdr;
}

uint64_t PackFileWriter::writeFrame(uint32_t frame_index, const void* data, size_t bytes) const {
  if (fd_ < 0) {
    throw std::logic_error("PackFileWriter::writeFrame called before open()");
  }
  if (frame_index >= header_.frame_count) {
    throw std::out_of_range("PackFileWriter frame_index out of range");
  }
  if (bytes != header_.frame_bytes) {
    throw std::runtime_error("PackFileWriter frame payload size mismatch");
  }
  const uint64_t offset = frameOffset(frame_index);
  if (bytes > 0) {
    pwriteAll(fd_, data, bytes, offset, path_);
  }
  return offset;
}

void PackFileWriter::sync() const {
  if (fd_ >= 0) {
    while (::fsync(fd_) != 0) {
      if (errno == EINTR) continue;
      throw std::system_error(errno, std::generic_category(), "fsync pack: " + path_.string());
    }
  }
}

void PackFileWriter::close() {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

} // namespace opencorr_pack
