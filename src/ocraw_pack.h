/*
 * Copyright (c) 2026 Chonglang Wang
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>

namespace opencorr_pack {

namespace fs = std::filesystem;

inline constexpr char kPackMagic[4] = {'O', 'C', 'R', 'P'};
inline constexpr uint32_t kPackVersion = 1;
inline constexpr uint32_t kPackHeaderBytes = 4096;
inline constexpr uint32_t kPackRecordBytes = 28; // default schema 0: u, v, ux, uy, vx, vy, zncc (7 x float32 LE)
inline constexpr uint32_t kPackRecordBytesUncert44 = 44; // schema 1: + sigma_u, sigma_v, sigma_uy, cov_u_uy (11 x float32 LE)
inline constexpr uint32_t kPackRecordBytesSecond52 = 52; // schema 2: p[0..11], zncc (13 x float32 LE)

enum class PackSchema : uint32_t {
  FirstOrder28 = 0,
  FirstOrderUncert44 = 1,
  SecondOrder52 = 2,
};

inline constexpr uint32_t packSchemaRecordBytes(PackSchema schema) noexcept {
  switch (schema) {
    case PackSchema::FirstOrder28: return kPackRecordBytes;
    case PackSchema::FirstOrderUncert44: return kPackRecordBytesUncert44;
    case PackSchema::SecondOrder52: return kPackRecordBytesSecond52;
  }
  return kPackRecordBytes;
}

inline constexpr const char* packSchemaName(PackSchema schema) noexcept {
  switch (schema) {
    case PackSchema::FirstOrder28: return "first-order-28";
    case PackSchema::FirstOrderUncert44: return "first-order-uncert-44";
    case PackSchema::SecondOrder52: return "second-order-52";
  }
  return "first-order-28";
}

inline constexpr bool packSchemaValid(uint32_t schema, uint32_t record_bytes) noexcept {
  return (schema == 0U && record_bytes == kPackRecordBytes)
      || (schema == 1U && record_bytes == kPackRecordBytesUncert44)
      || (schema == 2U && record_bytes == kPackRecordBytesSecond52);
}
inline constexpr uint32_t kPackGridEntryBytes = 8; // x, y (2 x int32 LE)
inline constexpr const char* kPackFileName = "frames.ocraw";
inline constexpr const char* kPackDefaultFileName = kPackFileName;
inline constexpr const char* kPackFormatName = "opencorr-gpu-raw-pack-v1";
inline constexpr const char* kPackCommitsFileName = "pack_commits.jsonl";

inline uint64_t align4096(uint64_t value) noexcept {
  return (value + 4095ULL) & ~4095ULL;
}

struct GridPoint {
  int32_t x = 0;
  int32_t y = 0;
};
static_assert(sizeof(GridPoint) == kPackGridEntryBytes, "GridPoint must be 8 bytes");

struct PackHeader {
  char magic[4] = {'O', 'C', 'R', 'P'};
  uint32_t version = kPackVersion;
  uint32_t flags = 0; // little-endian
  uint32_t record_bytes = kPackRecordBytes;
  uint32_t frame_count = 0;
  uint32_t poi_count = 0;
  uint32_t header_bytes = kPackHeaderBytes;
  uint32_t schema = 0; // PackSchema: 0=FirstOrder28, 1=FirstOrderUncert44, 2=SecondOrder52
  uint64_t grid_offset = kPackHeaderBytes;
  uint64_t data_offset = kPackHeaderBytes;
  uint64_t frame_stride = 0;
  uint64_t frame_bytes = 0;
  std::array<uint8_t, 16> contract_digest{};
  std::array<uint8_t, 16> grid_digest{};
};

struct PackCommitRecord {
  uint32_t frame_index = 0;
  std::string key;
  uint64_t offset = 0;
  uint64_t bytes = 0;
  uint64_t rows = 0;
  std::string digest; // 32-char lowercase hex XXH3-128
};

struct PackVerifyResult {
  bool ok = false;
  bool header_valid = false;
  bool grid_valid = false;
  PackHeader header{};
  std::set<uint32_t> verified_frames;
  std::map<uint32_t, PackCommitRecord> commits;
  std::vector<uint32_t> missing_frames;
  std::vector<uint32_t> corrupt_frames;
  uint64_t verified_bytes = 0;
  bool torn_tail = false; // the ledger ends in an unfinished record (see loadPackCommits)
  std::string error;
};

// Encodes/decodes the 4096-byte page-aligned header in canonical little-endian byte order.
void encodePackHeader(const PackHeader& hdr, uint8_t out[kPackHeaderBytes]);
bool decodePackHeader(const uint8_t in[kPackHeaderBytes], PackHeader& hdr, std::string& error);

// Builds a header for `frame_count` frames and `poi_count` POIs.
PackHeader makePackHeader(uint32_t frame_count,
                          uint32_t poi_count,
                          const std::string& contract_digest_hex,
                          const std::string& grid_digest_hex,
                          PackSchema schema = PackSchema::FirstOrder28);

// Computes XXH3-128 hex digest over a byte range in an open file descriptor via pread().
std::string digestFdRange(int fd, uint64_t offset, uint64_t length);

// Parses `.opencorr-state/pack_commits.jsonl`. A run killed while it appends a record can
// leave a last line that has no newline and is not JSON. That frame was not committed: the
// line is skipped and `torn_tail` set. Any other line that is not a record is an error.
bool loadPackCommits(const fs::path& commits_path,
                     std::map<uint32_t, PackCommitRecord>& out,
                     bool& torn_tail,
                     std::string& error);

// Makes the next record appended through `fd` start on a line of its own: cuts a torn last
// line off, or ends a last record that lacks only its newline. Returns the bytes cut.
uint64_t closePackCommitsTail(int fd, const fs::path& commits_path);

// The contract digest a header has to carry if it describes `frames` frames: that of the
// run's own contract, cut to its first `frames` targets. Empty if the run has no such list.
using PackContractDigestFn = std::function<std::string(uint32_t frames)>;

// Verifies a `frames.ocraw` container + `pack_commits.jsonl` against the `expected_frames`
// targets of the recorded contract. One rule for a resume and for --verify-only: whatever
// frame count the header gives, its digest must be the one `contract_digest` returns for
// that count. The caller compares `header.frame_count` with `expected_frames`; ledger
// records of frames past `expected_frames` are returned in `commits` and not judged.
PackVerifyResult verifyPackContainer(const fs::path& pack_path,
                                     const fs::path& commits_path,
                                     const PackContractDigestFn& contract_digest,
                                     uint32_t expected_frames,
                                     uint64_t expected_rows_per_frame,
                                     uint32_t expected_schema);

// Makes the header of an existing container describe `frame_count` frames of the contract
// with this digest. Nothing else in the file changes, and nothing at all if it already does.
void setPackHeaderContract(const fs::path& pack_path,
                           uint32_t frame_count,
                           const std::string& contract_digest_hex,
                           bool sync);

// Single-file page-aligned container handle supporting lock-free parallel pwrite() across worker threads.
class PackFileWriter {
public:
  PackFileWriter() = default;
  ~PackFileWriter();
  PackFileWriter(const PackFileWriter&) = delete;
  PackFileWriter& operator=(const PackFileWriter&) = delete;

  // Creates or opens `pack_path` for `frame_count` frames and `grid` coordinates.
  // When `resume_existing` is true and `pack_path` exists, validates header & grid compatibility
  // and gives the file room for `frame_count` frames. The header on disk stays as it is: it
  // describes the recorded contract, and changes with it (setPackHeaderContract), not before.
  void open(const fs::path& pack_path,
            uint32_t frame_count,
            const std::vector<GridPoint>& grid,
            const std::string& contract_digest_hex,
            bool resume_existing,
            PackSchema schema = PackSchema::FirstOrder28);

  // Lock-free parallel write of one frame payload at its fixed page-aligned offset.
  // Safe to call concurrently from multiple worker threads for distinct `frame_index` values.
  uint64_t writeFrame(uint32_t frame_index, const void* data, size_t bytes) const;

  void sync() const;
  void close();

  const PackHeader& header() const noexcept { return header_; }
  uint64_t frameOffset(uint32_t frame_index) const noexcept {
    return header_.data_offset + static_cast<uint64_t>(frame_index) * header_.frame_stride;
  }
  bool isOpen() const noexcept { return fd_ >= 0; }

private:
  int fd_ = -1;
  fs::path path_;
  PackHeader header_{};
};

} // namespace opencorr_pack
