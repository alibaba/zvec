// Copyright 2025-present the zvec project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Encoder/decoder for the collection manifest.
//!
//! Legacy manifests use protobuf wire format. Manifests referencing custom
//! FTS bases wrap that payload in a checksummed, versioned envelope whose
//! leading field-zero byte makes old readers fail closed. This header and its
//! implementation in manifest/manifest_codec.cc are the authoritative
//! definition of that format: the field numbers assigned there and the enum
//! values in manifest_enum.h are part of the persisted format and must never
//! change (only append).
//!
//! Compared with the generated protobuf code this converts directly between
//! zvec's own C++ types and bytes, without an intermediate message object.

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include <zvec/db/index_params.h>
#include <zvec/db/schema.h>
#include <zvec/db/status.h>
#include "db/index/common/meta.h"

namespace zvec {

//! In-memory representation of the manifest file contents.
struct ManifestData {
  uint32_t version{0};
  // Once explicit commit records are in use, keep the old-reader gate even
  // if a later DDL removes the last custom FTS base.
  bool requires_commit_record{false};
  bool writing_protocol{false};
  // A crash after gating the legacy numbered checkpoint but before installing
  // manifest.current leaves this one recoverable kind of gated manifest.
  bool bootstrap_baseline{false};
  bool use_fts_runs{false};
  CollectionSchema::Ptr schema;
  bool prefer_sealed_fts{false};
  bool enable_mmap{false};
  std::vector<SegmentMeta::Ptr> persisted_segment_metas;
  SegmentMeta::Ptr writing_segment_meta;  // null when absent
  uint32_t id_map_path_suffix{0};
  uint32_t delete_snapshot_path_suffix{0};
  uint32_t next_segment_id{0};
};

//! Converts between ManifestData and its on-disk byte representation.
struct ManifestCodec {
  static std::array<uint8_t, 32> SchemaIdentity(const CollectionSchema &schema);
  //! Serializes a manifest. Appends to `out`.
  static Status Encode(const ManifestData &data, std::string *out);

  //! Parses a manifest. Returns an error for malformed input.
  static Status Decode(std::string_view buf, ManifestData *data);

  // Wrap the exact bytes of a committed legacy checkpoint when they fit.
  // Otherwise re-encode the decoded version to omit unknown or redundant
  // protobuf fields. Only the bootstrap path may assign the baseline role.
  static Result<std::string> GateLegacyBaseline(std::string_view bytes,
                                                size_t limit);

  // The helpers below are exposed for unit testing so that each message can
  // be checked against the format independently.

  static void EncodeIndexParams(const IndexParams *params, std::string *out);
  static std::optional<size_t> FtsIndexParamsSize(const FtsIndexParams &params,
                                                  size_t limit);
  static IndexParams::Ptr DecodeIndexParams(std::string_view buf);

  static void EncodeFieldSchema(const FieldSchema &field, std::string *out);
  static FieldSchema::Ptr DecodeFieldSchema(std::string_view buf);

  static void EncodeCollectionSchema(const CollectionSchema &schema,
                                     std::string *out);
  static CollectionSchema::Ptr DecodeCollectionSchema(std::string_view buf);

  static void EncodeBlockMeta(const BlockMeta &meta, std::string *out);
  static BlockMeta::Ptr DecodeBlockMeta(std::string_view buf,
                                        Status *error = nullptr);

  static void EncodeSegmentMeta(const SegmentMeta &meta, std::string *out);
  static SegmentMeta::Ptr DecodeSegmentMeta(std::string_view buf,
                                            Status *error = nullptr);
};

}  // namespace zvec
