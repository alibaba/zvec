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

#pragma once

#include <map>
#include <string>
#include <gtest/gtest.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/framework/index_helper.h>
#include "utility/document_slot_mapping.h"

namespace zvec::core::test {

// Earlier streamers omitted the key-mode option when using the default.
inline void RemoveStoredStreamerKeyMode(IndexStorage *storage,
                                        const std::string &option) {
  IndexMeta meta;
  ASSERT_EQ(0, IndexHelper::DeserializeFromStorage(storage, &meta));
  auto params = meta.streamer_params();
  ASSERT_TRUE(params.erase(option));
  meta.set_streamer(meta.streamer_name(), meta.streamer_revision(), params);
  ASSERT_EQ(0, IndexHelper::SerializeToStorage(meta, storage));
}

// Copy the real builder output, removing only the key-mode attribute that
// older builders omitted. Retain segment offsets for DiskANN sector reads.
inline void WriteLegacyDocumentSlotsIndex(const std::string &source,
                                          const std::string &destination) {
  auto input = IndexFactory::CreateStorage("MMapFileReadStorage");
  ASSERT_EQ(0, input->open(source, false));
  auto output = IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, output->create(destination));
  std::multimap<size_t, std::string> ordered;
  for (const auto &[name, segment] : input->get_all()) {
    if (name != "IndexVersion") ordered.emplace(segment->data_offset(), name);
  }
  for (const auto &[offset, name] : ordered) {
    auto segment = input->get(name);
    const size_t capacity = segment->capacity();
    ASSERT_EQ(offset, output->size());
    if (name == "IndexMeta") {
      IndexMeta meta;
      ASSERT_EQ(0, IndexHelper::DeserializeFromStorage(input.get(), &meta));
      ASSERT_TRUE(meta.mutable_attributes()->erase(kExternalVectorKeys));
      std::string bytes;
      meta.serialize(&bytes);
      const size_t size = bytes.size();
      ASSERT_LE(size, capacity);
      const auto crc = ailego::Crc32c::Hash(bytes.data(), size, 0);
      bytes.resize(capacity);
      ASSERT_EQ(capacity, output->write(bytes.data(), capacity));
      ASSERT_EQ(0, output->append(name, size, capacity - size, crc));
    } else {
      ASSERT_EQ(capacity, output->write(segment->base_data(), capacity));
      ASSERT_EQ(
          0, output->append(name, segment->data_size(), segment->padding_size(),
                            segment->data_crc()));
    }
  }
  ASSERT_EQ(0, output->close());
}

}  // namespace zvec::core::test
