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

#include "db/index/common/version_manager.h"
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <memory>
#include <gtest/gtest.h>
#include "db/common/file_helper.h"
#include "db/index/common/meta.h"
#include "zvec/db/schema.h"

namespace zvec {

namespace {

std::vector<uint64_t> ListManifestIds(const std::string &dir) {
  std::vector<uint64_t> ids;
  const std::string prefix = "manifest.";
  for (const auto &entry : std::filesystem::directory_iterator(dir)) {
    if (!entry.is_regular_file()) continue;
    const std::string name = entry.path().filename().string();
    if (name.rfind(prefix, 0) != 0) continue;
    const std::string suffix = name.substr(prefix.size());
    if (suffix.empty() ||
        !std::all_of(suffix.begin(), suffix.end(), [](unsigned char c) {
          return std::isdigit(c) != 0;
        })) {
      continue;
    }
    ids.push_back(std::stoull(suffix));
  }
  std::sort(ids.begin(), ids.end());
  return ids;
}

}  // namespace

class VersionManagerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Create a temporary directory for testing
    test_path_ = "./test_version_manager";
    FileHelper::RemoveDirectory(test_path_);
    ASSERT_TRUE(FileHelper::CreateDirectory(test_path_))
        << ailego::FileHelper::GetLastErrorString();
  }

  void TearDown() override {
    // Clean up temporary files
    FileHelper::RemoveDirectory(test_path_);
  }

  std::string test_path_;
};

// Test basic Version functionality
TEST_F(VersionManagerTest, VersionBasicOperations) {
  Version version;

  // Create a sample schema
  CollectionSchema schema;
  schema.set_name("test_collection");

  version.set_schema(schema);

  // Verify schema is set correctly
  EXPECT_EQ(version.schema().name(), "test_collection");

  // Test segment meta operations
  auto segment_meta = std::make_shared<SegmentMeta>(1);
  segment_meta->set_id(1);

  // Add segment meta
  EXPECT_TRUE(version.add_persisted_segment_meta(segment_meta).ok());

  // Try to add duplicate - should fail
  EXPECT_FALSE(version.add_persisted_segment_meta(segment_meta).ok());

  // Get segment metas
  auto segment_metas = version.persisted_segment_metas();
  EXPECT_EQ(segment_metas.size(), 1);
  EXPECT_EQ(segment_metas[0]->id(), 1);

  // Remove segment meta
  EXPECT_TRUE(version.remove_persisted_segment_meta(1).ok());
  EXPECT_EQ(version.persisted_segment_metas().size(), 0);

  // Try to remove non-existent segment - should fail
  EXPECT_FALSE(version.remove_persisted_segment_meta(1).ok());

  std::cout << version.to_string() << std::endl;
  std::cout << version.to_string_formatted() << std::endl;
}

// Test Version Load/Save operations
TEST_F(VersionManagerTest, VersionLoadSave) {
  std::string manifest_path = test_path_ + "/manifest";

  // Create and populate a version
  Version version;

  CollectionSchema schema;
  schema.set_name("test_collection");

  // A vector field carrying HNSW index parameters.
  auto vector_field = std::make_shared<FieldSchema>();
  vector_field->set_name("vector_field");
  vector_field->set_data_type(DataType::VECTOR_FP32);
  vector_field->set_dimension(128);
  vector_field->set_index_params(
      std::make_shared<HnswIndexParams>(MetricType::IP, 32, 200));
  schema.add_field(vector_field);

  // A scalar field with an inverted index.
  auto scalar_field = std::make_shared<FieldSchema>();
  scalar_field->set_name("title");
  scalar_field->set_data_type(DataType::STRING);
  scalar_field->set_index_params(
      std::make_shared<InvertIndexParams>(true, true));
  schema.add_field(scalar_field);

  version.set_schema(schema);
  version.set_enable_mmap(true);

  // Persisted segment with two blocks and an indexed vector field.
  auto segment_meta = std::make_shared<SegmentMeta>(1);
  segment_meta->set_id(1);
  segment_meta->add_persisted_block(
      BlockMeta(1, BlockType::SCALAR, 0, 99, 100, {"vector_field", "title"}));
  segment_meta->add_persisted_block(
      BlockMeta(2, BlockType::VECTOR_INDEX, 0, 99));
  segment_meta->add_indexed_vector_field("vector_field");
  EXPECT_TRUE(version.add_persisted_segment_meta(segment_meta).ok());

  // Writing segment with an in-flight forward block.
  auto writing_meta = std::make_shared<SegmentMeta>(2);
  writing_meta->set_id(2);
  writing_meta->set_writing_forward_block(
      BlockMeta(10, BlockType::SCALAR, 100, 149, 50, {"vector_field"}));
  version.reset_writing_segment_meta(writing_meta);

  version.set_id_map_path_suffix(100);
  version.set_delete_snapshot_path_suffix(200);
  version.set_next_segment_id(3);

  // Save version
  EXPECT_TRUE(Version::Save(manifest_path, version).ok());

  // Load version
  Version loaded_version;
  EXPECT_TRUE(Version::Load(manifest_path, &loaded_version).ok());

  // Verify loaded version matches original
  EXPECT_EQ(loaded_version.schema().name(), "test_collection");
  EXPECT_TRUE(loaded_version.enable_mmap());
  const auto loaded_fields = loaded_version.schema().fields();
  ASSERT_EQ(loaded_fields.size(), 2u);

  const auto &loaded_vector_field = loaded_fields[0];
  EXPECT_EQ(loaded_vector_field->name(), "vector_field");
  EXPECT_EQ(loaded_vector_field->data_type(), DataType::VECTOR_FP32);
  EXPECT_EQ(loaded_vector_field->dimension(), 128u);
  ASSERT_NE(loaded_vector_field->index_params(), nullptr);
  EXPECT_EQ(*loaded_vector_field->index_params(),
            HnswIndexParams(MetricType::IP, 32, 200));

  const auto &loaded_scalar_field = loaded_fields[1];
  EXPECT_EQ(loaded_scalar_field->name(), "title");
  EXPECT_EQ(loaded_scalar_field->data_type(), DataType::STRING);
  ASSERT_NE(loaded_scalar_field->index_params(), nullptr);
  EXPECT_EQ(*loaded_scalar_field->index_params(),
            InvertIndexParams(true, true));

  ASSERT_EQ(loaded_version.persisted_segment_metas().size(), 1u);
  const auto loaded_segments = loaded_version.persisted_segment_metas();
  ASSERT_EQ(loaded_segments.size(), 1u);
  const auto &loaded_segment = loaded_segments[0];
  EXPECT_EQ(loaded_segment->id(), 1u);
  ASSERT_EQ(loaded_segment->persisted_blocks().size(), 2u);
  EXPECT_EQ(
      loaded_segment->persisted_blocks()[0],
      BlockMeta(1, BlockType::SCALAR, 0, 99, 100, {"vector_field", "title"}));
  EXPECT_EQ(loaded_segment->persisted_blocks()[1],
            BlockMeta(2, BlockType::VECTOR_INDEX, 0, 99));
  EXPECT_TRUE(loaded_segment->vector_indexed("vector_field"));

  ASSERT_NE(loaded_version.writing_segment_meta(), nullptr);
  EXPECT_EQ(loaded_version.writing_segment_meta()->id(), 2u);
  ASSERT_TRUE(
      loaded_version.writing_segment_meta()->has_writing_forward_block());
  EXPECT_EQ(
      loaded_version.writing_segment_meta()->writing_forward_block().value(),
      BlockMeta(10, BlockType::SCALAR, 100, 149, 50, {"vector_field"}));

  EXPECT_EQ(loaded_version.id_map_path_suffix(), 100);
  EXPECT_EQ(loaded_version.delete_snapshot_path_suffix(), 200);
  EXPECT_EQ(loaded_version.next_segment_id(), 3);
}

// Test VersionManager creation and recovery
TEST_F(VersionManagerTest, VersionManagerCreateAndRecover) {
  std::string version_path = test_path_ + "/version";

  std::filesystem::create_directories(version_path);

  // Create initial version
  Version initial_version;
  CollectionSchema schema;
  schema.set_name("initial_collection");
  initial_version.set_schema(schema);

  auto segment_meta = std::make_shared<SegmentMeta>(1);
  segment_meta->set_id(1);
  initial_version.add_persisted_segment_meta(segment_meta);

  // Create VersionManager
  auto create_result = VersionManager::Create(version_path, initial_version);
  ASSERT_TRUE(create_result.has_value());

  auto version_manager = create_result.value();

  // Get current version and verify
  auto current_version = version_manager->get_current_version();
  EXPECT_EQ(current_version.schema().name(), "initial_collection");

  // Modify version
  auto new_segment = std::make_shared<SegmentMeta>(2);
  new_segment->set_id(2);
  EXPECT_TRUE(version_manager->add_persisted_segment_meta(new_segment).ok());

  // Flush changes
  ASSERT_TRUE(version_manager->flush().ok());

  // Recover VersionManager
  auto recover_result = VersionManager::Recovery(version_path);
  ASSERT_TRUE(recover_result.has_value());

  auto recovered_manager = recover_result.value();
  auto recovered_version = recovered_manager->get_current_version();

  // Verify recovered version matches modified version
  EXPECT_EQ(recovered_version.schema().name(), "initial_collection");
  EXPECT_EQ(recovered_version.persisted_segment_metas().size(), 2);
}

// Test VersionManager operations
TEST_F(VersionManagerTest, VersionManagerOperations) {
  std::string version_path = test_path_ + "/version_ops";

  std::filesystem::create_directories(version_path);

  // Create initial version
  Version initial_version;
  CollectionSchema schema;
  schema.set_name("test_collection");
  initial_version.set_schema(schema);

  auto create_result = VersionManager::Create(version_path, initial_version);
  auto version_manager = create_result.value();

  // Test segment meta operations through VersionManager
  auto segment_meta = std::make_shared<SegmentMeta>(1);
  segment_meta->set_id(1);
  EXPECT_TRUE(version_manager->add_persisted_segment_meta(segment_meta).ok());

  // Test reset writing segment meta
  auto writing_segment = std::make_shared<SegmentMeta>(100);
  writing_segment->set_id(100);
  EXPECT_TRUE(
      version_manager->reset_writing_segment_meta(writing_segment).ok());

  // Test suffix setters
  version_manager->set_id_map_path_suffix(50);
  version_manager->set_delete_snapshot_path_suffix(60);
  version_manager->set_next_segment_id(3);

  // Flush and verify
  EXPECT_TRUE(version_manager->flush().ok());

  auto current_version = version_manager->get_current_version();
  EXPECT_EQ(current_version.id_map_path_suffix(), 50);
  EXPECT_EQ(current_version.delete_snapshot_path_suffix(), 60);
  EXPECT_EQ(current_version.next_segment_id(), 3);
  EXPECT_EQ(current_version.writing_segment_meta()->id(), 100);
}

// Test Version equality operator
TEST_F(VersionManagerTest, VersionEquality) {
  Version version1, version2;

  CollectionSchema schema1, schema2;
  schema1.set_name("collection1");
  schema2.set_name("collection1");

  version1.set_schema(schema1);
  version2.set_schema(schema2);

  auto segment_meta1 = std::make_shared<SegmentMeta>(1);
  segment_meta1->set_id(1);
  version1.add_persisted_segment_meta(segment_meta1);

  auto segment_meta2 = std::make_shared<SegmentMeta>(1);
  segment_meta2->set_id(1);
  version2.add_persisted_segment_meta(segment_meta2);

  // Versions should be equal
  EXPECT_TRUE(version1 == version2);

  // Make them different
  auto segment_meta3 = std::make_shared<SegmentMeta>(2);
  segment_meta3->set_id(2);
  version2.add_persisted_segment_meta(segment_meta3);

  // Versions should not be equal now
  EXPECT_FALSE(version1 == version2);
}

// Test error conditions
TEST_F(VersionManagerTest, ErrorConditions) {
  std::string version_path = test_path_ + "/error_test";

  std::filesystem::create_directories(version_path);

  // Create initial version
  Version initial_version;
  CollectionSchema schema;
  schema.set_name("test");
  initial_version.set_schema(schema);

  auto create_result = VersionManager::Create(version_path, initial_version);
  auto version_manager = create_result.value();

  // Test operations with null segment meta
  EXPECT_FALSE(version_manager->add_persisted_segment_meta(nullptr).ok());

  // Test operations with non-existent segment ID
  EXPECT_FALSE(version_manager->remove_persisted_segment_meta(999).ok());
}

// Test that a schema round-trips through a Version object.
TEST_F(VersionManagerTest, SchemaConversion) {
  CollectionSchema internal_schema;
  internal_schema.set_name("test_collection");

  auto field = std::make_shared<FieldSchema>();
  field->set_name("vector_field");
  field->set_data_type(DataType::VECTOR_FP32);
  field->set_dimension(128);
  internal_schema.add_field(field);

  Version version;
  version.set_schema(internal_schema);

  EXPECT_EQ(version.schema().name(), "test_collection");
  ASSERT_EQ(version.schema().fields().size(), 1u);
  EXPECT_EQ(version.schema().fields()[0]->dimension(), 128u);
}

// Test SegmentMeta functionality
TEST_F(VersionManagerTest, SegmentMetaOperations) {
  SegmentMeta segment_meta(10);

  EXPECT_EQ(segment_meta.id(), 10);

  // Test block operations
  BlockMeta block(1, BlockType::SCALAR, 0, 100);
  segment_meta.add_persisted_block(block);

  EXPECT_EQ(segment_meta.persisted_blocks().size(), 1);
  EXPECT_EQ(segment_meta.persisted_blocks()[0].id(), 1);

  // Test indexed vector fields
  EXPECT_FALSE(segment_meta.vector_indexed("field1"));
  segment_meta.add_indexed_vector_field("field1");
  EXPECT_TRUE(segment_meta.vector_indexed("field1"));

  // Test min/max doc id
  EXPECT_EQ(segment_meta.min_doc_id(), 0);
  EXPECT_EQ(segment_meta.max_doc_id(), 100);
}

TEST_F(VersionManagerTest, ManifestRetentionKeepsRecentGenerations) {
  const std::string version_path = test_path_ + "/retention";
  ASSERT_TRUE(std::filesystem::create_directories(version_path));

  Version initial;
  CollectionSchema schema;
  schema.set_name("retention_collection");
  initial.set_schema(schema);
  auto created = VersionManager::Create(version_path, initial);
  ASSERT_TRUE(created.has_value());
  auto vm = created.value();

  for (int i = 1; i <= 5; ++i) {
    auto segment_meta = std::make_shared<SegmentMeta>(i);
    segment_meta->set_id(i);
    ASSERT_TRUE(vm->add_persisted_segment_meta(segment_meta).ok());
    ASSERT_TRUE(vm->flush().ok());
  }

  // Five flushes write manifest.0..manifest.4; keep the newest three.
  const auto ids = ListManifestIds(version_path);
  EXPECT_EQ(ids, (std::vector<uint64_t>{2, 3, 4}));
  for (uint64_t id : ids) {
    Version loaded;
    const auto path =
        FileHelper::MakeFilePath(version_path, FileID::MANIFEST_FILE, id);
    EXPECT_TRUE(Version::Load(path, &loaded).ok()) << path;
    EXPECT_FALSE(FileHelper::FileExists(path + ".tmp")) << path;
    EXPECT_FALSE(FileHelper::FileExists(path + ".pending")) << path;
  }
  auto recovered = VersionManager::Recovery(version_path);
  ASSERT_TRUE(recovered.has_value()) << recovered.error().message();
  EXPECT_EQ(
      recovered.value()->get_current_version().persisted_segment_metas().size(),
      5u);
}

TEST_F(VersionManagerTest, RecoveryFallsBackWhenNewestManifestIsCorrupt) {
  const std::string version_path = test_path_ + "/fallback";
  ASSERT_TRUE(std::filesystem::create_directories(version_path));

  Version initial;
  CollectionSchema schema;
  schema.set_name("fallback_collection");
  initial.set_schema(schema);
  auto created = VersionManager::Create(version_path, initial);
  ASSERT_TRUE(created.has_value());
  auto vm = created.value();
  ASSERT_TRUE(vm->flush().ok());

  auto segment_meta = std::make_shared<SegmentMeta>(7);
  segment_meta->set_id(7);
  ASSERT_TRUE(vm->add_persisted_segment_meta(segment_meta).ok());
  ASSERT_TRUE(vm->flush().ok());

  const auto newest =
      FileHelper::MakeFilePath(version_path, FileID::MANIFEST_FILE, 1);
  {
    std::ofstream truncate(newest, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(truncate.good());
  }
  ASSERT_EQ(std::filesystem::file_size(newest), 0u);

  auto recovered = VersionManager::Recovery(version_path);
  ASSERT_TRUE(recovered.has_value()) << recovered.error().message();
  auto version = recovered.value()->get_current_version();
  EXPECT_EQ(version.schema().name(), "fallback_collection");
  EXPECT_EQ(version.persisted_segment_metas().size(), 0u);

  // The next save must not reuse the corrupt manifest id.
  auto next_meta = std::make_shared<SegmentMeta>(8);
  next_meta->set_id(8);
  ASSERT_TRUE(recovered.value()->add_persisted_segment_meta(next_meta).ok());
  ASSERT_TRUE(recovered.value()->flush().ok());
  const auto ids = ListManifestIds(version_path);
  ASSERT_FALSE(ids.empty());
  EXPECT_EQ(ids.back(), 2u);
}

TEST_F(VersionManagerTest, VersionSaveReplacesDestinationWithoutStaging) {
  const std::string manifest_path = test_path_ + "/manifest.save";

  Version version;
  CollectionSchema schema;
  schema.set_name("save_collection");
  version.set_schema(schema);
  version.set_next_segment_id(1);
  ASSERT_TRUE(Version::Save(manifest_path, version).ok());
  EXPECT_FALSE(FileHelper::FileExists(manifest_path + ".tmp"));
  EXPECT_FALSE(FileHelper::FileExists(manifest_path + ".pending"));

  version.set_next_segment_id(9);
  {
    std::ofstream stale(manifest_path + ".pending",
                        std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(stale.good());
    stale << "stale";
  }
  ASSERT_TRUE(Version::Save(manifest_path, version).ok());
  EXPECT_FALSE(FileHelper::FileExists(manifest_path + ".tmp"));
  EXPECT_FALSE(FileHelper::FileExists(manifest_path + ".pending"));
  Version loaded;
  ASSERT_TRUE(Version::Load(manifest_path, &loaded).ok());
  EXPECT_EQ(loaded.next_segment_id(), 9u);
}

}  // namespace zvec
