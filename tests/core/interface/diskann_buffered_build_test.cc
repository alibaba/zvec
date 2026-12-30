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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/buffer/vector_page_table.h>
#include <zvec/ailego/hash/crc32c.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/core/interface/index.h>
#include <zvec/core/interface/index_factory.h>
#include <zvec/core/interface/index_param_builders.h>
#if DISKANN_SUPPORTED
#include "algorithm/diskann/diskann_builder.h"
#include "algorithm/diskann/diskann_params.h"

namespace zvec::core {
struct DiskAnnBuilderTestPeer {
  static const DiskAnnBuilderEntity &entity(const DiskAnnBuilder &builder) {
    return builder.entity_;
  }

  static void encode_holder(DiskAnnBuilder &builder, std::string *bytes) {
    auto quantizer = builder.quantizer_;
    if (builder.buffered_build()) {
      // Even on a failed dump only the serialized model should remain live.
      ASSERT_FALSE(quantizer);
      const auto &saved = builder.entity_.pq_quantizer_meta_buffer();
      std::string blob(saved.data(), saved.size());
      ASSERT_EQ(0, DiskAnnUtil::load_quantizer(blob, builder.raw_meta_,
                                               builder.pq_chunk_num_, false,
                                               true, &quantizer));
    }
    ASSERT_TRUE(quantizer);
    auto rows = builder.holder_->create_iterator();
    ASSERT_TRUE(rows);
    const auto chunks = builder.pq_chunk_num_;
    bytes->resize(builder.entity_.doc_cnt() * chunks);
    for (size_t id = 0; id < builder.entity_.doc_cnt(); ++id) {
      ASSERT_TRUE(rows->is_valid());
      const auto *data = rows->data();
      ASSERT_NE(nullptr, data);
      quantizer->quantize_data(
          data, reinterpret_cast<uint8_t *>(bytes->data()) + id * chunks);
      rows->next();
    }
    EXPECT_FALSE(rows->is_valid());
    EXPECT_EQ(0, rows->status());
  }
};
}  // namespace zvec::core

namespace zvec::core_interface {
namespace {

// Inspect the actual bytes retained for retry, including when the backing
// file has no directory entry.
class CodeDumper : public core::IndexDumper {
 public:
  int init(const ailego::Params &) override {
    return 0;
  }
  int cleanup() override {
    return 0;
  }
  int create(const std::string &) override {
    return 0;
  }
  int close() override {
    return 0;
  }
  uint32_t magic() const override {
    return 0;
  }
  int append(const std::string &, size_t size, size_t padding,
             uint32_t crc) override {
    if (bytes.size() != size + padding) return core::IndexError_Mismatch;
    bytes.resize(size);
    EXPECT_EQ(ailego::Crc32c::Hash(bytes.data(), size), crc);
    return 0;
  }
  size_t write(const void *data, size_t size) override {
    bytes.append(static_cast<const char *>(data), size);
    return size;
  }
  std::string bytes;
};

std::string ReadCodes(const core::DiskAnnBuilder &builder) {
  auto dumper = std::make_shared<CodeDumper>();
  const auto &entity = core::DiskAnnBuilderTestPeer::entity(builder);
  EXPECT_EQ(0, entity.dump_pq_data_segment(dumper));
  return std::move(dumper->bytes);
}

class InspectableBufferedDiskAnn : public DiskAnnIndex {
 public:
  int initialize(const BaseIndexParam &param) {
    proxima_index_params_.set(core::PARAM_DISKANN_BUILDER_THREAD_COUNT, 2U);
    return init(param);
  }

  bool buffered_build_requested() const {
    bool value = false;
    return proxima_index_params_.get(core::PARAM_DISKANN_BUILDER_BUFFERED_BUILD,
                                     &value) &&
           value;
  }

  bool has_build_storage_params() const {
    const auto &params = proxima_index_params_;
    return params.has(core::PARAM_DISKANN_BUILDER_BUFFERED_BUILD) ||
           params.has(core::PARAM_DISKANN_BUILDER_BUILD_STORAGE_PATH);
  }

  std::shared_ptr<core::DiskAnnBuilder> builder() const {
    return std::dynamic_pointer_cast<core::DiskAnnBuilder>(builder_);
  }
};

BaseIndexParam::Pointer BuildParam(bool fp16, uint32_t dimension) {
  return DiskAnnIndexParamBuilder()
      .with_dimension(dimension)
      .with_metric_type(MetricType::kL2sq)
      .with_data_type(DataType::DT_FP32)
      .with_quantizer_param(
          QuantizerParam(fp16 ? QuantizerType::kFP16 : QuantizerType::kNone))
      .with_max_degree(16)
      .with_list_size(32)
      .with_pq_chunk_num(4)
      .build();
}

std::vector<float> BuildValues(uint32_t count, uint32_t dimension) {
  std::vector<float> values(static_cast<size_t>(count) * dimension);
  for (uint32_t id = 0; id < count; ++id) {
    for (uint32_t d = 0; d < dimension; ++d) {
      values[static_cast<size_t>(id) * dimension + d] =
          std::sin(static_cast<float>(id * 23 + d * 17 + 1)) +
          0.01f * static_cast<float>(id % 11);
    }
  }
  return values;
}

std::string ReadBytes(const std::filesystem::path &path) {
  std::ifstream file(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(file),
                     std::istreambuf_iterator<char>());
}

class DiskAnnBufferedBuildTest : public ::testing::Test {
 protected:
  static constexpr uint32_t kDocCount = 256;
  const std::filesystem::path directory_{"diskann_buffered_build_test_data"};
  size_t previous_capacity_{0};
  size_t writable_metadata_{0};
  size_t pool_budget_{0};

  void SetUp() override {
    auto &pool = ailego::MemoryLimitPool::get_instance();
    previous_capacity_ = pool.capacity();
    // At Stage the input, vectors and graph may all be writable.
    writable_metadata_ =
        ailego::VecBufferPool::metadata_bytes_for_page_count(4096, true, true);
    pool_budget_ =
        std::max<size_t>(32UL * 1024UL * 1024UL,
                         3 * writable_metadata_ + 16UL * 1024UL * 1024UL);
    ASSERT_EQ(pool.used(), 0u);
    ASSERT_EQ(pool.init(pool_budget_), 0);
    std::error_code error;
    std::filesystem::remove_all(directory_, error);
    ASSERT_FALSE(error);
    ASSERT_TRUE(std::filesystem::create_directory(directory_, error));
    ASSERT_FALSE(error);
  }

  void TearDown() override {
    std::error_code error;
    std::filesystem::remove_all(directory_, error);
    EXPECT_FALSE(error);
    auto &pool = ailego::MemoryLimitPool::get_instance();
    EXPECT_EQ(pool.external_used(), 0u);
    EXPECT_EQ(pool.init(previous_capacity_), 0);
  }

  std::vector<std::filesystem::path> scratch_directories() const {
    std::vector<std::filesystem::path> result;
    for (const auto &entry :
         std::filesystem::recursive_directory_iterator(directory_)) {
      const auto name = entry.path().filename().string();
      if (name.find(".zvec-buffer-build-") == 0 ||
          name.find(".diskann-build-") != std::string::npos) {
        result.push_back(entry.path());
      }
    }
    return result;
  }

  void check_pending_scratch(const core::DiskAnnBuilder &builder,
                             bool merge) const {
    const auto &entity = core::DiskAnnBuilderTestPeer::entity(builder);
    core::DiskAnnBuildIds neighbors(entity.build_allocator());
    ASSERT_EQ(0, entity.read_neighbors(0, &neighbors));
    EXPECT_FALSE(neighbors.empty());
    core::IndexStorage::MemoryBlock row;
    EXPECT_EQ(merge, entity.read_vector(0, row) == 0);
#if defined(_WIN32)
    EXPECT_FALSE(scratch_directories().empty());
#else
    // The builder keeps the open files for retry without leaving names.
    EXPECT_TRUE(scratch_directories().empty());
#endif
  }

  void add_all(const Index::Pointer &index, const std::vector<float> &values,
               uint32_t dimension) {
    for (uint32_t id = 0; id < values.size() / dimension; ++id) {
      ASSERT_EQ(
          index->add(VectorData{DenseVector{
                         values.data() + static_cast<size_t>(id) * dimension}},
                     id),
          0);
    }
  }

  void fetch_all(const Index::Pointer &index, const std::vector<float> &values,
                 uint32_t dimension, bool fp16) {
    const auto count = values.size() / dimension;
    ASSERT_EQ(index->get_doc_count(), count);
    for (uint32_t id = 0; id < count; ++id) {
      SCOPED_TRACE(id);
      VectorDataBuffer result;
      // These core-interface document IDs are dense ordinals. In particular,
      // Flat merge preserves the source ordinal range, including any holes.
      ASSERT_EQ(index->fetch(id, &result), 0);
      const auto &bytes =
          std::get<DenseVectorBuffer>(result.vector_buffer).data;
      ASSERT_EQ(bytes.size(), static_cast<size_t>(dimension) * sizeof(float));
      for (uint32_t d = 0; d < dimension; ++d) {
        float actual = 0;
        std::memcpy(&actual, bytes.data() + d * sizeof(float), sizeof(actual));
        ASSERT_NEAR(actual, values[static_cast<size_t>(id) * dimension + d],
                    fp16 ? 0.002f : 0.00001f);
      }
    }
    VectorDataBuffer missing;
    EXPECT_NE(index->fetch(count, &missing), 0);
  }

  using QueryResult = std::vector<std::pair<uint64_t, float>>;
  void query(const Index::Pointer &index, const std::vector<float> &values,
             uint32_t dimension, uint32_t id, QueryResult *output) {
    auto params = std::make_shared<DiskAnnQueryParam>();
    params->topk = 5;
    params->list_size = 64;
    SearchResult result;
    ASSERT_EQ(
        index->search(VectorData{DenseVector{
                          values.data() + static_cast<size_t>(id) * dimension}},
                      params, &result),
        0);
    ASSERT_EQ(result.doc_list_.size(), 5u);
    EXPECT_EQ(result.doc_list_[0].key(), id);
    output->clear();
    for (const auto &doc : result.doc_list_) {
      output->emplace_back(doc.key(), doc.score());
    }
  }

  void run_lifecycle(bool fp16, bool merge, bool pressure,
                     bool diskann_source = false, bool nested_target = false) {
    uint32_t dimension = pressure ? 768 : 32;
    // Force the non-Flat merge snapshot past its 64 KiB inline limit.
    if (diskann_source) dimension = 128;
    const uint32_t count = pressure ? 1024 : kDocCount;
    const auto values = BuildValues(count, dimension);
    const auto parent =
        nested_target ? directory_ / "first" / "second" : directory_;
    const auto path = (parent / "target.index").string();
    const auto source_path = (directory_ / "source.index").string();
    auto param = BuildParam(fp16, dimension);
    auto inspected = std::make_shared<InspectableBufferedDiskAnn>();
    ASSERT_EQ(inspected->initialize(*param), 0);
    Index::Pointer target = inspected;
    ASSERT_EQ(
        target->open(path, {StorageOptions::StorageType::kBufferPool, true}),
        0);
    ASSERT_TRUE(inspected->buffered_build_requested());

    auto &pool = ailego::MemoryLimitPool::get_instance();
    size_t reservation = 0;
    auto release = ailego::ScopeGuard::Make([&]() {
      if (reservation != 0) pool.release_external(reservation);
    });
    if (pressure) {
      // Account for the writable stores separately from the training tiles
      // and codebook. The remaining budget cannot hold both vector copies.
      constexpr size_t workspace_headroom = 4UL * 1024UL * 1024UL;
      const size_t occupied = std::max(pool.used(), pool.committed());
      const size_t available =
          occupied + 3 * writable_metadata_ + workspace_headroom;
      const size_t resident_vector_bytes =
          static_cast<size_t>(count) * dimension *
          (fp16 ? sizeof(uint16_t) : sizeof(float));
      ASSERT_GT(values.size() * sizeof(float) + resident_vector_bytes,
                workspace_headroom);
      ASSERT_LT(available, pool_budget_);
      const size_t requested = pool_budget_ - available;
      ASSERT_TRUE(pool.try_charge_external(requested));
      reservation = requested;
    }

    Index::Pointer source;
    if (merge) {
      auto flat_param = FlatIndexParamBuilder()
                            .with_dimension(dimension)
                            .with_metric_type(MetricType::kL2sq)
                            .with_data_type(DataType::DT_FP32)
                            .build();
      source = IndexFactory::CreateAndInitIndex(diskann_source ? *param
                                                               : *flat_param);
      ASSERT_NE(source, nullptr);
      ASSERT_EQ(source->open(source_path,
                             {StorageOptions::StorageType::kBufferPool, true}),
                0);
    }
    ASSERT_NO_FATAL_FAILURE(
        add_all(merge ? source : target, values, dimension));
    if (diskann_source) {
      ASSERT_EQ(0, source->train());
    }
    if (nested_target) ASSERT_FALSE(std::filesystem::exists(parent));
    ASSERT_EQ(
        merge ? target->merge({source}, {}, {2, nullptr}) : target->train(), 0);
    if (pressure) {
      EXPECT_LE(pool.used(), pool_budget_);
    }
    EXPECT_TRUE(target->is_trained());
    EXPECT_TRUE(scratch_directories().empty());
    ASSERT_NO_FATAL_FAILURE(fetch_all(target, values, dimension, fp16));
    QueryResult built_result;
    ASSERT_NO_FATAL_FAILURE(
        query(target, values, dimension, 73, &built_result));
    if (source) {
      ASSERT_EQ(source->close(), 0);
      source.reset();
    }
    ASSERT_EQ(target->close(), 0);
    target.reset();
    inspected.reset();
    EXPECT_TRUE(scratch_directories().empty());

    // Reopen exactly the same bytes through both readers: no rebuild may
    // obscure a storage-dependent result difference.
    for (auto mode : {StorageOptions::StorageType::kBufferPool,
                      StorageOptions::StorageType::kMMAP}) {
      auto reopened = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(reopened, nullptr);
      ASSERT_EQ(reopened->open(path, {mode, false, true}), 0);
      ASSERT_NO_FATAL_FAILURE(fetch_all(reopened, values, dimension, fp16));
      QueryResult reopened_result;
      ASSERT_NO_FATAL_FAILURE(
          query(reopened, values, dimension, 73, &reopened_result));
      EXPECT_EQ(reopened_result, built_result);
      ASSERT_EQ(reopened->close(), 0);
    }
    // Both providers can legitimately hold budget while open. Once they are
    // closed, only the reservation that created pressure should remain.
    if (pressure) {
      EXPECT_EQ(pool.external_used(), reservation);
    }
    EXPECT_TRUE(scratch_directories().empty());
    ASSERT_TRUE(std::filesystem::remove(path));
    if (merge) {
      ASSERT_TRUE(std::filesystem::remove(source_path));
    }
  }
};

TEST_F(DiskAnnBufferedBuildTest, EntryPointSurvivesDistanceOverflow) {
  constexpr uint32_t dimension = 16;
  for (bool fp16 : {false, true}) {
    SCOPED_TRACE(fp16);
    auto index = IndexFactory::CreateAndInitIndex(*BuildParam(fp16, dimension));
    ASSERT_NE(nullptr, index);
    const auto path = directory_ / (fp16 ? "fp16.index" : "fp32.index");
    ASSERT_EQ(0, index->open(path.string(),
                             {StorageOptions::StorageType::kBufferPool, true}));
    // The FP32 case forces the fallback even on CPUs that widen FP16.
    const float value = fp16 ? 60000.0f : 1.0e19f;
    std::vector<float> values(2 * dimension, value);
    std::fill_n(values.begin(), dimension, -value);
    ASSERT_NO_FATAL_FAILURE(add_all(index, values, dimension));
    ASSERT_EQ(0, index->train());
    ASSERT_NO_FATAL_FAILURE(fetch_all(index, values, dimension, fp16));
    EXPECT_EQ(0, index->close());
  }
}

TEST_F(DiskAnnBufferedBuildTest, DirectFp16RoundTrip) {
  run_lifecycle(/*fp16=*/true, /*merge=*/false, /*pressure=*/false);
}

TEST_F(DiskAnnBufferedBuildTest, MergeCreatesMissingTargetParents) {
  run_lifecycle(/*fp16=*/false, /*merge=*/true, /*pressure=*/false,
                /*diskann_source=*/false, /*nested_target=*/true);
}

TEST_F(DiskAnnBufferedBuildTest, DirectAndMergedBuildsSurvivePagePressure) {
  ASSERT_NO_FATAL_FAILURE(
      run_lifecycle(/*fp16=*/false, /*merge=*/false, /*pressure=*/true));
  ASSERT_NO_FATAL_FAILURE(
      run_lifecycle(/*fp16=*/true, /*merge=*/true, /*pressure=*/true));
}

TEST_F(DiskAnnBufferedBuildTest, MergedDiskAnnSourcePreservesFp16Vectors) {
  ASSERT_NO_FATAL_FAILURE(run_lifecycle(true, true, false, true));
}

TEST_F(DiskAnnBufferedBuildTest, MergeReportsRssRefusalAndRetries) {
  constexpr uint32_t dimension = 32;
  auto flat = FlatIndexParamBuilder()
                  .with_dimension(dimension)
                  .with_metric_type(MetricType::kL2sq)
                  .with_data_type(DataType::DT_FP32)
                  .build();
  auto source = IndexFactory::CreateAndInitIndex(*flat);
  auto target = IndexFactory::CreateAndInitIndex(*BuildParam(false, dimension));
  ASSERT_NE(source, nullptr);
  ASSERT_NE(target, nullptr);
  using Storage = StorageOptions::StorageType;
  ASSERT_EQ(0, source->open((directory_ / "merge-src.index").string(),
                            {Storage::kBufferPool, true}));
  ASSERT_EQ(0, target->open((directory_ / "merge-dst.index").string(),
                            {Storage::kBufferPool, true}));
  const auto values = BuildValues(kDocCount, dimension);
  ASSERT_NO_FATAL_FAILURE(add_all(source, values, dimension));
  ASSERT_EQ(0, source->flush());

  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous_limit = pool.process_rss_limit();
  auto restore = ailego::ScopeGuard::Make(
      [&] { EXPECT_TRUE(pool.configure_process_rss_limit(previous_limit)); });
  ASSERT_TRUE(pool.configure_process_rss_limit(1));
  EXPECT_EQ(core::IndexError_NoMemory,
            target->merge({source}, {}, {2, nullptr}));
  EXPECT_FALSE(target->is_trained());
  ASSERT_TRUE(pool.configure_process_rss_limit(previous_limit));
  ASSERT_EQ(0, target->merge({source}, {}, {2, nullptr}));
  ASSERT_NO_FATAL_FAILURE(fetch_all(target, values, dimension, false));
  ASSERT_EQ(0, target->close());
  ASSERT_EQ(0, source->close());
}

TEST_F(DiskAnnBufferedBuildTest, PruneLogFailureDiscardsGraphButKeepsInput) {
  struct FaultLogger : ailego::Logger {
    int init(const ailego::Params &) override {
      return 0;
    }
    int cleanup() override {
      return 0;
    }
    void log(int, const char *, int, const char *format, va_list) override {
      auto &pool = ailego::MemoryLimitPool::get_instance();
      if (std::strcmp(format, "Start final cleanup..") == 0) {
        // Prune context setup must succeed without a visit filter. Deny the
        // first allocation for the node's adjacency instead.
        EXPECT_TRUE(pool.configure_process_rss_limit(1));
      } else if (std::strcmp(format, "DiskAnn graph prune node failed") == 0) {
        EXPECT_TRUE(pool.configure_process_rss_limit(previous_limit));
        injected = true;
        throw std::bad_alloc();
      }
    }
    const size_t previous_limit =
        ailego::MemoryLimitPool::get_instance().process_rss_limit();
    bool injected{false};
  };
  constexpr uint32_t dim = 32;
  auto inspected = std::make_shared<InspectableBufferedDiskAnn>();
  ASSERT_EQ(0, inspected->initialize(*BuildParam(false, dim)));
  Index::Pointer index = inspected;
  const auto path = directory_ / "prune-retry.index";
  ASSERT_EQ(0, index->open(path.string(),
                           {StorageOptions::StorageType::kBufferPool, true}));
  const auto values = BuildValues(kDocCount, dim);
  ASSERT_NO_FATAL_FAILURE(add_all(index, values, dim));
  // Windows keeps the input file named until the retry releases it.
  const auto input_scratch = scratch_directories();
  {
    auto fault = std::make_shared<FaultLogger>();
    auto previous = ailego::LoggerBroker::Register(fault);
    int level = ailego::Logger::LEVEL_DEBUG;
    while (level < ailego::Logger::LEVEL_FATAL &&
           !ailego::LoggerBroker::IsLevelEnabled(level))
      ++level;
    auto restore = ailego::ScopeGuard::Make([&] {
      ailego::LoggerBroker::SetLevel(level);
      ailego::LoggerBroker::Register(std::move(previous));
      EXPECT_TRUE(
          ailego::MemoryLimitPool::get_instance().configure_process_rss_limit(
              fault->previous_limit));
    });
    ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_INFO);
    EXPECT_EQ(core::IndexError_NoMemory, index->train());
    EXPECT_TRUE(fault->injected);
  }
  EXPECT_FALSE(std::filesystem::exists(path));
  EXPECT_FALSE(inspected->builder());
  EXPECT_EQ(input_scratch, scratch_directories());
  EXPECT_EQ(kDocCount, index->get_doc_count());
  ASSERT_EQ(0, index->train());
  EXPECT_TRUE(scratch_directories().empty());
  ASSERT_NO_FATAL_FAILURE(fetch_all(index, values, dim, false));
  EXPECT_EQ(0, index->close());
}

TEST_F(DiskAnnBufferedBuildTest, InputAdmissionFailureCanRetry) {
  constexpr uint32_t kDimension = 32;
  auto param = BuildParam(false, kDimension);
  const auto values = BuildValues(kDocCount, kDimension);
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(index, nullptr);
  const auto path = directory_ / "input-retry.index";
  ASSERT_EQ(index->open(path.string(),
                        {StorageOptions::StorageType::kBufferPool, true}),
            0);

  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto limit = pool.process_rss_limit();
  {
    auto restore = ailego::ScopeGuard::Make(
        [&] { EXPECT_TRUE(pool.configure_process_rss_limit(limit)); });
    ASSERT_TRUE(pool.configure_process_rss_limit(1));
    ASSERT_GT(pool.process_rss(), pool.process_rss_limit());
    const auto before = pool.external_used();
    EXPECT_EQ(index->add(VectorData{DenseVector{values.data()}}, 0),
              core::IndexError_NoMemory);
    EXPECT_EQ(index->get_doc_count(), 0u);
    EXPECT_EQ(pool.external_used(), before);
  }

  ASSERT_NO_FATAL_FAILURE(add_all(index, values, kDimension));
  EXPECT_EQ(index->get_doc_count(), kDocCount);
  ASSERT_EQ(index->train(), 0);
  ASSERT_NO_FATAL_FAILURE(fetch_all(index, values, kDimension, false));
  EXPECT_EQ(index->close(), 0);
}

TEST_F(DiskAnnBufferedBuildTest,
       StagedCosineCodesMatchHolderIncludingTailBatch) {
  for (bool fp16 : {false, true}) {
    SCOPED_TRACE(fp16);
    // The stored norm and the row's page padding are not PQ input.
    const auto dim =
        static_cast<uint32_t>(3 * ailego::kVectorPageSize / 4 / (fp16 ? 2 : 4));
    auto param = BuildParam(fp16, dim);
    param->metric_type = MetricType::kCosine;
    auto inspected = std::make_shared<InspectableBufferedDiskAnn>();
    ASSERT_EQ(0, inspected->initialize(*param));
    Index::Pointer target = inspected;
    const auto output = directory_ / (fp16 ? "cosine16" : "cosine32");
    ASSERT_TRUE(std::filesystem::create_directory(output));
    ASSERT_EQ(0,
              target->open(output.string(),
                           {StorageOptions::StorageType::kBufferPool, true}));
    ASSERT_NO_FATAL_FAILURE(add_all(target, BuildValues(65, dim), dim));
    // Force publication to fail so the built codes remain inspectable.
    ASSERT_NE(0, target->train());
    const auto builder = inspected->builder();
    ASSERT_TRUE(builder);
    ASSERT_EQ(65u, builder->stats().built_count());
    std::string reference;
    ASSERT_NO_FATAL_FAILURE(
        core::DiskAnnBuilderTestPeer::encode_holder(*builder, &reference));
    EXPECT_EQ(reference, ReadCodes(*builder));
  }
}

TEST_F(DiskAnnBufferedBuildTest, MmapEncodesFullBatchAndTailInPlace) {
  constexpr size_t dim = 8192;
  constexpr size_t rows = (4UL << 20) / (dim * sizeof(float)) + 1;
  core::IndexMeta meta(core::IndexMeta::DT_FP32, dim);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  auto holder = std::make_shared<core::RandomAccessIndexHolder>(meta);
  const auto values = BuildValues(rows, dim);
  for (size_t i = 0; i < rows; ++i) {
    holder->emplace(i, values.data() + i * dim);
  }
  auto builder = core::IndexFactory::CreateBuilder("DiskAnnBuilder");
  ASSERT_NE(nullptr, builder);
  ailego::Params params;
  params.set(core::PARAM_DISKANN_BUILDER_THREAD_COUNT, 2U);
  params.set(core::PARAM_DISKANN_BUILDER_MAX_PQ_CHUNK_NUM, 4U);
  ASSERT_EQ(0, builder->init(meta, params));
  ASSERT_EQ(0, builder->train(holder));
  ASSERT_EQ(0, builder->build(holder));
  auto *diskann = dynamic_cast<core::DiskAnnBuilder *>(builder.get());
  ASSERT_NE(nullptr, diskann);
  ASSERT_FALSE(diskann->buffered_build());
  std::string reference;
  ASSERT_NO_FATAL_FAILURE(
      core::DiskAnnBuilderTestPeer::encode_holder(*diskann, &reference));
  ASSERT_FALSE(reference.empty());
  for (int dump = 0; dump < 2; ++dump) {
    EXPECT_EQ(reference, ReadCodes(*diskann));
  }
}

TEST_F(DiskAnnBufferedBuildTest, SingleVectorUsesEmptyAdjacency) {
  auto values = BuildValues(1, 16);
  for (auto storage : {StorageOptions::StorageType::kMMAP,
                       StorageOptions::StorageType::kBufferPool}) {
    const auto path =
        directory_ / (storage == StorageOptions::StorageType::kMMAP
                          ? "single-mmap"
                          : "single-bp");
    auto index = IndexFactory::CreateAndInitIndex(*BuildParam(false, 16));
    ASSERT_NE(nullptr, index);
    ASSERT_EQ(0, index->open(path.string(), {storage, true}));
    const VectorData input{DenseVector{values.data()}};
    ASSERT_EQ(0, index->add(input, 42));
    ASSERT_EQ(0, index->train());
    auto query = std::make_shared<DiskAnnQueryParam>();
    query->topk = 1;
    query->list_size = 32;
    SearchResult result;
    ASSERT_EQ(0, index->search(input, query, &result));
    ASSERT_EQ(1u, result.doc_list_.size());
    EXPECT_EQ(42u, result.doc_list_.front().key());
    ASSERT_EQ(0, index->close());
  }
}

TEST_F(DiskAnnBufferedBuildTest, PqDumpFitsOnePageOfScratch) {
  core::DiskAnnBuilderEntity entity;
  ASSERT_EQ(0, entity.enable_buffered_build((directory_ / "pq").string()));
  constexpr size_t rows = 4097, chunks = 256;
  *entity.mutable_doc_cnt() = rows;
  entity.mutable_pq_meta()->chunk_num = chunks;
  std::string codes(rows * chunks, '\0');
  for (size_t i = 0; i < codes.size(); ++i)
    codes[i] = static_cast<char>(i + i / 4096);
  ASSERT_EQ(0, entity.prepare_codes(codes.size()));
  ASSERT_EQ(0, entity.append_codes(codes.data(), codes.size()));

  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t page = ailego::MemoryLimitPool::page_buffer_size();
  // Allow a single mapping and its descriptor, but not a second page.
  ASSERT_GT(pool.available(), page + page / 2);
  const size_t pressure = pool.available() - page - page / 2;
  ASSERT_TRUE(pool.try_charge_external(pressure));
  auto release =
      ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
  auto dumper = std::make_shared<CodeDumper>();
  ASSERT_EQ(0, entity.dump_pq_data_segment(dumper));
  EXPECT_EQ(codes, dumper->bytes);
}

TEST_F(DiskAnnBufferedBuildTest, FailedDumpRetainsScratchAndRetryCleansIt) {
  for (bool fp16 : {false, true}) {
    SCOPED_TRACE(fp16);
    constexpr uint32_t kDimension = 32;
    auto param = BuildParam(fp16, kDimension);
    const auto values = BuildValues(kDocCount, kDimension);
    const auto output = directory_ / "blocked.index";
    ASSERT_TRUE(std::filesystem::create_directory(output));
    const auto marker = output / "do-not-remove";
    std::ofstream(marker) << "unrelated output-directory content";
    auto inspected = std::make_shared<InspectableBufferedDiskAnn>();
    ASSERT_EQ(inspected->initialize(*param), 0);
    Index::Pointer target = inspected;
    ASSERT_EQ(target->open(output.string(),
                           {StorageOptions::StorageType::kBufferPool, true}),
              0);
    ASSERT_NO_FATAL_FAILURE(add_all(target, values, kDimension));
    ASSERT_NE(target->train(), 0);
    EXPECT_FALSE(target->is_trained());
    auto builder = inspected->builder();
    ASSERT_NE(builder, nullptr);
    ASSERT_TRUE(builder->buffered_build());
    EXPECT_EQ(builder->stats().built_count(), kDocCount);
    check_pending_scratch(*builder, false);
    const auto codes = ReadCodes(*builder);
    ASSERT_FALSE(codes.empty());
    std::string reference;
    ASSERT_NO_FATAL_FAILURE(
        core::DiskAnnBuilderTestPeer::encode_holder(*builder, &reference));
    EXPECT_EQ(reference, codes);
    EXPECT_EQ(ReadBytes(marker), "unrelated output-directory content");

    EXPECT_NE(target->train(), 0);
    EXPECT_EQ(inspected->builder(), builder);
    check_pending_scratch(*builder, false);
    EXPECT_EQ(codes, ReadCodes(*builder));
    EXPECT_TRUE(std::filesystem::exists(marker));
    ASSERT_TRUE(std::filesystem::remove(marker));
    ASSERT_TRUE(std::filesystem::remove(output));
    std::weak_ptr<core::DiskAnnBuilder> previous_builder = builder;
    builder.reset();
    ASSERT_EQ(target->train(), 0);
    EXPECT_TRUE(previous_builder.expired());
    EXPECT_TRUE(scratch_directories().empty());
    ASSERT_NO_FATAL_FAILURE(fetch_all(target, values, kDimension, fp16));
    QueryResult result;
    ASSERT_NO_FATAL_FAILURE(query(target, values, kDimension, 73, &result));
    ASSERT_EQ(target->close(), 0);
    target.reset();
    inspected.reset();
    EXPECT_TRUE(scratch_directories().empty());
    ASSERT_TRUE(std::filesystem::remove(output));
  }
}

TEST_F(DiskAnnBufferedBuildTest, MutableMergeDumpRetryUsesBuiltVectors) {
  constexpr uint32_t dimension = 32;
  using Storage = StorageOptions::StorageType;
  const auto values = BuildValues(kDocCount, dimension);
  const auto flat = FlatIndexParamBuilder()
                        .with_dimension(dimension)
                        .with_metric_type(MetricType::kL2sq)
                        .with_data_type(DataType::DT_FP32)
                        .build();
  for (bool fp16 : {false, true}) {
    SCOPED_TRACE(fp16);
    const auto suffix = fp16 ? "fp16" : "fp32";
    const auto source_path = directory_ / (std::string("mutable-") + suffix);
    const auto output = directory_ / (std::string("blocked-") + suffix);
    ASSERT_TRUE(std::filesystem::create_directory(output));
    const auto target_param = BuildParam(fp16, dimension);
    auto source = IndexFactory::CreateAndInitIndex(*flat);
    auto inspected = std::make_shared<InspectableBufferedDiskAnn>();
    Index::Pointer target = inspected;
    ASSERT_NE(source, nullptr);
    ASSERT_EQ(0, inspected->initialize(*target_param));
    ASSERT_EQ(0,
              source->open(source_path.string(), {Storage::kBufferPool, true}));
    ASSERT_EQ(0, target->open(output.string(), {Storage::kBufferPool, true}));
    ASSERT_NO_FATAL_FAILURE(add_all(source, values, dimension));

    ASSERT_NE(0, target->merge({source}, {}, {2, nullptr}));
    EXPECT_TRUE(inspected->buffered_build_requested());
    ASSERT_NE(inspected->builder(), nullptr);
    EXPECT_EQ(kDocCount, inspected->builder()->stats().built_count());
    check_pending_scratch(*inspected->builder(), true);

    const std::vector<float> changed(dimension, 42.0f);
    ASSERT_EQ(0, source->add(VectorData{DenseVector{changed.data()}}, 2));
    ASSERT_EQ(0,
              source->add(VectorData{DenseVector{changed.data()}}, kDocCount));
    EXPECT_EQ(kDocCount + 1u, source->get_doc_count());
    ASSERT_EQ(0, source->close());
    source.reset();

    ASSERT_TRUE(std::filesystem::remove(output));
    ASSERT_EQ(0, target->train());
    EXPECT_FALSE(inspected->has_build_storage_params());
    EXPECT_TRUE(scratch_directories().empty());
    ASSERT_EQ(0, target->close());
    ASSERT_EQ(0, target->open(output.string(), {Storage::kMMAP, false, true}));
    EXPECT_FALSE(inspected->has_build_storage_params());
    ASSERT_EQ(0, target->close());
    ASSERT_EQ(
        0, target->open(output.string(), {Storage::kBufferPool, false, true}));
    ASSERT_NO_FATAL_FAILURE(fetch_all(target, values, dimension, fp16));
    ASSERT_EQ(0, target->close());
  }
}

TEST_F(DiskAnnBufferedBuildTest, AbandonedFailedDumpCleansOwnedScratchOnly) {
  constexpr uint32_t kDimension = 32;
  const auto output = directory_ / "abandoned.index";
  ASSERT_TRUE(std::filesystem::create_directory(output));
  const auto marker = output / "keep";
  std::ofstream(marker) << "keep";
  {
    auto inspected = std::make_shared<InspectableBufferedDiskAnn>();
    ASSERT_EQ(inspected->initialize(*BuildParam(false, kDimension)), 0);
    Index::Pointer target = inspected;
    ASSERT_EQ(target->open(output.string(),
                           {StorageOptions::StorageType::kBufferPool, true}),
              0);
    const auto values = BuildValues(kDocCount, kDimension);
    ASSERT_NO_FATAL_FAILURE(add_all(target, values, kDimension));
    ASSERT_NE(target->train(), 0);
    ASSERT_TRUE(inspected->builder()->buffered_build());
    check_pending_scratch(*inspected->builder(), false);
  }
  EXPECT_TRUE(scratch_directories().empty());
  EXPECT_EQ(ReadBytes(marker), "keep");
}

}  // namespace
}  // namespace zvec::core_interface
#endif  // DISKANN_SUPPORTED
