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

#include <chrono>
#include <cstdlib>
#include <functional>
#include <future>
#include <new>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/vector_page_table.h>
#include "hnsw_params.h"
#include "hnsw_streamer.h"
#include "hnsw_streamer_entity.h"
#include "../streamer_layout_test_helper.h"

namespace {
thread_local bool fail_neighbor_allocations = false;
thread_local size_t fail_neighbor_allocation_size = 0;
}  // namespace

void *operator new(std::size_t size) {
  if (!fail_neighbor_allocations && (!fail_neighbor_allocation_size ||
                                     size != fail_neighbor_allocation_size)) {
    if (void *ptr = std::malloc(size ? size : 1)) return ptr;
  }
  throw std::bad_alloc();
}

void operator delete(void *ptr) noexcept {
  std::free(ptr);
}

void operator delete(void *ptr, std::size_t) noexcept {
  std::free(ptr);
}

namespace zvec::core {
namespace {

// A bulk mmap copy can be observed after its first word is stored. Sample
// the graph at that point instead of relying on a rare thread preemption.
class ObservedNeighborSegment : public LayoutTestSegment {
 public:
  explicit ObservedNeighborSegment(size_t capacity)
      : LayoutTestSegment(capacity) {}

  bool write_batch(const IndexStorage::SegmentData *writes,
                   size_t count) override {
    batch_error_ = batch_failure ? batch_failure() : 0;
    return batch_error_ == 0 && LayoutTestSegment::write_batch(writes, count);
  }

  int write_error() const override {
    return batch_error_ == 0 ? IndexError_WriteData : batch_error_;
  }

  size_t read(size_t offset, IndexStorage::MemoryBlock &block,
              size_t len) override {
    if (read_failure && read_failure(offset)) {
      block.reset();
      return 0;
    }
    return LayoutTestSegment::read(offset, block, len);
  }

  size_t write(size_t offset, const void *data, size_t len) override {
    if (!observe || len <= sizeof(uint32_t)) {
      auto written = LayoutTestSegment::write(offset, data, len);
      if (observe) observe();
      return written;
    }
    const auto head = LayoutTestSegment::write(offset, data, sizeof(uint32_t));
    observe();
    return head + LayoutTestSegment::write(
                      offset + head, static_cast<const char *>(data) + head,
                      len - head);
  }

  size_t data_offset() const override {
    return file_offset;
  }

  std::function<void()> observe;
  std::function<bool(size_t)> read_failure;
  std::function<int()> batch_failure;
  size_t file_offset{0};

 private:
  int batch_error_{0};
};

class ObservedNeighborStorage : public LayoutTestStorage {
 public:
  explicit ObservedNeighborStorage(const char *observed_id = "HnswT4S0")
      : observed_id_(observed_id) {}

  int append(const std::string &id, size_t size) override {
    int ret = LayoutTestStorage::append(id, size);
    if (ret == 0 && id == observed_id_) {
      segment = std::make_shared<ObservedNeighborSegment>(
          segments.at(id)->capacity());
      segments[id] = segment;
    }
    return ret;
  }
  std::shared_ptr<ObservedNeighborSegment> segment;

 private:
  const std::string observed_id_;
};

TEST(HnswNeighborPublication, ReadersNeverSeeUnwrittenUpperNeighborIds) {
  auto storage = std::make_shared<ObservedNeighborStorage>();
  IndexStreamer::Stats stats;
  HnswMmapStreamerEntity entity(stats);
  entity.set_vector_size(sizeof(float));
  entity.set_l0_neighbor_cnt(16);
  entity.set_upper_neighbor_cnt(16);
  entity.set_scaling_factor(16);
  entity.set_ef_construction(100);
  ASSERT_EQ(0, entity.init(10000));
  ASSERT_EQ(0, entity.open(storage, 32 * 1024 * 1024, false));
  float vector = 1.0f;
  for (node_id_t id = 0; id < 3; ++id) {
    ASSERT_EQ(0, entity.add_vector_with_id(id == 0 ? 0 : 1, id, &vector));
  }
  ASSERT_NE(nullptr, storage->segment);
  size_t observations = 0;
  storage->segment->observe = [&]() {
    ++observations;
    auto neighbors = entity.get_neighbors_typed(1, 1);
    // The old empty list and the complete new list are both valid. Node 0
    // has no upper layer and must never be exposed as an upper neighbor.
    ASSERT_LE(neighbors.size(), 1U);
    if (neighbors.size() == 1) EXPECT_EQ(2U, neighbors[0]);
  };
  ASSERT_EQ(0, entity.update_neighbors(1, 1, {{2, 0.0f}}));
  EXPECT_GT(observations, 0U);
  storage->segment->observe = nullptr;
  auto neighbors = entity.get_neighbors_typed(1, 1);
  ASSERT_EQ(1U, neighbors.size());
  EXPECT_EQ(2U, neighbors[0]);
  EXPECT_EQ(0, entity.close());
}

TEST(HnswNeighborPublication, AdmissionFailureFallsBackBeforePublishingCount) {
  auto storage = std::make_shared<ObservedNeighborStorage>();
  IndexStreamer::Stats stats;
  HnswBufferPoolStreamerEntity entity(stats);
  entity.set_vector_size(sizeof(float));
  entity.set_l0_neighbor_cnt(16);
  entity.set_upper_neighbor_cnt(16);
  entity.set_scaling_factor(16);
  entity.set_ef_construction(100);
  ASSERT_EQ(0, entity.init(10000));
  ASSERT_EQ(0, entity.open(storage, 32 * 1024 * 1024, false));
  const float vector = 1.0f;
  for (node_id_t id = 0; id < 3; ++id) {
    ASSERT_EQ(0, entity.add_vector_with_id(1, id, &vector));
  }
  ASSERT_NE(nullptr, storage->segment);
  storage->segment->batch_failure = [] { return IndexError_NoMemory; };
  std::vector<uint32_t> observed_counts;
  storage->segment->observe = [&] {
    const auto neighbors = entity.get_neighbors(1, 0);
    observed_counts.push_back(neighbors.size());
    if (neighbors.size() >= 1) EXPECT_EQ(1U, neighbors[0]);
    if (neighbors.size() >= 2) EXPECT_EQ(2U, neighbors[1]);
  };
  EXPECT_EQ(0, entity.update_neighbors(1, 0, {{1, 0.0f}}));
  entity.add_neighbor(1, 0, 1, 2);
  EXPECT_EQ((std::vector<uint32_t>{0, 1, 1, 2}), observed_counts);
  storage->segment->observe = nullptr;
  EXPECT_EQ(0, entity.close());
}

TEST(HnswNeighborPublication, BufferPoolCrossPageWriteSkipsBatchAdmission) {
  auto storage = std::make_shared<ObservedNeighborStorage>();
  IndexStreamer::Stats stats;
  HnswBufferPoolStreamerEntity entity(stats);
  entity.set_vector_size(sizeof(float));
  entity.set_l0_neighbor_cnt(16);
  entity.set_upper_neighbor_cnt(16);
  entity.set_scaling_factor(16);
  entity.set_ef_construction(100);
  ASSERT_EQ(0, entity.init(10000));
  ASSERT_EQ(0, entity.open(storage, 32 * 1024 * 1024, false));
  float vector = 1.0f;
  ASSERT_EQ(0, entity.add_vector_with_id(1, 0, &vector));
  ASSERT_EQ(0, entity.add_vector_with_id(1, 1, &vector));
  ASSERT_NE(nullptr, storage->segment);
  storage->segment->file_offset = ailego::kVectorPageSize - sizeof(uint32_t);
  storage->segment->batch_failure = [] {
    ADD_FAILURE() << "A cross-page write tried to pin both pages";
    return IndexError_NoMemory;
  };

  ASSERT_EQ(0, entity.update_neighbors(1, 0, {{1, 0.0f}}));
  auto neighbors = entity.get_neighbors(1, 0);
  ASSERT_EQ(1U, neighbors.size());
  EXPECT_EQ(1U, neighbors[0]);
  EXPECT_EQ(0, entity.close());
}

TEST(HnswNeighborPublication, AdjacencyFailureDoesNotRejectPublishedKey) {
  for (int failing_batch : {1, 2}) {
    SCOPED_TRACE(failing_batch);
    auto storage = std::make_shared<ObservedNeighborStorage>("HnswT3S0");
    auto streamer = IndexFactory::CreateStreamer("HnswStreamer");
    ASSERT_NE(nullptr, streamer);
    const auto type = IndexMeta::DataType::DT_FP32;
    constexpr size_t kDimension = 4;
    IndexMeta meta(type, kDimension);
    meta.set_metric("SquaredEuclidean", 0, ailego::Params{});
    ailego::Params params;
    params.set(PARAM_HNSW_STREAMER_FILTER_SAME_KEY, true);
    params.set(PARAM_HNSW_STREAMER_USE_ID_MAP, true);
    ASSERT_EQ(0, streamer->init(meta, params));
    ASSERT_EQ(0, streamer->open(storage));
    auto ctx = streamer->create_context();
    ASSERT_NE(nullptr, ctx);
    IndexQueryMeta qmeta(type, kDimension);
    const float first[kDimension]{1.0f};
    const float second[kDimension]{2.0f};
    ASSERT_EQ(0, streamer->add_impl(0, first, qmeta, ctx));
    ASSERT_NE(nullptr, storage->segment);
    int batches = 0;
    storage->segment->batch_failure = [&] {
      return ++batches == failing_batch ? IndexError_WriteData : 0;
    };
    EXPECT_EQ(0, streamer->add_impl(1, second, qmeta, ctx));
    EXPECT_EQ(2, batches);
    EXPECT_NE(nullptr, streamer->get_vector(1));
    storage->segment->batch_failure = nullptr;
    ctx.reset();
    EXPECT_EQ(0, streamer->close());
  }
}

TEST(HnswNeighborPublication, FailedEdgesAreRepairedBeforeClose) {
  auto storage = std::make_shared<ObservedNeighborStorage>("HnswT3S0");
  auto streamer = IndexFactory::CreateStreamer("HnswStreamer");
  ASSERT_NE(nullptr, streamer);
  const auto type = IndexMeta::DataType::DT_FP32;
  IndexMeta meta(type, 4);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params{});
  ailego::Params params;
  params.set(PARAM_HNSW_STREAMER_BRUTE_FORCE_THRESHOLD, 0u);
  params.set(PARAM_HNSW_STREAMER_USE_ID_MAP, true);
  ASSERT_EQ(0, streamer->init(meta, params));
  ASSERT_EQ(0, streamer->open(storage));
  auto ctx = streamer->create_context();
  ASSERT_NE(nullptr, ctx);
  const IndexQueryMeta qmeta(type, 4);
  const float vectors[][4] = {{1}, {2}, {3}};
  ASSERT_EQ(0, streamer->add_impl(0, vectors[0], qmeta, ctx));
  ASSERT_NE(nullptr, storage->segment);
  storage->segment->batch_failure = [] { return IndexError_WriteData; };
  ASSERT_EQ(0, streamer->add_impl(1, vectors[1], qmeta, ctx));
  ASSERT_EQ(0, streamer->add_impl(2, vectors[2], qmeta, ctx));
  auto check_search = [&] {
    ctx->set_topk(3);
    ASSERT_EQ(0, streamer->search_impl(vectors[2], qmeta, ctx));
    ASSERT_EQ(3u, ctx->result().size());
    EXPECT_EQ(2u, ctx->result()[0].key());
  };
  ASSERT_NO_FATAL_FAILURE(check_search());
  storage->segment->batch_failure = []() -> int { throw std::bad_alloc(); };
  EXPECT_EQ(IndexError_NoMemory, streamer->flush(0));
  storage->segment->batch_failure = [] { return IndexError_WriteData; };
  EXPECT_EQ(IndexError_WriteData, streamer->flush(0));
  EXPECT_EQ(IndexError_WriteData, streamer->close());
  storage->segment->batch_failure = nullptr;
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, streamer->open(storage));
  ctx = streamer->create_context();
  ASSERT_NE(nullptr, ctx);
  ASSERT_NO_FATAL_FAILURE(check_search());
  ASSERT_EQ(0, streamer->close());
}

TEST(HnswNeighborPublication,
     PublishedInsertionResumesAfterRecoveryAllocationFails) {
  auto storage = std::make_shared<ObservedNeighborStorage>("HnswT3S0");
  auto streamer = IndexFactory::CreateStreamer("HnswStreamer");
  IndexMeta meta(IndexMeta::DT_FP32, 4);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params{});
  ailego::Params params;
  params.set(PARAM_HNSW_STREAMER_BRUTE_FORCE_THRESHOLD, 0u);
  ASSERT_EQ(0, streamer->init(meta, params));
  ASSERT_EQ(0, streamer->open(storage));
  auto ctx = streamer->create_context();
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, 4);
  const float vectors[][4] = {{1}, {2}};
  ASSERT_EQ(0, streamer->add_impl(0, vectors[0], qmeta, ctx));
  storage->segment->batch_failure = [] {
    // The forward write failed after publication. Its saved list and the
    // remaining reverse edges must survive even if another slot cannot grow.
    fail_neighbor_allocations = true;
    return IndexError_WriteData;
  };
  int status;
  {
    AILEGO_DEFER([&] { fail_neighbor_allocations = false; });
    status = streamer->add_impl(1, vectors[1], qmeta, ctx);
  }
  ASSERT_EQ(0, status);
  storage->segment->batch_failure = nullptr;
  ctx->set_topk(2);
  ASSERT_EQ(0, streamer->search_impl(vectors[1], qmeta, ctx));
  ASSERT_EQ(2u, ctx->result().size());
  ctx.reset();
  ASSERT_EQ(0, std::async(std::launch::async, [&] {
                 return streamer->flush(1);
               }).get());
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, streamer->open(storage));
  ctx = streamer->create_context();
  ctx->set_topk(2);
  ASSERT_EQ(0, streamer->search_impl(vectors[1], qmeta, ctx));
  ASSERT_EQ(2u, ctx->result().size());
  EXPECT_EQ(1u, ctx->result()[0].key());
  EXPECT_EQ(0, streamer->close());
}

TEST(HnswNeighborPublication, UnreadableReverseListPreservesCommittedEdges) {
  auto storage = std::make_shared<ObservedNeighborStorage>("HnswT3S0");
  auto streamer = IndexFactory::CreateStreamer("HnswStreamer");
  IndexMeta meta(IndexMeta::DT_FP32, 4);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params{});
  ailego::Params params;
  params.set(PARAM_HNSW_STREAMER_BRUTE_FORCE_THRESHOLD, 0u);
  params.set(PARAM_HNSW_STREAMER_NEIGHBOR_PRUNE_MULTIPLIER, 0.03f);
  params.set(PARAM_HNSW_STREAMER_MIN_NEIGHBOR_COUNT, 0u);
  ASSERT_EQ(0, streamer->init(meta, params));
  ASSERT_EQ(0, streamer->open(storage));
  auto ctx = streamer->create_context();
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, 4);
  const float vectors[][4] = {{0}, {10}, {-1}};
  ASSERT_EQ(0, streamer->add_impl(0, vectors[0], qmeta, ctx));
  ASSERT_EQ(0, streamer->add_impl(1, vectors[1], qmeta, ctx));
  constexpr size_t first_list = sizeof(vectors[0]) + sizeof(uint64_t);
  auto first_edges = [&] {
    uint32_t count{};
    storage->segment->fetch(first_list, &count, sizeof(count));
    std::vector<uint32_t> ids(count);
    storage->segment->fetch(first_list + sizeof(count), ids.data(),
                            count * sizeof(uint32_t));
    return ids;
  };
  ASSERT_EQ((std::vector<uint32_t>{1}), first_edges());

  bool forward_written = false, read_failed = false;
  storage->segment->batch_failure = [&] {
    forward_written = true;
    return read_failed ? IndexError_WriteData : 0;
  };
  storage->segment->read_failure = [&](size_t offset) {
    if (forward_written && offset == first_list) read_failed = true;
    return forward_written && offset == first_list;
  };
  ASSERT_EQ(0, streamer->add_impl(2, vectors[2], qmeta, ctx));
  ASSERT_TRUE(read_failed);
  ASSERT_EQ(IndexError_ReadData, streamer->flush(1));
  ASSERT_EQ((std::vector<uint32_t>{1}), first_edges());
  ctx.reset();
  storage->segment->read_failure = nullptr;
  ASSERT_EQ(IndexError_WriteData, streamer->flush(1));
  storage->segment->batch_failure = nullptr;
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, streamer->open(storage));
  EXPECT_EQ((std::vector<uint32_t>{1, 2}), first_edges());
  ctx = streamer->create_context();
  ctx->set_topk(1);
  ASSERT_EQ(0, streamer->search_impl(vectors[1], qmeta, ctx));
  ASSERT_EQ(1u, ctx->result().size());
  EXPECT_EQ(1u, ctx->result()[0].key());
  EXPECT_EQ(0, streamer->close());
}

TEST(HnswNeighborPublication, InsertionHeapAdmissionCanBeRetried) {
  for (bool by_id : {false, true}) {
    SCOPED_TRACE(by_id);
    auto storage = std::make_shared<LayoutTestStorage>();
    auto streamer = IndexFactory::CreateStreamer("HnswStreamer");
    ASSERT_NE(nullptr, streamer);
    IndexMeta meta(IndexMeta::DT_FP32, 4);
    meta.set_metric("SquaredEuclidean", 0, ailego::Params{});
    ailego::Params params;
    constexpr size_t construction = 137;
    params.set(PARAM_HNSW_STREAMER_EFCONSTRUCTION, construction);
    params.set(PARAM_HNSW_STREAMER_USE_ID_MAP, !by_id);
    params.set(PARAM_HNSW_STREAMER_GET_VECTOR_ENABLE, true);
    ASSERT_EQ(0, streamer->init(meta, params));
    ASSERT_EQ(0, streamer->open(storage));
    auto context = streamer->create_context();
    ASSERT_NE(nullptr, context);
    const IndexQueryMeta qmeta(IndexMeta::DT_FP32, 4);
    const float vector[4]{42};
    auto add = [&] {
      return by_id ? streamer->add_with_id_impl(0, vector, qmeta, context)
                   : streamer->add_impl(0, vector, qmeta, context);
    };
    int status = IndexError_Runtime;
    ASSERT_NO_THROW({
      AILEGO_DEFER([&] { fail_neighbor_allocation_size = 0; });
      fail_neighbor_allocation_size =
          construction * sizeof(std::pair<node_id_t, dist_t>);
      status = add();
    });
    ASSERT_EQ(IndexError_NoMemory, status);
    EXPECT_EQ(nullptr, streamer->get_vector(0));
    ASSERT_EQ(0, add());
    EXPECT_NE(nullptr, streamer->get_vector(0));
    EXPECT_EQ(0, streamer->close());
  }
}

class PausedDumper : public IndexDumper {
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
  int append(const std::string &, size_t, size_t, uint32_t) override {
    return 0;
  }
  size_t write(const void *, size_t length) override {
    if (!waiting_) {
      waiting_ = true;
      entered.set_value();
      release.get_future().wait();
    }
    return length;
  }

  std::promise<void> entered, release;

 private:
  bool waiting_{false};
};

TEST(HnswNeighborPublication, DumpRejectsInsertWhileCheckpointIsQueued) {
  using namespace std::chrono_literals;
  auto storage = std::make_shared<LayoutTestStorage>();
  auto streamer = IndexFactory::CreateStreamer("HnswStreamer");
  ASSERT_NE(nullptr, streamer);
  IndexMeta meta(IndexMeta::DT_FP32, 4);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params{});
  ailego::Params params;
  params.set(PARAM_HNSW_STREAMER_USE_ID_MAP, true);
  params.set(PARAM_HNSW_STREAMER_GET_VECTOR_ENABLE, true);
  ASSERT_EQ(0, streamer->init(meta, params));
  ASSERT_EQ(0, streamer->open(storage));
  auto context = streamer->create_context();
  ASSERT_NE(nullptr, context);
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, 4);
  const float vectors[][4] = {{1}, {2}};
  ASSERT_EQ(0, streamer->add_impl(0, vectors[0], qmeta, context));

  auto dumper = std::make_shared<PausedDumper>();
  auto entered = dumper->entered.get_future();
  auto dump =
      std::async(std::launch::async, [&] { return streamer->dump(dumper); });
  if (entered.wait_for(2s) != std::future_status::ready) {
    dumper->release.set_value();
    FAIL() << "dump did not reach its first write";
  }
  std::promise<void> checkpoint_started;
  auto started = checkpoint_started.get_future();
  auto checkpoint = std::async(std::launch::async, [&] {
    checkpoint_started.set_value();
    return streamer->flush(3);
  });
  started.wait();
  EXPECT_EQ(std::future_status::timeout, checkpoint.wait_for(100ms));
  auto insert = std::async(std::launch::async, [&] {
    return streamer->add_impl(1, vectors[1], qmeta, context);
  });
  const auto insert_state = insert.wait_for(2s);
  dumper->release.set_value();
  EXPECT_EQ(std::future_status::ready, insert_state);
  EXPECT_EQ(IndexError_Unsupported, insert.get());
  EXPECT_EQ(0, dump.get());
  EXPECT_EQ(0, checkpoint.get());
  EXPECT_EQ(nullptr, streamer->get_vector(1));
  EXPECT_EQ(0, streamer->close());
}

TEST(HnswNeighborPublication, NullReservationWaitsForCheckpoint) {
  using namespace std::chrono_literals;
  auto storage = std::make_shared<ObservedNeighborStorage>("HnswT1S0");
  auto streamer = IndexFactory::CreateStreamer("HnswStreamer");
  IndexMeta meta(IndexMeta::DT_FP32, 4);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params{});
  ailego::Params params;
  params.set(PARAM_HNSW_STREAMER_USE_ID_MAP, false);
  ASSERT_EQ(0, streamer->init(meta, params));
  ASSERT_EQ(0, streamer->open(storage));
  ASSERT_EQ(0, streamer->reserve_slots(1));
  ASSERT_NE(nullptr, storage->segment);

  std::promise<void> header_write, resume;
  auto paused = header_write.get_future();
  storage->segment->observe = [&] {
    header_write.set_value();
    resume.get_future().wait();
  };
  auto checkpoint =
      std::async(std::launch::async, [&] { return streamer->flush(1); });
  if (paused.wait_for(2s) != std::future_status::ready) {
    resume.set_value();
    FAIL() << "checkpoint did not write the header";
  }
  auto reserve = std::async(std::launch::async,
                            [&] { return streamer->reserve_slots(3); });
  EXPECT_EQ(std::future_status::timeout, reserve.wait_for(100ms));
  resume.set_value();
  EXPECT_EQ(0, checkpoint.get());
  EXPECT_EQ(0, reserve.get());
  storage->segment->observe = nullptr;
  EXPECT_EQ(3u, streamer->create_provider()->slot_count());
  EXPECT_EQ(0u, streamer->vector_count());
  EXPECT_EQ(0, streamer->close());
}

TEST(HnswNeighborPublication, CloseFailureKeepsIndexOpenForRetry) {
  auto storage = std::make_shared<LayoutTestStorage>();
  auto streamer = IndexFactory::CreateStreamer("HnswStreamer");
  ASSERT_NE(nullptr, streamer);
  const auto type = IndexMeta::DataType::DT_FP32;
  IndexMeta meta(type, 4);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params{});
  ailego::Params params;
  params.set(PARAM_HNSW_STREAMER_FILTER_SAME_KEY, true);
  params.set(PARAM_HNSW_STREAMER_USE_ID_MAP, true);
  ASSERT_EQ(0, streamer->init(meta, params));
  ASSERT_EQ(0, streamer->open(storage));
  auto ctx = streamer->create_context();
  ASSERT_NE(nullptr, ctx);
  const IndexQueryMeta qmeta(type, 4);
  const float vector[4]{42.0f};
  ASSERT_EQ(0, streamer->add_impl(0, vector, qmeta, ctx));
  ctx.reset();

  auto header = storage->segments.at("HnswT1S0");
  header->fail_write = true;
  EXPECT_EQ(IndexError_WriteData, streamer->flush(0));
  EXPECT_EQ(IndexError_WriteData, streamer->close());
  header->fail_write = false;
  auto metadata = storage->segments.at("HnswT2S0");
  metadata->fail_write = true;
  EXPECT_EQ(IndexError_WriteData, streamer->close());
  EXPECT_EQ(IndexError_WriteData, streamer->cleanup());
  const auto *data = static_cast<const float *>(streamer->get_vector(0));
  ASSERT_NE(nullptr, data);
  EXPECT_EQ(vector[0], data[0]);

  metadata->fail_write = false;
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, streamer->open(storage));
  data = static_cast<const float *>(streamer->get_vector(0));
  ASSERT_NE(nullptr, data);
  EXPECT_EQ(vector[0], data[0]);
  EXPECT_EQ(0, streamer->close());
}
}  // namespace
}  // namespace zvec::core
