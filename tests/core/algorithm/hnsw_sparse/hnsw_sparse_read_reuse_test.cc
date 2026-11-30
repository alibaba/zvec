// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <memory>
#include <gtest/gtest.h>
#include <zvec/core/framework/index_factory.h>
#include "hnsw_sparse_algorithm.h"
#include "hnsw_sparse_builder_entity.h"

namespace zvec::core {
namespace {

class ObservedSparseEntity : public HnswSparseBuilderEntity {
 public:
  using HnswSparseBuilderEntity::get_sparse_data_from_vector;
  using HnswSparseBuilderEntity::get_vector_meta;

  std::pair<const void *, uint32_t> get_sparse_data_from_vector(
      const void *meta) const override {
    ++legacy_reads;
    return HnswSparseBuilderEntity::get_sparse_data_from_vector(meta);
  }

  int get_vector_meta(node_id_t id,
                      IndexStorage::MemoryBlock &block) const override {
    if (fail_meta) return IndexError_ReadData;
    return HnswSparseBuilderEntity::get_vector_meta(id, block);
  }

  int get_sparse_data_from_vector(const void *meta,
                                  IndexStorage::MemoryBlock &block,
                                  int &length) const override {
    ++payload_reads;
    if (fail_payload) return IndexError_ReadData;
    const auto data =
        HnswSparseBuilderEntity::get_sparse_data_from_vector(meta);
    length = data.second;
    // Model independent owned snapshots, so overwriting an output must release
    // its previous owner before another payload is admitted.
    auto owner = std::shared_ptr<void>(const_cast<void *>(data.first),
                                       [this](void *) { --live; });
    ++live;
    maximum_live = std::max(maximum_live, live);
    block = IndexStorage::MemoryBlock::MakeSharedView(
        const_cast<void *>(data.first), owner);
    return 0;
  }

  int update_neighbors(
      level_t level, node_id_t id,
      const std::vector<std::pair<node_id_t, dist_t>> &neighbors) override {
    if (live != 0) ++writes_with_payloads;
    return HnswSparseBuilderEntity::update_neighbors(level, id, neighbors);
  }

  void add_neighbor(level_t level, node_id_t id, uint32_t size,
                    node_id_t neighbor) override {
    if (live != 0) ++writes_with_payloads;
    HnswSparseBuilderEntity::add_neighbor(level, id, size, neighbor);
  }

  mutable size_t legacy_reads{0}, payload_reads{0}, live{0}, maximum_live{0};
  size_t writes_with_payloads{0};
  bool fail_meta{false}, fail_payload{false};
};

class HnswSparseReadReuseTest : public testing::Test {
 protected:
  void SetUp() override {
    metric = IndexFactory::CreateMetric("InnerProductSparse");
    ASSERT_TRUE(metric);
    ASSERT_EQ(0, metric->init(IndexMeta(IndexMeta::MetaType::MT_SPARSE,
                                        IndexMeta::DataType::DT_FP32),
                              ailego::Params()));
    entity = std::make_shared<ObservedSparseEntity>();
    entity->set_vector_size(0);
    entity->set_sparse_meta_size(HnswSparseEntity::kSparseMetaSize);
    entity->set_sparse_unit_size(sizeof(float));
    entity->set_l0_neighbor_cnt(4);
    entity->set_upper_neighbor_cnt(4);
    entity->set_ef_construction(16);
    entity->set_prune_cnt(4);
    entity->set_scaling_factor(5);
    ASSERT_EQ(0, entity->init());
    ASSERT_EQ(0, entity->reserve_space(32, 32 * 4));
    for (node_id_t i = 0; i < 32; ++i) {
      const std::array<uint32_t, 4> indices{{0, 3, 9, 27}};
      const std::array<float, 4> values{
          {1.0f, float(i + 1) / 32, float((i * 7) % 17) / 17, 0.5f}};
      node_id_t id;
      ASSERT_EQ(0, entity->add_vector(0, i, indices.size(), indices.data(),
                                      values.data(), &id));
      ASSERT_EQ(i, id);
    }
  }
  IndexMetric::Pointer metric;
  std::shared_ptr<ObservedSparseEntity> entity;
};

TEST_F(HnswSparseReadReuseTest, QueryDistancesAvoidCompatibilityCopies) {
  HnswSparseDistCalculator dc(entity.get(), metric);
  const auto query =
      entity->HnswSparseBuilderEntity::get_sparse_data_from_vector(
          entity->get_vector_meta(0));
  const auto target =
      entity->HnswSparseBuilderEntity::get_sparse_data_from_vector(
          entity->get_vector_meta(1));
  float expected;
  metric->sparse_distance()(target.first, query.first, &expected);
  dc.reset_query(query.first);
  EXPECT_FLOAT_EQ(expected, dc.dist(node_id_t{1}));
  EXPECT_FLOAT_EQ(expected, dc.dist(entity->get_vector_meta(1)));
  EXPECT_EQ(2U, dc.compare_cnt());
  EXPECT_EQ(2U, entity->payload_reads);
  EXPECT_EQ(0U, entity->legacy_reads);
  EXPECT_EQ(0U, entity->live);
}

TEST_F(HnswSparseReadReuseTest, MetadataFailureStopsBeforePayloadDecode) {
  HnswSparseDistCalculator dc(entity.get(), metric);
  entity->fail_meta = true;
  EXPECT_FLOAT_EQ(0.0f, dc.dist(node_id_t{1}));
  EXPECT_TRUE(dc.error());
  EXPECT_EQ(0U, entity->payload_reads);
  entity->fail_meta = false;
  entity->fail_payload = true;
  dc.clear();
  EXPECT_FLOAT_EQ(0.0f, dc.dist(entity->get_vector_meta(1)));
  EXPECT_TRUE(dc.error());
  EXPECT_EQ(0U, entity->live);
}

TEST_F(HnswSparseReadReuseTest, BuildReleasesPairSnapshotsBeforeGraphWrites) {
  HnswSparseAlgorithm algorithm(*entity);
  ASSERT_EQ(0, algorithm.init());
  HnswSparseContext context(metric, entity);
  context.set_max_scan_num(10000);
  ASSERT_EQ(0, context.init(HnswSparseContext::kSparseBuilderContext));
  for (node_id_t i = 0; i < 32; ++i) {
    const auto query =
        entity->HnswSparseBuilderEntity::get_sparse_data_from_vector(
            entity->get_vector_meta(i));
    context.reset_query(query.first);
    ASSERT_EQ(0, algorithm.add_node(i, 0, &context));
    ASSERT_FALSE(context.error());
    EXPECT_EQ(0U, entity->live);
    EXPECT_LE(entity->maximum_live, 2U);
    const auto neighbors = entity->get_neighbors(0, i);
    EXPECT_LE(neighbors.size(), 4U);
    for (uint32_t j = 0; j < neighbors.size(); ++j) {
      EXPECT_LT(neighbors[j], 32U);
      EXPECT_NE(neighbors[j], i);
    }
  }
  EXPECT_EQ(0U, entity->legacy_reads);
  EXPECT_GT(entity->payload_reads, 32U);
  EXPECT_EQ(0U, entity->writes_with_payloads);
}

}  // namespace
}  // namespace zvec::core
