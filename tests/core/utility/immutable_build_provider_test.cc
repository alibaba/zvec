// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "utility/immutable_build_provider.h"
#include <array>
#include <gtest/gtest.h>

namespace zvec::core {
namespace {

class StableTestProvider : public IndexProvider, public StableVectorHolder {
 public:
  class StableIterator : public Iterator {
   public:
    explicit StableIterator(StableTestProvider *source) : source_(source) {}
    const void *data() const override {
      return source_->data->data() + 2 * position_;
    }
    bool is_valid() const override {
      return position_ < source_->iterator_count;
    }
    int status() const override {
      return source_->read_error;
    }
    uint64_t key() const override {
      if (source_->permuted) return 1 - position_;
      return position_ + (source_->nonpositional ? 100 : 0);
    }
    void next() override {
      ++position_;
    }

   private:
    StableTestProvider *source_;
    size_t position_{0};
  };
  Iterator::Pointer create_iterator() override {
    return std::make_unique<StableIterator>(this);
  }
  size_t count() const override {
    return 2;
  }
  size_t dimension() const override {
    return 2;
  }
  size_t element_size() const override {
    return 2 * sizeof(float);
  }
  IndexMeta::DataType data_type() const override {
    return IndexMeta::DT_FP32;
  }
  const std::string &owner_class() const override {
    static const std::string name = "StableTestProvider";
    return name;
  }
  int retain_stable_data(std::shared_ptr<const void> *lifetime) override {
    if (!supported) return IndexError_NotImplemented;
    *lifetime = data;
    return 0;
  }
  const void *get_vector(uint64_t key) const override {
    return key < 2 ? data->data() + 2 * key : nullptr;
  }
  int get_vector(uint64_t key,
                 IndexStorage::MemoryBlock &block) const override {
    ++reads;
    if (read_error) return read_error;
    if (key >= 2) return IndexError_NoExist;
    block = IndexStorage::MemoryBlock::MakeBorrowedView(data->data() + 2 * key);
    return 0;
  }
  std::shared_ptr<std::array<float, 4>> data =
      std::make_shared<std::array<float, 4>>(
          std::array<float, 4>{{1, 2, 3, 4}});
  mutable size_t reads{0};
  int read_error{0};
  bool supported{true}, nonpositional{false}, permuted{false};
  size_t iterator_count{2};
};

TEST(ImmutableBuildProvider, ReusesStableAddressesAndDelegatesAfterDeactivate) {
  auto source = std::make_shared<StableTestProvider>();
  std::shared_ptr<ImmutableBuildVectorProvider> view;
  ASSERT_EQ(0, ImmutableBuildVectorProvider::TryCreate(source, &view));
  ASSERT_TRUE(view);
  EXPECT_EQ(0U, source->reads);
  const uint64_t keys[] = {1, 0, 1};
  std::vector<IndexStorage::MemoryBlock> blocks;
  ASSERT_EQ(0, view->get_vectors(keys, 3, blocks));
  EXPECT_EQ(source->data->data() + 2, blocks[0].data());
  EXPECT_EQ(source->data->data(), blocks[1].data());
  EXPECT_EQ(blocks[0].data(), blocks[2].data());
  EXPECT_EQ(0U, source->reads);
  blocks.clear();
  view->deactivate();
  ASSERT_EQ(0, view->get_vectors(keys, 3, blocks));
  EXPECT_EQ(3U, source->reads);
}

TEST(ImmutableBuildProvider, UnsupportedSourcesAndMissingKeysUseFallback) {
  auto source = std::make_shared<StableTestProvider>();
  std::shared_ptr<ImmutableBuildVectorProvider> view;
  source->supported = false;
  EXPECT_EQ(IndexError_NotImplemented,
            ImmutableBuildVectorProvider::TryCreate(source, &view));
  EXPECT_FALSE(view);
  EXPECT_EQ(0U, source->reads);
  source->supported = true;
  source->nonpositional = true;
  EXPECT_EQ(IndexError_NotImplemented,
            ImmutableBuildVectorProvider::TryCreate(source, &view));
  EXPECT_FALSE(view);
  source->nonpositional = false;
  source->permuted = true;
  EXPECT_EQ(IndexError_NotImplemented,
            ImmutableBuildVectorProvider::TryCreate(source, &view));
  EXPECT_FALSE(view);
  source->permuted = false;
  source->iterator_count = 1;
  EXPECT_EQ(IndexError_NotImplemented,
            ImmutableBuildVectorProvider::TryCreate(source, &view));
  EXPECT_FALSE(view);
}

TEST(ImmutableBuildProvider, PropagatesReadErrorsAndInvalidBatchKeys) {
  auto source = std::make_shared<StableTestProvider>();
  std::shared_ptr<ImmutableBuildVectorProvider> view;
  source->read_error = IndexError_ReadData;
  EXPECT_EQ(IndexError_ReadData,
            ImmutableBuildVectorProvider::TryCreate(source, &view));
  EXPECT_FALSE(view);
  source->read_error = 0;
  ASSERT_EQ(0, ImmutableBuildVectorProvider::TryCreate(source, &view));
  const uint64_t keys[] = {1, 2};
  std::vector<IndexStorage::MemoryBlock> blocks;
  EXPECT_EQ(IndexError_NoExist, view->get_vectors(keys, 2, blocks));
}

}  // namespace
}  // namespace zvec::core
