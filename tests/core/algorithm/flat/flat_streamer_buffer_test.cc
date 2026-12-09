#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <functional>
#include <numeric>
#include <string>
#include <utility>
#include <vector>
#include <ailego/utility/math_helper.h>
#include <ailego/utility/memory_helper.h>
#include <gtest/gtest.h>
#include <zvec/core/framework/index_framework.h>
#include <zvec/core/framework/index_streamer.h>
#include "flat/flat_index_format.h"
#include "flat/flat_streamer.h"
#include "flat/flat_utility.h"
#include "tests/test_util.h"
#include "../../../ailego/buffer/pool_payload_budget.h"
#include "../../test_storage_helpers.h"

using namespace zvec::core;
using namespace zvec::ailego;
using namespace std;

#if defined(__GNUC__) || defined(__GNUG__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-result"
#endif

constexpr size_t static dim = 16;

class FlatStreamerTest : public testing::Test {
 protected:
  void SetUp() override;
  void TearDown() override;
  void hybrid_scale(std::vector<float> &dense_value,
                    std::vector<float> &sparse_value, float alpha_scale);

  static std::string dir_;
  static std::shared_ptr<IndexMeta> index_meta_ptr_;
};

std::string FlatStreamerTest::dir_("flat_streamer_buffer_test_dir/");
std::shared_ptr<IndexMeta> FlatStreamerTest::index_meta_ptr_;

void FlatStreamerTest::SetUp() {
  auto &budget = ::zvec::ailego::PoolPayloadBudget::get_instance();
  if (budget.capacity() == 0) {
    budget.init(2 * 1024UL * 1024UL * 1024UL);
  }
  index_meta_ptr_.reset(new (std::nothrow)
                            IndexMeta(IndexMeta::DataType::DT_FP32, dim));
  index_meta_ptr_->set_metric("SquaredEuclidean", 0, Params());

  zvec::test_util::RemoveTestPath(dir_);
}

void FlatStreamerTest::TearDown() {
  zvec::test_util::RemoveTestPath(dir_);
}

TEST_F(FlatStreamerTest, TestLinearSearch) {
  ::zvec::ailego::PoolPayloadBudget::get_instance().init(2 * 1024UL * 1024UL *
                                                         1024UL);
  IndexStreamer::Pointer write_streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_TRUE(write_streamer != nullptr);

  Params params;
  ASSERT_EQ(0, write_streamer->init(*index_meta_ptr_, params));
  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  Params stg_params;
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "Test/LinearSearch", true));
  ASSERT_EQ(0, write_streamer->open(storage));

  auto ctx = write_streamer->create_context();
  ASSERT_TRUE(!!ctx);

  size_t cnt = 10000UL;
  IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
  for (size_t i = 0; i < cnt; i++) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    write_streamer->add_impl(i, vec.data(), qmeta, ctx);
  }
  write_streamer->flush(0UL);
  write_streamer->close();
  write_streamer.reset();
  storage->close();

  IndexStreamer::Pointer read_streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_EQ(0, read_streamer->init(*index_meta_ptr_, params));
  auto read_storage = IndexFactory::CreateStorage("BufferStorage");
  ASSERT_NE(nullptr, read_storage);
  ASSERT_EQ(0, read_storage->init(stg_params));
  ASSERT_EQ(0, read_storage->open(dir_ + "Test/LinearSearch", false));
  ASSERT_EQ(0, read_streamer->open(read_storage));
  size_t topk = 3;
  auto provider = read_streamer->create_provider();
  for (size_t i = 0; i < cnt; i += 1) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result1 = ctx->result();
    ASSERT_EQ(topk, result1.size());
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0, provider->get_vector(result1[0].key(), block));
    const float *data = (float *)block.data();
    for (size_t j = 0; j < dim; ++j) {
      ASSERT_FLOAT_EQ(data[j], i);
    }
    ASSERT_EQ(i, result1[0].key());

    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i + 0.1f;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result2 = ctx->result();
    ASSERT_EQ(topk, result2.size());
    ASSERT_EQ(i, result2[0].key());
    ASSERT_EQ(i == cnt - 1 ? i - 1 : i + 1, result2[1].key());
    ASSERT_EQ(i == 0 ? 2 : (i == cnt - 1 ? i - 2 : i - 1), result2[2].key());
  }

  ctx->set_topk(100U);
  NumericalVector<float> vec(dim);
  for (size_t j = 0; j < dim; ++j) {
    vec[j] = 10.1f;
  }
  ASSERT_EQ(0, read_streamer->search_bf_impl(vec.data(), qmeta, ctx));
  auto &result = ctx->result();
  ASSERT_EQ(100U, result.size());
  ASSERT_EQ(10, result[0].key());
  ASSERT_EQ(11, result[1].key());
  ASSERT_EQ(5, result[10].key());
  ASSERT_EQ(0, result[20].key());
  ASSERT_EQ(30, result[30].key());
  ASSERT_EQ(35, result[35].key());
  ASSERT_EQ(99, result[99].key());

  ElapsedTime elapsed_time;
  for (size_t i = 0; i < cnt; i += 1) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result1 = ctx->result();
    ASSERT_EQ(topk, result1.size());
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0, provider->get_vector(result1[0].key(), block));
    const float *data = (float *)block.data();
    for (size_t j = 0; j < dim; ++j) {
      ASSERT_FLOAT_EQ(data[j], i);
    }
    ASSERT_EQ(i, result1[0].key());

    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i + 0.1f;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result2 = ctx->result();
    ASSERT_EQ(topk, result2.size());
    ASSERT_EQ(i, result2[0].key());
    ASSERT_EQ(i == cnt - 1 ? i - 1 : i + 1, result2[1].key());
    ASSERT_EQ(i == 0 ? 2 : (i == cnt - 1 ? i - 2 : i - 1), result2[2].key());
  }
  cout << "Elapsed time: " << elapsed_time.milli_seconds() << " ms" << endl;

  read_streamer->close();
  read_streamer.reset();
}

TEST_F(FlatStreamerTest, TestLinearSearchBuffer) {
  ::zvec::ailego::PoolPayloadBudget::get_instance().init(2 * 1024UL * 1024UL *
                                                         1024UL);
  IndexStreamer::Pointer write_streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_TRUE(write_streamer != nullptr);

  Params params;
  ASSERT_EQ(0, write_streamer->init(*index_meta_ptr_, params));
  auto storage = IndexFactory::CreateStorage("BufferStorage");
  ASSERT_NE(nullptr, storage);
  Params stg_params;
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "Test/LinearSearchBuffer", true));
  ASSERT_EQ(0, write_streamer->open(storage));

  auto ctx = write_streamer->create_context();
  ASSERT_TRUE(!!ctx);

  size_t cnt = 10000UL;
  IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
  for (size_t i = 0; i < cnt; i++) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    write_streamer->add_impl(i, vec.data(), qmeta, ctx);
  }
  write_streamer->flush(0UL);
  write_streamer->close();
  write_streamer.reset();
  storage->close();

  IndexStreamer::Pointer read_streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_EQ(0, read_streamer->init(*index_meta_ptr_, params));
  auto read_storage = IndexFactory::CreateStorage("BufferStorage");
  ASSERT_NE(nullptr, read_storage);
  ASSERT_EQ(0, read_storage->init(stg_params));
  ASSERT_EQ(0, read_storage->open(dir_ + "Test/LinearSearchBuffer", false));
  ASSERT_EQ(0, read_streamer->open(read_storage));
  size_t topk = 3;
  auto provider = read_streamer->create_provider();
  for (size_t i = 0; i < cnt; i += 1) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result1 = ctx->result();
    ASSERT_EQ(topk, result1.size());
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0, provider->get_vector(result1[0].key(), block));
    const float *data = (float *)block.data();
    for (size_t j = 0; j < dim; ++j) {
      ASSERT_FLOAT_EQ(data[j], i);
    }
    ASSERT_EQ(i, result1[0].key());

    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i + 0.1f;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result2 = ctx->result();
    ASSERT_EQ(topk, result2.size());
    ASSERT_EQ(i, result2[0].key());
    ASSERT_EQ(i == cnt - 1 ? i - 1 : i + 1, result2[1].key());
    ASSERT_EQ(i == 0 ? 2 : (i == cnt - 1 ? i - 2 : i - 1), result2[2].key());
  }

  ctx->set_topk(100U);
  NumericalVector<float> vec(dim);
  for (size_t j = 0; j < dim; ++j) {
    vec[j] = 10.1f;
  }
  ASSERT_EQ(0, read_streamer->search_bf_impl(vec.data(), qmeta, ctx));
  auto &result = ctx->result();
  ASSERT_EQ(100U, result.size());
  ASSERT_EQ(10, result[0].key());
  ASSERT_EQ(11, result[1].key());
  ASSERT_EQ(5, result[10].key());
  ASSERT_EQ(0, result[20].key());
  ASSERT_EQ(30, result[30].key());
  ASSERT_EQ(35, result[35].key());
  ASSERT_EQ(99, result[99].key());

  ElapsedTime elapsed_time;
  for (size_t i = 0; i < cnt; i += 1) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result1 = ctx->result();
    ASSERT_EQ(topk, result1.size());
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0, provider->get_vector(result1[0].key(), block));
    const float *data = (float *)block.data();
    for (size_t j = 0; j < dim; ++j) {
      ASSERT_FLOAT_EQ(data[j], i);
    }
    ASSERT_EQ(i, result1[0].key());

    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i + 0.1f;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result2 = ctx->result();
    ASSERT_EQ(topk, result2.size());
    ASSERT_EQ(i, result2[0].key());
    ASSERT_EQ(i == cnt - 1 ? i - 1 : i + 1, result2[1].key());
    ASSERT_EQ(i == 0 ? 2 : (i == cnt - 1 ? i - 2 : i - 1), result2[2].key());
  }
  cout << "Elapsed time: " << elapsed_time.milli_seconds() << " ms" << endl;

  read_streamer->close();
  read_streamer.reset();
}

TEST_F(FlatStreamerTest, TestLinearSearchBufferMMap) {
  ::zvec::ailego::PoolPayloadBudget::get_instance().init(2 * 1024UL * 1024UL *
                                                         1024UL);
  IndexStreamer::Pointer write_streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_TRUE(write_streamer != nullptr);

  Params params;
  ASSERT_EQ(0, write_streamer->init(*index_meta_ptr_, params));
  auto storage = IndexFactory::CreateStorage("BufferStorage");
  ASSERT_NE(nullptr, storage);
  Params stg_params;
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "Test/LinearSearchBuffer", true));
  ASSERT_EQ(0, write_streamer->open(storage));

  auto ctx = write_streamer->create_context();
  ASSERT_TRUE(!!ctx);

  size_t cnt = 10000UL;
  IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
  for (size_t i = 0; i < cnt; i++) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    write_streamer->add_impl(i, vec.data(), qmeta, ctx);
  }
  write_streamer->flush(0UL);
  write_streamer->close();
  write_streamer.reset();
  storage->close();

  IndexStreamer::Pointer read_streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_EQ(0, read_streamer->init(*index_meta_ptr_, params));
  auto read_storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, read_storage);
  ASSERT_EQ(0, read_storage->init(stg_params));
  ASSERT_EQ(0, read_storage->open(dir_ + "Test/LinearSearchBuffer", false));
  ASSERT_EQ(0, read_streamer->open(read_storage));
  size_t topk = 3;
  auto provider = read_streamer->create_provider();
  for (size_t i = 0; i < cnt; i += 1) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result1 = ctx->result();
    ASSERT_EQ(topk, result1.size());
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0, provider->get_vector(result1[0].key(), block));
    const float *data = (float *)block.data();
    for (size_t j = 0; j < dim; ++j) {
      ASSERT_FLOAT_EQ(data[j], i);
    }
    ASSERT_EQ(i, result1[0].key());

    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i + 0.1f;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result2 = ctx->result();
    ASSERT_EQ(topk, result2.size());
    ASSERT_EQ(i, result2[0].key());
    ASSERT_EQ(i == cnt - 1 ? i - 1 : i + 1, result2[1].key());
    ASSERT_EQ(i == 0 ? 2 : (i == cnt - 1 ? i - 2 : i - 1), result2[2].key());
  }

  ctx->set_topk(100U);
  NumericalVector<float> vec(dim);
  for (size_t j = 0; j < dim; ++j) {
    vec[j] = 10.1f;
  }
  ASSERT_EQ(0, read_streamer->search_bf_impl(vec.data(), qmeta, ctx));
  auto &result = ctx->result();
  ASSERT_EQ(100U, result.size());
  ASSERT_EQ(10, result[0].key());
  ASSERT_EQ(11, result[1].key());
  ASSERT_EQ(5, result[10].key());
  ASSERT_EQ(0, result[20].key());
  ASSERT_EQ(30, result[30].key());
  ASSERT_EQ(35, result[35].key());
  ASSERT_EQ(99, result[99].key());

  ElapsedTime elapsed_time;
  for (size_t i = 0; i < cnt; i += 1) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result1 = ctx->result();
    ASSERT_EQ(topk, result1.size());
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0, provider->get_vector(result1[0].key(), block));
    const float *data = (float *)block.data();
    for (size_t j = 0; j < dim; ++j) {
      ASSERT_FLOAT_EQ(data[j], i);
    }
    ASSERT_EQ(i, result1[0].key());

    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i + 0.1f;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result2 = ctx->result();
    ASSERT_EQ(topk, result2.size());
    ASSERT_EQ(i, result2[0].key());
    ASSERT_EQ(i == cnt - 1 ? i - 1 : i + 1, result2[1].key());
    ASSERT_EQ(i == 0 ? 2 : (i == cnt - 1 ? i - 2 : i - 1), result2[2].key());
  }
  cout << "Elapsed time: " << elapsed_time.milli_seconds() << " ms" << endl;

  read_streamer->close();
  read_streamer.reset();
}


TEST_F(FlatStreamerTest, TestLinearSearchWithLRU) {
  ::zvec::ailego::PoolPayloadBudget::get_instance().init(100 * 1024UL * 1024UL);
#ifdef __ANDROID__
  GTEST_SKIP()
      << "Skipped on Android: requires ~6GB memory/disk (emulator limit)";
#endif
  constexpr size_t static dim = 1600;
  IndexStreamer::Pointer write_streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_TRUE(write_streamer != nullptr);

  Params params;
  IndexMeta meta = IndexMeta(IndexMeta::DataType::DT_FP32, dim);
  meta.set_metric("SquaredEuclidean", 0, Params());
  ASSERT_EQ(0, write_streamer->init(meta, params));
  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  Params stg_params;
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "/Test/LinearSearchWithLRU", true));
  ASSERT_EQ(0, write_streamer->open(storage));

  auto ctx = write_streamer->create_context();
  ASSERT_TRUE(!!ctx);

  size_t cnt = 50000UL;
  IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
  for (size_t i = 0; i < cnt; i++) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    write_streamer->add_impl(i, vec.data(), qmeta, ctx);
  }
  write_streamer->flush(0UL);
  write_streamer->close();
  write_streamer.reset();
  storage->close();


  IndexStreamer::Pointer read_streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_EQ(0, read_streamer->init(meta, params));
  auto read_storage = IndexFactory::CreateStorage("BufferStorage");
  ASSERT_NE(nullptr, read_storage);
  ASSERT_EQ(0, read_storage->init(stg_params));
  ASSERT_EQ(0, read_storage->open(dir_ + "/Test/LinearSearchWithLRU", false));
  ASSERT_EQ(0, read_streamer->open(read_storage));
  size_t topk = 3;
  auto provider = read_streamer->create_provider();
  ElapsedTime elapsed_time;
  for (size_t i = 0; i < 10; i += 1) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result1 = ctx->result();
    ASSERT_EQ(topk, result1.size());
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0, provider->get_vector(result1[0].key(), block));
    const float *data = (float *)block.data();
    for (size_t j = 0; j < dim; ++j) {
      ASSERT_EQ(data[j], i);
    }
    ASSERT_EQ(i, result1[0].key());

    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i + 0.1f;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result2 = ctx->result();
    ASSERT_EQ(topk, result2.size());
    ASSERT_EQ(i, result2[0].key());
    ASSERT_EQ(i == cnt - 1 ? i - 1 : i + 1, result2[1].key());
    ASSERT_EQ(i == 0 ? 2 : (i == cnt - 1 ? i - 2 : i - 1), result2[2].key());
  }
  cout << "Elapsed time: " << elapsed_time.milli_seconds() << " ms" << endl;

  read_streamer->close();
  read_streamer.reset();
}

TEST_F(FlatStreamerTest, TestLinearSearchMMap) {
  IndexStreamer::Pointer write_streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_TRUE(write_streamer != nullptr);

  Params params;
  ASSERT_EQ(0, write_streamer->init(*index_meta_ptr_, params));
  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  Params stg_params;
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "Test/LinearSearchMMap", true));
  ASSERT_EQ(0, write_streamer->open(storage));

  auto ctx = write_streamer->create_context();
  ASSERT_TRUE(!!ctx);

  size_t cnt = 10000UL;
  IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
  for (size_t i = 0; i < cnt; i++) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    write_streamer->add_impl(i, vec.data(), qmeta, ctx);
  }
  write_streamer->flush(0UL);
  write_streamer->close();
  write_streamer.reset();
  storage->close();

  IndexStreamer::Pointer read_streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_EQ(0, read_streamer->init(*index_meta_ptr_, params));
  auto read_storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, read_storage);
  ASSERT_EQ(0, read_storage->init(stg_params));
  ASSERT_EQ(0, read_storage->open(dir_ + "Test/LinearSearchMMap", false));
  ASSERT_EQ(0, read_streamer->open(read_storage));
  size_t topk = 3;
  auto provider = read_streamer->create_provider();
  for (size_t i = 0; i < cnt; i += 1) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result1 = ctx->result();
    ASSERT_EQ(topk, result1.size());
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0, provider->get_vector(result1[0].key(), block));
    const float *data = (float *)block.data();
    for (size_t j = 0; j < dim; ++j) {
      ASSERT_FLOAT_EQ(data[j], i);
    }
    ASSERT_EQ(i, result1[0].key());

    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i + 0.1f;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result2 = ctx->result();
    ASSERT_EQ(topk, result2.size());
    ASSERT_EQ(i, result2[0].key());
    ASSERT_EQ(i == cnt - 1 ? i - 1 : i + 1, result2[1].key());
    ASSERT_EQ(i == 0 ? 2 : (i == cnt - 1 ? i - 2 : i - 1), result2[2].key());
  }

  ctx->set_topk(100U);
  NumericalVector<float> vec(dim);
  for (size_t j = 0; j < dim; ++j) {
    vec[j] = 10.1f;
  }
  ASSERT_EQ(0, read_streamer->search_bf_impl(vec.data(), qmeta, ctx));
  auto &result = ctx->result();
  ASSERT_EQ(100U, result.size());
  ASSERT_EQ(10, result[0].key());
  ASSERT_EQ(11, result[1].key());
  ASSERT_EQ(5, result[10].key());
  ASSERT_EQ(0, result[20].key());
  ASSERT_EQ(30, result[30].key());
  ASSERT_EQ(35, result[35].key());
  ASSERT_EQ(99, result[99].key());

  ElapsedTime elapsed_time;
  for (size_t i = 0; i < cnt; i += 1) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result1 = ctx->result();
    ASSERT_EQ(topk, result1.size());
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0, provider->get_vector(result1[0].key(), block));
    for (size_t j = 0; j < dim; ++j) {
      const float *data = (float *)provider->get_vector(result1[0].key());
      EXPECT_FLOAT_EQ(data[j], i);
    }
    ASSERT_EQ(i, result1[0].key());

    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i + 0.1f;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result2 = ctx->result();
    ASSERT_EQ(topk, result2.size());
    ASSERT_EQ(i, result2[0].key());
    ASSERT_EQ(i == cnt - 1 ? i - 1 : i + 1, result2[1].key());
    ASSERT_EQ(i == 0 ? 2 : (i == cnt - 1 ? i - 2 : i - 1), result2[2].key());
  }

  read_streamer->close();
  read_streamer.reset();
  cout << "Elapsed time: " << elapsed_time.milli_seconds() << " ms" << endl;
}

namespace {

struct FlatStorageFailure {
  size_t length{0};
  size_t remaining{0};
  std::string fail_read_segment{};
  size_t fail_read_remaining{0};
  std::function<void()> before_read;
  std::function<void(const std::string &, size_t, size_t)> on_read;
  std::function<void(const std::string &, size_t, size_t)> on_fetch;
};

class FailingFlatSegment : public test::ForwardingSegment {
 public:
  FailingFlatSegment(Pointer segment,
                     std::shared_ptr<FlatStorageFailure> failure,
                     std::string segment_id = {})
      : ForwardingSegment(std::move(segment)),
        failure_(std::move(failure)),
        segment_id_(std::move(segment_id)) {}

  size_t fetch(size_t offset, void *data, size_t length) const override {
    fail_read_ = length == failure_->length && failure_->remaining != 0 &&
                 --failure_->remaining == 0;
    if (fail_read_) return 0;
    if (failure_->on_fetch) failure_->on_fetch(segment_id_, offset, length);
    return inner_->fetch(offset, data, length);
  }
  size_t read(size_t offset, IndexStorage::MemoryBlock &block,
              size_t length) override {
    if (failure_->on_read) failure_->on_read(segment_id_, offset, length);
    fail_read_ = !failure_->fail_read_segment.empty() &&
                 segment_id_ == failure_->fail_read_segment &&
                 failure_->fail_read_remaining != 0 &&
                 --failure_->fail_read_remaining == 0;
    if (fail_read_) return 0;
    if (failure_->before_read) failure_->before_read();
    return inner_->read(offset, block, length);
  }
  int read_error() const override {
    return fail_read_ ? IndexError_NoMemory : inner_->read_error();
  }
  Pointer clone() override {
    auto segment = inner_->clone();
    return segment ? std::make_shared<FailingFlatSegment>(segment, failure_,
                                                          segment_id_)
                   : nullptr;
  }

 private:
  std::shared_ptr<FlatStorageFailure> failure_;
  std::string segment_id_;
  mutable bool fail_read_{false};
};

class FailingFlatStorage : public test::ForwardingStorage {
 public:
  explicit FailingFlatStorage(IndexStorage::Pointer storage)
      : ForwardingStorage(std::move(storage)),
        failure_(std::make_shared<FlatStorageFailure>()) {}

  void fail_fetch(size_t length, size_t matching_fetch) {
    failure_->length = length;
    failure_->remaining = matching_fetch;
  }
  void fail_read(std::string segment_id, size_t matching_read) {
    failure_->fail_read_segment = std::move(segment_id);
    failure_->fail_read_remaining = matching_read;
  }
  void set_before_read(std::function<void()> hook) {
    failure_->before_read = std::move(hook);
  }
  void set_on_read(
      std::function<void(const std::string &, size_t, size_t)> hook) {
    failure_->on_read = std::move(hook);
  }
  void set_on_fetch(
      std::function<void(const std::string &, size_t, size_t)> hook) {
    failure_->on_fetch = std::move(hook);
  }

 protected:
  Segment::Pointer wrap_segment(const std::string &id,
                                Segment::Pointer seg) override {
    return std::make_shared<FailingFlatSegment>(std::move(seg), failure_, id);
  }

 private:
  std::shared_ptr<FlatStorageFailure> failure_;
};

}  // namespace

TEST_F(FlatStreamerTest, CrossPageAndPinnedOverwriteBudgetAtomicity) {
  test::ScopedBudget scoped_budget(64UL << 20);

  // Wide cross-page overwrite fails atomically under tight budget (preserving
  // old bytes, key, revision, and all read views), then retries and persists.
  for (bool use_id_map : {true, false}) {
    SCOPED_TRACE(use_id_map ? "id_map_on" : "id_map_off");
    const size_t wide_dim =
        use_id_map ? std::max<size_t>(16384, kVectorPageSize) : 6144u;
    const size_t wide_bytes = wide_dim * sizeof(float);
    IndexMeta wide_meta(IndexMeta::DT_FP32, wide_dim);
    wide_meta.set_metric("SquaredEuclidean", 0, Params());
    const IndexQueryMeta wide_qmeta(IndexMeta::DT_FP32, wide_dim);
    const std::string path =
        dir_ + "wide-overwrite-" + (use_id_map ? "idmap" : "noidmap");
    Params params;
    params.set(PARAM_FLAT_USE_ID_MAP, use_id_map);

    auto storage = IndexFactory::CreateStorage("BufferStorage");
    auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, storage->init({}));
    ASSERT_EQ(0, storage->open(path, true));
    ASSERT_EQ(0, streamer->init(wide_meta, params));
    ASSERT_EQ(0, streamer->open(storage));
    auto ctx = streamer->create_context();

    const uint64_t initial_key0 = use_id_map ? 42u : 0u;
    const std::vector<float> old_v0(wide_dim, 1.5f), new_v0(wide_dim, 8.25f),
        v1(wide_dim, 3.75f);
    if (use_id_map) {
      ASSERT_EQ(
          0, streamer->add_impl(initial_key0, old_v0.data(), wide_qmeta, ctx));
      ASSERT_EQ(0, streamer->add_impl(1u, v1.data(), wide_qmeta, ctx));
    } else {
      ASSERT_EQ(0,
                streamer->add_with_id_impl(0u, old_v0.data(), wide_qmeta, ctx));
      ASSERT_EQ(0, streamer->add_with_id_impl(1u, v1.data(), wide_qmeta, ctx));
    }
    ASSERT_EQ(0, streamer->flush(0));

    auto verify_readers = [&](IndexStreamer &s, uint64_t k0,
                              const std::vector<float> &exp0) {
      auto prov = s.create_provider();
      ASSERT_EQ(2u, prov->count());
      IndexStorage::MemoryBlock b0, b1;
      ASSERT_EQ(0, prov->get_vector(k0, b0));
      ASSERT_EQ(0, prov->get_vector(1u, b1));
      EXPECT_EQ(0, std::memcmp(exp0.data(), b0.data(), wide_bytes));
      EXPECT_EQ(0, std::memcmp(v1.data(), b1.data(), wide_bytes));
      auto iter = prov->create_iterator();
      ASSERT_TRUE(iter->is_valid());
      EXPECT_EQ(k0, iter->key());
      EXPECT_EQ(0, std::memcmp(exp0.data(), iter->data(), wide_bytes));
      iter->next();
      ASSERT_TRUE(iter->is_valid());
      EXPECT_EQ(1u, iter->key());
      EXPECT_EQ(0, std::memcmp(v1.data(), iter->data(), wide_bytes));
      iter->next();
      EXPECT_FALSE(iter->is_valid());
      EXPECT_EQ(0, iter->status());
    };

    auto features = storage->get(FLAT_SEGMENT_FEATURES_SEG_ID + "1");
    auto *flat = dynamic_cast<FlatStreamer<32> *>(streamer.get());
    const auto revision = streamer->stats().revision_id();
    std::vector<float> readback(wide_dim);
    test::WithBudgetHeadroom(
        use_id_map ? 2 * kVectorPageSize : kVectorPageSize, [&] {
          EXPECT_EQ(
              IndexError_NoMemory,
              streamer->add_with_id_impl(0u, new_v0.data(), wide_qmeta, ctx));
          ASSERT_EQ(wide_bytes,
                    features->fetch(0, readback.data(), wide_bytes));
          EXPECT_EQ(0, std::memcmp(old_v0.data(), readback.data(), wide_bytes));
        });
    features.reset();
    uint64_t stored_key = kInvalidKey;
    ASSERT_EQ(0, flat->entity().get_key(0u, &stored_key));
    EXPECT_EQ(initial_key0, stored_key);
    EXPECT_EQ(revision, streamer->stats().revision_id());
    ASSERT_NO_FATAL_FAILURE(verify_readers(*streamer, initial_key0, old_v0));

    // Retry succeeds, updates key 42->0 (when id_map=on), and persists reopen.
    ASSERT_EQ(0,
              streamer->add_with_id_impl(0u, new_v0.data(), wide_qmeta, ctx));
    ASSERT_NO_FATAL_FAILURE(verify_readers(*streamer, 0u, new_v0));
    if (use_id_map) {
      IndexStorage::MemoryBlock missing;
      EXPECT_EQ(IndexError_NoExist,
                streamer->create_provider()->get_vector(initial_key0, missing));
    }
    ASSERT_EQ(0, streamer->flush(0));
    ctx.reset();
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());

    ASSERT_EQ(0, storage->open(path, false));
    ASSERT_EQ(0, streamer->open(storage));
    ASSERT_NO_FATAL_FAILURE(verify_readers(*streamer, 0u, new_v0));
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());
  }
}

TEST_F(FlatStreamerTest, DumpReportsNoMemoryOnReadAndIteratorExhaustion) {
  test::ScopedBudget budget_guard(64UL << 20);
  const std::array<float, dim> vector{};
  const IndexQueryMeta query_meta(IndexMeta::DT_FP32, dim);

  for (const auto major_order : {IndexMeta::MO_ROW, IndexMeta::MO_COLUMN}) {
    SCOPED_TRACE(major_order);
    IndexMeta meta(*index_meta_ptr_);
    meta.set_major_order(major_order);
    const std::string path = dir_ + "dump-oom-" + std::to_string(major_order);

    // 1) Deferred read failure during dump (row vector & next block header).
    {
      auto storage = std::make_shared<FailingFlatStorage>(
          IndexFactory::CreateStorage("BufferStorage"));
      auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
      ASSERT_EQ(0, storage->init({}));
      ASSERT_EQ(0, storage->open(path, true));
      ASSERT_EQ(0, streamer->init(meta, {}));
      ASSERT_EQ(0, streamer->open(storage));
      auto ctx = streamer->create_context();
      for (uint32_t id = 0; id < 33; ++id) {
        ASSERT_EQ(
            0, streamer->add_with_id_impl(id, vector.data(), query_meta, ctx));
      }
      auto run_dump = [&](const std::string &suffix) {
        auto dumper = IndexFactory::CreateDumper("FileDumper");
        EXPECT_EQ(0, dumper->create(path + suffix));
        int ret = streamer->dump(dumper);
        if (ret == 0) EXPECT_EQ(0, dumper->close());
        return ret;
      };
      storage->fail_fetch(sizeof(vector), 1);
      EXPECT_EQ(IndexError_NoMemory, run_dump("-row-err"));
      storage->fail_fetch(sizeof(BlockHeader), 2);
      EXPECT_EQ(IndexError_NoMemory, run_dump("-blk-err"));
      EXPECT_EQ(0, run_dump("-ok"));
      ctx.reset();
      ASSERT_EQ(0, streamer->close());
      ASSERT_EQ(0, storage->close());
    }

    // 2) Zero budget during iterator creation reports NoMemory, then retries.
    {
      auto read_stg = IndexFactory::CreateStorage("BufferReadStorage");
      auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
      ASSERT_EQ(0, read_stg->init({}));
      ASSERT_EQ(0, read_stg->open(path, false));
      ASSERT_EQ(0, streamer->init(meta, {}));
      ASSERT_EQ(0, streamer->open(read_stg));
      auto provider = streamer->create_provider();

      test::WithBudgetHeadroom(0, [&] {
        auto iter = provider->create_iterator();
        ASSERT_NE(nullptr, iter);
        EXPECT_FALSE(iter->is_valid());
        EXPECT_EQ(IndexError_NoMemory, iter->status());
        auto oom_dumper = IndexFactory::CreateDumper("FileDumper");
        ASSERT_EQ(0, oom_dumper->create(path + "-iter-oom"));
        EXPECT_EQ(IndexError_NoMemory, streamer->dump(oom_dumper));
      });
      auto retry_dumper = IndexFactory::CreateDumper("FileDumper");
      ASSERT_EQ(0, retry_dumper->create(path + "-iter-retry"));
      ASSERT_EQ(0, streamer->dump(retry_dumper));
      ASSERT_EQ(0, retry_dumper->close());
      provider.reset();
      ASSERT_EQ(0, streamer->close());
      ASSERT_EQ(0, read_stg->close());
    }
  }
}

TEST_F(FlatStreamerTest,
       DisabledIdMapPreservesNonSequentialKeysAndExportedLookups) {
  test::ScopedBudget scoped_budget(64UL << 20);
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
  const std::array<uint64_t, 3> stored_keys = {42u, 16392u, 7u};
  std::array<std::array<float, dim>, 4> rows;
  for (size_t i = 0; i < rows.size(); ++i) {
    rows[i].fill(static_cast<float>(i + 1));
  }

  for (const auto major_order : {IndexMeta::MO_ROW, IndexMeta::MO_COLUMN}) {
    SCOPED_TRACE(major_order);
    IndexMeta meta(*index_meta_ptr_);
    meta.set_major_order(major_order);
    Params no_id_map;
    no_id_map.set(PARAM_FLAT_USE_ID_MAP, false);

    const std::string stream_path =
        dir_ + "no-id-map-" + std::to_string(major_order);
    auto storage = IndexFactory::CreateStorage("BufferStorage");
    auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, storage->init({}));
    ASSERT_EQ(0, storage->open(stream_path, true));
    ASSERT_EQ(0, streamer->init(meta, no_id_map));
    ASSERT_EQ(0, streamer->open(storage));
    auto ctx = streamer->create_context();

    for (size_t i = 0; i < stored_keys.size(); ++i) {
      ASSERT_EQ(0,
                streamer->add_impl(stored_keys[i], rows[i].data(), qmeta, ctx));
    }
    EXPECT_EQ(IndexError_Duplicate,
              streamer->add_impl(16392u, rows[3].data(), qmeta, ctx));
    EXPECT_EQ(stored_keys.size(), streamer->create_provider()->count());

    const std::string dump_path = stream_path + ".dumped";
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, dumper->create(dump_path));
    ASSERT_EQ(0, streamer->dump(dumper));
    ASSERT_EQ(0, dumper->close());
    ctx.reset();
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());

    // Reopen streamer with ID map off: positional reads + preserved keys.
    streamer = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, streamer->init(meta, no_id_map));
    ASSERT_EQ(0, storage->open(stream_path, false));
    ASSERT_EQ(0, streamer->open(storage));
    {
      auto provider = streamer->create_provider();
      EXPECT_EQ(stored_keys.size(), provider->count());
      IndexStorage::MemoryBlock block;
      for (uint32_t row = 0; row < stored_keys.size(); ++row) {
        ASSERT_EQ(0, provider->get_vector(row, block));
        EXPECT_EQ(
            0, std::memcmp(rows[row].data(), block.data(), sizeof(rows[row])));
      }
      auto iter = provider->create_iterator();
      for (size_t i = 0; i < stored_keys.size(); ++i) {
        ASSERT_TRUE(iter->is_valid());
        EXPECT_EQ(stored_keys[i], iter->key());
        EXPECT_EQ(0,
                  std::memcmp(rows[i].data(), iter->data(), sizeof(rows[i])));
        iter->next();
      }
      EXPECT_FALSE(iter->is_valid());
      EXPECT_EQ(0, iter->status());
    }
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());

    // Exported FlatSearcher lookup uses in-memory ID map (0 mapping reads at
    // query time) and propagates vector read errors as NoMemory.
    auto failing_storage = std::make_shared<FailingFlatStorage>(
        IndexFactory::CreateStorage("BufferReadStorage"));
    ASSERT_EQ(0, failing_storage->init({}));
    ASSERT_EQ(0, failing_storage->open(dump_path, false));
    auto searcher = IndexFactory::CreateSearcher("FlatSearcher");
    ASSERT_EQ(0, searcher->init(no_id_map));
    ASSERT_EQ(0, searcher->load(failing_storage, nullptr));

    size_t mapping_reads = 0;
    auto count_mapping = [&](const std::string &seg_id, size_t, size_t) {
      if (seg_id == FLAT_SEGMENT_MAPPING_SEG_ID) ++mapping_reads;
    };
    failing_storage->set_on_fetch(count_mapping);
    failing_storage->set_on_read(count_mapping);

    IndexStorage::MemoryBlock vec;
    ASSERT_EQ(0, searcher->get_vector(16392u, vec));
    EXPECT_EQ(0, std::memcmp(rows[1].data(), vec.data(), sizeof(rows[1])));
    EXPECT_EQ(IndexError_NoExist, searcher->get_vector(999999u, vec));

    auto sctx = searcher->create_context();
    sctx->set_topk(4);
    ASSERT_EQ(0, searcher->search_bf_by_p_keys_impl(
                     rows[1].data(), {{16392u, 42u, 999999u}}, qmeta, 1, sctx));
    ASSERT_EQ(2u, sctx->result().size());
    EXPECT_EQ(16392u, sctx->result()[0].key());
    EXPECT_EQ(1u, sctx->result()[0].index());
    EXPECT_EQ(0u, mapping_reads);

    if (major_order == IndexMeta::MO_ROW) {
      failing_storage->fail_read(FLAT_SEGMENT_FEATURES_SEG_ID, 1);
      EXPECT_EQ(IndexError_NoMemory, searcher->get_vector(16392u, vec));
      failing_storage->fail_read(FLAT_SEGMENT_FEATURES_SEG_ID, 1);
      EXPECT_EQ(IndexError_NoMemory,
                searcher->search_bf_by_p_keys_impl(rows[1].data(), {{16392u}},
                                                   qmeta, 1, sctx));
    }
    vec.reset();
    sctx.reset();
    ASSERT_EQ(0, searcher->unload());
    ASSERT_EQ(0, failing_storage->close());
  }
}

TEST_F(FlatStreamerTest,
       MMapOpenIgnoresExhaustedBufferPoolBudgetWhileBufferPoolEnforcesIt) {
  test::ScopedBudget scoped_budget(64UL << 20);
  constexpr size_t kDim = 16;
  constexpr size_t kRows = 256;
  IndexMeta meta(IndexMeta::DT_FP32, kDim);
  meta.set_metric("SquaredEuclidean", 0, Params());
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDim);
  auto make_key = [](size_t i) -> uint64_t { return 1000u + i * 7u; };
  auto make_vec = [](size_t i) {
    std::array<float, kDim> v{};
    v.fill(static_cast<float>(i + 1));
    return v;
  };

  const std::string stream_path = dir_ + "mmap_zero_budget_stream.idx";
  const std::string dump_path = dir_ + "mmap_zero_budget_exported.idx";
  {
    auto stg = IndexFactory::CreateStorage("MMapFileStorage");
    auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, stg->init({}));
    ASSERT_EQ(0, stg->open(stream_path, true));
    ASSERT_EQ(0, streamer->init(meta, {}));
    ASSERT_EQ(0, streamer->open(stg));
    auto ctx = streamer->create_context();
    for (size_t i = 0; i < kRows; ++i) {
      const auto vec = make_vec(i);
      ASSERT_EQ(0, streamer->add_impl(make_key(i), vec.data(), qmeta, ctx));
    }
    ASSERT_EQ(0, streamer->flush(0));
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, dumper->create(dump_path));
    ASSERT_EQ(0, streamer->dump(dumper));
    ASSERT_EQ(0, dumper->close());
    ctx.reset();
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, stg->close());
  }

  for (const bool bp : {false, true}) {
    const char *stg_name = bp ? "BufferReadStorage" : "MMapFileReadStorage";
    SCOPED_TRACE(stg_name);
    auto exported = IndexFactory::CreateStorage(stg_name);
    auto stream = IndexFactory::CreateStorage(stg_name);
    ASSERT_EQ(0, exported->init({}));
    ASSERT_EQ(0, exported->open(dump_path, false));
    ASSERT_EQ(0, stream->init({}));
    ASSERT_EQ(0, stream->open(stream_path, false));

    test::WithBudgetHeadroom(0, [&] {
      auto searcher = IndexFactory::CreateSearcher("FlatSearcher");
      auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
      ASSERT_EQ(0, searcher->init({}));
      ASSERT_EQ(0, streamer->init(meta, {}));
      if (bp) {
        EXPECT_EQ(IndexError_NoMemory, searcher->load(exported, nullptr));
        EXPECT_EQ(IndexError_NoMemory, streamer->open(stream));
      } else {
        ASSERT_EQ(0, searcher->load(exported, nullptr));
        ASSERT_EQ(0, streamer->open(stream));
        auto provider = streamer->create_provider();
        const auto expected = make_vec(73);
        IndexStorage::MemoryBlock v_s, v_p;
        ASSERT_EQ(0, searcher->get_vector(make_key(73), v_s));
        ASSERT_EQ(0, provider->get_vector(make_key(73), v_p));
        EXPECT_EQ(0,
                  std::memcmp(expected.data(), v_s.data(), sizeof(expected)));
        EXPECT_EQ(0,
                  std::memcmp(expected.data(), v_p.data(), sizeof(expected)));
        provider.reset();
        ASSERT_EQ(0, searcher->unload());
        ASSERT_EQ(0, streamer->close());
      }
    });
    ASSERT_EQ(0, stream->close());
    ASSERT_EQ(0, exported->close());
  }
}

TEST_F(FlatStreamerTest,
       BatchGetVectorsBudgetPolicyAndOnDemandOverwriteTracking) {
  test::ScopedBudget scoped_budget(64UL << 20);
  constexpr size_t kRows = 129;  // > kInlineBatch (128)
  constexpr size_t kDim = 8;
  constexpr size_t kElemBytes = kDim * sizeof(float);
  IndexMeta meta(IndexMeta::DT_FP32, kDim);
  meta.set_metric("SquaredEuclidean", 0, Params());
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDim);

  const auto key_for = [](size_t i) -> uint64_t { return 2000u + i * 3u; };
  const auto vec_for = [](size_t i) {
    std::array<float, kDim> v{};
    v.fill(static_cast<float>(i + 1));
    return v;
  };
  std::vector<uint64_t> all_keys(kRows);
  for (size_t i = 0; i < kRows; ++i) all_keys[i] = key_for(i);

  const std::string path = dir_ + "batch_get_vectors_budget_policy.idx";
  {
    auto stg = IndexFactory::CreateStorage("MMapFileStorage");
    auto str = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, stg->init({}));
    ASSERT_EQ(0, stg->open(path, true));
    ASSERT_EQ(0, str->init(meta, {}));
    ASSERT_EQ(0, str->open(stg));
    auto ctx = str->create_context();
    for (size_t i = 0; i < kRows; ++i) {
      const auto v = vec_for(i);
      ASSERT_EQ(0, str->add_impl(key_for(i), v.data(), qmeta, ctx));
    }
    ASSERT_EQ(0, str->flush(0));
    ctx.reset();
    ASSERT_EQ(0, str->close());
    ASSERT_EQ(0, stg->close());
  }

  // 1) FileReadStorage: locs/blocks.reserve are unbudgeted; only vector read
  // buffers consume budget.
  {
    auto file_stg = IndexFactory::CreateStorage("FileReadStorage");
    auto str = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, file_stg->init({}));
    ASSERT_EQ(0, file_stg->open(path, false));
    ASSERT_EQ(0, str->init(meta, {}));
    ASSERT_EQ(0, str->open(file_stg));
    auto prov = str->create_provider();

    std::vector<IndexStorage::MemoryBlock> blocks;
    test::WithBudgetHeadroom(kRows * kElemBytes, [&] {
      ASSERT_EQ(0, prov->get_vectors(all_keys.data(), kRows, blocks));
    });
    ASSERT_EQ(kRows, blocks.size());
    const auto expected_last = vec_for(kRows - 1);
    EXPECT_EQ(
        0, std::memcmp(expected_last.data(), blocks.back().data(), kElemBytes));

    blocks.clear();
    test::WithBudgetHeadroom(kRows * kElemBytes - 1, [&] {
      EXPECT_EQ(IndexError_NoMemory,
                prov->get_vectors(all_keys.data(), kRows, blocks));
    });
    EXPECT_TRUE(blocks.empty());
    prov.reset();
    ASSERT_EQ(0, str->close());
    ASSERT_EQ(0, file_stg->close());
  }

  // 2) Read-only BufferReadStorage in pure bypass mode: locs & blocks.reserve
  // are budgeted while row_keys is skipped.
  {
    const std::string bypass_path = dir_ + "batch_get_vectors_bypass_ro.idx";
    {
      auto stg = IndexFactory::CreateStorage("BufferStorage");
      auto str = IndexFactory::CreateStreamer("FlatStreamer");
      ASSERT_EQ(0, stg->init({}));
      ASSERT_EQ(0, stg->open(bypass_path, true));
      ASSERT_EQ(0, str->init(meta, {}));
      ASSERT_EQ(0, str->open(stg));
      auto ctx = str->create_context();
      for (size_t i = 0; i < kRows; ++i) {
        const auto v = vec_for(i);
        ASSERT_EQ(0, str->add_impl(key_for(i), v.data(), qmeta, ctx));
      }
      ASSERT_EQ(0, str->flush(0));
      ctx.reset();
      ASSERT_EQ(0, str->close());
      ASSERT_EQ(0, stg->append("bypass_pad", 16384 * kVectorPageSize));
      ASSERT_EQ(0, stg->flush());
      ASSERT_EQ(0, stg->close());
    }
    const size_t file_size = std::filesystem::file_size(bypass_path);
    const size_t page_count = (file_size - 1) / kVectorPageSize + 1;
    const size_t metadata_bytes =
        VecBufferPool::metadata_bytes_for_page_count(page_count);
    auto bp_stg = IndexFactory::CreateStorage("BufferReadStorage");
    ASSERT_EQ(0, bp_stg->init({}));
    test::WithBudgetHeadroom(metadata_bytes, [&] {
      ASSERT_EQ(0, bp_stg->open(bypass_path, false));
    });
    ASSERT_FALSE(bp_stg->vec_buffer_pool()->cache_enabled());

    auto str = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, str->init(meta, {}));
    ASSERT_EQ(0, str->open(bp_stg));
    auto prov = str->create_provider();

    const size_t vec_buf_bytes = kRows * 4096UL;
    const size_t locs_bytes = kRows * sizeof(VectorLocation);
    const size_t row_keys_bytes = kRows * (3 * sizeof(uint32_t));
    std::vector<IndexStorage::MemoryBlock> blocks;
    test::WithBudgetHeadroom(
        vec_buf_bytes + locs_bytes + row_keys_bytes / 2, [&] {
          ASSERT_EQ(0, prov->get_vectors(all_keys.data(), kRows, blocks));
        });
    ASSERT_EQ(kRows, blocks.size());
    blocks.clear();
    test::WithBudgetHeadroom(vec_buf_bytes + locs_bytes / 2, [&] {
      EXPECT_EQ(IndexError_NoMemory,
                prov->get_vectors(all_keys.data(), kRows, blocks));
    });
    EXPECT_TRUE(blocks.empty());
    prov.reset();
    ASSERT_EQ(0, str->close());
    ASSERT_EQ(0, bp_stg->close());
  }

  // 3) Writable BufferStorage: concurrent overwrite returns Busy and retries;
  // tight budget returns NoMemory and retries cleanly.
  {
    const std::string wpath = dir_ + "batch_get_vectors_writable_bp.idx";
    auto stg = std::make_shared<FailingFlatStorage>(
        IndexFactory::CreateStorage("BufferStorage"));
    auto str = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, stg->init({}));
    ASSERT_EQ(0, stg->open(wpath, true));
    ASSERT_EQ(0, str->init(meta, {}));
    ASSERT_EQ(0, str->open(stg));
    auto ctx = str->create_context();
    for (size_t i = 0; i < kRows; ++i) {
      const auto v = vec_for(i);
      ASSERT_EQ(0, str->add_with_id_impl(static_cast<uint32_t>(i), v.data(),
                                         qmeta, ctx));
    }
    auto prov = str->create_provider();
    std::vector<uint64_t> pos_keys(kRows);
    std::iota(pos_keys.begin(), pos_keys.end(), uint64_t{0});

    std::array<float, kDim> updated0{};
    updated0.fill(777.0f);
    std::vector<IndexStorage::MemoryBlock> blocks;
    int write_ret = -1, read_ret = 0;
    ASSERT_TRUE(test::RunPausedAsync(
        [&](auto hook) { stg->set_before_read(std::move(hook)); },
        [&] { stg->set_before_read({}); },
        [&] { return prov->get_vectors(pos_keys.data(), kRows, blocks); },
        [&] {
          write_ret = str->add_with_id_impl(0u, updated0.data(), qmeta, ctx);
        },
        &read_ret));
    ASSERT_EQ(0, write_ret);
    EXPECT_EQ(IndexError_Busy, read_ret);
    EXPECT_TRUE(blocks.empty());

    ASSERT_EQ(0, str->flush(0));
    test::WithBudgetHeadroom(64 * sizeof(VectorLocation), [&] {
      EXPECT_EQ(IndexError_NoMemory,
                prov->get_vectors(pos_keys.data(), kRows, blocks));
    });
    EXPECT_TRUE(blocks.empty());

    ASSERT_EQ(0, prov->get_vectors(pos_keys.data(), kRows, blocks));
    ASSERT_EQ(kRows, blocks.size());
    EXPECT_EQ(0, std::memcmp(updated0.data(), blocks[0].data(), kElemBytes));
    blocks.clear();
    prov.reset();
    ctx.reset();
    ASSERT_EQ(0, str->close());
    ASSERT_EQ(0, stg->close());
  }
}

#if defined(__GNUC__) || defined(__GNUG__)
#pragma GCC diagnostic pop
#endif
