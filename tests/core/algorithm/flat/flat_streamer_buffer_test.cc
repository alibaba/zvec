#include <algorithm>
#include <array>
#include <cstring>
#include <string>
#include <vector>
#include <ailego/utility/math_helper.h>
#include <ailego/utility/memory_helper.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/core/framework/index_framework.h>
#include <zvec/core/framework/index_streamer.h>
#include "flat/flat_streamer.h"
#include "flat/flat_utility.h"
#include "tests/test_util.h"
#include "utility/ordinal_access_holder.h"
#include "../../../ailego/buffer/pool_payload_budget.h"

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
    budget.init(size_t{2} << 30);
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

template <typename Fn>
void WithHeadroom(size_t headroom, Fn &&fn) {
  auto &budget = PoolPayloadBudget::get_instance();
  auto &queue = BlockEvictionQueue::get_instance();
  for (int i = 0; i < 16; ++i) queue.reclaim_for_allocation(budget.capacity());
  MemoryReservation hold;
  if (budget.available() > headroom) hold.add(budget.available() - headroom);
  fn();
}

}  // namespace

TEST_F(FlatStreamerTest, CrossPageOverwriteAndDumpBudgetAtomicity) {
  auto &budget = PoolPayloadBudget::get_instance();
  const size_t prev_cap = budget.capacity();
  ASSERT_EQ(0, budget.init(64UL << 20));
  const auto restore =
      ScopeGuard::Make([&] { EXPECT_EQ(0, budget.init(prev_cap)); });

  // 1) Wide cross-page overwrite fails atomically under tight budget
  // (preserving old bytes, key, and revision), then retries and persists.
  const size_t wide_dim = std::max<size_t>(16384, kVectorPageSize);
  const size_t wide_bytes = wide_dim * sizeof(float);
  IndexMeta wide_meta(IndexMeta::DT_FP32, wide_dim);
  wide_meta.set_metric("SquaredEuclidean", 0, Params());
  const IndexQueryMeta wide_qmeta(IndexMeta::DT_FP32, wide_dim);
  const std::string path = dir_ + "wide-overwrite";

  auto storage = IndexFactory::CreateStorage("BufferStorage");
  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(path, true));
  ASSERT_EQ(0, streamer->init(wide_meta, {}));
  ASSERT_EQ(0, streamer->open(storage));
  auto ctx = streamer->create_context();

  const std::vector<float> old_v0(wide_dim, 1.5f), new_v0(wide_dim, 8.25f);
  ASSERT_EQ(0, streamer->add_impl(42u, old_v0.data(), wide_qmeta, ctx));
  ASSERT_EQ(0, streamer->flush(0));

  const auto revision = streamer->stats().revision_id();
  WithHeadroom(2 * kVectorPageSize, [&] {
    EXPECT_EQ(IndexError_NoMemory,
              streamer->add_with_id_impl(0u, new_v0.data(), wide_qmeta, ctx));
  });
  EXPECT_EQ(revision, streamer->stats().revision_id());
  IndexStorage::MemoryBlock blk;
  ASSERT_EQ(0, streamer->create_provider()->get_vector(42u, blk));
  EXPECT_EQ(0, std::memcmp(old_v0.data(), blk.data(), wide_bytes));
  blk.reset();

  ASSERT_EQ(0, streamer->add_with_id_impl(0u, new_v0.data(), wide_qmeta, ctx));
  ASSERT_EQ(0, streamer->flush(0));
  ctx.reset();
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());

  // 2) Reopen read-only: zero-budget iterator & dump report NoMemory, retry OK.
  auto read_stg = IndexFactory::CreateStorage("BufferReadStorage");
  ASSERT_EQ(0, read_stg->init({}));
  ASSERT_EQ(0, read_stg->open(path, false));
  ASSERT_EQ(0, streamer->open(read_stg));
  auto prov = streamer->create_provider();
  ASSERT_EQ(0, prov->get_vector(0u, blk));
  EXPECT_EQ(0, std::memcmp(new_v0.data(), blk.data(), wide_bytes));
  blk.reset();

  WithHeadroom(0, [&] {
    auto iter = prov->create_iterator();
    ASSERT_NE(nullptr, iter);
    EXPECT_EQ(IndexError_NoMemory, iter->status());
    auto oom_dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, oom_dumper->create(path + "-oom"));
    EXPECT_EQ(IndexError_NoMemory, streamer->dump(oom_dumper));
  });
  auto ok_dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, ok_dumper->create(path + "-ok"));
  ASSERT_EQ(0, streamer->dump(ok_dumper));
  ASSERT_EQ(0, ok_dumper->close());
  prov.reset();
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, read_stg->close());
}

TEST_F(FlatStreamerTest, MMapOpenAndDisabledIdMapBudgetPolicy) {
  auto &budget = PoolPayloadBudget::get_instance();
  const size_t prev_cap = budget.capacity();
  ASSERT_EQ(0, budget.init(64UL << 20));
  const auto restore =
      ScopeGuard::Make([&] { EXPECT_EQ(0, budget.init(prev_cap)); });

  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
  const std::array<uint64_t, 3> keys = {42u, 16392u, 7u};
  std::array<std::array<float, dim>, 3> rows;
  for (size_t i = 0; i < rows.size(); ++i)
    rows[i].fill(static_cast<float>(i + 1));

  // 1) Disabled ID map: unique non-sequential appends, duplicate rejection,
  // reopen, and exported FlatSearcher lookup.
  const std::string stream_path = dir_ + "no-id-map";
  const std::string dump_path = dir_ + "no-id-map.dumped";
  Params no_id_map;
  no_id_map.set(PARAM_FLAT_USE_ID_MAP, false);
  {
    auto stg = IndexFactory::CreateStorage("BufferStorage");
    auto str = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, stg->init({}));
    ASSERT_EQ(0, stg->open(stream_path, true));
    ASSERT_EQ(0, str->init(*index_meta_ptr_, no_id_map));
    ASSERT_EQ(0, str->open(stg));
    auto ctx = str->create_context();
    for (size_t i = 0; i < keys.size(); ++i) {
      ASSERT_EQ(0, str->add_impl(keys[i], rows[i].data(), qmeta, ctx));
    }
    EXPECT_EQ(IndexError_Duplicate,
              str->add_impl(16392u, rows[0].data(), qmeta, ctx));
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, dumper->create(dump_path));
    ASSERT_EQ(0, str->dump(dumper));
    ASSERT_EQ(0, dumper->close());
    ctx.reset();
    ASSERT_EQ(0, str->close());
    ASSERT_EQ(0, stg->close());
  }

  // 2) MMap open/load ignores exhausted Buffer Pool budget while
  // BufferReadStorage enforces it.
  for (const bool bp : {false, true}) {
    const char *name = bp ? "BufferReadStorage" : "MMapFileReadStorage";
    auto exported = IndexFactory::CreateStorage(name);
    auto stream = IndexFactory::CreateStorage(name);
    ASSERT_EQ(0, exported->init({}));
    ASSERT_EQ(0, exported->open(dump_path, false));
    ASSERT_EQ(0, stream->init({}));
    ASSERT_EQ(0, stream->open(stream_path, false));

    WithHeadroom(0, [&] {
      auto searcher = IndexFactory::CreateSearcher("FlatSearcher");
      auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
      ASSERT_EQ(0, searcher->init({}));
      ASSERT_EQ(0, streamer->init(*index_meta_ptr_, {}));
      if (bp) {
        EXPECT_EQ(IndexError_NoMemory, searcher->load(exported, nullptr));
        EXPECT_EQ(IndexError_NoMemory, streamer->open(stream));
      } else {
        ASSERT_EQ(0, searcher->load(exported, nullptr));
        ASSERT_EQ(0, streamer->open(stream));
        IndexStorage::MemoryBlock vec;
        ASSERT_EQ(0, searcher->get_vector(16392u, vec));
        EXPECT_EQ(0, std::memcmp(rows[1].data(), vec.data(), sizeof(rows[1])));
        ASSERT_EQ(0, streamer->create_provider()->get_vector(16392u, vec));
        EXPECT_EQ(0, std::memcmp(rows[1].data(), vec.data(), sizeof(rows[1])));
        ASSERT_EQ(0, searcher->unload());
        ASSERT_EQ(0, streamer->close());
      }
    });
    ASSERT_EQ(0, stream->close());
    ASSERT_EQ(0, exported->close());
  }
}

TEST_F(FlatStreamerTest, FullScanSkipsSupersededRows) {
  IndexMeta meta(IndexMeta::DT_FP32, 4);
  meta.set_metric("SquaredEuclidean", 0, Params());
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, 4);
  const float other[] = {1, 1, 1, 1};
  const float query[] = {2, 2, 2, 2};
  const float replacement[] = {9, 9, 9, 9};

  for (bool use_map : {true, false}) {
    SCOPED_TRACE(use_map);
    const std::string path = dir_ + (use_map ? "map" : "no-map");
    Params params;
    params.set(PARAM_FLAT_USE_ID_MAP, use_map);
    params.set(PARAM_FLAT_USE_CONTIGUOUS_MEMORY, true);
    auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, streamer->init(meta, params));
    for (const char *name :
         {"BufferStorage", "BufferReadStorage", "MMapFileReadStorage"}) {
      SCOPED_TRACE(name);
      const bool write = std::string(name) == "BufferStorage";
      auto storage = IndexFactory::CreateStorage(name);
      ASSERT_EQ(0, storage->init({}));
      ASSERT_EQ(0, storage->open(path, write));
      ASSERT_EQ(0, streamer->open(storage));
      auto ctx = streamer->create_context();
      if (write) {
        ASSERT_EQ(0, streamer->add_impl(10, other, qmeta, ctx));
        ASSERT_EQ(0, streamer->add_impl(0, query, qmeta, ctx));
        ASSERT_EQ(0, streamer->add_with_id_impl(0, replacement, qmeta, ctx));
        ASSERT_EQ(0, streamer->flush(0));
      }

      // The physical iterator still exposes both slots. Merge reads only
      // the replacement, including after reopening the source read-only.
      {
        auto provider = streamer->create_provider();
        ASSERT_EQ(2u, provider->count());
        IndexHolder::Iterator::Pointer iter;
        ASSERT_EQ(0, CreateHolderIterator(provider.get(), &iter));
        ASSERT_TRUE(iter->is_valid());
        iter->next();
        ASSERT_TRUE(iter->is_valid());
        EXPECT_EQ(0u, iter->key());
        ASSERT_EQ(0, CreateMergeIterator(provider.get(), &iter));
        ASSERT_TRUE(iter->is_valid());
        EXPECT_EQ(0u, iter->key());
        ASSERT_NE(nullptr, iter->data());
        EXPECT_EQ(0, std::memcmp(replacement, iter->data(), sizeof(query)));
        iter->next();
        EXPECT_FALSE(iter->is_valid());
        EXPECT_EQ(0, iter->status());
      }

      ctx->set_fetch_vector(true);
      for (uint32_t k : {1u, 2u}) {
        ctx->set_topk(k);
        for (bool filtered : {false, true}) {
          size_t calls = 0;
          if (filtered) {
            ctx->set_filter([&](uint64_t key) {
              ++calls;
              return key != 0;
            });
          }
          ASSERT_EQ(0, streamer->search_impl(query, qmeta, ctx));
          ctx->reset_filter();
          EXPECT_EQ(filtered ? 1u : 0u, calls);
          ASSERT_EQ(1u, ctx->result().size());
          const auto &doc = ctx->result().front();
          EXPECT_EQ(0u, doc.key());
          EXPECT_FLOAT_EQ(196.0f, doc.score());
          ASSERT_NE(nullptr, doc.vector());
          EXPECT_EQ(0, std::memcmp(replacement, doc.vector(), sizeof(query)));
        }
      }
      ctx->set_topk(1);
      ctx->set_threshold(0.0f);
      ASSERT_EQ(0, streamer->search_impl(query, qmeta, ctx));
      EXPECT_TRUE(ctx->result().empty());
      ctx.reset();
      ASSERT_EQ(0, streamer->close());
      ASSERT_EQ(0, storage->close());
    }
  }
}

TEST_F(FlatStreamerTest, FullScanFetchesMatchedPositionsWithoutIdMap) {
  IndexMeta meta(IndexMeta::DT_FP32, 4);
  meta.set_metric("SquaredEuclidean", 0, Params());
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, 4);
  const float queries[][4] = {{2, 2, 2, 2}, {1, 1, 1, 1}, {3, 3, 3, 3}};
  constexpr uint64_t wide_key = (uint64_t{1} << 48) + 10;
  const uint64_t keys[] = {0, 10, wide_key};

  Params params;
  params.set(PARAM_FLAT_USE_ID_MAP, false);
  params.set(PARAM_FLAT_USE_CONTIGUOUS_MEMORY, true);
  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_EQ(0, streamer->init(meta, params));
  for (const char *name :
       {"BufferStorage", "BufferReadStorage", "MMapFileReadStorage"}) {
    SCOPED_TRACE(name);
    const bool write = std::string(name) == "BufferStorage";
    auto storage = IndexFactory::CreateStorage(name);
    ASSERT_EQ(0, storage->init({}));
    ASSERT_EQ(0, storage->open(dir_ + "mixed-keys", write));
    ASSERT_EQ(0, streamer->open(storage));
    auto ctx = streamer->create_context();
    if (write) {
      ASSERT_EQ(0, streamer->add_impl(0, queries[0], qmeta, ctx));
      ASSERT_EQ(0, streamer->add_impl(10, queries[1], qmeta, ctx));
      // The positional write in the second block supersedes a first-block
      // alias. The wide key shares its low bits with another live key.
      const float far[] = {20, 20, 20, 20};
      ASSERT_EQ(0, streamer->add_impl(32, queries[0], qmeta, ctx));
      ASSERT_EQ(0, streamer->add_with_id_impl(32, far, qmeta, ctx));
      ASSERT_EQ(0, streamer->add_impl(wide_key, queries[2], qmeta, ctx));
      ASSERT_EQ(0, streamer->flush(0));
    }
    size_t rejected = 0;
    ctx->set_filter([&](uint64_t key) {
      if (key != 32) return false;
      ++rejected;
      return true;
    });
    for (uint32_t k : {1u, 2u, 34u}) {
      ctx->set_topk(k);
      for (bool fetch : {false, true}) {
        ctx->set_fetch_vector(fetch);
        rejected = 0;
        ASSERT_EQ(0, streamer->search_impl(queries, qmeta, 3, ctx));
        EXPECT_EQ(3u, rejected);
        for (size_t i = 0; i < 3; ++i) {
          ASSERT_EQ(std::min(k, 3u), ctx->result(i).size());
          const auto &doc = ctx->result(i).front();
          EXPECT_EQ(keys[i], doc.key());
          EXPECT_EQ(static_cast<uint32_t>(keys[i]), doc.index());
          EXPECT_FLOAT_EQ(0.0f, doc.score());
          if (fetch) {
            ASSERT_NE(nullptr, doc.vector());
            EXPECT_EQ(
                0, std::memcmp(queries[i], doc.vector(), sizeof(queries[i])));
          } else {
            EXPECT_EQ(nullptr, doc.vector());
          }
        }
      }
    }
    ctx.reset();
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());
  }
}

TEST_F(FlatStreamerTest, FullScanRejectsReboundKeysAcrossBlocks) {
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
  std::array<float, dim> original{}, replacement{};
  replacement.fill(1.0f);
  for (bool grouped : {true, false}) {
    for (bool mapped : {true, false}) {
      for (bool fetch : {true, false}) {
        const auto tag = std::to_string(grouped) + std::to_string(mapped) +
                         std::to_string(fetch);
        SCOPED_TRACE(tag);
        auto storage = IndexFactory::CreateStorage("BufferStorage");
        auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
        Params params;
        params.set(PARAM_FLAT_USE_ID_MAP, mapped);
        ASSERT_EQ(0, storage->init({}));
        ASSERT_EQ(0, storage->open(dir_ + "rebind-" + tag, true));
        ASSERT_EQ(0, streamer->init(*index_meta_ptr_, params));
        ASSERT_EQ(0, streamer->open(storage));
        auto writer = streamer->create_context();
        // Group scans visit the first block first, ordinary scans the last.
        // Put the alias in the first block visited and its native slot in
        // the other block.
        const uint32_t key = grouped ? 32 : 0;
        for (uint32_t i = 0; i <= 32; ++i) {
          const uint32_t id = i == key ? 100 : (i == 32 - key ? key : i);
          ASSERT_EQ(0, streamer->add_impl(id, original.data(), qmeta, writer));
        }
        auto ctx = streamer->create_context();
        ctx->set_topk(2);
        ctx->set_fetch_vector(fetch);
        bool changed = false;
        auto rebind = [&] {
          if (changed) return;
          changed = true;
          EXPECT_EQ(0, streamer->add_with_id_impl(key, replacement.data(),
                                                  qmeta, writer));
        };
        ctx->set_filter([&](uint64_t k) {
          if (!grouped && k == key) rebind();
          return k != key;
        });
        if (grouped) {
          ctx->set_group_params(1, 2);
          ctx->set_group_by([&](uint64_t) {
            rebind();
            return std::string("group");
          });
        }
        EXPECT_EQ(IndexError_Busy,
                  streamer->search_impl(original.data(), qmeta, ctx));
        ASSERT_TRUE(changed);
        EXPECT_TRUE(grouped ? ctx->group_result().empty()
                            : ctx->result().empty());
        ASSERT_EQ(0, streamer->search_impl(original.data(), qmeta, ctx));
        if (grouped) ASSERT_EQ(1u, ctx->group_result().size());
        const auto &docs =
            grouped ? ctx->group_result()[0].docs() : ctx->result();
        ASSERT_EQ(1u, docs.size());
        EXPECT_EQ(key, docs[0].key());
        EXPECT_FLOAT_EQ(static_cast<float>(dim), docs[0].score());
        if (fetch) {
          ASSERT_NE(nullptr, docs[0].vector());
          EXPECT_FLOAT_EQ(1.0f, *static_cast<const float *>(docs[0].vector()));
        }
        ctx.reset();
        writer.reset();
        ASSERT_EQ(0, streamer->close());
        ASSERT_EQ(0, storage->close());
      }
    }
  }
}

TEST_F(FlatStreamerTest, FullScanClearsBatchOnSlotConflict) {
  auto storage = IndexFactory::CreateStorage("BufferStorage");
  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(dir_ + "scan-conflict", true));
  ASSERT_EQ(0, streamer->init(*index_meta_ptr_, {}));
  ASSERT_EQ(0, streamer->open(storage));
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
  std::array<float, 2 * dim> queries{};
  std::fill_n(queries.begin(), dim, 1.0f);
  auto writer = streamer->create_context();
  ASSERT_EQ(0, streamer->add_impl(10, queries.data() + dim, qmeta, writer));
  ASSERT_EQ(0, streamer->add_impl(1, queries.data(), qmeta, writer));

  auto ctx = streamer->create_context();
  ctx->set_topk(1);
  ctx->set_fetch_vector(true);
  // Change the second winner's key between reading the block and fetching
  // its vector. The first query's result must also be discarded.
  size_t visits = 0;
  ctx->set_filter([&](uint64_t key) {
    if (key == 10 && ++visits == 2) {
      EXPECT_EQ(0,
                streamer->add_with_id_impl(0, queries.data(), qmeta, writer));
    }
    return false;
  });
  EXPECT_EQ(IndexError_Busy,
            streamer->search_impl(queries.data(), qmeta, 2, ctx));
  EXPECT_TRUE(ctx->result(0).empty());
  EXPECT_TRUE(ctx->result(1).empty());
  ctx->reset_filter();
  ASSERT_EQ(0, streamer->search_impl(queries.data(), qmeta, 2, ctx));
  EXPECT_EQ(1u, ctx->result(0).size());
  EXPECT_EQ(1u, ctx->result(1).size());
  ctx.reset();
  writer.reset();
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
}

TEST_F(FlatStreamerTest,
       DumpAuthoritativeRowsColumnBudgetSearchOomAndNoIdMapGroupBy) {
  auto &budget = PoolPayloadBudget::get_instance();
  const size_t prev_cap = budget.capacity();
  ASSERT_EQ(0, budget.init(64UL << 20));
  const auto restore =
      ScopeGuard::Make([&] { EXPECT_EQ(0, budget.init(prev_cap)); });

  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);

  // 1) Overwriting slot 0 with key 0 supersedes the earlier non-positional
  // alias at slot 1 across both row/column dumps and enabled/disabled ID map.
  for (const bool use_id_map : {true, false}) {
    for (const auto order : {IndexMeta::MO_ROW, IndexMeta::MO_COLUMN}) {
      IndexMeta meta(IndexMeta::DT_FP32, dim);
      meta.set_metric("SquaredEuclidean", 0, Params());
      meta.set_major_order(order);
      Params params;
      params.set(PARAM_FLAT_USE_ID_MAP, use_id_map);

      const std::string tag = std::string(use_id_map ? "map-" : "nomap-") +
                              (order == IndexMeta::MO_COLUMN ? "col" : "row");
      const std::string stream_path = dir_ + "alias-" + tag;
      const std::string dump_path = dir_ + "alias-" + tag + ".dump";

      auto stg = IndexFactory::CreateStorage("BufferStorage");
      auto str = IndexFactory::CreateStreamer("FlatStreamer");
      ASSERT_EQ(0, stg->init({}));
      ASSERT_EQ(0, stg->open(stream_path, true));
      ASSERT_EQ(0, str->init(meta, params));
      ASSERT_EQ(0, str->open(stg));
      auto ctx = str->create_context();

      std::vector<float> v_other(dim, 1.0f), v_old(dim, 2.0f), v_new(dim, 9.0f);
      ASSERT_EQ(0, str->add_impl(10u, v_other.data(), qmeta, ctx));
      ASSERT_EQ(0, str->add_impl(0u, v_old.data(), qmeta, ctx));
      ASSERT_EQ(0, str->add_with_id_impl(0u, v_new.data(), qmeta, ctx));

      auto dumper = IndexFactory::CreateDumper("FileDumper");
      ASSERT_EQ(0, dumper->create(dump_path));
      ASSERT_EQ(0, str->dump(dumper));
      ASSERT_EQ(0, dumper->close());
      ctx.reset();
      ASSERT_EQ(0, str->close());
      ASSERT_EQ(0, stg->close());

      auto exp_stg = IndexFactory::CreateStorage("MMapFileReadStorage");
      auto searcher = IndexFactory::CreateSearcher("FlatSearcher");
      ASSERT_EQ(0, exp_stg->init({}));
      ASSERT_EQ(0, exp_stg->open(dump_path, false));
      ASSERT_EQ(0, searcher->init({}));
      ASSERT_EQ(0, searcher->load(exp_stg, nullptr));
      EXPECT_EQ(1u, searcher->stats().loaded_count()) << tag;
      IndexStorage::MemoryBlock vec;
      ASSERT_EQ(0, searcher->get_vector(0u, vec)) << tag;
      EXPECT_EQ(0, std::memcmp(v_new.data(), vec.data(), dim * sizeof(float)))
          << tag;
      ASSERT_EQ(0, searcher->unload());
      ASSERT_EQ(0, exp_stg->close());
    }
  }

  // 2) Disabled ID map group_by scans physical slots instead of treating
  // primary keys as physical positions (both with and without fetch_vector).
  {
    const std::string path = dir_ + "nomap-groupby";
    Params no_id_map;
    no_id_map.set(PARAM_FLAT_USE_ID_MAP, false);
    auto stg = IndexFactory::CreateStorage("BufferStorage");
    auto str = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, stg->init({}));
    ASSERT_EQ(0, stg->open(path, true));
    ASSERT_EQ(0, str->init(*index_meta_ptr_, no_id_map));
    ASSERT_EQ(0, str->open(stg));
    auto ctx = str->create_context();

    const std::array<uint64_t, 4> keys = {100u, 200u, 1u, 0u};
    const std::array<float, 4> vals = {1.0f, 3.0f, 5.0f, 7.0f};
    for (size_t i = 0; i < keys.size(); ++i) {
      std::vector<float> v(dim, vals[i]);
      ASSERT_EQ(0, str->add_impl(keys[i], v.data(), qmeta, ctx));
    }
    const std::vector<float> query(dim, 0.0f);
    for (const bool fetch_vec : {false, true}) {
      ctx->set_fetch_vector(fetch_vec);
      ctx->set_group_params(4, 1);
      ctx->set_group_by([](uint64_t k) { return "g-" + std::to_string(k); });
      ASSERT_EQ(0, str->search_bf_impl(query.data(), qmeta, ctx));
      const auto &groups = ctx->group_result();
      ASSERT_EQ(4u, groups.size());
      for (size_t i = 0; i < keys.size(); ++i) {
        ASSERT_EQ(1u, groups[i].docs().size());
        const auto &doc = groups[i].docs()[0];
        EXPECT_EQ(keys[i], doc.key());
        EXPECT_FLOAT_EQ(vals[i] * vals[i] * dim, doc.score());
        if (fetch_vec) {
          ASSERT_NE(nullptr, doc.vector());
          EXPECT_FLOAT_EQ(vals[i], static_cast<const float *>(doc.vector())[0]);
        }
      }
    }
    ctx.reset();
    ASSERT_EQ(0, str->close());
    ASSERT_EQ(0, stg->close());
  }

  // 3) Direct FlatStreamer::dump() column-major transpose buffers respect the
  // Buffer Pool budget (while mmap stays heap-allocated), and OOM during
  // FlatStreamerEntity::search() returns NoMemory instead of crashing.
  {
    constexpr size_t kColDim = 1024;
    constexpr size_t kElemBytes = kColDim * sizeof(float);
    constexpr size_t kTransposeBlockBytes = kElemBytes * 32;  // 128 KiB
    IndexMeta col_meta(IndexMeta::DT_FP32, kColDim);
    col_meta.set_metric("SquaredEuclidean", 0, Params());
    col_meta.set_major_order(IndexMeta::MO_COLUMN);
    const IndexQueryMeta col_qmeta(IndexMeta::DT_FP32, kColDim);
    const std::string path = dir_ + "col-dump-budget";

    {
      auto stg = IndexFactory::CreateStorage("BufferStorage");
      auto str = IndexFactory::CreateStreamer("FlatStreamer");
      ASSERT_EQ(0, stg->init({}));
      ASSERT_EQ(0, stg->open(path, true));
      ASSERT_EQ(0, str->init(col_meta, {}));
      ASSERT_EQ(0, str->open(stg));
      auto ctx = str->create_context();
      for (size_t i = 0; i < 40; ++i) {
        std::vector<float> v(kColDim, static_cast<float>(i + 1));
        ASSERT_EQ(0, str->add_impl(i, v.data(), col_qmeta, ctx));
      }
      ASSERT_EQ(0, str->flush(0));
      ctx.reset();
      ASSERT_EQ(0, str->close());
      ASSERT_EQ(0, stg->close());
    }

    auto bp_stg = IndexFactory::CreateStorage("BufferReadStorage");
    auto bp_str = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, bp_stg->init({}));
    ASSERT_EQ(0, bp_stg->open(path, false));
    ASSERT_EQ(0, bp_str->init(col_meta, {}));
    ASSERT_EQ(0, bp_str->open(bp_stg));

    // OOM on cold search returns NoMemory cleanly without null dereference.
    {
      auto ctx = bp_str->create_context();
      ctx->set_topk(64);
      const std::vector<float> query(kColDim, 0.0f);
      WithHeadroom(0, [&] {
        EXPECT_EQ(IndexError_NoMemory,
                  bp_str->search_bf_impl(query.data(), col_qmeta, ctx));
      });
    }

    // Room for iterator creation and page reads, but not 2 * 128 KiB transpose
    // buffers: iterator succeeds while direct column-major dump returns
    // NoMemory.
    WithHeadroom(kTransposeBlockBytes, [&] {
      auto iter = bp_str->create_provider()->create_iterator();
      ASSERT_NE(nullptr, iter);
      EXPECT_EQ(0, iter->status());
      iter.reset();
      auto oom_dumper = IndexFactory::CreateDumper("FileDumper");
      ASSERT_EQ(0, oom_dumper->create(path + "-bp-oom"));
      EXPECT_EQ(IndexError_NoMemory, bp_str->dump(oom_dumper));
    });
    auto ok_dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, ok_dumper->create(path + "-bp-ok"));
    ASSERT_EQ(0, bp_str->dump(ok_dumper));
    ASSERT_EQ(0, ok_dumper->close());
    ASSERT_EQ(0, bp_str->close());
    ASSERT_EQ(0, bp_stg->close());

    // MMap direct column-major dump stays heap-allocated at zero pool headroom.
    auto mm_stg = IndexFactory::CreateStorage("MMapFileReadStorage");
    auto mm_str = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, mm_stg->init({}));
    ASSERT_EQ(0, mm_stg->open(path, false));
    ASSERT_EQ(0, mm_str->init(col_meta, {}));
    ASSERT_EQ(0, mm_str->open(mm_stg));
    WithHeadroom(0, [&] {
      auto mm_dumper = IndexFactory::CreateDumper("FileDumper");
      ASSERT_EQ(0, mm_dumper->create(path + "-mm-ok"));
      EXPECT_EQ(0, mm_str->dump(mm_dumper));
      EXPECT_EQ(0, mm_dumper->close());
    });
    ASSERT_EQ(0, mm_str->close());
    ASSERT_EQ(0, mm_stg->close());
  }
}

#if defined(__GNUC__) || defined(__GNUG__)
#pragma GCC diagnostic pop
#endif
