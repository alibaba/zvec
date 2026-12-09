#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <numeric>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <ailego/utility/math_helper.h>
#include <ailego/utility/memory_helper.h>
#include <gtest/gtest.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/framework/index_framework.h>
#include <zvec/core/framework/index_memory.h>
#include <zvec/core/framework/index_segment_storage.h>
#include <zvec/core/framework/index_streamer.h>
#include "ailego/pattern/scope_guard.h"
#include "flat/flat_index_format.h"
#include "flat/flat_streamer.h"
#include "flat/flat_utility.h"
#include "utility/staged_write_segment.h"
#include "tests/test_util.h"
#include "../../../ailego/buffer/pool_payload_budget.h"
#include "../../test_storage_helpers.h"

#if !defined(_WIN32)
#include <limits.h>
#include <unistd.h>
#endif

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

template <typename Func>
void WithTwoAvailableBufferPages(Func run) {
  for (int i = 0; i < 4; ++i)
    BlockEvictionQueue::get_instance().reclaim_for_allocation(1UL << 20);
  auto &budget = PoolPayloadBudget::get_instance();
  const size_t available = budget.available();
  const size_t working_pages = 2 * kVectorPageSize;
  ASSERT_GT(available, working_pages);
  const size_t held = available - working_pages;
  ASSERT_TRUE(budget.try_charge_external(held));
  const auto release = ScopeGuard::Make([&] { budget.release_external(held); });
  run();
}

struct FlatStorageFailure {
  size_t length{0};
  size_t remaining{0};
  std::string fail_read_segment{};
  size_t fail_read_remaining{0};
  std::function<void()> before_read;
  std::function<void(const std::string &, size_t, size_t)> on_read;
  std::function<void()> before_fetch;
  std::function<void(const std::string &, size_t, size_t)> on_fetch;
  std::function<int()> before_prepare_write;
  std::function<void()> before_commit_write;
  std::function<void()> after_commit_write;
  std::function<bool()> before_write_batch;
  bool disable_prepare_write{false};
};

class FailingPreparedWrite : public IndexStorage::Segment::PreparedWrite {
 public:
  FailingPreparedWrite(
      std::unique_ptr<IndexStorage::Segment::PreparedWrite> inner,
      std::shared_ptr<FlatStorageFailure> failure)
      : inner_(std::move(inner)), failure_(std::move(failure)) {}

  void commit() noexcept override {
    if (failure_->before_commit_write) failure_->before_commit_write();
    inner_->commit();
    if (failure_->after_commit_write) failure_->after_commit_write();
  }

 private:
  std::unique_ptr<IndexStorage::Segment::PreparedWrite> inner_;
  std::shared_ptr<FlatStorageFailure> failure_;
};

class FailingFlatSegment : public test::ForwardingSegment,
                           public StagedWriteSegment {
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
    if (failure_->before_fetch) failure_->before_fetch();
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
  size_t write(size_t offset, const void *data, size_t length) override {
    fail_write_ = false;
    return inner_->write(offset, data, length);
  }
  int write_error() const override {
    return fail_write_ ? IndexError_NoMemory : inner_->write_error();
  }
  bool write_batch(const IndexStorage::SegmentData *writes,
                   size_t count) override {
    fail_write_ = false;
    if (failure_->before_write_batch && !failure_->before_write_batch()) {
      fail_write_ = true;
      return false;
    }
    return inner_->write_batch(writes, count);
  }
  bool write_batch_staged(const IndexStorage::SegmentData *writes, size_t count,
                          const std::function<void()> &on_prepared) override {
    fail_write_ = false;
    if (failure_->disable_prepare_write) {
      if (failure_->before_write_batch && !failure_->before_write_batch()) {
        fail_write_ = true;
        return false;
      }
      if (on_prepared) on_prepared();
      return inner_->write_batch(writes, count);
    }
    if (failure_->before_prepare_write) {
      const int status = failure_->before_prepare_write();
      if (status != 0) {
        fail_write_ = true;
        return false;
      }
    }
    const bool ok = WriteSegmentBatchStaged(inner_.get(), writes, count, [&] {
      if (on_prepared) on_prepared();
      if (failure_->before_commit_write) failure_->before_commit_write();
    });
    if (ok && failure_->after_commit_write) failure_->after_commit_write();
    return ok;
  }
  int prepare_write_batch(const IndexStorage::SegmentData *writes, size_t count,
                          std::unique_ptr<PreparedWrite> *out) override {
    if (failure_->disable_prepare_write) return IndexError_Unsupported;
    if (failure_->before_prepare_write) {
      const int status = failure_->before_prepare_write();
      if (status != 0) return status;
    }
    std::unique_ptr<PreparedWrite> inner;
    const int status = inner_->prepare_write_batch(writes, count, &inner);
    if (status != 0) return status;
    *out = std::make_unique<FailingPreparedWrite>(std::move(inner), failure_);
    return 0;
  }
  Pointer clone() override {
    auto segment = inner_->clone();
    return segment
               ? std::make_shared<FailingFlatSegment>(segment, failure_,
                                                      segment_id_)
               : nullptr;
  }

 private:
  std::shared_ptr<FlatStorageFailure> failure_;
  std::string segment_id_;
  mutable bool fail_read_{false};
  bool fail_write_{false};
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
  void set_before_read(std::function<void()> before_read) {
    failure_->before_read = std::move(before_read);
  }
  void set_on_read(
      std::function<void(const std::string &, size_t, size_t)> on_read) {
    failure_->on_read = std::move(on_read);
  }
  void set_before_fetch(std::function<void()> before_fetch) {
    failure_->before_fetch = std::move(before_fetch);
  }
  void set_on_fetch(
      std::function<void(const std::string &, size_t, size_t)> on_fetch) {
    failure_->on_fetch = std::move(on_fetch);
  }
  void set_before_prepare_write(std::function<int()> hook) {
    failure_->before_prepare_write = std::move(hook);
  }
  void set_before_commit_write(std::function<void()> hook) {
    failure_->before_commit_write = std::move(hook);
  }
  void set_after_commit_write(std::function<void()> hook) {
    failure_->after_commit_write = std::move(hook);
  }
  void set_before_write_batch(std::function<bool()> hook) {
    failure_->before_write_batch = std::move(hook);
  }
  void set_disable_prepare_write(bool disabled) {
    failure_->disable_prepare_write = disabled;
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

TEST_F(FlatStreamerTest, WritesProceedWhileProviderReadIsPaused) {
  auto &budget = PoolPayloadBudget::get_instance();
  const size_t previous_capacity = budget.capacity();
  ASSERT_EQ(0, budget.init(64UL << 20));
  const auto restore_budget =
      ScopeGuard::Make([&] { EXPECT_EQ(0, budget.init(previous_capacity)); });

  auto backing = IndexFactory::CreateStorage("BufferStorage");
  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_NE(nullptr, backing);
  ASSERT_NE(nullptr, streamer);
  auto storage = std::make_shared<FailingFlatStorage>(backing);
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(dir_ + "paused-provider-read", true));
  ASSERT_EQ(0, streamer->init(*index_meta_ptr_, {}));
  ASSERT_EQ(0, streamer->open(storage));
  auto context = streamer->create_context();
  auto provider = streamer->create_provider();
  ASSERT_NE(nullptr, context);
  ASSERT_NE(nullptr, provider);

  constexpr uint64_t kOldKey = 42;
  const IndexQueryMeta meta(IndexMeta::DT_FP32, dim);
  std::array<float, dim> original, updated;
  original.fill(1.0f);
  updated.fill(2.0f);
  ASSERT_EQ(0, streamer->add_impl(kOldKey, original.data(), meta, context));

  for (const bool overwrite : {false, true}) {
    SCOPED_TRACE(overwrite);
    constexpr auto kWait = std::chrono::seconds(5);
    std::promise<void> read_started;
    auto started = read_started.get_future();
    std::promise<void> resume_read;
    auto resume = resume_read.get_future();
    storage->set_before_read([&] {
      read_started.set_value();
      resume.wait();
    });
    const auto clear_hook =
        ScopeGuard::Make([&] { storage->set_before_read({}); });
    IndexStorage::MemoryBlock result;
    auto reader = std::async(std::launch::async, [&] {
      return provider->get_vector(kOldKey, result);
    });
    bool resumed = false;
    const auto unblock = ScopeGuard::Make([&] {
      if (!resumed) resume_read.set_value();
    });
    ASSERT_EQ(std::future_status::ready, started.wait_for(kWait));

    auto writer = std::async(std::launch::async, [&] {
      return overwrite
                 ? streamer->add_with_id_impl(0, updated.data(), meta, context)
                 : streamer->add_impl(43, updated.data(), meta, context);
    });
    const auto write_status = writer.wait_for(kWait);
    resume_read.set_value();
    resumed = true;
    EXPECT_EQ(std::future_status::ready, write_status);
    ASSERT_EQ(0, writer.get());
    if (overwrite) {
      EXPECT_EQ(IndexError_Busy, reader.get());
      EXPECT_EQ(nullptr, result.data());
    } else {
      ASSERT_EQ(0, reader.get());
      ASSERT_NE(nullptr, result.data());
      EXPECT_EQ(0,
                std::memcmp(original.data(), result.data(), sizeof(original)));
    }
  }

  IndexStorage::MemoryBlock result;
  EXPECT_EQ(IndexError_NoExist, provider->get_vector(kOldKey, result));
  ASSERT_EQ(0, provider->get_vector(0, result));
  ASSERT_NE(nullptr, result.data());
  EXPECT_EQ(0, std::memcmp(updated.data(), result.data(), sizeof(updated)));
  result.reset();
  provider.reset();
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
}

TEST_F(FlatStreamerTest, PositionalReopenOnlyReadsMetadata) {
  auto &budget = PoolPayloadBudget::get_instance();
  const size_t previous_capacity = budget.capacity();
  ASSERT_EQ(0, budget.init(64UL << 20));
  const auto restore_budget =
      ScopeGuard::Make([&] { EXPECT_EQ(0, budget.init(previous_capacity)); });

  constexpr size_t kDimension = 128;
  IndexMeta meta(IndexMeta::DT_FP32, kDimension);
  meta.set_metric("SquaredEuclidean", 0, Params());
  const IndexQueryMeta query_meta(IndexMeta::DT_FP32, kDimension);
  Params params;
  params.set(PARAM_FLAT_USE_ID_MAP, false);

  struct ReopenCase {
    uint32_t count;
    bool has_hole;
  };
  const ReopenCase cases[] = {
      {64, false},
      {8192, false},
      {8192, true},
  };
  for (const auto &[count, has_hole] : cases) {
    SCOPED_TRACE(count);
    SCOPED_TRACE(has_hole);
    const auto path =
        dir_ + std::to_string(count) + "_" + std::to_string(has_hole);
    auto storage = IndexFactory::CreateStorage("BufferStorage");
    auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, storage->init({}));
    ASSERT_EQ(0, storage->open(path, true));
    ASSERT_EQ(0, streamer->init(meta, params));
    ASSERT_EQ(0, streamer->open(storage));
    auto context = streamer->create_context();
    std::array<float, kDimension> row{};
    for (uint32_t id = 0; id < count; ++id) {
      if (has_hole && id == 1) continue;
      row.fill(static_cast<float>(id));
      ASSERT_EQ(
          0, streamer->add_with_id_impl(id, row.data(), query_meta, context));
    }
    context.reset();
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());

    streamer = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, streamer->init(meta, params));
    ASSERT_EQ(0, storage->open(path, false));
    const auto pool = storage->vec_buffer_pool();
    ASSERT_NE(nullptr, pool);
    const auto before = pool->stats().miss;
    ASSERT_EQ(0, streamer->open(storage));
    // Reading the linear metadata is independent of the number of blocks.
    EXPECT_LE(pool->stats().miss - before, 4u);

    context = streamer->create_context();
    ASSERT_NE(nullptr, context);
    context->set_topk(1);
    const auto before_search = pool->stats().miss;
    ASSERT_EQ(0, streamer->search_bf_by_p_keys_impl(row.data(), {{0}},
                                                    query_meta, 1, context));
    // The first vector and its key are on different pages.
    EXPECT_LE(pool->stats().miss - before_search, 1u);
    ASSERT_EQ(1u, context->result().size());
    EXPECT_EQ(0u, context->result().front().key());
    context.reset();

    auto provider = streamer->create_provider();
    ASSERT_NE(nullptr, provider);
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0, provider->get_vector(count - 1, block));
    EXPECT_EQ(0, std::memcmp(row.data(), block.data(), sizeof(row)));
    if (has_hole) {
      ASSERT_EQ(0, provider->get_vector(1, block));
      ASSERT_NE(nullptr, block.data());
      EXPECT_FLOAT_EQ(0.0f, static_cast<const float *>(block.data())[0]);
    }
    block.reset();
    provider.reset();
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());
  }
}

TEST_F(FlatStreamerTest, CrossPageAndPinnedOverwriteBudgetAtomicity) {
  test::ScopedBudget scoped_budget(64UL << 20);
  constexpr size_t kTinyHeadroom = 64;

  // Part 1: Same-page pinned overwrite succeeds even with 64 B headroom.
  {
    const std::string path = dir_ + "overwrite-pinned-single-page";
    auto storage = IndexFactory::CreateStorage("BufferStorage");
    auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, storage->init({}));
    ASSERT_EQ(0, storage->open(path, true));
    ASSERT_EQ(0, streamer->init(*index_meta_ptr_, {}));
    ASSERT_EQ(0, streamer->open(storage));
    auto ctx = streamer->create_context();
    auto provider = streamer->create_provider();
    const IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
    std::array<float, dim> v1{}, v7{};
    v1.fill(1.0f);
    v7.fill(7.0f);
    ASSERT_EQ(0, streamer->add_with_id_impl(0, v1.data(), qmeta, ctx));

    auto buffer_pool = storage->vec_buffer_pool();
    auto seg = storage->get(std::string(FLAT_SEGMENT_FEATURES_SEG_ID) + "1");
    const block_id_t target_page =
        static_cast<block_id_t>(seg->data_offset() / kVectorPageSize);
    char *pinned_page = nullptr;
    ASSERT_TRUE(buffer_pool->acquire_pages(&target_page, 1, &pinned_page));
    const auto unpin =
        ScopeGuard::Make([&] { buffer_pool->release_pages(&target_page, 1); });
    test::WithBudgetHeadroom(kTinyHeadroom, [&] {
      EXPECT_EQ(0, streamer->add_with_id_impl(0, v7.data(), qmeta, ctx));
    });
    IndexStorage::MemoryBlock check;
    ASSERT_EQ(0, provider->get_vector(0, check));
    EXPECT_EQ(0, std::memcmp(v7.data(), check.data(), sizeof(v7)));
    check.reset();
    provider.reset();
    ctx.reset();
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());
  }

  // Part 2: Vector-pinned + key-cold cross-page overwrite fails atomically at
  // 64 B headroom, preserving old bytes, then retries and persists.
  {
    constexpr size_t kMidDim = 512;  // 2 KiB/vec * 32 rows = 64 KiB/block
    const std::string path = dir_ + "overwrite-cross-page-pinned";
    IndexMeta mid_meta(IndexMeta::DT_FP32, kMidDim);
    mid_meta.set_metric("SquaredEuclidean", 0, Params{});
    const IndexQueryMeta mid_qmeta(IndexMeta::DT_FP32, kMidDim);
    auto storage = IndexFactory::CreateStorage("BufferStorage");
    auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, storage->init({}));
    ASSERT_EQ(0, storage->open(path, true));
    ASSERT_EQ(0, streamer->init(mid_meta, {}));
    ASSERT_EQ(0, streamer->open(storage));
    auto ctx = streamer->create_context();
    auto provider = streamer->create_provider();
    std::vector<float> v1(kMidDim, 1.0f), v7(kMidDim, 7.0f);
    ASSERT_EQ(0, streamer->add_with_id_impl(0, v1.data(), mid_qmeta, ctx));
    ASSERT_EQ(0, streamer->flush(0));
    test::DrainEvictablePages();
    IndexStorage::MemoryBlock vec_pin;
    ASSERT_EQ(0, provider->get_vector(0, vec_pin));
    test::WithBudgetHeadroom(kTinyHeadroom, [&] {
      EXPECT_EQ(IndexError_NoMemory,
                streamer->add_with_id_impl(0, v7.data(), mid_qmeta, ctx));
    });
    vec_pin.reset();
    IndexStorage::MemoryBlock check;
    ASSERT_EQ(0, provider->get_vector(0, check));
    EXPECT_EQ(0, std::memcmp(v1.data(), check.data(), v1.size() * sizeof(float)));
    check.reset();
    ASSERT_EQ(0, streamer->add_with_id_impl(0, v7.data(), mid_qmeta, ctx));
    provider.reset();
    ctx.reset();
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());
  }

  // Part 3: Wide cross-page overwrite (>= 64 KiB for key-change with id_map=on;
  // 24 KiB for id_map=off) fails atomically on OOM, preserves raw bytes,
  // revision, key, and single/batch/iterator reads, then retries & persists.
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
      ASSERT_EQ(0,
                streamer->add_impl(initial_key0, old_v0.data(), wide_qmeta, ctx));
      ASSERT_EQ(0, streamer->add_impl(1u, v1.data(), wide_qmeta, ctx));
    } else {
      ASSERT_EQ(0, streamer->add_with_id_impl(0u, old_v0.data(), wide_qmeta, ctx));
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
      const std::array<uint64_t, 2> keys = {k0, 1u};
      std::vector<IndexStorage::MemoryBlock> batch;
      ASSERT_EQ(0, prov->get_vectors(keys.data(), 2u, batch));
      EXPECT_EQ(0, std::memcmp(exp0.data(), batch[0].data(), wide_bytes));
      EXPECT_EQ(0, std::memcmp(v1.data(), batch[1].data(), wide_bytes));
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
    ASSERT_NO_FATAL_FAILURE(verify_readers(*streamer, initial_key0, old_v0));

    auto features = storage->get(FLAT_SEGMENT_FEATURES_SEG_ID + "1");
    auto *flat = dynamic_cast<FlatStreamer<32> *>(streamer.get());
    const auto revision = streamer->stats().revision_id();
    std::vector<float> readback(wide_dim);
    auto run_oom = [&] {
      EXPECT_EQ(IndexError_NoMemory,
                streamer->add_with_id_impl(0u, new_v0.data(), wide_qmeta, ctx));
      ASSERT_EQ(wide_bytes, features->fetch(0, readback.data(), wide_bytes));
      EXPECT_EQ(0, std::memcmp(old_v0.data(), readback.data(), wide_bytes));
    };
    if (use_id_map) {
      ASSERT_NO_FATAL_FAILURE(WithTwoAvailableBufferPages(run_oom));
    } else {
      test::WithBudgetHeadroom(kVectorPageSize, run_oom);
    }
    features.reset();
    uint64_t stored_key = kInvalidKey;
    ASSERT_EQ(0, flat->entity().get_key(0u, &stored_key));
    EXPECT_EQ(initial_key0, stored_key);
    EXPECT_EQ(revision, streamer->stats().revision_id());
    if (use_id_map) {
      IndexStorage::MemoryBlock missing;
      EXPECT_EQ(IndexError_NoExist,
                streamer->create_provider()->get_vector(0u, missing));
    }
    ASSERT_NO_FATAL_FAILURE(verify_readers(*streamer, initial_key0, old_v0));

    // Retry succeeds, updates key 42->0 (when id_map=on), and persists reopen.
    ASSERT_EQ(0, streamer->add_with_id_impl(0u, new_v0.data(), wide_qmeta, ctx));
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

#if !defined(_WIN32)
TEST_F(FlatStreamerTest, OpensExistingIndexViaShortPathFromDeepDirectory) {
  namespace fs = std::filesystem;
  const auto original_directory = fs::current_path();
  const auto source = original_directory / dir_ / "index";
  const auto deep_root = original_directory / dir_ / "deep";
  const size_t target_depth = PATH_MAX - 128;
  size_t depth = deep_root.native().size();
  if (depth >= target_depth) GTEST_SKIP() << "Test directory already too deep";
  ASSERT_TRUE(fs::create_directories(deep_root));

  auto &budget = PoolPayloadBudget::get_instance();
  const size_t previous_capacity = budget.capacity();
  ASSERT_EQ(0, budget.init(64UL << 20));
  const auto restore_budget =
      ScopeGuard::Make([&] { EXPECT_EQ(0, budget.init(previous_capacity)); });
  auto storage = IndexFactory::CreateStorage("BufferStorage");
  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_NE(nullptr, storage);
  ASSERT_NE(nullptr, streamer);
  const size_t dimension = std::max<size_t>(16384, kVectorPageSize);
  IndexMeta meta(IndexMeta::DT_FP32, dimension);
  meta.set_metric("SquaredEuclidean", 0, Params());
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(FileHelper::PathToUtf8(source), true));
  ASSERT_EQ(0, streamer->init(meta, {}));
  ASSERT_EQ(0, streamer->open(storage));
  auto context = streamer->create_context();
  ASSERT_NE(nullptr, context);
  const IndexQueryMeta query_meta(IndexMeta::DT_FP32, dimension);
  std::vector<float> row(dimension, 7.0f);
  ASSERT_EQ(0, streamer->add_with_id_impl(0, row.data(), query_meta, context));
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());

  const std::string relative_index(156, 'i');
  bool index_moved = false;
  const auto restore_directory = ScopeGuard::Make([&] {
    if (index_moved) EXPECT_EQ(0, unlink(relative_index.c_str()));
    std::error_code error;
    fs::current_path(original_directory, error);
    EXPECT_FALSE(error);
  });
  fs::current_path(deep_root);
  // Resolve each component relative to the current directory so the full path
  // is never passed to a system call while creating the fixture.
  while (depth + 1 < target_depth) {
    const std::string component(std::min<size_t>(200, target_depth - depth - 1),
                                'd');
    ASSERT_TRUE(fs::create_directory(component));
    fs::current_path(component);
    depth += component.size() + 1;
  }
  fs::rename(source, relative_index);
  index_moved = true;
  std::error_code error;
  EXPECT_FALSE(fs::exists(fs::current_path() / relative_index, error));
  ASSERT_EQ(std::errc::filename_too_long, error);
  ASSERT_TRUE(fs::is_regular_file(relative_index));

  for (bool writable : {false, true, false}) {
    ASSERT_EQ(0, storage->open(relative_index, writable));
    ASSERT_EQ(0, streamer->open(storage));
    auto provider = streamer->create_provider();
    ASSERT_NE(nullptr, provider);
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0, provider->get_vector(0, block));
    EXPECT_EQ(
        0, std::memcmp(row.data(), block.data(), row.size() * sizeof(float)));
    block.reset();
    provider.reset();
    if (writable) {
      context = streamer->create_context();
      ASSERT_NE(nullptr, context);
      std::fill(row.begin(), row.end(), 9.0f);
      ASSERT_EQ(0,
                streamer->add_with_id_impl(0, row.data(), query_meta, context));
    }
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());
  }
}

#endif

TEST_F(FlatStreamerTest, DumpReportsDeferredBufferPoolReadFailure) {
  auto &pool = PoolPayloadBudget::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  auto restore =
      ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous_capacity)); });

  const std::array<float, dim> vector{};
  IndexQueryMeta query_meta(IndexMeta::DT_FP32, dim);
  for (const auto major_order : {IndexMeta::MO_ROW, IndexMeta::MO_COLUMN}) {
    SCOPED_TRACE(major_order);
    auto backing = IndexFactory::CreateStorage("BufferStorage");
    ASSERT_NE(nullptr, backing);
    auto storage = std::make_shared<FailingFlatStorage>(backing);
    ASSERT_EQ(0, storage->init({}));
    const auto path = dir_ + "dump-" + std::to_string(major_order);
    ASSERT_EQ(0, storage->open(path, true));

    auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_NE(nullptr, streamer);
    IndexMeta meta(*index_meta_ptr_);
    meta.set_major_order(major_order);
    ASSERT_EQ(0, streamer->init(meta, {}));
    ASSERT_EQ(0, streamer->open(storage));
    auto context = streamer->create_context();
    ASSERT_NE(nullptr, context);
    // The last row starts a second Flat block.
    for (uint32_t id = 0; id < 33; ++id) {
      ASSERT_EQ(0, streamer->add_with_id_impl(id, vector.data(), query_meta,
                                              context));
    }

    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(nullptr, dumper);
    ASSERT_EQ(0, dumper->create(path + "-row-error"));
    storage->fail_fetch(sizeof(vector), 1);
    EXPECT_EQ(IndexError_NoMemory, streamer->dump(dumper));
    dumper.reset();

    dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(nullptr, dumper);
    ASSERT_EQ(0, dumper->create(path + "-next-block-error"));
    storage->fail_fetch(sizeof(BlockHeader), 2);
    EXPECT_EQ(IndexError_NoMemory, streamer->dump(dumper));
    dumper.reset();

    dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(nullptr, dumper);
    ASSERT_EQ(0, dumper->create(path + "-retry"));
    ASSERT_EQ(0, streamer->dump(dumper));
    ASSERT_EQ(0, dumper->close());
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());
  }
}

TEST_F(FlatStreamerTest,
       DumpReportsNoMemoryWhenIteratorCreationExhaustsBudget) {
  test::ScopedBudget budget_guard(64UL << 20);
  for (const auto major_order : {IndexMeta::MO_ROW, IndexMeta::MO_COLUMN}) {
    SCOPED_TRACE(major_order);
    const std::string path =
        dir_ + "dump-empty-oom-" + std::to_string(major_order);
    IndexMeta meta(*index_meta_ptr_);
    meta.set_major_order(major_order);

    {
      auto create_storage = IndexFactory::CreateStorage("BufferStorage");
      auto create_streamer = IndexFactory::CreateStreamer("FlatStreamer");
      ASSERT_NE(nullptr, create_storage);
      ASSERT_NE(nullptr, create_streamer);
      ASSERT_EQ(0, create_storage->init({}));
      ASSERT_EQ(0, create_storage->open(path, true));
      ASSERT_EQ(0, create_streamer->init(meta, {}));
      ASSERT_EQ(0, create_streamer->open(create_storage));
      ASSERT_EQ(0, create_streamer->flush(0));
      ASSERT_EQ(0, create_streamer->close());
      ASSERT_EQ(0, create_storage->close());
    }

    auto read_storage = IndexFactory::CreateStorage("BufferReadStorage");
    auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_NE(nullptr, read_storage);
    ASSERT_NE(nullptr, streamer);
    ASSERT_EQ(0, read_storage->init({}));
    ASSERT_EQ(0, read_storage->open(path, false));
    ASSERT_EQ(0, streamer->init(meta, {}));
    ASSERT_EQ(0, streamer->open(read_storage));

    auto provider = streamer->create_provider();
    ASSERT_NE(nullptr, provider);

    test::WithBudgetHeadroom(0, [&] {
      auto iter = provider->create_iterator();
      ASSERT_NE(nullptr, iter);
      EXPECT_FALSE(iter->is_valid());
      EXPECT_EQ(IndexError_NoMemory, iter->status());

      auto oom_dumper = IndexFactory::CreateDumper("FileDumper");
      ASSERT_NE(nullptr, oom_dumper);
      ASSERT_EQ(0, oom_dumper->create(path + "-oom"));
      EXPECT_EQ(IndexError_NoMemory, streamer->dump(oom_dumper));
    });

    auto retry_dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(nullptr, retry_dumper);
    ASSERT_EQ(0, retry_dumper->create(path + "-retry"));
    ASSERT_EQ(0, streamer->dump(retry_dumper));
    ASSERT_EQ(0, retry_dumper->close());

    provider.reset();
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, read_storage->close());
  }
}

TEST_F(FlatStreamerTest,
       OverwritePreparationFailureLeavesOldAndUnrelatedRowsReadable) {
  auto &budget = PoolPayloadBudget::get_instance();
  const size_t previous_capacity = budget.capacity();
  ASSERT_EQ(0, budget.init(64UL << 20));
  const auto restore_budget =
      ScopeGuard::Make([&] { EXPECT_EQ(0, budget.init(previous_capacity)); });

  const IndexQueryMeta meta(IndexMeta::DT_FP32, dim);
  std::array<float, dim> row0, row1, updated;
  row0.fill(1.0f);
  row1.fill(2.0f);
  updated.fill(9.0f);

  for (const bool use_id_map : {true, false}) {
    for (const bool fallback_write_batch : {false, true}) {
      SCOPED_TRACE(use_id_map);
      SCOPED_TRACE(fallback_write_batch);
      auto backing = IndexFactory::CreateStorage("BufferStorage");
      auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
      ASSERT_NE(nullptr, backing);
      ASSERT_NE(nullptr, streamer);
      auto storage = std::make_shared<FailingFlatStorage>(backing);
      ASSERT_EQ(0, storage->init({}));
      const std::string path = dir_ + "overwrite-prep-" +
                               std::to_string(use_id_map) + "-" +
                               std::to_string(fallback_write_batch);
      ASSERT_EQ(0, storage->open(path, true));
      Params params;
      params.set(PARAM_FLAT_USE_ID_MAP, use_id_map);
      ASSERT_EQ(0, streamer->init(*index_meta_ptr_, params));
      ASSERT_EQ(0, streamer->open(storage));
      auto context = streamer->create_context();
      auto provider = streamer->create_provider();
      ASSERT_NE(nullptr, context);
      ASSERT_NE(nullptr, provider);

      const uint64_t key0 = use_id_map ? 42u : 0u;
      const uint64_t key1 = use_id_map ? 43u : 1u;
      ASSERT_EQ(0, streamer->add_impl(key0, row0.data(), meta, context));
      ASSERT_EQ(0, streamer->add_impl(key1, row1.data(), meta, context));

      constexpr auto kWait = std::chrono::seconds(5);
      std::promise<void> paused;
      auto paused_future = paused.get_future();
      std::promise<void> resume;
      auto resume_future = resume.get_future();
      bool resumed = false;
      const auto unblock = ScopeGuard::Make([&] {
        if (!resumed) resume.set_value();
      });

      if (fallback_write_batch) {
        storage->set_disable_prepare_write(true);
        storage->set_before_write_batch([&] {
          paused.set_value();
          resume_future.wait();
          return false;
        });
      } else {
        storage->set_before_prepare_write([&] {
          paused.set_value();
          resume_future.wait();
          return IndexError_NoMemory;
        });
      }
      const auto clear_hooks = ScopeGuard::Make([&] {
        storage->set_before_prepare_write({});
        storage->set_before_write_batch({});
        storage->set_disable_prepare_write(false);
      });

      auto writer = std::async(std::launch::async, [&] {
        return streamer->add_with_id_impl(0, updated.data(), meta, context);
      });
      ASSERT_EQ(std::future_status::ready, paused_future.wait_for(kWait));

      // Unrelated row 1 in the same block must remain readable even while row 0
      // is preparing (or failing in the fallback write_batch path).
      IndexStorage::MemoryBlock block;
      ASSERT_EQ(0, provider->get_vector(key1, block));
      ASSERT_NE(nullptr, block.data());
      EXPECT_EQ(0, std::memcmp(row1.data(), block.data(), sizeof(row1)));

      std::vector<IndexStorage::MemoryBlock> batch;
      ASSERT_EQ(0, provider->get_vectors(&key1, 1, batch));
      ASSERT_EQ(1u, batch.size());
      EXPECT_EQ(0, std::memcmp(row1.data(), batch[0].data(), sizeof(row1)));

      if (!fallback_write_batch) {
        // Before page preparation completes, the old row itself and full scans
        // must also remain readable.
        ASSERT_EQ(0, provider->get_vector(key0, block));
        ASSERT_NE(nullptr, block.data());
        EXPECT_EQ(0, std::memcmp(row0.data(), block.data(), sizeof(row0)));

        const uint64_t both[] = {key0, key1};
        ASSERT_EQ(0, provider->get_vectors(both, 2, batch));
        ASSERT_EQ(2u, batch.size());
        EXPECT_EQ(0, std::memcmp(row0.data(), batch[0].data(), sizeof(row0)));
        EXPECT_EQ(0, std::memcmp(row1.data(), batch[1].data(), sizeof(row1)));

        auto iter = provider->create_iterator();
        ASSERT_NE(nullptr, iter);
        ASSERT_TRUE(iter->is_valid());
        EXPECT_EQ(key0, iter->key());
        ASSERT_NE(nullptr, iter->data());
        EXPECT_EQ(0, std::memcmp(row0.data(), iter->data(), sizeof(row0)));
        iter->next();
        ASSERT_TRUE(iter->is_valid());
        EXPECT_EQ(key1, iter->key());
        ASSERT_NE(nullptr, iter->data());
        EXPECT_EQ(0, std::memcmp(row1.data(), iter->data(), sizeof(row1)));
        iter->next();
        EXPECT_FALSE(iter->is_valid());
        EXPECT_EQ(0, iter->status());

        auto search_ctx = streamer->create_context();
        ASSERT_NE(nullptr, search_ctx);
        search_ctx->set_topk(2);
        ASSERT_EQ(0, streamer->search_bf_impl(row0.data(), meta, search_ctx));
        ASSERT_EQ(2u, search_ctx->result().size());
        EXPECT_EQ(key0, search_ctx->result()[0].key());
      }

      resume.set_value();
      resumed = true;
      ASSERT_EQ(std::future_status::ready, writer.wait_for(kWait));
      EXPECT_EQ(IndexError_NoMemory, writer.get());

      // After preparation failure, both row 0 (old value) and row 1 are intact.
      ASSERT_EQ(0, provider->get_vector(key0, block));
      EXPECT_EQ(0, std::memcmp(row0.data(), block.data(), sizeof(row0)));
      ASSERT_EQ(0, provider->get_vector(key1, block));
      EXPECT_EQ(0, std::memcmp(row1.data(), block.data(), sizeof(row1)));
      if (use_id_map) {
        EXPECT_EQ(IndexError_NoExist, provider->get_vector(0, block));
      }

      batch.clear();
      block.reset();
      provider.reset();
      context.reset();
      ASSERT_EQ(0, streamer->close());
      ASSERT_EQ(0, storage->close());
    }
  }
}

TEST_F(FlatStreamerTest,
       OverwriteCommitScopesConflictAndPreservesKeyValuePairing) {
  auto &budget = PoolPayloadBudget::get_instance();
  const size_t previous_capacity = budget.capacity();
  ASSERT_EQ(0, budget.init(64UL << 20));
  const auto restore_budget =
      ScopeGuard::Make([&] { EXPECT_EQ(0, budget.init(previous_capacity)); });

  const IndexQueryMeta meta(IndexMeta::DT_FP32, dim);
  std::array<float, dim> row0, row1, row32, updated;
  row0.fill(1.0f);
  row1.fill(2.0f);
  row32.fill(5.0f);
  updated.fill(9.0f);

  for (const bool pause_after_bytes : {false, true}) {
    SCOPED_TRACE(pause_after_bytes);
    auto backing = IndexFactory::CreateStorage("BufferStorage");
    auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_NE(nullptr, backing);
    ASSERT_NE(nullptr, streamer);
    auto storage = std::make_shared<FailingFlatStorage>(backing);
    ASSERT_EQ(0, storage->init({}));
    ASSERT_EQ(0, storage->open(dir_ + "overwrite-commit-" +
                                   std::to_string(pause_after_bytes),
                               true));
    ASSERT_EQ(0, streamer->init(*index_meta_ptr_, {}));
    ASSERT_EQ(0, streamer->open(storage));
    auto context = streamer->create_context();
    auto provider = streamer->create_provider();
    auto *flat = dynamic_cast<FlatStreamer<32> *>(streamer.get());
    ASSERT_NE(nullptr, context);
    ASSERT_NE(nullptr, provider);
    ASSERT_NE(nullptr, flat);

    constexpr uint64_t kOldKey = 42;
    constexpr uint64_t kRow1Key = 43;
    constexpr uint64_t kBlock1Key = 200;
    ASSERT_EQ(0, streamer->add_impl(kOldKey, row0.data(), meta, context));
    ASSERT_EQ(0, streamer->add_impl(kRow1Key, row1.data(), meta, context));
    std::array<float, dim> filler;
    for (uint32_t i = 2; i < 32; ++i) {
      filler.fill(static_cast<float>(10 + i));
      ASSERT_EQ(0, streamer->add_impl(100 + i, filler.data(), meta, context));
    }
    ASSERT_EQ(0, streamer->add_impl(kBlock1Key, row32.data(), meta, context));

    // Position an iterator on row 1 in the SAME block 0 before pausing row 0's
    // commit: row 1 must stay readable across both commit windows.
    auto row1_iter = provider->create_iterator();
    ASSERT_NE(nullptr, row1_iter);
    ASSERT_TRUE(row1_iter->is_valid());
    row1_iter->next();
    ASSERT_TRUE(row1_iter->is_valid());

    // Position an iterator on block 1 before pausing block 0's commit.
    auto block1_iter = provider->create_iterator();
    ASSERT_NE(nullptr, block1_iter);
    for (uint32_t i = 0; i < 32; ++i) {
      ASSERT_TRUE(block1_iter->is_valid());
      block1_iter->next();
    }
    ASSERT_TRUE(block1_iter->is_valid());

    // Position another iterator on row 0 and observe its old key before commit.
    auto observed_row0_iter = provider->create_iterator();
    ASSERT_NE(nullptr, observed_row0_iter);
    ASSERT_TRUE(observed_row0_iter->is_valid());
    ASSERT_EQ(kOldKey, observed_row0_iter->key());

    constexpr auto kWait = std::chrono::seconds(5);
    std::promise<void> commit_paused;
    auto commit_paused_future = commit_paused.get_future();
    std::promise<void> resume_commit;
    auto resume_commit_future = resume_commit.get_future();
    bool resumed = false;
    const auto unblock = ScopeGuard::Make([&] {
      if (!resumed) resume_commit.set_value();
    });
    auto pause_hook = [&] {
      commit_paused.set_value();
      resume_commit_future.wait();
    };
    if (pause_after_bytes) {
      storage->set_after_commit_write(pause_hook);
    } else {
      storage->set_before_commit_write(pause_hook);
    }
    const auto clear_hooks = ScopeGuard::Make([&] {
      storage->set_before_commit_write({});
      storage->set_after_commit_write({});
    });

    auto writer = std::async(std::launch::async, [&] {
      return streamer->add_with_id_impl(0, updated.data(), meta, context);
    });
    ASSERT_EQ(std::future_status::ready, commit_paused_future.wait_for(kWait));

    // Unrelated row 1 in the same block and row 32 in block 1 stay readable
    // across single read, batch read, and iterator positioned on row 1.
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0, provider->get_vector(kRow1Key, block));
    EXPECT_EQ(0, std::memcmp(row1.data(), block.data(), sizeof(row1)));
    const uint64_t unrelated[] = {kRow1Key, kBlock1Key};
    std::vector<IndexStorage::MemoryBlock> batch;
    ASSERT_EQ(0, provider->get_vectors(unrelated, 2, batch));
    ASSERT_EQ(2u, batch.size());
    EXPECT_EQ(0, std::memcmp(row1.data(), batch[0].data(), sizeof(row1)));
    EXPECT_EQ(0, std::memcmp(row32.data(), batch[1].data(), sizeof(row32)));
    EXPECT_EQ(kRow1Key, row1_iter->key());
    ASSERT_NE(nullptr, row1_iter->data());
    EXPECT_EQ(0, std::memcmp(row1.data(), row1_iter->data(), sizeof(row1)));
    EXPECT_EQ(0, row1_iter->status());

    // Filtered full scan and grouped full scan keeping only row 1 in the SAME
    // block 0 must succeed while row 0 is paused in either commit window.
    {
      auto scan_ctx = streamer->create_context();
      ASSERT_NE(nullptr, scan_ctx);
      IndexFilter keep_row1;
      keep_row1.set([](uint64_t key) { return key != kRow1Key; });
      scan_ctx->set_filter(keep_row1);
      scan_ctx->set_topk(4);
      ASSERT_EQ(0, streamer->search_impl(row1.data(), meta, scan_ctx));
      ASSERT_EQ(1u, scan_ctx->result().size());
      EXPECT_EQ(kRow1Key, scan_ctx->result()[0].key());

      IndexGroupBy group_by;
      group_by.set([](uint64_t) { return std::string("g0"); });
      scan_ctx->set_group_by(group_by);
      scan_ctx->set_group_params(2, 2);
      ASSERT_EQ(0, streamer->search_impl(row1.data(), meta, scan_ctx));
      ASSERT_EQ(1u, scan_ctx->group_result().size());
      ASSERT_EQ(1u, scan_ctx->group_result()[0].docs().size());
      EXPECT_EQ(kRow1Key, scan_ctx->group_result()[0].docs()[0].key());
    }

    // Unrelated block 1 stays scannable during block 0's commit.
    EXPECT_EQ(kBlock1Key, block1_iter->key());
    ASSERT_NE(nullptr, block1_iter->data());
    EXPECT_EQ(0, std::memcmp(row32.data(), block1_iter->data(), sizeof(row32)));
    EXPECT_EQ(0, block1_iter->status());
    uint64_t block1_live_key = kInvalidKey;
    ASSERT_EQ(0, flat->entity().get_live_keys_in_block(32, 1, &block1_live_key));
    EXPECT_EQ(kBlock1Key, block1_live_key);

    // Affected row 0 must never expose a mismatched key/value pair during
    // commit (even after storage bytes already hold new key=0, vec=9.0).
    EXPECT_EQ(IndexError_Busy, provider->get_vector(kOldKey, block));
    EXPECT_EQ(nullptr, block.data());
    EXPECT_EQ(IndexError_NoExist, provider->get_vector(0, block));
    EXPECT_EQ(nullptr, observed_row0_iter->data());
    EXPECT_EQ(IndexError_Busy, observed_row0_iter->status());
    auto fresh_row0_iter = provider->create_iterator();
    ASSERT_NE(nullptr, fresh_row0_iter);
    EXPECT_FALSE(fresh_row0_iter->is_valid());
    EXPECT_EQ(IndexError_Busy, fresh_row0_iter->status());
    std::array<uint64_t, 32> block0_keys{};
    EXPECT_EQ(IndexError_Busy,
              flat->entity().get_live_keys_in_block(0, 32, block0_keys.data()));

    resume_commit.set_value();
    resumed = true;
    ASSERT_EQ(std::future_status::ready, writer.wait_for(kWait));
    ASSERT_EQ(0, writer.get());

    // After commit completes, row 0 exposes the new key/vector pair cleanly.
    EXPECT_EQ(IndexError_NoExist, provider->get_vector(kOldKey, block));
    ASSERT_EQ(0, provider->get_vector(0, block));
    EXPECT_EQ(0, std::memcmp(updated.data(), block.data(), sizeof(updated)));

    // Same-key overwrite on row 0 (0 -> 0) paused mid-commit: a fresh iterator
    // starting at row 0 (as used by Index::merge) can inspect key 0, filter it
    // out, advance to row 1, and read row 1 cleanly, while reading row 0's data
    // still returns Busy.
    {
      std::promise<void> same_key_paused;
      auto same_key_paused_future = same_key_paused.get_future();
      std::promise<void> resume_same_key;
      auto resume_same_key_future = resume_same_key.get_future();
      bool same_resumed = false;
      const auto same_unblock = ScopeGuard::Make([&] {
        if (!same_resumed) resume_same_key.set_value();
      });
      auto same_hook = [&] {
        same_key_paused.set_value();
        resume_same_key_future.wait();
      };
      if (pause_after_bytes) {
        storage->set_after_commit_write(same_hook);
      } else {
        storage->set_before_commit_write(same_hook);
      }
      std::array<float, dim> updated2;
      updated2.fill(11.0f);
      auto writer2 = std::async(std::launch::async, [&] {
        return streamer->add_with_id_impl(0, updated2.data(), meta, context);
      });
      ASSERT_EQ(std::future_status::ready,
                same_key_paused_future.wait_for(kWait));

      auto merge_iter = provider->create_iterator();
      ASSERT_NE(nullptr, merge_iter);
      ASSERT_TRUE(merge_iter->is_valid());
      EXPECT_EQ(0u, merge_iter->key());
      merge_iter->next();
      ASSERT_TRUE(merge_iter->is_valid());
      EXPECT_EQ(kRow1Key, merge_iter->key());
      ASSERT_NE(nullptr, merge_iter->data());
      EXPECT_EQ(0, std::memcmp(row1.data(), merge_iter->data(), sizeof(row1)));
      EXPECT_EQ(0, merge_iter->status());

      auto row0_data_iter = provider->create_iterator();
      ASSERT_NE(nullptr, row0_data_iter);
      ASSERT_TRUE(row0_data_iter->is_valid());
      EXPECT_EQ(0u, row0_data_iter->key());
      EXPECT_EQ(nullptr, row0_data_iter->data());
      EXPECT_EQ(IndexError_Busy, row0_data_iter->status());

      // Grouped full scan filter callback must NOT run under key_info_map_lock_:
      // verify that unblocking the paused post-commit writer from inside the
      // filter callback lets the writer acquire key_info_map_lock_ and complete
      // before the filter callback returns.
      {
        auto group_ctx = streamer->create_context();
        ASSERT_NE(nullptr, group_ctx);
        std::atomic<bool> unblocked{false};
        IndexFilter unblocking_filter;
        unblocking_filter.set([&](uint64_t key) {
          if (!unblocked.exchange(true)) {
            resume_same_key.set_value();
            same_resumed = true;
            EXPECT_EQ(std::future_status::ready, writer2.wait_for(kWait));
          }
          return key != kRow1Key;
        });
        group_ctx->set_filter(unblocking_filter);
        IndexGroupBy group_by;
        group_by.set([](uint64_t) { return std::string("g0"); });
        group_ctx->set_group_by(group_by);
        group_ctx->set_group_params(2, 2);
        ASSERT_EQ(0, streamer->search_impl(row1.data(), meta, group_ctx));
        ASSERT_EQ(1u, group_ctx->group_result().size());
        ASSERT_EQ(1u, group_ctx->group_result()[0].docs().size());
        EXPECT_EQ(kRow1Key, group_ctx->group_result()[0].docs()[0].key());
        EXPECT_TRUE(unblocked.load());
      }

      merge_iter.reset();
      row0_data_iter.reset();
      if (!same_resumed) {
        resume_same_key.set_value();
        same_resumed = true;
      }
      ASSERT_EQ(std::future_status::ready, writer2.wait_for(kWait));
      ASSERT_EQ(0, writer2.get());
      storage->set_before_commit_write({});
      storage->set_after_commit_write({});
      updated = updated2;
    }
    auto after_iter = provider->create_iterator();
    ASSERT_NE(nullptr, after_iter);
    ASSERT_TRUE(after_iter->is_valid());
    EXPECT_EQ(0u, after_iter->key());
    ASSERT_NE(nullptr, after_iter->data());
    EXPECT_EQ(0, std::memcmp(updated.data(), after_iter->data(), sizeof(updated)));

    batch.clear();
    block.reset();
    row1_iter.reset();
    block1_iter.reset();
    observed_row0_iter.reset();
    fresh_row0_iter.reset();
    after_iter.reset();
    provider.reset();
    context.reset();
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());
  }

  // Hole-fill overwrite on row 0 (kInvalidKey -> 0) paused in both commit
  // windows: row 1 remains readable via point read and filtered full scan,
  // while an unfiltered provider iterator positioned at row 0 reports Busy
  // until the overwrite completes and then reads both rows cleanly.
  for (const bool pause_after_bytes : {false, true}) {
    SCOPED_TRACE(pause_after_bytes);
    auto base = IndexFactory::CreateStorage("BufferStorage");
    auto storage = std::make_shared<FailingFlatStorage>(base);
    auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, storage->init({}));
    ASSERT_EQ(0, storage->open(dir_ + "overwrite-hole-fill-merge-" +
                                   std::to_string(pause_after_bytes),
                               true));
    ASSERT_EQ(0, streamer->init(*index_meta_ptr_, {}));
    ASSERT_EQ(0, streamer->open(storage));
    auto context = streamer->create_context();
    auto provider = streamer->create_provider();

    // Write ID 1 first, leaving row 0 as a kInvalidKey hole.
    ASSERT_EQ(0, streamer->add_with_id_impl(1, row1.data(), meta, context));

    constexpr auto kWait = std::chrono::seconds(5);
    std::promise<void> paused;
    auto paused_future = paused.get_future();
    std::promise<void> resume;
    auto resume_future = resume.get_future();
    bool resumed = false;
    const auto unblock = ScopeGuard::Make([&] {
      if (!resumed) resume.set_value();
    });
    auto hook = [&] {
      paused.set_value();
      resume_future.wait();
    };
    if (pause_after_bytes) {
      storage->set_after_commit_write(hook);
    } else {
      storage->set_before_commit_write(hook);
    }
    const auto clear_hooks = ScopeGuard::Make([&] {
      storage->set_before_commit_write({});
      storage->set_after_commit_write({});
    });

    auto writer = std::async(std::launch::async, [&] {
      return streamer->add_with_id_impl(0, updated.data(), meta, context);
    });
    ASSERT_EQ(std::future_status::ready, paused_future.wait_for(kWait));

    IndexStorage::MemoryBlock row1_block;
    ASSERT_EQ(0, provider->get_vector(1u, row1_block));
    EXPECT_EQ(0, std::memcmp(row1.data(), row1_block.data(), sizeof(row1)));
    row1_block.reset();

    auto busy_iter = provider->create_iterator();
    ASSERT_NE(nullptr, busy_iter);
    EXPECT_FALSE(busy_iter->is_valid());
    EXPECT_EQ(IndexError_Busy, busy_iter->status());
    busy_iter.reset();

    resume.set_value();
    resumed = true;
    ASSERT_EQ(std::future_status::ready, writer.wait_for(kWait));
    ASSERT_EQ(0, writer.get());

    auto retry_iter = provider->create_iterator();
    ASSERT_NE(nullptr, retry_iter);
    std::vector<uint64_t> seen_keys;
    while (retry_iter->is_valid()) {
      ASSERT_EQ(0, retry_iter->status());
      const uint64_t k = retry_iter->key();
      const void *vec = retry_iter->data();
      ASSERT_EQ(0, retry_iter->status());
      ASSERT_NE(nullptr, vec);
      seen_keys.push_back(k);
      retry_iter->next();
    }
    EXPECT_EQ(0, retry_iter->status());
    EXPECT_EQ((std::vector<uint64_t>{0u, 1u}), seen_keys);
    retry_iter.reset();

    provider.reset();
    context.reset();
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());
  }

  // Concurrent pairing check: repeated same-row overwrites must never let a
  // reader observe a torn vector or mismatched key/value pair.
  {
    auto storage = IndexFactory::CreateStorage("BufferStorage");
    auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, storage->init({}));
    ASSERT_EQ(0, storage->open(dir_ + "overwrite-pairing-stress", true));
    ASSERT_EQ(0, streamer->init(*index_meta_ptr_, {}));
    ASSERT_EQ(0, streamer->open(storage));
    auto writer_ctx = streamer->create_context();
    auto provider = streamer->create_provider();
    ASSERT_NE(nullptr, writer_ctx);
    ASSERT_NE(nullptr, provider);

    ASSERT_EQ(0, streamer->add_with_id_impl(0, row0.data(), meta, writer_ctx));
    ASSERT_EQ(0, streamer->add_with_id_impl(1, row1.data(), meta, writer_ctx));

    std::atomic<bool> stop{false};
    std::atomic<int> mismatch{0};
    auto check_uniform = [](const float *data) -> float {
      const float first = data[0];
      for (size_t i = 1; i < dim; ++i) {
        if (data[i] != first) return -1.0f;
      }
      return first;
    };

    std::thread reader([&] {
      while (!stop.load(std::memory_order_acquire)) {
        IndexStorage::MemoryBlock block;
        int ret = provider->get_vector(0, block);
        if (ret == 0) {
          const float v = check_uniform(static_cast<const float *>(block.data()));
          if (v < 1.0f) mismatch.fetch_add(1, std::memory_order_relaxed);
        } else if (ret != IndexError_Busy) {
          mismatch.fetch_add(1, std::memory_order_relaxed);
        }
        ret = provider->get_vector(1, block);
        if (ret != 0 ||
            std::memcmp(row1.data(), block.data(), sizeof(row1)) != 0) {
          mismatch.fetch_add(1, std::memory_order_relaxed);
        }
        auto iter = provider->create_iterator();
        if (iter && iter->is_valid()) {
          const uint64_t k = iter->key();
          const void *d = iter->data();
          if (iter->status() == 0 && d != nullptr) {
            const float v = check_uniform(static_cast<const float *>(d));
            if (k != 0u || v < 1.0f) {
              mismatch.fetch_add(1, std::memory_order_relaxed);
            }
          }
        }
      }
    });

    std::array<float, dim> next_row;
    for (int iter = 1; iter <= 200; ++iter) {
      next_row.fill(static_cast<float>(iter));
      ASSERT_EQ(0,
                streamer->add_with_id_impl(0, next_row.data(), meta, writer_ctx));
    }
    stop.store(true, std::memory_order_release);
    reader.join();
    EXPECT_EQ(0, mismatch.load());

    provider.reset();
    writer_ctx.reset();
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());
  }
}

TEST_F(FlatStreamerTest,
       DisabledIdMapPreservesNonSequentialKeysAndExportedLookups) {
  auto &budget = PoolPayloadBudget::get_instance();
  const size_t previous_capacity = budget.capacity();
  ASSERT_EQ(0, budget.init(64UL << 20));
  const auto restore_budget =
      ScopeGuard::Make([&] { EXPECT_EQ(0, budget.init(previous_capacity)); });

  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
  const std::array<uint64_t, 3> stored_keys = {42u, 16392u, 7u};
  std::array<std::array<float, dim>, 4> rows;
  for (size_t i = 0; i < rows.size(); ++i) {
    rows[i].fill(static_cast<float>(i + 1));
  }

  for (const auto major_order : {IndexMeta::MO_ROW, IndexMeta::MO_COLUMN}) {
    for (const char *backend : {"MMapFileStorage", "BufferStorage"}) {
      SCOPED_TRACE(major_order);
      SCOPED_TRACE(backend);
      IndexMeta meta(*index_meta_ptr_);
      meta.set_major_order(major_order);
      Params no_id_map;
      no_id_map.set(PARAM_FLAT_USE_ID_MAP, false);

      const std::string stream_path =
          dir_ + "no-id-map-" + backend + "-" + std::to_string(major_order);
      auto storage = IndexFactory::CreateStorage(backend);
      auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
      ASSERT_NE(nullptr, storage);
      ASSERT_NE(nullptr, streamer);
      ASSERT_EQ(0, storage->init({}));
      ASSERT_EQ(0, storage->open(stream_path, true));
      ASSERT_EQ(0, streamer->init(meta, no_id_map));
      ASSERT_EQ(0, streamer->open(storage));
      auto ctx = streamer->create_context();
      ASSERT_NE(nullptr, ctx);

      // Appending unique non-sequential primary keys succeeds with ID map off,
      // while appending a duplicate primary key is rejected without adding rows.
      for (size_t i = 0; i < stored_keys.size(); ++i) {
        ASSERT_EQ(0, streamer->add_impl(stored_keys[i], rows[i].data(), qmeta,
                                        ctx));
      }
      EXPECT_EQ(IndexError_Duplicate,
                streamer->add_impl(16392u, rows[3].data(), qmeta, ctx));
      EXPECT_EQ(stored_keys.size(), streamer->create_provider()->count());

      // Full scan on the live streamer returns the persisted primary keys.
      ctx->set_topk(4);
      ASSERT_EQ(0, streamer->search_bf_impl(rows[0].data(), qmeta, ctx));
      ASSERT_EQ(3u, ctx->result().size());
      EXPECT_EQ(42u, ctx->result()[0].key());
      EXPECT_FLOAT_EQ(0.0f, ctx->result()[0].score());

      const std::string dump_path = stream_path + ".dumped";
      auto dumper = IndexFactory::CreateDumper("FileDumper");
      ASSERT_NE(nullptr, dumper);
      ASSERT_EQ(0, dumper->create(dump_path));
      ASSERT_EQ(0, streamer->dump(dumper));
      ASSERT_EQ(0, dumper->close());

      ctx.reset();
      ASSERT_EQ(0, streamer->close());
      ASSERT_EQ(0, storage->close());

      // Reopen the streamer with ID map off: reads locate by row number,
      // scans and iterators preserve persisted keys, and duplicate primary-key
      // appends remain rejected after reopen without growing the index.
      streamer = IndexFactory::CreateStreamer("FlatStreamer");
      ASSERT_EQ(0, streamer->init(meta, no_id_map));
      ASSERT_EQ(0, storage->open(stream_path, false));
      ASSERT_EQ(0, streamer->open(storage));
      {
        auto reopen_ctx = streamer->create_context();
        ASSERT_NE(nullptr, reopen_ctx);
        EXPECT_EQ(IndexError_Duplicate,
                  streamer->add_impl(16392u, rows[3].data(), qmeta, reopen_ctx));
        auto provider = streamer->create_provider();
        ASSERT_NE(nullptr, provider);
        EXPECT_EQ(stored_keys.size(), provider->count());
        IndexStorage::MemoryBlock block;
        for (uint32_t row = 0; row < stored_keys.size(); ++row) {
          ASSERT_EQ(0, provider->get_vector(row, block));
          EXPECT_EQ(0,
                    std::memcmp(rows[row].data(), block.data(), sizeof(rows[row])));
        }
        EXPECT_EQ(IndexError_NoExist, provider->get_vector(42u, block));
        EXPECT_EQ(IndexError_NoExist, provider->get_vector(16392u, block));

        auto iter = provider->create_iterator();
        ASSERT_NE(nullptr, iter);
        for (size_t i = 0; i < stored_keys.size(); ++i) {
          ASSERT_TRUE(iter->is_valid());
          EXPECT_EQ(stored_keys[i], iter->key());
          ASSERT_NE(nullptr, iter->data());
          EXPECT_EQ(0,
                    std::memcmp(rows[i].data(), iter->data(), sizeof(rows[i])));
          iter->next();
        }
        EXPECT_FALSE(iter->is_valid());
        EXPECT_EQ(0, iter->status());
      }
      ASSERT_EQ(0, streamer->close());
      ASSERT_EQ(0, storage->close());

      // Load the dumped index in FlatSearcher with ID map off: on-demand lookup
      // via the sorted mapping segment must match ID-map-enabled behavior.
      for (const char *read_backend :
           {"MMapFileReadStorage", "FileReadStorage", "BufferReadStorage"}) {
        SCOPED_TRACE(read_backend);
        auto read_storage = IndexFactory::CreateStorage(read_backend);
        ASSERT_NE(nullptr, read_storage);
        ASSERT_EQ(0, read_storage->init({}));
        ASSERT_EQ(0, read_storage->open(dump_path, false));
        auto searcher = IndexFactory::CreateSearcher("FlatSearcher");
        ASSERT_NE(nullptr, searcher);
        ASSERT_EQ(0, searcher->init(no_id_map));
        ASSERT_EQ(0, searcher->load(read_storage, nullptr));

        auto sctx = searcher->create_context();
        ASSERT_NE(nullptr, sctx);
        sctx->set_topk(4);
        ASSERT_EQ(0, searcher->search_bf_by_p_keys_impl(
                         rows[1].data(), {{16392u, 42u, 999999u}}, qmeta, 1,
                         sctx));
        ASSERT_EQ(2u, sctx->result().size());
        EXPECT_EQ(16392u, sctx->result()[0].key());
        EXPECT_EQ(1u, sctx->result()[0].index());
        EXPECT_FLOAT_EQ(0.0f, sctx->result()[0].score());
        EXPECT_EQ(42u, sctx->result()[1].key());
        EXPECT_EQ(0u, sctx->result()[1].index());

        // Grouped candidate search with vector fetch also works with ID map off.
        sctx->set_group_params(2, 2);
        sctx->set_group_by(
            [](uint64_t k) { return k == 42u ? "g42" : "g_other"; });
        sctx->set_fetch_vector(true);
        ASSERT_EQ(0, searcher->search_bf_by_p_keys_impl(
                         rows[1].data(), {{42u, 16392u, 999999u}}, qmeta, 1,
                         sctx));
        ASSERT_EQ(2u, sctx->group_result().size());
        EXPECT_EQ("g_other", sctx->group_result()[0].group_id());
        ASSERT_EQ(1u, sctx->group_result()[0].docs().size());
        EXPECT_EQ(16392u, sctx->group_result()[0].docs()[0].key());
        ASSERT_NE(nullptr, sctx->group_result()[0].docs()[0].vector());
        EXPECT_EQ(0, std::memcmp(rows[1].data(),
                                 sctx->group_result()[0].docs()[0].vector(),
                                 sizeof(rows[1])));

        IndexStorage::MemoryBlock vec;
        ASSERT_EQ(0, searcher->get_vector(16392u, vec));
        EXPECT_EQ(0, std::memcmp(rows[1].data(), vec.data(), sizeof(rows[1])));
        ASSERT_EQ(0, searcher->get_vector(42u, vec));
        EXPECT_EQ(0, std::memcmp(rows[0].data(), vec.data(), sizeof(rows[0])));
        ASSERT_EQ(0, searcher->get_vector(7u, vec));
        EXPECT_EQ(0, std::memcmp(rows[2].data(), vec.data(), sizeof(rows[2])));
        EXPECT_EQ(IndexError_NoExist, searcher->get_vector(999999u, vec));
        const void *legacy = searcher->get_vector(42u);
        ASSERT_NE(nullptr, legacy);
        EXPECT_EQ(0, std::memcmp(rows[0].data(), legacy, sizeof(rows[0])));
        EXPECT_EQ(nullptr, searcher->get_vector(999999u));

        vec.reset();
        sctx.reset();
        ASSERT_EQ(0, searcher->unload());
        ASSERT_EQ(0, read_storage->close());
      }

      // Public FlatSearcher uses its in-memory ID map without reading the
      // mapping segment at query time, while vector segment read errors still
      // propagate as NoMemory instead of NoExist or empty candidate hits.
      if (major_order == IndexMeta::MO_ROW &&
          std::string(backend) == "BufferStorage") {
        auto raw_storage = IndexFactory::CreateStorage("BufferReadStorage");
        auto failing_storage =
            std::make_shared<FailingFlatStorage>(raw_storage);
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
        auto sctx = searcher->create_context();
        ASSERT_NE(nullptr, sctx);
        sctx->set_topk(1);
        ASSERT_EQ(0, searcher->search_bf_by_p_keys_impl(
                         rows[1].data(), {{16392u}}, qmeta, 1, sctx));
        ASSERT_EQ(1u, sctx->result().size());
        EXPECT_EQ(16392u, sctx->result()[0].key());
        EXPECT_EQ(1u, sctx->result()[0].index());
        EXPECT_FLOAT_EQ(0.0f, sctx->result()[0].score());
        EXPECT_EQ(0u, mapping_reads);

        failing_storage->fail_read(FLAT_SEGMENT_FEATURES_SEG_ID, 1);
        EXPECT_EQ(IndexError_NoMemory, searcher->get_vector(16392u, vec));
        failing_storage->fail_read(FLAT_SEGMENT_FEATURES_SEG_ID, 1);
        EXPECT_EQ(IndexError_NoMemory,
                  searcher->search_bf_by_p_keys_impl(rows[1].data(), {{16392u}},
                                                     qmeta, 1, sctx));
        EXPECT_EQ(0u, mapping_reads);
        sctx.reset();
        ASSERT_EQ(0, searcher->unload());
        ASSERT_EQ(0, failing_storage->close());
      }
    }
  }
}

TEST_F(FlatStreamerTest, OverwriteExactIdentityNoSlotCollision) {
  constexpr uint32_t kRowCount = 2100;  // Covers row 128 and block 64 (64*32)
  constexpr uint32_t kSameOldRowStripe = 128;
  constexpr uint32_t kSameOldBlockStripeRow = 64 * 32;  // 2048
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);

  auto base = IndexFactory::CreateStorage("BufferStorage");
  auto storage = std::make_shared<FailingFlatStorage>(base);
  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(dir_ + "overwrite-exact-identity", true));
  ASSERT_EQ(0, streamer->init(*index_meta_ptr_, {}));
  ASSERT_EQ(0, streamer->open(storage));
  auto ctx = streamer->create_context();
  auto provider = streamer->create_provider();

  std::array<float, dim> vec{}, updated{};
  for (uint32_t id = 0; id < kRowCount; ++id) {
    vec.fill(static_cast<float>(id));
    ASSERT_EQ(0, streamer->add_with_id_impl(id, vec.data(), qmeta, ctx));
  }

  auto run_paused = [&](bool pause_fetch, auto &&reader_fn,
                        auto &&while_paused) {
    decltype(reader_fn()) read_ret{};
    const bool paused = test::RunPausedAsync(
        [&](auto hook) {
          if (pause_fetch) {
            storage->set_before_fetch(std::move(hook));
          } else {
            storage->set_before_read(std::move(hook));
          }
        },
        [&] {
          storage->set_before_read({});
          storage->set_before_fetch({});
        },
        reader_fn, while_paused, &read_ret);
    EXPECT_TRUE(paused);
    return read_ret;
  };

  // 1) Distinct row/block identities (old stripes row 128 & block 64) and 65
  // unrelated overwrites of row 0 must not spuriously conflict.
  {
    IndexStorage::MemoryBlock blk;
    ASSERT_EQ(0, run_paused(
                     false,
                     [&] {
                       return provider->get_vector(kSameOldRowStripe, blk);
                     },
                     [&] {
                       updated.fill(999.0f);
                       ASSERT_EQ(0, streamer->add_with_id_impl(0, updated.data(),
                                                               qmeta, ctx));
                     }));
    EXPECT_FLOAT_EQ(static_cast<float>(kSameOldRowStripe),
                    static_cast<const float *>(blk.data())[0]);
  }
  {
    const uint64_t keys[2] = {kSameOldRowStripe, kSameOldBlockStripeRow};
    std::vector<IndexStorage::MemoryBlock> blocks;
    ASSERT_EQ(0, run_paused(
                     false, [&] { return provider->get_vectors(keys, 2, blocks); },
                     [&] {
                       updated.fill(1000.0f);
                       ASSERT_EQ(0, streamer->add_with_id_impl(0, updated.data(),
                                                               qmeta, ctx));
                     }));
    ASSERT_EQ(2u, blocks.size());
    EXPECT_FLOAT_EQ(static_cast<float>(kSameOldRowStripe),
                    static_cast<const float *>(blocks[0].data())[0]);
    EXPECT_FLOAT_EQ(static_cast<float>(kSameOldBlockStripeRow),
                    static_cast<const float *>(blocks[1].data())[0]);
  }
  {
    auto iter = provider->create_iterator();
    for (uint32_t i = 0; i < kSameOldBlockStripeRow; ++i) iter->next();
    ASSERT_TRUE(iter->is_valid());
    EXPECT_EQ(kSameOldBlockStripeRow, iter->key());
    updated.fill(1001.0f);
    ASSERT_EQ(0, streamer->add_with_id_impl(0, updated.data(), qmeta, ctx));
    ASSERT_NE(nullptr, iter->data());
    EXPECT_EQ(0, iter->status());
    EXPECT_FLOAT_EQ(static_cast<float>(kSameOldBlockStripeRow),
                    static_cast<const float *>(iter->data())[0]);
  }
  // 65 unrelated overwrites of row 0 across single, batch, and block-1 reads.
  auto overwrite_row0_n = [&](int base_val, int n) {
    for (int i = 0; i < n; ++i) {
      updated.fill(static_cast<float>(base_val + i));
      ASSERT_EQ(0, streamer->add_with_id_impl(0, updated.data(), qmeta, ctx));
    }
  };
  {
    IndexStorage::MemoryBlock blk;
    ASSERT_EQ(0, run_paused(false, [&] { return provider->get_vector(1, blk); },
                            [&] { overwrite_row0_n(2000, 65); }));
    EXPECT_FLOAT_EQ(1.0f, static_cast<const float *>(blk.data())[0]);
  }
  {
    const uint64_t keys[2] = {1, kSameOldRowStripe};
    std::vector<IndexStorage::MemoryBlock> blocks;
    ASSERT_EQ(0, run_paused(
                     false, [&] { return provider->get_vectors(keys, 2, blocks); },
                     [&] { overwrite_row0_n(3000, 65); }));
    EXPECT_FLOAT_EQ(1.0f, static_cast<const float *>(blocks[0].data())[0]);
    EXPECT_FLOAT_EQ(static_cast<float>(kSameOldRowStripe),
                    static_cast<const float *>(blocks[1].data())[0]);
  }
  {
    auto *flat = dynamic_cast<FlatStreamer<32> *>(streamer.get());
    std::array<uint64_t, 32> block1_keys{};
    ASSERT_EQ(0, run_paused(
                     true,
                     [&] {
                       return flat->entity().get_live_keys_in_block(
                           32, 32, block1_keys.data());
                     },
                     [&] { overwrite_row0_n(4000, 65); }));
    EXPECT_EQ(32u, block1_keys[0]);
    EXPECT_EQ(63u, block1_keys[31]);
  }

  // 2) Real same-row conflict on row 0 returns Busy across single, batch, iter.
  {
    IndexStorage::MemoryBlock blk;
    EXPECT_EQ(IndexError_Busy,
              run_paused(false, [&] { return provider->get_vector(0, blk); },
                         [&] { overwrite_row0_n(1002, 1); }));
    EXPECT_EQ(nullptr, blk.data());
  }
  {
    const uint64_t keys[2] = {0, kSameOldRowStripe};
    std::vector<IndexStorage::MemoryBlock> blocks;
    EXPECT_EQ(IndexError_Busy,
              run_paused(false,
                         [&] { return provider->get_vectors(keys, 2, blocks); },
                         [&] { overwrite_row0_n(1003, 1); }));
    EXPECT_TRUE(blocks.empty());
  }
  {
    auto iter = provider->create_iterator();
    ASSERT_TRUE(iter->is_valid());
    EXPECT_EQ(0u, iter->key());
    EXPECT_EQ(nullptr, run_paused(true, [&] { return iter->data(); },
                                  [&] { overwrite_row0_n(1004, 1); }));
    EXPECT_EQ(IndexError_Busy, iter->status());
  }

  // 3) Key-change overwrite (42 -> 0) between iter->key() and iter->data().
  {
    auto pair_storage = IndexFactory::CreateStorage("BufferStorage");
    auto pair_streamer = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, pair_storage->init({}));
    ASSERT_EQ(0, pair_storage->open(dir_ + "overwrite-iter-key-data-pair", true));
    ASSERT_EQ(0, pair_streamer->init(*index_meta_ptr_, {}));
    ASSERT_EQ(0, pair_streamer->open(pair_storage));
    auto pair_ctx = pair_streamer->create_context();
    auto pair_provider = pair_streamer->create_provider();
    vec.fill(1.0f);
    updated.fill(9.0f);
    ASSERT_EQ(0, pair_streamer->add_impl(42, vec.data(), qmeta, pair_ctx));
    auto iter = pair_provider->create_iterator();
    ASSERT_TRUE(iter->is_valid());
    EXPECT_EQ(42u, iter->key());
    ASSERT_EQ(0, pair_streamer->add_with_id_impl(0, updated.data(), qmeta,
                                                 pair_ctx));
    EXPECT_EQ(nullptr, iter->data());
    EXPECT_EQ(IndexError_Busy, iter->status());
    iter.reset();
    pair_provider.reset();
    pair_ctx.reset();
    ASSERT_EQ(0, pair_streamer->close());
    ASSERT_EQ(0, pair_storage->close());
  }

  provider.reset();
  ctx.reset();
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
}

TEST_F(FlatStreamerTest, BudgetWaitDoesNotBlockConcurrentPointRead) {
  auto &pool = PoolPayloadBudget::get_instance();
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
  std::array<float, dim> v0{}, v1{};
  v0.fill(1.0f);
  v1.fill(2.0f);

  enum class WaitCase { kSecondInsert, kFirstInsertEmpty, kNoIdMapCreateIter };
  for (auto wc : {WaitCase::kSecondInsert, WaitCase::kFirstInsertEmpty,
                  WaitCase::kNoIdMapCreateIter}) {
    SCOPED_TRACE(static_cast<int>(wc));
    auto storage = IndexFactory::CreateStorage("BufferStorage");
    auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, storage->init({}));
    ASSERT_EQ(0, storage->open(
                     dir_ + "budget-wait-" + std::to_string(static_cast<int>(wc)),
                     true));
    Params params;
    if (wc == WaitCase::kNoIdMapCreateIter) {
      params.set(PARAM_FLAT_USE_ID_MAP, false);
    }
    ASSERT_EQ(0, streamer->init(*index_meta_ptr_, params));
    ASSERT_EQ(0, streamer->open(storage));
    auto ctx = streamer->create_context();
    auto provider = streamer->create_provider();
    if (wc != WaitCase::kFirstInsertEmpty) {
      ASSERT_EQ(0, streamer->add_with_id_impl(0, v0.data(), qmeta, ctx));
    }

    const size_t held = pool.available();
    ASSERT_GT(held, 0u);
    ASSERT_TRUE(pool.try_charge_external(held));
    bool released = false;
    const auto release_guard = ScopeGuard::Make([&] {
      if (!released) pool.release_external(held);
    });

    auto blocked_op = std::async(std::launch::async, [&]() -> int {
      if (wc == WaitCase::kSecondInsert) {
        return streamer->add_with_id_impl(1, v1.data(), qmeta, ctx);
      }
      if (wc == WaitCase::kFirstInsertEmpty) {
        return streamer->add_with_id_impl(0, v0.data(), qmeta, ctx);
      }
      auto it = provider->create_iterator();
      return it ? 0 : IndexError_NoMemory;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    IndexStorage::MemoryBlock block;
    const uint64_t read_key = (wc == WaitCase::kFirstInsertEmpty) ? 999u : 0u;
    auto reader = std::async(std::launch::async, [&] {
      return provider->get_vector(read_key, block);
    });
    ASSERT_EQ(std::future_status::ready,
              reader.wait_for(std::chrono::seconds(2)));
    if (wc == WaitCase::kFirstInsertEmpty) {
      EXPECT_EQ(IndexError_NoExist, reader.get());
    } else {
      ASSERT_EQ(0, reader.get());
      EXPECT_FLOAT_EQ(1.0f, static_cast<const float *>(block.data())[0]);
    }
    block.reset();

    pool.release_external(held);
    released = true;
    ASSERT_EQ(std::future_status::ready,
              blocked_op.wait_for(std::chrono::seconds(5)));
    ASSERT_EQ(0, blocked_op.get());
    if (wc == WaitCase::kFirstInsertEmpty) {
      ASSERT_EQ(0, provider->get_vector(0, block));
      EXPECT_FLOAT_EQ(1.0f, static_cast<const float *>(block.data())[0]);
      block.reset();
    }
    provider.reset();
    ctx.reset();
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());
  }
}

TEST_F(FlatStreamerTest, SparseIdGapWideVectorUnderTightBudget) {
  auto &pool = PoolPayloadBudget::get_instance();
  constexpr size_t kWideDim = 20000;  // 80 KiB per FP32 vector > 64 KiB budget
  constexpr size_t kTightBudget = 64 * 1024;
  IndexMeta wide_meta(IndexMeta::DT_FP32, kWideDim);
  wide_meta.set_metric("SquaredEuclidean", 0, Params{});
  const IndexQueryMeta wide_qmeta(IndexMeta::DT_FP32, kWideDim);

  std::vector<float> v0(kWideDim, 1.0f);
  std::vector<float> v2(kWideDim, 3.0f);

  for (const char *storage_type : {"MMapFileStorage", "BufferStorage"}) {
    SCOPED_TRACE(storage_type);
    const std::string path = dir_ + std::string("sparse-gap-") + storage_type;
    auto storage = IndexFactory::CreateStorage(storage_type);
    auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, storage->init({}));
    ASSERT_EQ(0, storage->open(path, true));
    Params no_id_map;
    no_id_map.set(PARAM_FLAT_USE_ID_MAP, false);
    ASSERT_EQ(0, streamer->init(wide_meta, no_id_map));
    ASSERT_EQ(0, streamer->open(storage));
    auto ctx = streamer->create_context();

    ASSERT_EQ(0, streamer->add_with_id_impl(0, v0.data(), wide_qmeta, ctx));
    ASSERT_EQ(0, streamer->flush(0));
    auto &queue = BlockEvictionQueue::get_instance();
    for (int i = 0; i < 16; ++i) queue.reclaim_for_allocation(64UL << 20);

    {
      const size_t available = pool.available();
      ASSERT_GT(available, kTightBudget);
      const size_t held = available - kTightBudget;
      ASSERT_TRUE(pool.try_charge_external(held));
      const auto release =
          ScopeGuard::Make([&] { pool.release_external(held); });
      // Skipping hole ID 1 and writing 80 KiB ID 2 must succeed under 64 KiB.
      EXPECT_EQ(0, streamer->add_with_id_impl(2, v2.data(), wide_qmeta, ctx));
    }

    ASSERT_EQ(0, streamer->flush(0));
    ctx.reset();
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());

    // Reopen and verify IDs 0 and 2 are searchable while hole ID 1 is excluded.
    auto reopen_storage = IndexFactory::CreateStorage(storage_type);
    auto reopen_streamer = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, reopen_storage->init({}));
    ASSERT_EQ(0, reopen_storage->open(path, false));
    ASSERT_EQ(0, reopen_streamer->init(wide_meta, no_id_map));
    ASSERT_EQ(0, reopen_streamer->open(reopen_storage));
    auto search_ctx = reopen_streamer->create_context();
    search_ctx->set_topk(10);
    ASSERT_EQ(0, reopen_streamer->search_impl(v2.data(), wide_qmeta, search_ctx));
    const auto &results = search_ctx->result();
    ASSERT_EQ(2u, results.size());
    EXPECT_EQ(2u, results[0].key());
    EXPECT_EQ(0u, results[1].key());

    search_ctx.reset();
    ASSERT_EQ(0, reopen_streamer->close());
    ASSERT_EQ(0, reopen_storage->close());
  }
}

TEST_F(FlatStreamerTest, PrepareKeyFailureLeavesNoPhantomRow) {
  auto &pool = PoolPayloadBudget::get_instance();
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
  std::array<float, dim> v0;
  std::array<float, dim> v1;
  v0.fill(1.0f);
  v1.fill(5.0f);

  auto raw_storage = IndexFactory::CreateStorage("BufferStorage");
  auto storage = std::make_shared<FailingFlatStorage>(raw_storage);
  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(dir_ + "prepare-key-no-phantom", true));
  ASSERT_EQ(0, streamer->init(*index_meta_ptr_, {}));
  ASSERT_EQ(0, streamer->open(storage));
  auto ctx = streamer->create_context();
  auto provider = streamer->create_provider();

  // Prime segment 1 and block 0 on BufferStorage while failing add_to_block's
  // BlockHeader read before prepare_key(), then flush/evict all other pages
  // and pin only the head and block-0 pages so background eviction cannot free
  // 16 KiB mid-probe while exercising prepare_key()'s exact bucket/node budget.
  storage->fail_fetch(sizeof(BlockHeader), 1);
  ASSERT_EQ(IndexError_NoMemory,
            streamer->add_with_id_impl(0, v0.data(), qmeta, ctx));
  ASSERT_EQ(0, streamer->flush(0));
  for (int i = 0; i < 16; ++i) {
    BlockEvictionQueue::get_instance().reclaim_for_allocation(64UL << 20);
  }
  auto buffer_pool = raw_storage->vec_buffer_pool();
  ASSERT_NE(nullptr, buffer_pool);
  auto head_seg = storage->get(FLAT_LINEAR_LIST_HEAD_SEG_ID);
  auto feat_seg = storage->get(FLAT_SEGMENT_FEATURES_SEG_ID + "1");
  ASSERT_NE(nullptr, head_seg);
  ASSERT_NE(nullptr, feat_seg);
  std::vector<zvec::ailego::block_id_t> pinned_ids;
  auto add_unique_page = [&](size_t abs_offset) {
    const auto pid =
        static_cast<zvec::ailego::block_id_t>(abs_offset / kVectorPageSize);
    if (std::find(pinned_ids.begin(), pinned_ids.end(), pid) ==
        pinned_ids.end()) {
      pinned_ids.push_back(pid);
    }
  };
  add_unique_page(head_seg->data_offset());
  add_unique_page(feat_seg->data_offset());
  add_unique_page(feat_seg->data_offset() + 4096u);
  std::sort(pinned_ids.begin(), pinned_ids.end());
  std::vector<char *> pinned_ptrs(pinned_ids.size(), nullptr);
  ASSERT_TRUE(buffer_pool->acquire_pages(pinned_ids.data(), pinned_ids.size(),
                                         pinned_ptrs.data()));
  bool pins_released = false;
  auto unpin_pages = [&] {
    if (pins_released) return;
    pins_released = true;
    buffer_pool->release_pages(pinned_ids.data(), pinned_ids.size());
    feat_seg.reset();
    head_seg.reset();
  };
  const auto release_pins = ScopeGuard::Make([&] { unpin_pages(); });

  // If the first insert reserves the initial bucket table and then fails on
  // node allocation, retrying with only single-node headroom (72 B) must reuse
  // the existing buckets instead of allocating a second table.
  auto with_headroom = [&](size_t h, auto &&fn) {
    const size_t available = pool.available();
    ASSERT_GT(available, h);
    const size_t held = available - h;
    ASSERT_TRUE(pool.try_charge_external(held));
    const auto release = ScopeGuard::Make([&] { pool.release_external(held); });
    fn();
  };
  {
    auto *flat0 = dynamic_cast<FlatStreamer<32> *>(streamer.get());
    ASSERT_NE(nullptr, flat0);
    ASSERT_EQ(0u, flat0->entity().key_map_bucket_count());
    size_t headroom = 64;
    while (flat0->entity().key_map_bucket_count() == 0) {
      const size_t before = pool.available();
      int ret = 0;
      with_headroom(headroom, [&] {
        ret = streamer->add_with_id_impl(0, v0.data(), qmeta, ctx);
      });
      ASSERT_EQ(IndexError_NoMemory, ret);
      headroom = pool.available() < before ? 64 : headroom + 16;
      ASSERT_LE(headroom, 512u);
    }
    EXPECT_GT(flat0->entity().key_map_bucket_count(), 0u);
  }
  with_headroom(72, [&] {
    ASSERT_EQ(0, streamer->add_with_id_impl(0, v0.data(), qmeta, ctx));
  });

  // Exhaust remaining budget so prepare_key() for ID 1 fails with NoMemory
  // before any block header is published.
  with_headroom(0, [&] {
    EXPECT_EQ(IndexError_NoMemory,
              streamer->add_with_id_impl(1, v1.data(), qmeta, ctx));
  });

  // Neither linear scan nor point lookup may see ID 1.
  IndexStorage::MemoryBlock block;
  EXPECT_EQ(IndexError_NoExist, provider->get_vector(1, block));
  ctx->set_topk(10);
  ASSERT_EQ(0, streamer->search_impl(v1.data(), qmeta, ctx));
  ASSERT_EQ(1u, ctx->result().size());
  EXPECT_EQ(0u, ctx->result()[0].key());

  // With 1 key in map, 2nd key succeeds with single-node headroom (96 B).
  with_headroom(96, [&] {
    ASSERT_EQ(0, streamer->add_with_id_impl(1, v1.data(), qmeta, ctx));
  });
  ASSERT_EQ(0, streamer->search_impl(v1.data(), qmeta, ctx));
  ASSERT_EQ(2u, ctx->result().size());
  EXPECT_EQ(1u, ctx->result()[0].key());
  EXPECT_EQ(0u, ctx->result()[1].key());

  // Fill up to bucket_count - 1: last in-bucket key fits in 96 B, next key
  // (requiring rehash) fails with NoMemory and stays invisible.
  auto *flat = dynamic_cast<FlatStreamer<32> *>(streamer.get());
  ASSERT_NE(nullptr, flat);
  EXPECT_TRUE(flat->entity().has_scratch_key_map());
  const size_t buckets = flat->entity().key_map_bucket_count();
  ASSERT_GE(buckets, 2u);
  for (uint32_t id = 2; id + 1 < buckets; ++id) {
    ASSERT_EQ(0, streamer->add_with_id_impl(id, v0.data(), qmeta, ctx));
  }
  const uint32_t last_in_bucket = static_cast<uint32_t>(buckets - 1);
  const uint32_t first_rehash_id = static_cast<uint32_t>(buckets);
  with_headroom(96, [&] {
    EXPECT_EQ(0,
              streamer->add_with_id_impl(last_in_bucket, v0.data(), qmeta, ctx));
  });
  test::DrainEvictablePages();
  with_headroom(96, [&] {
    EXPECT_EQ(IndexError_NoMemory,
              streamer->add_with_id_impl(first_rehash_id, v1.data(), qmeta, ctx));
  });
  EXPECT_EQ(IndexError_NoExist, provider->get_vector(first_rehash_id, block));
  ctx->set_topk(static_cast<uint32_t>(buckets + 10));
  ASSERT_EQ(0, streamer->search_impl(v1.data(), qmeta, ctx));
  EXPECT_EQ(buckets, ctx->result().size());

  block.reset();
  provider.reset();
  ctx.reset();
  unpin_pages();
  ASSERT_EQ(0, streamer->close());
  EXPECT_FALSE(flat->entity().has_scratch_key_map());
  ASSERT_EQ(0, storage->close());

  // Reopen pre-allocates scratch_key_map_ buckets for writers, skips for RO.
  {
    const std::string reopen_path = dir_ + "prepare-key-reopen";
    auto stg1 = IndexFactory::CreateStorage("MMapFileStorage");
    auto str1 = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, stg1->init({}));
    ASSERT_EQ(0, stg1->open(reopen_path, true));
    ASSERT_EQ(0, str1->init(*index_meta_ptr_, {}));
    ASSERT_EQ(0, str1->open(stg1));
    auto c1 = str1->create_context();
    for (uint32_t id = 0; id < 3; ++id) {
      ASSERT_EQ(0, str1->add_with_id_impl(id, v0.data(), qmeta, c1));
    }
    ASSERT_EQ(0, str1->flush(0));
    c1.reset();
    ASSERT_EQ(0, str1->close());
    ASSERT_EQ(0, stg1->close());

    auto stg2 = IndexFactory::CreateStorage("MMapFileStorage");
    auto str2 = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, stg2->init({}));
    ASSERT_EQ(0, stg2->open(reopen_path, false));
    ASSERT_EQ(0, str2->init(*index_meta_ptr_, {}));
    ASSERT_EQ(0, str2->open(stg2));
    auto *flat2 = dynamic_cast<FlatStreamer<32> *>(str2.get());
    EXPECT_TRUE(flat2->entity().has_scratch_key_map());
    ASSERT_GT(flat2->entity().key_map_bucket_count(), 3u);
    auto c2 = str2->create_context();
    with_headroom(96, [&] {
      EXPECT_EQ(0, str2->add_with_id_impl(3, v1.data(), qmeta, c2));
    });
    c2.reset();
    ASSERT_EQ(0, str2->close());
    EXPECT_FALSE(flat2->entity().has_scratch_key_map());
    ASSERT_EQ(0, stg2->close());

    auto ro_stg = IndexFactory::CreateStorage("MMapFileReadStorage");
    auto ro_str = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, ro_stg->init({}));
    ASSERT_EQ(0, ro_stg->open(reopen_path, false));
    ASSERT_EQ(0, ro_str->init(*index_meta_ptr_, {}));
    ASSERT_EQ(0, ro_str->open(ro_stg));
    EXPECT_FALSE(
        dynamic_cast<FlatStreamer<32> *>(ro_str.get())->entity().has_scratch_key_map());
    ASSERT_EQ(0, ro_str->close());
    ASSERT_EQ(0, ro_stg->close());
  }

  // Closing an empty read-only mmap Flat under 0 B remaining budget must not
  // allocate a replacement KeyMap or throw, and must reopen cleanly.
  {
    const std::string empty_path = dir_ + "empty-ro-zero-budget-close";
    auto init_stg = IndexFactory::CreateStorage("MMapFileStorage");
    auto init_str = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, init_stg->init({}));
    ASSERT_EQ(0, init_stg->open(empty_path, true));
    ASSERT_EQ(0, init_str->init(*index_meta_ptr_, {}));
    ASSERT_EQ(0, init_str->open(init_stg));
    ASSERT_EQ(0, init_str->flush(0));
    ASSERT_EQ(0, init_str->close());
    ASSERT_EQ(0, init_stg->close());

    auto ro_stg = IndexFactory::CreateStorage("MMapFileReadStorage");
    auto ro_str = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, ro_stg->init({}));
    ASSERT_EQ(0, ro_stg->open(empty_path, false));
    ASSERT_EQ(0, ro_str->init(*index_meta_ptr_, {}));
    ASSERT_EQ(0, ro_str->open(ro_stg));
    with_headroom(0, [&] { ASSERT_EQ(0, ro_str->close()); });
    ASSERT_EQ(0, ro_stg->close());

    auto reopen_stg = IndexFactory::CreateStorage("MMapFileReadStorage");
    ASSERT_EQ(0, reopen_stg->init({}));
    ASSERT_EQ(0, reopen_stg->open(empty_path, false));
    ASSERT_EQ(0, ro_str->open(reopen_stg));
    ASSERT_EQ(0, ro_str->close());
    ASSERT_EQ(0, reopen_stg->close());
  }
}

TEST_F(FlatStreamerTest,
       DisabledIdMapDuplicateOverwriteAndBudgetedNonPositionalTracking) {
  IndexMeta meta(IndexMeta::DataType::DT_FP32, dim);
  meta.set_metric("SquaredEuclidean", 0, Params());
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, dim);
  Params params;
  params.set(PARAM_FLAT_USE_ID_MAP, false);

  auto make_vec = [](float base) {
    std::vector<float> vec(dim);
    for (size_t i = 0; i < dim; ++i) {
      vec[i] = base + static_cast<float>(i) * 0.1f;
    }
    return vec;
  };

  for (const std::string storage_name : {"MMapFileStorage", "BufferStorage"}) {
    SCOPED_TRACE(storage_name);
    const std::string path =
        dir_ + "/disabled_id_map_dup_overwrite_" + storage_name + ".index";
    std::filesystem::remove(path);

    // Seed a historical file with duplicate non-positional key 99 at rows 0 & 1
    // plus key 3 at both non-positional row 2 and positional row 3.
    {
      auto stg = IndexFactory::CreateStorage(storage_name);
      ASSERT_NE(nullptr, stg);
      ASSERT_EQ(0, stg->init({}));
      ASSERT_EQ(0, stg->open(path, true));

      IndexStreamer::Stats stats;
      FlatStreamerEntity entity(stats);
      entity.set_block_vector_count(32);
      entity.set_segment_size(64UL * 1024UL);
      entity.enable_filter_same_key(false);
      entity.set_linear_list_count(1);
      entity.set_use_key_info_map(false);
      *entity.mutable_meta() = meta;
      ASSERT_EQ(0, entity.open(stg, meta));

      const auto v0 = make_vec(1.0f);
      const auto v1 = make_vec(2.0f);
      const auto v2 = make_vec(3.0f);
      const auto v3 = make_vec(4.0f);
      ASSERT_EQ(0, entity.add(99u, v0.data(), meta.element_size()));
      ASSERT_EQ(0, entity.add(99u, v1.data(), meta.element_size()));
      ASSERT_EQ(0, entity.add(3u, v2.data(), meta.element_size()));
      ASSERT_EQ(0, entity.add(3u, v3.data(), meta.element_size()));
      ASSERT_EQ(0, entity.flush(0));
      ASSERT_EQ(0, entity.close());
      ASSERT_EQ(0, stg->close());
    }

    auto stg = IndexFactory::CreateStorage(storage_name);
    auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_NE(nullptr, stg);
    ASSERT_NE(nullptr, streamer);
    ASSERT_EQ(0, stg->init({}));
    ASSERT_EQ(0, stg->open(path, true));
    ASSERT_EQ(0, streamer->init(meta, params));
    ASSERT_EQ(0, streamer->open(stg));
    auto ctx = streamer->create_context();
    ASSERT_NE(nullptr, ctx);

    const auto probe = make_vec(10.0f);
    const auto ov0 = make_vec(20.0f);
    const auto ov1 = make_vec(30.0f);
    const auto ov2 = make_vec(40.0f);

    EXPECT_EQ(IndexError_Duplicate,
              streamer->add_impl(99u, probe.data(), qmeta, ctx));
    EXPECT_EQ(4u, streamer->create_provider()->count());

    // Overwriting one of the two duplicate non-positional rows (row 0 -> key 0)
    // must still keep row 1 blocking duplicate append of key 99.
    ASSERT_EQ(0, streamer->add_with_id_impl(0u, ov0.data(), qmeta, ctx));
    EXPECT_EQ(IndexError_Duplicate,
              streamer->add_impl(99u, probe.data(), qmeta, ctx));
    EXPECT_EQ(4u, streamer->create_provider()->count());

    // Overwriting the second duplicate non-positional row (row 1 -> key 1)
    // releases key 99 so a fresh append succeeds and then blocks repeats again.
    ASSERT_EQ(0, streamer->add_with_id_impl(1u, ov1.data(), qmeta, ctx));
    ASSERT_EQ(0, streamer->add_impl(99u, probe.data(), qmeta, ctx));
    EXPECT_EQ(5u, streamer->create_provider()->count());
    EXPECT_EQ(IndexError_Duplicate,
              streamer->add_impl(99u, probe.data(), qmeta, ctx));
    EXPECT_EQ(5u, streamer->create_provider()->count());

    // Overwriting non-positional alias row 2 (3 -> 2) must still let positional
    // row 3 (stored_key == 3) block duplicate append of key 3.
    ASSERT_EQ(0, streamer->add_with_id_impl(2u, ov2.data(), qmeta, ctx));
    EXPECT_EQ(IndexError_Duplicate,
              streamer->add_impl(3u, probe.data(), qmeta, ctx));
    EXPECT_EQ(5u, streamer->create_provider()->count());

    ctx.reset();
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, stg->close());

    // Budget exhaustion when allocating the non-positional count table must
    // return NoMemory before writing the row or advancing vector count.
    const std::string oom_path =
        dir_ + "/disabled_id_map_oom_" + storage_name + ".index";
    std::filesystem::remove(oom_path);
    auto oom_stg = IndexFactory::CreateStorage(storage_name);
    auto oom_streamer = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_NE(nullptr, oom_stg);
    ASSERT_NE(nullptr, oom_streamer);
    ASSERT_EQ(0, oom_stg->init({}));
    ASSERT_EQ(0, oom_stg->open(oom_path, true));
    ASSERT_EQ(0, oom_streamer->init(meta, params));
    ASSERT_EQ(0, oom_streamer->open(oom_stg));
    auto oom_ctx = oom_streamer->create_context();
    ASSERT_NE(nullptr, oom_ctx);
    // Append one positional row first (zero table memory), flush & reclaim all
    // evictable pages, then exhaust budget so the first non-positional key's
    // table allocation fails with NoMemory before touching storage.
    ASSERT_EQ(0, oom_streamer->add_impl(0u, ov0.data(), qmeta, oom_ctx));
    ASSERT_EQ(1u, oom_streamer->create_provider()->count());
    ASSERT_EQ(0, oom_streamer->flush(0));
    {
      auto &budget = PoolPayloadBudget::get_instance();
      for (int i = 0; i < 16; ++i) {
        BlockEvictionQueue::get_instance().reclaim_for_allocation(64UL << 20);
      }
      {
        const size_t available = budget.available();
        ASSERT_GT(available, 0u);
        ASSERT_TRUE(budget.try_charge_external(available));
        const auto release =
            ScopeGuard::Make([&] { budget.release_external(available); });
        if (storage_name == "BufferStorage") {
          EXPECT_EQ(IndexError_NoMemory,
                    oom_streamer->add_impl(777u, probe.data(), qmeta, oom_ctx));
        } else {
          // MMap storage keeps its plain heap allocation and must not be
          // blocked by Buffer Pool budget exhaustion.
          ASSERT_EQ(0,
                    oom_streamer->add_impl(777u, probe.data(), qmeta, oom_ctx));
        }
      }
      if (storage_name == "BufferStorage") {
        EXPECT_EQ(1u, oom_streamer->create_provider()->count());
        ASSERT_EQ(0, oom_streamer->add_impl(777u, probe.data(), qmeta, oom_ctx));
      }
      EXPECT_EQ(2u, oom_streamer->create_provider()->count());
      EXPECT_EQ(IndexError_Duplicate,
                oom_streamer->add_impl(777u, probe.data(), qmeta, oom_ctx));
      EXPECT_EQ(2u, oom_streamer->create_provider()->count());
    }
    oom_ctx.reset();
    ASSERT_EQ(0, oom_streamer->close());
    ASSERT_EQ(0, oom_stg->close());
  }
}

TEST_F(FlatStreamerTest, DisabledIdMapUniqueAppendScansHistoricalKeysOnlyOnce) {
  IndexMeta meta(IndexMeta::DataType::DT_FP32, dim);
  meta.set_metric("SquaredEuclidean", 0, Params());
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, dim);
  Params params;
  params.set(PARAM_FLAT_USE_ID_MAP, false);

  std::vector<float> vec(dim, 1.5f);
  const std::string feature_prefix = FLAT_SEGMENT_FEATURES_SEG_ID;
  constexpr size_t kPositionalCount = 128;
  constexpr size_t kNonPositionalCount = 256;
  constexpr size_t kHistoricalCount = kPositionalCount + kNonPositionalCount;
  constexpr size_t kFollowupCount = 1024;

  for (const std::string storage_name : {"MMapFileStorage", "BufferStorage"}) {
    SCOPED_TRACE(storage_name);
    const std::string path =
        dir_ + "/disabled_id_map_scan_once_" + storage_name + ".index";
    std::filesystem::remove(path);

    // Phase A: brand-new index never needs a historical scan for unique keys.
    {
      auto raw_stg = IndexFactory::CreateStorage(storage_name);
      ASSERT_NE(nullptr, raw_stg);
      ASSERT_EQ(0, raw_stg->init({}));
      ASSERT_EQ(0, raw_stg->open(path, true));
      auto stg = std::make_shared<FailingFlatStorage>(raw_stg);

      size_t key_batch_fetches = 0;
      stg->set_on_fetch([&](const std::string &seg_id, size_t, size_t len) {
        if (seg_id.rfind(feature_prefix, 0) == 0 && len > sizeof(BlockHeader)) {
          ++key_batch_fetches;
        }
      });

      auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
      ASSERT_EQ(0, streamer->init(meta, params));
      ASSERT_EQ(0, streamer->open(stg));
      auto ctx = streamer->create_context();

      for (uint64_t k = 0; k < kPositionalCount; ++k) {
        ASSERT_EQ(0, streamer->add_impl(k, vec.data(), qmeta, ctx));
      }
      EXPECT_EQ(0u, key_batch_fetches);
      EXPECT_EQ(IndexError_Duplicate,
                streamer->add_impl(42u, vec.data(), qmeta, ctx));

      key_batch_fetches = 0;
      for (uint64_t i = 0; i < kNonPositionalCount; ++i) {
        ASSERT_EQ(0, streamer->add_impl(10000u + i, vec.data(), qmeta, ctx));
      }
      EXPECT_EQ(0u, key_batch_fetches);

      ASSERT_EQ(0, streamer->flush(0));
      ctx.reset();
      ASSERT_EQ(0, streamer->close());
      ASSERT_EQ(0, stg->close());
    }

    // Phase B: reopen must not scan keys on open; first add() scans once;
    // subsequent unique appends never re-scan historical blocks.
    {
      auto raw_stg = IndexFactory::CreateStorage(storage_name);
      ASSERT_NE(nullptr, raw_stg);
      ASSERT_EQ(0, raw_stg->init({}));
      ASSERT_EQ(0, raw_stg->open(path, true));
      auto hist_seg = raw_stg->get(feature_prefix + "1");
      ASSERT_NE(nullptr, hist_seg);
      const size_t historical_end_offset = hist_seg->data_size();
      ASSERT_GT(historical_end_offset, 0u);
      hist_seg.reset();

      auto stg = std::make_shared<FailingFlatStorage>(raw_stg);
      size_t feature_fetches = 0;
      size_t historical_fetches = 0;
      stg->set_on_fetch([&](const std::string &seg_id, size_t off, size_t) {
        if (seg_id.rfind(feature_prefix, 0) == 0) {
          ++feature_fetches;
          if (seg_id == feature_prefix + "1" && off < historical_end_offset) {
            ++historical_fetches;
          }
        }
      });

      auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
      ASSERT_EQ(0, streamer->init(meta, params));
      ASSERT_EQ(0, streamer->open(stg));
      EXPECT_EQ(0u, feature_fetches);

      auto ctx = streamer->create_context();
      ASSERT_EQ(0, streamer->add_impl(20000u, vec.data(), qmeta, ctx));
      EXPECT_GT(historical_fetches, 0u);

      // Reset and append 1,024 more unique keys: zero historical block reads.
      historical_fetches = 0;
      for (uint64_t i = 1; i <= kFollowupCount; ++i) {
        ASSERT_EQ(0, streamer->add_impl(20000u + i, vec.data(), qmeta, ctx));
      }
      EXPECT_EQ(0u, historical_fetches);
      EXPECT_EQ(kHistoricalCount + 1 + kFollowupCount,
                streamer->create_provider()->count());

      // Historical positional, historical non-positional, and newly added keys
      // are all still rejected as duplicates.
      EXPECT_EQ(IndexError_Duplicate,
                streamer->add_impl(42u, vec.data(), qmeta, ctx));
      EXPECT_EQ(IndexError_Duplicate,
                streamer->add_impl(10042u, vec.data(), qmeta, ctx));
      EXPECT_EQ(IndexError_Duplicate,
                streamer->add_impl(20500u, vec.data(), qmeta, ctx));
      EXPECT_EQ(kHistoricalCount + 1 + kFollowupCount,
                streamer->create_provider()->count());

      ctx.reset();
      ASSERT_EQ(0, streamer->close());
      ASSERT_EQ(0, stg->close());
    }
  }
}

TEST_F(FlatStreamerTest,
       MMapOpenIgnoresExhaustedBufferPoolBudgetWhileBufferPoolEnforcesIt) {
  auto &budget = PoolPayloadBudget::get_instance();
  const size_t previous_capacity = budget.capacity();
  ASSERT_EQ(0, budget.init(64UL << 20));
  const auto restore_budget =
      ScopeGuard::Make([&] { EXPECT_EQ(0, budget.init(previous_capacity)); });

  constexpr size_t kDim = 16;
  constexpr size_t kRows = 256;
  IndexMeta meta(IndexMeta::DT_FP32, kDim);
  meta.set_metric("SquaredEuclidean", 0, Params());
  meta.set_major_order(IndexMeta::MO_ROW);
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDim);

  auto make_key = [](size_t i) -> uint64_t { return 1000u + i * 7u; };
  auto make_vec = [](size_t i) {
    std::array<float, kDim> v{};
    for (size_t d = 0; d < kDim; ++d) {
      v[d] = static_cast<float>(i) + static_cast<float>(d) * 0.25f;
    }
    return v;
  };

  const std::string stream_path = dir_ + "/mmap_zero_budget_stream.index";
  const std::string dump_path = dir_ + "/mmap_zero_budget_exported.index";
  std::filesystem::remove(stream_path);
  std::filesystem::remove(dump_path);

  // Build both a streaming Flat index (with ID map) and an exported Flat index.
  {
    auto stg = IndexFactory::CreateStorage("MMapFileStorage");
    auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, stg->init({}));
    ASSERT_EQ(0, stg->open(stream_path, true));
    Params params;
    params.set(PARAM_FLAT_USE_ID_MAP, true);
    ASSERT_EQ(0, streamer->init(meta, params));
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

  // Verify MMapFileReadStorage ignores exhausted Buffer Pool budget while
  // BufferReadStorage rejects both load() and open() with NoMemory.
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
      ASSERT_EQ(0, searcher->init({}));
      auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
      Params params;
      params.set(PARAM_FLAT_USE_ID_MAP, true);
      ASSERT_EQ(0, streamer->init(meta, params));
      if (bp) {
        EXPECT_EQ(IndexError_NoMemory, searcher->load(exported, nullptr));
        EXPECT_EQ(IndexError_NoMemory, streamer->open(stream));
      } else {
        ASSERT_EQ(0, searcher->load(exported, nullptr));
        ASSERT_EQ(0, streamer->open(stream));
        auto provider = streamer->create_provider();
        for (size_t i : {size_t{0}, size_t{73}, kRows - 1}) {
          const auto expected = make_vec(i);
          IndexStorage::MemoryBlock v_s, v_p;
          ASSERT_EQ(0, searcher->get_vector(make_key(i), v_s));
          ASSERT_EQ(0, provider->get_vector(make_key(i), v_p));
          EXPECT_EQ(0, std::memcmp(expected.data(), v_s.data(), sizeof(expected)));
          EXPECT_EQ(0, std::memcmp(expected.data(), v_p.data(), sizeof(expected)));
        }
        provider.reset();
        ASSERT_EQ(0, searcher->unload());
        ASSERT_EQ(0, streamer->close());
      }
    });
    ASSERT_EQ(0, stream->close());
    ASSERT_EQ(0, exported->close());
  }
}

TEST_F(FlatStreamerTest, LegacyThreeArgSegmentExtensionSupportsFlatOverwrite) {
  // Custom external IndexStorage::Segment subclass overriding only the
  // published 3-argument prepare_write_batch(...) signature (no internal
  // StagedWriteSegment mixin).
  class LegacyCustomSegment final : public test::ForwardingSegment {
   public:
    LegacyCustomSegment(Pointer inner, std::shared_ptr<std::atomic<size_t>> cnt)
        : ForwardingSegment(std::move(inner)), calls_(std::move(cnt)) {}
    bool write_batch(const IndexStorage::SegmentData *writes,
                     size_t count) override {
      calls_->fetch_add(1, std::memory_order_relaxed);
      return inner_->write_batch(writes, count);
    }
    int prepare_write_batch(const IndexStorage::SegmentData *writes,
                            size_t count,
                            std::unique_ptr<PreparedWrite> *out) override {
      return inner_->prepare_write_batch(writes, count, out);
    }
    Pointer clone() override {
      auto cloned = inner_->clone();
      return cloned
                 ? std::make_shared<LegacyCustomSegment>(std::move(cloned),
                                                         calls_)
                 : nullptr;
    }

   private:
    std::shared_ptr<std::atomic<size_t>> calls_;
  };

  class LegacyCustomStorage final : public test::ForwardingStorage {
   public:
    explicit LegacyCustomStorage(IndexStorage::Pointer inner)
        : ForwardingStorage(std::move(inner)),
          calls_(std::make_shared<std::atomic<size_t>>(0)) {}
    size_t total_write_batch_calls() const {
      return calls_->load(std::memory_order_relaxed);
    }

   protected:
    Segment::Pointer wrap_segment(const std::string &,
                                  Segment::Pointer seg) override {
      return std::make_shared<LegacyCustomSegment>(std::move(seg), calls_);
    }

   private:
    std::shared_ptr<std::atomic<size_t>> calls_;
  };

  const std::string path = dir_ + "legacy_custom_segment.idx";
  auto inner = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_EQ(0, inner->init({}));
  ASSERT_EQ(0, inner->open(path, true));
  auto custom = std::make_shared<LegacyCustomStorage>(std::move(inner));

  IndexMeta meta(IndexMeta::DataType::DT_FP32, 8);
  meta.set_metric("SquaredEuclidean", 0, Params());
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, 8);

  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_EQ(0, streamer->init(meta, {}));
  ASSERT_EQ(0, streamer->open(custom));
  auto ctx = streamer->create_context();
  std::vector<float> v1(8, 1.0f), v9(8, 9.0f);
  ASSERT_EQ(0, streamer->add_with_id_impl(0u, v1.data(), qmeta, ctx));
  ASSERT_EQ(0, streamer->add_with_id_impl(0u, v9.data(), qmeta, ctx));
  EXPECT_GT(custom->total_write_batch_calls(), 0u);

  IndexStorage::MemoryBlock block;
  ASSERT_EQ(0, streamer->get_vector_by_id(0u, block));
  ASSERT_NE(nullptr, block.data());
  EXPECT_FLOAT_EQ(9.0f, static_cast<const float *>(block.data())[0]);
  EXPECT_FLOAT_EQ(9.0f, static_cast<const float *>(block.data())[7]);
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, custom->close());
}

TEST_F(FlatStreamerTest, MemoryReadStorageReopenRebuildsMultiBlockIdMap) {
  constexpr size_t kRows = 129;  // Spans 5 blocks of 32 rows.
  constexpr size_t kDim = 8;
  IndexMeta meta(IndexMeta::DT_FP32, kDim);
  meta.set_metric("SquaredEuclidean", 0, Params());
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDim);
  const auto key_for = [](size_t i) -> uint64_t { return 1000u + i * 7u; };
  const auto vec_for = [](size_t i) {
    std::array<float, kDim> v{};
    for (size_t d = 0; d < kDim; ++d) {
      v[d] = static_cast<float>(i * 10 + d) * 0.25f;
    }
    return v;
  };

  // Persist a multi-block FlatStreamer file (not FlatStreamer::dump(), which
  // writes FlatSearcher format) so reopening exercises load_segment_keys_to_map.
  const std::string file_path = dir_ + "memory_reopen_multiblock.idx";
  {
    auto stg = IndexFactory::CreateStorage("MMapFileStorage");
    auto str = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, stg->init({}));
    ASSERT_EQ(0, stg->open(file_path, true));
    Params params;
    params.set(PARAM_FLAT_USE_ID_MAP, true);
    ASSERT_EQ(0, str->init(meta, params));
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

  std::ifstream in(file_path, std::ios::binary | std::ios::ate);
  ASSERT_TRUE(in.is_open());
  const auto file_size = static_cast<size_t>(in.tellg());
  ASSERT_GT(file_size, 0u);
  in.seekg(0, std::ios::beg);
  std::vector<char> raw(file_size);
  ASSERT_TRUE(in.read(raw.data(), static_cast<std::streamsize>(file_size)));

  const std::string mem_key = "flat_streamer_memory_reopen_multiblock";
  const auto remove_mem =
      ScopeGuard::Make([&] { IndexMemory::Instance()->remove(mem_key); });
  auto rope = IndexMemory::Instance()->create(mem_key);
  ASSERT_NE(nullptr, rope);
  auto &mem_block = rope->append(0);
  ASSERT_EQ(raw.size(), mem_block.append(raw.data(), raw.size()));

  auto mem_stg = IndexFactory::CreateStorage("MemoryReadStorage");
  auto reopened = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_EQ(0, mem_stg->init({}));
  ASSERT_EQ(0, mem_stg->open(mem_key, false));
  Params params;
  params.set(PARAM_FLAT_USE_ID_MAP, true);
  ASSERT_EQ(0, reopened->init(meta, params));
  ASSERT_EQ(0, reopened->open(mem_stg));

  auto provider = reopened->create_provider();
  ASSERT_NE(nullptr, provider);
  for (size_t i : {size_t{0}, size_t{31}, size_t{32}, size_t{64}, size_t{128}}) {
    const auto expected = vec_for(i);
    IndexStorage::MemoryBlock got;
    ASSERT_EQ(0, provider->get_vector(key_for(i), got)) << "row=" << i;
    ASSERT_NE(nullptr, got.data());
    EXPECT_EQ(0, std::memcmp(expected.data(), got.data(), sizeof(expected)))
        << "row=" << i;
  }
  provider.reset();
  ASSERT_EQ(0, reopened->close());
  ASSERT_EQ(0, mem_stg->close());
}

TEST_F(FlatStreamerTest, BatchGetVectorsBudgetPolicyAndOnDemandOverwriteTracking) {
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

  // 1) FileReadStorage (use_pool_budget_=false, overwrite_state_=nullptr):
  // 2x2 matrix ({128, 129} x {unreserved, pre-reserved}) succeeds with exact
  // headroom = count * kElemBytes (only vector read buffers are charged), and
  // fails cleanly with IndexError_NoMemory below that threshold.
  {
    auto file_stg = IndexFactory::CreateStorage("FileReadStorage");
    auto str = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, file_stg->init({}));
    ASSERT_EQ(0, file_stg->open(path, false));
    ASSERT_EQ(0, str->init(meta, {}));
    ASSERT_EQ(0, str->open(file_stg));
    auto prov = str->create_provider();

    for (uint32_t count : {128u, 129u}) {
      for (bool pre_reserve : {false, true}) {
        SCOPED_TRACE("file count=" + std::to_string(count) +
                     " pre_reserve=" + std::to_string(pre_reserve));
        std::vector<IndexStorage::MemoryBlock> blocks;
        if (pre_reserve) blocks.reserve(count);
        test::WithBudgetHeadroom(count * kElemBytes, [&] {
          ASSERT_EQ(0, prov->get_vectors(all_keys.data(), count, blocks));
        });
        ASSERT_EQ(count, blocks.size());
        for (size_t i : {size_t{0}, size_t{count - 1}}) {
          const auto expected = vec_for(i);
          ASSERT_NE(nullptr, blocks[i].data());
          EXPECT_EQ(0, std::memcmp(expected.data(), blocks[i].data(),
                                   kElemBytes));
        }
      }
      // Strictly below vector-read buffer demand -> NoMemory + empty blocks.
      std::vector<IndexStorage::MemoryBlock> blocks;
      blocks.reserve(count);
      test::WithBudgetHeadroom(count * kElemBytes - 1, [&] {
        EXPECT_EQ(IndexError_NoMemory,
                  prov->get_vectors(all_keys.data(), count, blocks));
      });
      EXPECT_TRUE(blocks.empty());
    }
    prov.reset();
    ASSERT_EQ(0, str->close());
    ASSERT_EQ(0, file_stg->close());
  }

  // 2) Read-only BufferReadStorage in pure bypass mode (use_pool_budget_=true,
  // overwrite_state_=nullptr, count=129): locs & blocks.reserve remain
  // budgeted while row_keys is skipped.
  {
    // Persist the same streamer index into BufferStorage with a sparse trailing
    // pad segment so metadata_bytes >> unpacker scratch (> 64 KiB), allowing
    // BufferReadStorage::open() to unpack cleanly while forcing bypass mode.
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
    const size_t page_count =
        file_size == 0 ? 0 : (file_size - 1) / kVectorPageSize + 1;
    const size_t metadata_bytes =
        VecBufferPool::metadata_bytes_for_page_count(page_count);
    ASSERT_GT(metadata_bytes, 64UL << 10);

    auto bp_stg = IndexFactory::CreateStorage("BufferReadStorage");
    ASSERT_EQ(0, bp_stg->init({}));
    test::WithBudgetHeadroom(metadata_bytes, [&] {
      ASSERT_EQ(0, bp_stg->open(bypass_path, false));
    });
    ASSERT_NE(nullptr, bp_stg->vec_buffer_pool());
    ASSERT_FALSE(bp_stg->vec_buffer_pool()->cache_enabled());

    auto str = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, str->init(meta, {}));
    ASSERT_EQ(0, str->open(bp_stg));
    auto prov = str->create_provider();

    constexpr size_t kAlign = 4096UL;
    const size_t vec_buf_bytes = kRows * kAlign;
    const size_t locs_bytes = kRows * sizeof(VectorLocation);
    const size_t row_keys_bytes = kRows * (3 * sizeof(uint32_t));
    const size_t blocks_cap_bytes = kRows * sizeof(IndexStorage::MemoryBlock);

    // Pre-reserved blocks: upper bound (enough for locs + vectors, NOT
    // row_keys) succeeds; lower bound (not enough for locs) returns NoMemory.
    {
      std::vector<IndexStorage::MemoryBlock> blocks;
      blocks.reserve(kRows);
      test::WithBudgetHeadroom(vec_buf_bytes + locs_bytes + row_keys_bytes / 2,
                               [&] {
        ASSERT_EQ(0, prov->get_vectors(all_keys.data(), kRows, blocks));
      });
      ASSERT_EQ(kRows, blocks.size());
      const auto expected_last = vec_for(kRows - 1);
      EXPECT_EQ(0, std::memcmp(expected_last.data(), blocks.back().data(),
                               kElemBytes));
    }
    {
      std::vector<IndexStorage::MemoryBlock> blocks;
      blocks.reserve(kRows);
      test::WithBudgetHeadroom(vec_buf_bytes + locs_bytes / 2, [&] {
        EXPECT_EQ(IndexError_NoMemory,
                  prov->get_vectors(all_keys.data(), kRows, blocks));
      });
      EXPECT_TRUE(blocks.empty());
    }
    // Unreserved blocks: blocks.reserve(kRows) is scoped before vector reads
    // and must fail NoMemory when headroom < locs + blocks_cap, while the
    // non-row_keys upper bound still succeeds.
    {
      std::vector<IndexStorage::MemoryBlock> blocks;
      test::WithBudgetHeadroom(locs_bytes + blocks_cap_bytes - 1, [&] {
        EXPECT_EQ(IndexError_NoMemory,
                  prov->get_vectors(all_keys.data(), kRows, blocks));
      });
      EXPECT_TRUE(blocks.empty());
      EXPECT_EQ(0u, blocks.capacity());
    }
    {
      std::vector<IndexStorage::MemoryBlock> blocks;
      test::WithBudgetHeadroom(vec_buf_bytes + locs_bytes + row_keys_bytes / 2,
                               [&] {
        ASSERT_EQ(0, prov->get_vectors(all_keys.data(), kRows, blocks));
      });
      ASSERT_EQ(kRows, blocks.size());
    }
    prov.reset();
    ASSERT_EQ(0, str->close());
    ASSERT_EQ(0, bp_stg->close());
  }

  // 3) Writable BufferStorage (use_pool_budget_=true, overwrite_state_!=null,
  // count=129 > 128): concurrent overwrite returns Busy with empty blocks and
  // retry succeeds; budget exhaustion returns NoMemory with empty blocks and
  // clean guard unregistration, then retry succeeds.
  {
    const std::string wpath = dir_ + "batch_get_vectors_writable_bp.idx";
    auto raw_stg = IndexFactory::CreateStorage("BufferStorage");
    auto stg = std::make_shared<FailingFlatStorage>(raw_stg);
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

    // 3a) Concurrent overwrite of row 0 during count=129 batch read.
    std::array<float, kDim> updated0{};
    updated0.fill(777.0f);
    std::vector<IndexStorage::MemoryBlock> blocks;
    auto run_paused_overwrite = [&](int *write_ret, int *read_ret,
                                    bool *writer_ran) {
      *writer_ran = false;
      return test::RunPausedAsync(
          [&](auto hook) { stg->set_before_read(std::move(hook)); },
          [&] { stg->set_before_read({}); },
          [&] { return prov->get_vectors(pos_keys.data(), kRows, blocks); },
          [&] {
            *writer_ran = true;
            *write_ret = str->add_with_id_impl(0u, updated0.data(), qmeta, ctx);
          },
          read_ret);
    };

    // Reader failing before reaching the pause hook (e.g. OOM on heap_locs)
    // must wake wait_arrived() immediately instead of hanging.
    ASSERT_EQ(0, str->flush(0));
    test::WithBudgetHeadroom(64 * sizeof(VectorLocation), [&] {
      int write_ret = 0;
      int read_ret = 0;
      bool writer_ran = true;
      EXPECT_FALSE(run_paused_overwrite(&write_ret, &read_ret, &writer_ran));
      EXPECT_FALSE(writer_ran);
      EXPECT_EQ(IndexError_NoMemory, read_ret);
      EXPECT_TRUE(blocks.empty());
    });

    // Fault-injected overwrite preparation failure must release the latch and
    // join the paused reader promptly rather than hanging.
    {
      stg->set_before_prepare_write([] { return IndexError_NoMemory; });
      const auto clear_prep_hook =
          ScopeGuard::Make([&] { stg->set_before_prepare_write({}); });
      int write_ret = 0;
      int read_ret = -1;
      bool writer_ran = false;
      ASSERT_TRUE(run_paused_overwrite(&write_ret, &read_ret, &writer_ran));
      EXPECT_TRUE(writer_ran);
      EXPECT_EQ(IndexError_NoMemory, write_ret);
      EXPECT_EQ(0, read_ret);
      ASSERT_EQ(kRows, blocks.size());
      const auto orig0 = vec_for(0);
      EXPECT_EQ(0, std::memcmp(orig0.data(), blocks[0].data(), kElemBytes));
      blocks.clear();
    }

    // Successful concurrent overwrite during count=129 batch read -> Busy.
    {
      int write_ret = -1;
      int read_ret = 0;
      bool writer_ran = false;
      ASSERT_TRUE(run_paused_overwrite(&write_ret, &read_ret, &writer_ran));
      EXPECT_TRUE(writer_ran);
      ASSERT_EQ(0, write_ret);
      EXPECT_EQ(IndexError_Busy, read_ret);
      EXPECT_TRUE(blocks.empty());
    }

    ASSERT_EQ(0, prov->get_vectors(pos_keys.data(), kRows, blocks));
    ASSERT_EQ(kRows, blocks.size());
    EXPECT_EQ(0, std::memcmp(updated0.data(), blocks[0].data(), kElemBytes));
    blocks.clear();

    // 3b) Budget exhaustion during count=129 batch read -> NoMemory + retry.
    // Flush dirty pages first so DrainEvictablePages() leaves no reclaimable
    // pages when testing heap_locs/heap_keys admission failure.
    ASSERT_EQ(0, str->flush(0));
    test::WithBudgetHeadroom(64 * sizeof(VectorLocation), [&] {
      EXPECT_EQ(IndexError_NoMemory,
                prov->get_vectors(pos_keys.data(), kRows, blocks));
    });
    EXPECT_TRUE(blocks.empty());

    ASSERT_EQ(0, prov->get_vectors(pos_keys.data(), kRows, blocks));
    ASSERT_EQ(kRows, blocks.size());
    EXPECT_EQ(0, std::memcmp(updated0.data(), blocks[0].data(), kElemBytes));
    const auto expected_last = vec_for(kRows - 1);
    EXPECT_EQ(0, std::memcmp(expected_last.data(), blocks.back().data(),
                             kElemBytes));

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
