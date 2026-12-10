// Linux, C++17. From the zvec repository root:
//   cmake -S . -B build -DBUILD_CPP_EXAMPLES=ON -DCMAKE_BUILD_TYPE=Release
//   cmake --build build --target cancel-optimize-example -j4
//   ./build/bin/cancel-optimize-example cancel /tmp/zvec-cancel-demo
//   ./build/bin/cancel-optimize-example close  /tmp/zvec-close-demo
// Each run creates a fresh collection. Pass a row count as the last argument.
#include <pthread.h>
#include <signal.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <zvec/db/collection.h>
#include <zvec/db/config.h>

using namespace zvec;
using Clock = std::chrono::steady_clock;

namespace {
// The owning shared_ptr in main stays alive until the handler is removed.
std::atomic<Collection *> active{nullptr};
static_assert(decltype(active)::is_always_lock_free);

void on_sigint(int) noexcept {
  if (auto *collection = active.load(std::memory_order_relaxed)) {
    collection->cancel_optimize();
  }
}

void check(const Status &s) {
  if (!s.ok()) throw std::runtime_error(s.message());
}

Doc make_doc(int id) {
  std::mt19937 random(static_cast<uint32_t>(id));
  Doc doc;
  doc.set_pk(std::to_string(id));
  doc.set<int32_t>("pid", id);
  doc.set<int32_t>("dataTime", random() >> 1);
  doc.set("mail", "user" + std::to_string(id) + "@example.test");
  std::vector<float> vec(62);
  double norm = 0;
  for (auto &x : vec) {
    x = 2.f * float(random()) / random.max() - 1.f;
    norm += static_cast<double>(x) * x;
  }
  const float scale = 1.0 / std::sqrt(norm);
  for (auto &x : vec) x *= scale;
  doc.set("vec", std::move(vec));
  return doc;
}

void insert(Collection &coll, int first, int count) {
  std::vector<Doc> batch;
  for (int i = 0; i < count; ++i) batch.push_back(make_doc(first + i));
  auto result = coll.insert(batch);
  if (!result) throw std::runtime_error(result.error().message());
  for (const auto &s : *result) check(s);
}
}  // namespace

int main(int argc, char **argv) try {
  if (argc < 3 || argc > 4 ||
      (std::string(argv[1]) != "cancel" && std::string(argv[1]) != "close")) {
    std::cerr << "Usage: " << argv[0] << " cancel|close NEW_DB_PATH [rows]\n";
    return 2;
  }
  const bool cancel = std::string(argv[1]) == "cancel";
  const std::string path = argv[2];
  const int rows = argc == 4 ? std::stoi(argv[3]) : 100000;
  if (rows < 1 || rows == std::numeric_limits<int>::max() ||
      std::filesystem::exists(path)) {
    throw std::runtime_error(
        "Use a fresh database path and a positive row count below INT_MAX");
  }
  GlobalConfig::ConfigData config;
  config.optimize_thread_count = 1;
  check(GlobalConfig::Instance().initialize(config));
  CollectionSchema schema("cancel_demo");
  auto range = std::make_shared<InvertIndexParams>(true);
  auto hnsw = std::make_shared<HnswIndexParams>(MetricType::COSINE, 16, 200,
                                                QuantizeType::INT8);
  check(schema.add_field(
      std::make_shared<FieldSchema>("pid", DataType::INT32, true, range)));
  check(schema.add_field(
      std::make_shared<FieldSchema>("dataTime", DataType::INT32, true, range)));
  check(schema.add_field(
      std::make_shared<FieldSchema>("mail", DataType::STRING, false)));
  check(schema.add_field(std::make_shared<FieldSchema>(
      "vec", DataType::VECTOR_FP32, 62, false, hnsw)));
  auto created =
      Collection::CreateAndOpen(path, schema, CollectionOptions{false, true});
  if (!created) throw std::runtime_error(created.error().message());
  auto coll = *created;
  for (int i = 0; i < rows;) {
    int count = std::min(1000, rows - i);
    insert(*coll, i, count);
    i += count;
  }
  check(coll->flush());

  struct sigaction previous;
  sigset_t saved_mask;
  if (cancel) {
    active.store(coll.get());
    struct sigaction action = {};
    action.sa_handler = on_sigint;
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGINT, &action, &previous) != 0)
      throw std::runtime_error("sigaction failed");
    sigset_t interrupt;
    sigemptyset(&interrupt);
    sigaddset(&interrupt, SIGINT);
    if (pthread_sigmask(SIG_UNBLOCK, &interrupt, &saved_mask) != 0)
      throw std::runtime_error(
          "Could not unblock SIGINT on the optimizing thread");
  }
  auto main_thread = pthread_self();
  Clock::time_point request, close_return;
  Status close_status;
  int signal_error = 0;
  std::cout << "Starting single-thread optimize on " << rows << " rows"
            << std::endl;
  std::thread control([&] {
    std::this_thread::sleep_for(std::chrono::seconds(1));
    if (cancel) {
      request = Clock::now();
      signal_error = pthread_kill(main_thread, SIGINT);
    } else {
      std::cout << "Control thread entering close()" << std::endl;
      request = Clock::now();
      close_status = coll->close();
      close_return = Clock::now();
    }
  });
  auto status = coll->optimize(OptimizeOptions{1});
  auto returned = Clock::now();
  control.join();
  if (cancel) {
    active.store(nullptr);
    if (pthread_sigmask(SIG_SETMASK, &saved_mask, nullptr) != 0 ||
        sigaction(SIGINT, &previous, nullptr) != 0 || signal_error != 0)
      throw std::runtime_error("SIGINT setup or delivery failed");
  }
  if (returned <= request)
    throw std::runtime_error(
        "Optimize finished before the request. Increase rows.");
  using Millis = std::chrono::duration<double, std::milli>;
  if (cancel) {
    if (status.code() != StatusCode::CANCELLED)
      throw std::runtime_error("Expected CANCELLED, got: " + status.message());
    std::cout << "optimize returned CANCELLED after "
              << Millis(returned - request).count() << " ms\n";
    // Continue writing on the same handle after optimize unwinds.
    insert(*coll, rows, 1);
    check(coll->close());
  } else {
    check(status);
    check(close_status);
    std::cout << "optimize returned OK; close waited "
              << Millis(close_return - request).count() << " ms\n";
  }

  auto reopened = Collection::Open(path, CollectionOptions{true, true});
  if (!reopened) throw std::runtime_error(reopened.error().message());
  auto stats = (*reopened)->stats().value();
  int expected = rows + (cancel ? 1 : 0);
  if (stats.doc_count != static_cast<uint64_t>(expected) ||
      stats.index_completeness.at("vec") != (cancel ? 0.0 : 1.0))
    throw std::runtime_error(
        "Unexpected reopened row count or index completeness");
  for (int id : {0, rows / 2, rows - 1, expected - 1}) {
    auto key = std::to_string(id);
    auto doc = (*reopened)->fetch({key}).value().at(key);
    if (!doc || !(*doc == make_doc(id)))
      throw std::runtime_error("Mismatch for key " + key);
  }
  std::cout << "Reopened " << expected << " rows, HNSW completeness "
            << stats.index_completeness.at("vec")
            << ", sample fields and vectors match\n";
  check((*reopened)->close());
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
