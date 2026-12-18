// Linux, C++17. From the zvec repository root:
//   cmake -S . -B build -DBUILD_CPP_EXAMPLES=ON -DCMAKE_BUILD_TYPE=Release
//   cmake --build build --target cancel-optimize-example -j4
//   ./build/bin/cancel-optimize-example /tmp/zvec-cancel-demo
// Wait for the optimize prompt, then press Ctrl-C. Use a fresh path for each
// run.
#include <pthread.h>
#include <signal.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <zvec/db/collection.h>
#include <zvec/db/config.h>

using namespace zvec;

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
  if (argc != 2 || std::filesystem::exists(argv[1])) {
    std::cerr << "Usage: " << argv[0] << " NEW_DB_PATH\n";
    return 2;
  }
  const std::string path = argv[1];
  constexpr int rows = 100000;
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
  constexpr int batch_size = 1000;
  for (int i = 0; i < rows; i += batch_size) insert(*coll, i, batch_size);
  check(coll->flush());

  // Keep the collection alive while the native signal handler can access it.
  active.store(coll.get());
  struct sigaction action = {};
  struct sigaction previous;
  action.sa_handler = on_sigint;
  sigemptyset(&action.sa_mask);
  if (sigaction(SIGINT, &action, &previous) != 0)
    throw std::runtime_error("Could not install the SIGINT handler");
  sigset_t interrupt, saved_mask;
  sigemptyset(&interrupt);
  sigaddset(&interrupt, SIGINT);
  if (pthread_sigmask(SIG_UNBLOCK, &interrupt, &saved_mask) != 0)
    throw std::runtime_error("Could not unblock SIGINT");

  std::cout
      << "Starting optimize with one worker. Press Ctrl-C during the build."
      << std::endl;
  auto status = coll->optimize(OptimizeOptions{1});
  active.store(nullptr);
  if (pthread_sigmask(SIG_SETMASK, &saved_mask, nullptr) != 0 ||
      sigaction(SIGINT, &previous, nullptr) != 0)
    throw std::runtime_error("Could not restore SIGINT settings");
  if (status.ok()) {
    std::cout
        << "Optimize finished before cancellation. Rerun with a fresh path.\n";
    check(coll->close());
    return 2;
  }
  if (status.code() != StatusCode::CANCELLED)
    throw std::runtime_error(status.message());

  std::cout
      << "optimize returned CANCELLED; continuing on the same collection\n";
  insert(*coll, rows, 1);
  check(coll->close());
  auto reopened = Collection::Open(path, CollectionOptions{true, true});
  if (!reopened) throw std::runtime_error(reopened.error().message());
  auto stats = (*reopened)->stats().value();
  constexpr int expected = rows + 1;
  if (stats.doc_count != static_cast<uint64_t>(expected) ||
      stats.index_completeness.at("vec") != 0.0)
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
