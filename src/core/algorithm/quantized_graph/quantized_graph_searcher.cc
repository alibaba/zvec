// Copyright 2026-present the zvec project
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
#include "quantized_graph_searcher.h"
#include <cmath>
#include <zvec/core/framework/index_factory.h>
#include "quantized_graph_index.h"
#include "quantized_graph_query.h"
#include "quantized_graph_search_context.h"

namespace zvec::core {
namespace {
class GraphContext final : public QuantizedGraphSearchContext {
 public:
  GraphContext(size_t dim, bool angular, IndexMetric::MatrixDistance dist)
      : dimension(dim), cosine(angular), query(dim, std::move(dist)) {}

  void set_topk(uint32_t k) override {
    k_ = k;
  }

  uint32_t topk() const override {
    return k_;
  }

  const IndexDocumentList &result() const override {
    return result(0);
  }

  const IndexDocumentList &result(size_t i) const override {
    static const IndexDocumentList empty;
    return i < docs.size() ? docs[i] : empty;
  }

  IndexDocumentList *mutable_result(size_t i) override {
    return i < docs.size() ? &docs[i] : nullptr;
  }

  int configure(uint32_t c, float margin, float width, uint32_t expansions,
                uint32_t beam, float bonus) override {
    QuantizedGraphQuery::Options o;
    o.margin = margin;
    o.bucket_width = width;
    o.max_expansions = expansions;
    o.route_beam = beam;
    o.uncertainty_bonus = bonus;
    if (!c || !o.valid()) return IndexError_InvalidArgument;
    capacity = c;
    options = o;
    return 0;
  }

  int update(const ailego::Params &p) override {
    auto o = options;
    auto c = capacity;
    auto get = [&](const char *key, auto &v) {
      return !p.has(key) || p.get(key, &v);
    };
    if (!get("capacity", c) || !c || !get("margin", o.margin) ||
        !get("bucket_width", o.bucket_width) ||
        !get("route_beam", o.route_beam) ||
        !get("uncertainty_bonus", o.uncertainty_bonus) ||
        !get("max_expansions", o.max_expansions))
      return IndexError_InvalidArgument;
    return configure(c, o.margin, o.bucket_width, o.max_expansions,
                     o.route_beam, o.uncertainty_bonus);
  }

  size_t dimension;
  bool cosine;
  QuantizedGraphQuery query;
  QuantizedGraphQuery::Options options;
  uint32_t capacity = 128;
  std::vector<float> normalized;
  std::vector<IndexDocumentList> docs;

 private:
  uint32_t k_ = 10;
};
}  // namespace

int QuantizedGraphSearcher::cleanup() {
  entity_ = {};
  stats_.clear();
  return 0;
}

int QuantizedGraphSearcher::load(IndexStorage::Pointer storage,
                                 IndexMetric::Pointer metric) {
  if (!QuantizedGraphSupported()) return IndexError_Unsupported;
  if (!storage) return IndexError_InvalidArgument;

  QuantizedGraphSearcherEntity next;
  int rc = next.load(*storage);
  if (rc) return rc;

  const size_t dim = next.data()->dimension;
  const bool cosine = next.data()->cosine;
  IndexMeta meta(IndexMeta::DT_FP32, dim);
  if (cosine) meta.set_metric("Cosine", 0, ailego::Params{});
  if (metric && metric->name() != meta.metric_name())
    return IndexError_InvalidArgument;

  auto exact =
      IndexFactory::CreateMetric(cosine ? "InnerProduct" : "SquaredEuclidean");
  if (!exact || exact->init(meta, {})) return IndexError_Unsupported;
  distance_ = [dist = exact->distance(), cosine](const void *a, const void *b,
                                                 size_t d, float *v) {
    dist(a, b, d, v);
    if (cosine) *v += 1.f;
  };

  meta_ = std::move(meta);
  entity_ = std::move(next);
  stats_.set_loaded_count(entity_.keys().size());
  return 0;
}

IndexContext::Pointer QuantizedGraphSearcher::create_context() const {
  if (!entity_.index()) return nullptr;
  auto c = std::make_unique<GraphContext>(entity_.data()->dimension,
                                          entity_.data()->cosine, distance_);
  if (c->update(params_)) return nullptr;
  return c;
}

int QuantizedGraphSearcher::search_impl(const void *v, const IndexQueryMeta &m,
                                        uint32_t count,
                                        Context::Pointer &ctx) const {
  auto *c = dynamic_cast<GraphContext *>(ctx.get());
  if (!entity_.index() || !c || (!v && count) ||
      c->dimension != entity_.data()->dimension ||
      c->cosine != entity_.data()->cosine ||
      m.dimension() != entity_.data()->dimension ||
      m.data_type() != IndexMeta::DT_FP32 ||
      m.element_size() != meta_.element_size())
    return IndexError_InvalidArgument;

  c->docs.resize(count);
  for (uint32_t i = 0; i < count; ++i) {
    auto &docs = c->docs[i];
    docs.clear();
    if (!c->topk()) continue;

    const float *q = static_cast<const float *>(v) + i * c->dimension;
    double norm = 0;
    const double limit = std::sqrt(double(std::numeric_limits<float>::max()) /
                                   (16 * c->dimension));
    for (size_t d = 0; d < c->dimension; ++d) {
      if (!(std::abs(q[d]) <= limit)) return IndexError_InvalidArgument;
      if (c->cosine) norm += double(q[d]) * q[d];
    }
    if (c->cosine) {
      if (!norm) return IndexError_InvalidArgument;
      c->normalized.assign(q, q + c->dimension);
      const auto scale = 1 / std::sqrt(norm);
      for (auto &x : c->normalized) x *= scale;
      q = c->normalized.data();
    }

    QuantizedGraphQuery::Filter filter;
    if (c->filter().is_valid())
      filter = [this, c](uint32_t id) {
        return c->filter()(entity_.keys()[id]);
      };
    int rc =
        c->query.reset(q, std::min<size_t>(c->topk(), entity_.keys().size()),
                       c->capacity, c->options, 0, std::move(filter));
    if (!rc) rc = entity_.index()->search(*entity_.data(), c->query);
    if (rc) return rc;

    for (auto &hit : c->query.results()) {
      if (docs.size() == c->topk()) break;
      if (!c->threshold_set() || hit.second <= c->threshold())
        docs.emplace_back(entity_.keys()[hit.first], hit.second);
    }
  }
  return 0;
}

INDEX_FACTORY_REGISTER_SEARCHER(QuantizedGraphSearcher);
}  // namespace zvec::core
