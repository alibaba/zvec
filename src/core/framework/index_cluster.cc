// namespace aitheta2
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

#include <cmath>
#include <cstring>
#include <zvec/core/framework/index_bundle.h>
#include <zvec/core/framework/index_cluster.h>
#include <zvec/core/framework/index_error.h>
#include "cosine_layout.h"

namespace zvec {
namespace core {

// Clients built before cosine history was introduced own their vectors and
// destroy them with the original stride. Only convert at that ABI boundary.
struct IndexCluster::LegacyCentroid {
  std::string buffer;
  double score;
  size_t follows;
  std::vector<const void *> similars;
  LegacyList subitems;

  static CentroidList Import(const LegacyList &src) {
    CentroidList dest;
    dest.reserve(src.size());
    for (const auto &item : src) {
      auto &cent = dest.emplace_back(item.buffer.data(), item.buffer.size());
      cent.set_score(item.score);
      cent.set_follows(item.follows);
      cent.set_similars(item.similars);
      cent.set_subitems(Import(item.subitems));
    }
    return dest;
  }

  // A v1 client has no separate storage for a sum. Return its historical
  // arithmetic mean so a subsequent batch can recover mean * follows.
  template <typename T>
  static void WriteMean(const Centroid &cent, std::string *feature) {
    const auto &sum = cent.cosine_sum();
    for (size_t i = 0; i < sum.size(); ++i) {
      const T value = static_cast<float>(sum[i] / cent.follows());
      std::memcpy(feature->data() + i * sizeof(T), &value, sizeof(T));
    }
  }

  static void Export(const CentroidList &src, LegacyList &dest) {
    dest.resize(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
      const auto &cent = src[i];
      auto &item = dest[i];
      item.buffer = cent.buffer();
      const size_t dim = cent.cosine_sum().size();
      if (dim && cent.follows()) {
        if (cent.size() == dim * sizeof(float) + sizeof(float)) {
          WriteMean<float>(cent, &item.buffer);
        } else if (cent.size() ==
                   dim * sizeof(ailego::Float16) + sizeof(float)) {
          WriteMean<ailego::Float16>(cent, &item.buffer);
        }
      }
      item.score = cent.score();
      item.follows = cent.follows();
      item.similars = cent.similars();
      Export(cent.subitems(), item.subitems);
    }
  }
};

int IndexCluster::cluster_legacy(IndexThreads::Pointer threads,
                                 LegacyList &cents) {
  auto training = LegacyCentroid::Import(cents);
  int result = cluster(std::move(threads), training);
  if (result == 0) LegacyCentroid::Export(training, cents);
  return result;
}

int IndexCluster::classify_legacy(IndexThreads::Pointer threads,
                                  LegacyList &cents) {
  auto training = LegacyCentroid::Import(cents);
  int result = classify(std::move(threads), training);
  if (result == 0) LegacyCentroid::Export(training, cents);
  return result;
}

int IndexCluster::label_legacy(IndexThreads::Pointer threads,
                               const LegacyList &cents,
                               std::vector<uint32_t> *out) {
  return label(std::move(threads), LegacyCentroid::Import(cents), out);
}

static const std::string CLUSTER_CENTROIDS_FEATURES_NAME =
    "IndexCluster.Centroids.Features";
static const std::string CLUSTER_CENTROIDS_INDEXES_NAME =
    "IndexCluster.Centroids.Indexes";
static const std::string CLUSTER_COSINE_SUMS_NAME =
    "IndexCluster.Centroids.CosineSums";

/*! Item Centroid Format
 */
struct ItemCentroidFormat {
  uint32_t parent;
  uint32_t reserved0_;
  uint64_t follows;
  double score;
  uint64_t reserved1_;
};

static inline bool GatherSubitemsCount(const ItemCentroidFormat *format,
                                       size_t count,
                                       std::vector<uint32_t> *out) {
  out->resize(count + 1);

  for (const ItemCentroidFormat *it = format, *end = format + count; it != end;
       ++it) {
    uint32_t parent = it->parent + 1;
    if (parent > count) {
      return false;
    }
    (*out)[parent] += 1;
  }
  return (out->front() != 0);
}

// Optional records in preorder: uint64_t centroid ordinal followed by one
// double per coordinate. The Features and Indexes layouts stay unchanged.
static int RestoreCosineSums(
    const IndexMeta &meta, const ailego::BlobWrap &blob,
    const std::vector<IndexCluster::Centroid *> &items) {
  const size_t dim = CosineCoordinateCount(meta);
  if (!dim || !blob.is_valid() || blob.size() <= sizeof(uint64_t) ||
      dim > (blob.size() - sizeof(uint64_t)) / sizeof(double)) {
    return IndexError_InvalidFormat;
  }
  const size_t bytes = dim * sizeof(double);
  const size_t stride = sizeof(uint64_t) + bytes;
  if (blob.size() % stride != 0) return IndexError_InvalidLength;

  const auto *data = static_cast<const char *>(blob.buffer());
  size_t next = 0;
  for (size_t offset = 0; offset < blob.size(); offset += stride) {
    uint64_t index;
    std::memcpy(&index, data + offset, sizeof(index));
    if (index < next || index >= items.size()) return IndexError_InvalidFormat;
    const size_t ordinal = static_cast<size_t>(index);
    next = ordinal + 1;
    if (!items[ordinal]->follows()) return IndexError_InvalidFormat;
    std::vector<double> sum(dim);
    std::memcpy(sum.data(), data + offset + sizeof(index), bytes);
    for (double value : sum) {
      if (!std::isfinite(value)) return IndexError_InvalidFormat;
    }
    if (!items[ordinal]->set_cosine_sum(std::move(sum))) {
      return IndexError_InvalidFormat;
    }
  }
  return 0;
}

int IndexCluster::Deserialize(const IndexMeta &meta,
                              IndexBundle::Pointer bundle,
                              CentroidList *cents) {
  if (!bundle || !cents) {
    return IndexError_InvalidArgument;
  }

  ailego::BlobWrap features = bundle->get(CLUSTER_CENTROIDS_FEATURES_NAME);
  ailego::BlobWrap indexes = bundle->get(CLUSTER_CENTROIDS_INDEXES_NAME);

  if (!features.is_valid() || !indexes.is_valid()) {
    return IndexError_InvalidArgument;
  }

  if (features.size() % meta.element_size() != 0 ||
      indexes.size() % sizeof(ItemCentroidFormat) != 0) {
    return IndexError_InvalidLength;
  }

  size_t count = features.size() / meta.element_size();
  if (indexes.size() / sizeof(ItemCentroidFormat) != count) {
    return IndexError_InvalidLength;
  }

  const ItemCentroidFormat *format =
      reinterpret_cast<const ItemCentroidFormat *>(indexes.buffer());
  std::vector<uint32_t> subitems;

  if (!GatherSubitemsCount(format, count, &subitems)) {
    return IndexError_InvalidFormat;
  }

  std::vector<Centroid *> items;
  items.reserve(count);
  cents->clear();
  cents->reserve(subitems.front());

  const uint8_t *feat = reinterpret_cast<const uint8_t *>(features.buffer());
  size_t feat_size = meta.element_size();

  for (size_t i = 0; i < count; ++i, ++format, feat += feat_size) {
    CentroidList *current = cents;

    if (format->parent != static_cast<uint32_t>(-1)) {
      if (format->parent >= items.size()) {
        return IndexError_InvalidFormat;
      }
      current = items[format->parent]->mutable_subitems();
    }
    current->emplace_back(feat, feat_size);

    // Update information
    Centroid *last_one = &(current->back());
    last_one->set_follows(static_cast<size_t>(format->follows));
    last_one->set_score(format->score);
    last_one->mutable_subitems()->reserve(subitems[i + 1]);
    items.push_back(last_one);
  }
  if (bundle->has(CLUSTER_COSINE_SUMS_NAME)) {
    return RestoreCosineSums(meta, bundle->get(CLUSTER_COSINE_SUMS_NAME),
                             items);
  }
  return 0;
}

static bool SerializeToBuffers(const IndexCluster::CentroidList &cents,
                               size_t cosine_dim, std::string *features,
                               std::string *indexes, std::string *sums) {
  uint32_t parent =
      static_cast<uint32_t>(indexes->size() / sizeof(ItemCentroidFormat)) - 1;

  for (const auto &it : cents) {
    const auto &sum = it.cosine_sum();
    if (!sum.empty()) {
      if (sum.size() != cosine_dim || !it.follows()) return false;
      for (double value : sum) {
        if (!std::isfinite(value)) return false;
      }
      const uint64_t index = indexes->size() / sizeof(ItemCentroidFormat);
      sums->append(reinterpret_cast<const char *>(&index), sizeof(index));
      sums->append(reinterpret_cast<const char *>(sum.data()),
                   sum.size() * sizeof(double));
    }
    ItemCentroidFormat format{parent, 0, it.follows(), it.score(), 0};
    indexes->append(reinterpret_cast<const char *>(&format), sizeof(format));
    features->append(reinterpret_cast<const char *>(it.feature()), it.size());

    if (!it.subitems().empty() &&
        !SerializeToBuffers(it.subitems(), cosine_dim, features, indexes,
                            sums)) {
      return false;
    }
  }
  return true;
}

int IndexCluster::Serialize(const IndexMeta &meta, const CentroidList &cents,
                            IndexBundle::Pointer *out) {
  size_t cents_total = cents.size();

  // Check the centroids
  for (const auto &it : cents) {
    if (!it.is_matched(meta)) {
      return IndexError_Mismatch;
    }
    cents_total += it.subcount();
  }

  std::string features, indexes, sums;
  features.reserve(cents_total * meta.element_size());
  indexes.reserve(cents_total * sizeof(ItemCentroidFormat));
  if (!SerializeToBuffers(cents, CosineCoordinateCount(meta), &features,
                          &indexes, &sums)) {
    return IndexError_Mismatch;
  }

  std::shared_ptr<MemoryIndexBundle> bundle =
      std::make_shared<MemoryIndexBundle>();

  bundle->set(CLUSTER_CENTROIDS_FEATURES_NAME, std::move(features));
  bundle->set(CLUSTER_CENTROIDS_INDEXES_NAME, std::move(indexes));
  if (!sums.empty()) bundle->set(CLUSTER_COSINE_SUMS_NAME, std::move(sums));
  *out = std::move(bundle);

  return 0;
}

}  // namespace core
}  // namespace zvec
