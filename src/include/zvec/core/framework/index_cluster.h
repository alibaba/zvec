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
#pragma once

#include <cstdint>
#include <cstring>
#include <string_view>
#include <zvec/ailego/container/params.h>
#include <zvec/ailego/container/vector.h>
#include <zvec/ailego/parallel/thread_pool.h>
#include <zvec/core/framework/index_bundle.h>
#include <zvec/core/framework/index_features.h>
#include <zvec/core/framework/index_meta.h>
#include <zvec/core/framework/index_module.h>
#include <zvec/core/framework/index_threads.h>

namespace zvec {
namespace core {

/*! Index Cluster
 */
struct IndexCluster : public IndexModule {
 public:
  //! Index Cluster Pointer
  typedef std::shared_ptr<IndexCluster> Pointer;

  /*! Index Cluster Centroid
   */
  class Centroid {
   public:
    //! Constructor
    Centroid()
        : buffer_(), score_(0.0), follows_(0), similars_(), subitems_() {}

    //! Constructor
    Centroid(const void *feat, size_t bytes)
        : buffer_(std::string(reinterpret_cast<const char *>(feat), bytes)),
          score_(0.0),
          follows_(0),
          similars_(),
          subitems_() {}

    Centroid(const Centroid &) = default;
    Centroid(Centroid &&) = default;
    Centroid &operator=(const Centroid &rhs) = default;
    Centroid &operator=(Centroid &&) = default;

    //! Less than
    bool operator<(const Centroid &rhs) const {
      return (this->score_ < rhs.score_);
    }

    //! Test if matchs the meta
    bool is_matched(const IndexMeta &meta) const {
      if (size() != meta.element_size()) {
        return false;
      }
      for (const auto &it : subitems_) {
        if (!it.is_matched(meta)) {
          return false;
        }
      }
      return true;
    }

    //! Set feature of centroid
    void set_feature(const void *feat, size_t bytes) {
      buffer_.assign(std::string(reinterpret_cast<const char *>(feat), bytes));
    }

    //! Set feature of centroid
    template <typename T, typename Base>
    void set_feature(const ailego::NumericalVector<T, Base> &feat) {
      buffer_.assign(static_cast<const Base &>(feat));
    }

    //! Set feature of centroid
    template <typename T>
    void set_feature(ailego::NumericalVector<T> &&feat) {
      buffer_.assign(std::forward<ailego::NumericalVector<T>>(feat));
    }

    //! Set score of centroid
    void set_score(double val) {
      score_ = val;
    }

    //! Set follows of centroid
    void set_follows(size_t count) {
      if (follows_ != count) discard_cosine_sum();
      follows_ = count;
    }

    // A batch training record owns its sum after the feature prefix. The
    // footer is in-memory only. On disk the sum has its own bundle entry.
    size_t cosine_sum_size() const {
      const size_t bytes = buffer_.size();
      if (!follows_ || bytes < sizeof(SumFooter)) return 0;
      SumFooter footer;
      std::memcpy(&footer, buffer_.data() + bytes - sizeof(footer),
                  sizeof(footer));
      if (footer.magic != kSumMagic || !footer.dimensions) return 0;
      const size_t payload = bytes - sizeof(footer);
      if (footer.dimensions > payload / sizeof(double)) return 0;
      const size_t feature = payload - footer.dimensions * sizeof(double);
      const size_t dim = static_cast<size_t>(footer.dimensions);
      return matches_cosine_layout(feature, dim) ? dim : 0;
    }

    std::vector<double> cosine_sum() const {
      const size_t dim = cosine_sum_size();
      std::vector<double> sum(dim);
      if (dim) {
        const size_t bytes = dim * sizeof(double);
        const size_t offset = buffer_.size() - sizeof(SumFooter) - bytes;
        std::memcpy(sum.data(), buffer_.data() + offset, bytes);
      }
      return sum;
    }

    bool set_cosine_sum(const std::vector<double> &sum) {
      discard_cosine_sum();
      if (sum.empty()) return true;
      if (!follows_ || !matches_cosine_layout(buffer_.size(), sum.size())) {
        return false;
      }
      const SumFooter footer{sum.size(), kSumMagic};
      buffer_.reserve(buffer_.size() + sum.size() * sizeof(double) +
                      sizeof(footer));
      buffer_.append(reinterpret_cast<const char *>(sum.data()),
                     sum.size() * sizeof(double));
      buffer_.append(reinterpret_cast<const char *>(&footer), sizeof(footer));
      return true;
    }

    //! Set similars of centroid
    void set_similars(const std::vector<const void *> &feats) {
      similars_ = feats;
    }

    //! Set similars of centroid
    void set_similars(std::vector<const void *> &&feats) {
      similars_ = std::move(feats);
    }

    //! Set subitems of centroid
    void set_subitems(const std::vector<Centroid> &cents) {
      subitems_ = cents;
    }

    //! Set subitems of centroid
    void set_subitems(std::vector<Centroid> &&cents) {
      subitems_ = std::move(cents);
    }

    //! Retrieve feature buffer
    std::string *mutable_buffer() {
      discard_cosine_sum();
      return &buffer_;
    }

    //! Read-only feature view, valid until the centroid is modified.
    std::string_view buffer() const & {
      return {buffer_.data(), size()};
    }

    //! Retrieve feature vector
    template <typename T>
    ailego::NumericalVector<T> *mutable_vector() {
      discard_cosine_sum();
      return static_cast<ailego::NumericalVector<T> *>(&buffer_);
    }

    //! View only the feature, excluding any batch training data.
    template <typename T>
    ailego::NumericalVector<T, std::string_view> vector() const & {
      return buffer();
    }

    //! Retrieve feature pointer
    const void *feature() const {
      return buffer_.data();
    }

    //! Retrieve size of the routing feature in bytes.
    size_t size() const {
      const size_t dim = cosine_sum_size();
      return dim ? buffer_.size() - sizeof(SumFooter) - dim * sizeof(double)
                 : buffer_.size();
    }

    //! Retrieve score of centroid
    double score() const {
      return score_;
    }

    //! Retrieve follows' count of centroid
    size_t follows() const {
      return follows_;
    }

    //! Retrieve similars of centroid
    const std::vector<const void *> &similars() const {
      return similars_;
    }

    //! Retrieve similars of centroid
    std::vector<const void *> *mutable_similars() {
      return &similars_;
    }

    //! Retrieve the sub centroids
    const std::vector<Centroid> &subitems() const {
      return subitems_;
    }

    //! Retrieve the sub centroids
    std::vector<Centroid> *mutable_subitems() {
      return &subitems_;
    }

    //! Retrieve the count of subitems (includes children's children)
    size_t subcount() const {
      size_t total = subitems_.size();
      for (const auto &it : subitems_) {
        total += it.subcount();
      }
      return total;
    }

   private:
    struct SumFooter {
      uint64_t dimensions;
      uint64_t magic;
    };
    // The tag contains NaNs in both FP16 and FP32 and cannot occur in
    // ordinary finite floating-point features.
    static constexpr uint64_t kSumMagic = 0x7fc07e017fc07e02ULL;

    static bool matches_cosine_layout(size_t feature, size_t dim) {
      return feature == sizeof(float) + dim * sizeof(float) ||
             feature == sizeof(float) + dim * sizeof(ailego::Float16);
    }

    void discard_cosine_sum() {
      const size_t feature_bytes = size();
      if (feature_bytes != buffer_.size()) buffer_.resize(feature_bytes);
    }

    //! Members
    std::string buffer_;
    double score_;
    size_t follows_;
    std::vector<const void *> similars_;
    std::vector<Centroid> subitems_;
  };

  //! Index Cluster Centroid List
  typedef std::vector<Centroid> CentroidList;

  //! Destructor
  ~IndexCluster() override = default;

  //! Deserialize centroids from bundle
  static int Deserialize(const IndexMeta &meta, IndexBundle::Pointer bundle,
                         CentroidList *cents);

  //! Serialize centroids into bundle
  static int Serialize(const IndexMeta &meta, const CentroidList &cents,
                       IndexBundle::Pointer *out);

  //! Initialize Cluster
  virtual int init(const IndexMeta &meta, const ailego::Params &params) = 0;

  //! Cleanup Cluster
  virtual int cleanup() = 0;

  //! Reset Cluster
  virtual int reset() = 0;

  //! Update Cluster
  virtual int update(const ailego::Params &params) = 0;

  //! Suggest dividing to K clusters
  virtual void suggest(uint32_t k) = 0;

  //! Mount features
  virtual int mount(IndexFeatures::Pointer feats) = 0;

  //! Cluster
  virtual int cluster(CentroidList &cents) {
    return this->cluster(nullptr, cents);
  }

  //! Cluster
  virtual int cluster(IndexThreads::Pointer threads, CentroidList &cents) = 0;

  //! Classify
  virtual int classify(CentroidList &cents) {
    return this->classify(nullptr, cents);
  }

  //! Classify
  virtual int classify(IndexThreads::Pointer threads, CentroidList &cents) = 0;

  //! Label
  virtual int label(const CentroidList &cents, std::vector<uint32_t> *out) {
    return this->label(nullptr, cents, out);
  }

  //! Label
  virtual int label(IndexThreads::Pointer threads, const CentroidList &cents,
                    std::vector<uint32_t> *out) = 0;
};

}  // namespace core
}  // namespace zvec
