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

#include "zvec_cached_sql_parser.h"
#include <exception>
#include <typeinfo>
#include <ailego/pattern/scope_guard.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/utility/string_helper.h>
#include "atn/ParserATNSimulator.h"
#include "db/sqlengine/antlr/gen/SQLLexer.h"
#include "db/sqlengine/antlr/gen/SQLParser.h"
#include "db/sqlengine/common/util.h"
#include "case_changing_charstream.h"
#include "error_verbose_listener.h"
#include "node.h"
#include "select_info.h"
#include "selected_elem_info.h"

using namespace antlr4;
using namespace tree;
using namespace atn;

namespace zvec::sqlengine {

namespace {
// Parser caches are optional and configuration-sized, not corpus storage.
// Cap each input and reserve an AST/key allowance. This is deliberately a
// planning estimate, not an allocator-level bound for the parser itself.
constexpr size_t kMaxCachedSqlBytes = 32 * 1024;

// Only count charged owners destroyed by the thread clearing the cache.
thread_local bool *eviction_released = nullptr;
}  // namespace

std::unordered_map<std::string, SQLInfo::Ptr>
    ZVecCachedSQLParser::sql_info_map_{};
std::unordered_map<std::string, Node::Ptr> ZVecCachedSQLParser::filter_map_;
std::atomic<uint32_t> ZVecCachedSQLParser::hit{0};
std::atomic<uint32_t> ZVecCachedSQLParser::miss{0};

// Optional parser caches participate in the same pressure eviction as pages.
// Trees already returned to callers keep their allowance through aliasing
// shared ownership, even after the cache drops its reference.
class ZVecCachedSQLParser::CacheReclaimer : public ailego::EvictableBlockOwner {
 public:
  CacheReclaimer() {
    ailego::BlockEvictionQueue::get_instance().set_valid(this);
  }
  ~CacheReclaimer() override {
    ailego::BlockEvictionQueue::get_instance().set_invalid(this);
  }
  bool is_dead_block(size_t, size_t version) override {
    std::shared_lock guard(shared_mutex_);
    return version != generation_;
  }
  bool evict_block(size_t) override {
    std::unique_lock guard(shared_mutex_);
    if (!generation_) return false;
    bool released = false;
    auto *previous = eviction_released;
    auto restore =
        ailego::ScopeGuard::Make([previous] { eviction_released = previous; });
    eviction_released = &released;
    clear_locked();
    return released;
  }
  void eviction_requeue_failed(size_t, size_t version) override {
    std::unique_lock guard(shared_mutex_);
    if (generation_ == version) clear_locked();
  }

  // A nonzero generation covers both maps. Uncharged entries may only be
  // reused while the pool is disabled, including across parser instances.
  std::shared_lock<std::shared_mutex> lock_for_lookup() {
    std::shared_lock guard(shared_mutex_);
    if (stale_locked()) {
      guard.unlock();
      {
        std::unique_lock write(shared_mutex_);
        if (stale_locked()) clear_locked();
      }
      guard.lock();
    }
    return guard;
  }
  bool prepare_insert_locked(bool budgeted) {
    // The pool may have started between lookup and insertion.
    if (stale_locked()) clear_locked();
    if (budgeted) return ensure_queued_locked();
    if (ailego::MemoryLimitPool::get_instance().capacity()) return false;
    // An earlier failed emplace may have left an empty queue membership.
    generation_ = 0;
    return true;
  }

 private:
  bool stale_locked() const {
    return !generation_ && (!sql_info_map_.empty() || !filter_map_.empty()) &&
           ailego::MemoryLimitPool::get_instance().capacity();
  }
  void clear_locked() {
    generation_ = 0;
    sql_info_map_.clear();
    filter_map_.clear();
    hit = miss = 0;
  }
  bool ensure_queued_locked() {
    if (generation_) return true;
    auto &queue = ailego::BlockEvictionQueue::get_instance();
    const auto version = queue.next_version();
    if (!queue.add_single_block({0, version, this}, 0)) return false;
    generation_ = version;
    return true;
  }

  size_t generation_{0};
};

ZVecCachedSQLParser::CacheReclaimer &ZVecCachedSQLParser::cache_reclaimer() {
  // Constructed after the static maps; unregisters before their destruction.
  static CacheReclaimer reclaimer;
  return reclaimer;
}

ZVecCachedSQLParser::ZVecCachedSQLParser(uint32_t cache_count)
    : cache_count_(cache_count) {
  cache_reclaimer();
}

ZVecCachedSQLParser::~ZVecCachedSQLParser() = default;

SQLInfo::Ptr ZVecCachedSQLParser::parse(const std::string &query,
                                        bool need_formatted_tree) {
  std::string query_cache_key{""};
  SQLInfo::Ptr cached_sql_info = get_from_cache(query, &query_cache_key);
  if (cached_sql_info != nullptr) {
    return cached_sql_info;
  }

  SQLInfo::Ptr new_sql_info = real_parser_.parse(query, need_formatted_tree);
  if (new_sql_info == nullptr) {
    // no need to cache parse failed sql. just return.
    err_msg_ = real_parser_.err_msg();
    return nullptr;
  }

  return put_into_cache(sql_info_map_, query_cache_key, new_sql_info,
                        query.size());
}

template <typename T>
std::shared_ptr<T> ZVecCachedSQLParser::put_into_cache(
    std::unordered_map<std::string, std::shared_ptr<T>> &cache,
    const std::string &key, const std::shared_ptr<T> &tree, size_t bytes) {
  if (!tree || !cache_count_ || key.empty() || bytes > kMaxCachedSqlBytes) {
    return tree;
  }
  struct Owner {
    ailego::MemoryReservation memory;
    std::shared_ptr<T> tree;

    ~Owner() {
      if (eviction_released && memory.bytes()) *eviction_released = true;
    }
  };
  try {
    auto &pool = ailego::MemoryLimitPool::get_instance();
    std::shared_ptr<T> cached = tree;
    const bool budgeted = pool.capacity() != 0;
    if (budgeted) {
      auto owner = std::make_shared<Owner>();
      // Never wait for or evict live pages to retain an optional tree.
      owner->memory.template add_for_allocation<false>(
          4096 + bytes * 128, [&] { owner->tree = tree; });
      if (!owner->memory.bytes()) return tree;
      cached = std::shared_ptr<T>(owner, tree.get());
    }
    std::unique_lock guard(shared_mutex_);
    if (!cache_reclaimer().prepare_insert_locked(budgeted)) return tree;
    // Another parser may have populated the key while we parsed. A SQL
    // cache key omits the vector, so keep our own result in this case.
    if (cache.find(key) != cache.end()) return tree;
    if (cache.size() >= cache_count_) {
      cache.clear();
      hit = miss = 0;
    }
    cache.emplace(key, cached);
    return cached;
  } catch (const std::bad_alloc &) {
    return tree;
  }
}

SQLInfo::Ptr ZVecCachedSQLParser::get_from_cache(const std::string &query,
                                                 std::string *query_cache_key) {
  if (!cache_count_ || query.size() > kMaxCachedSqlBytes) return nullptr;
  // find [ and ], must only one occurrence.
  std::string::size_type left_pos, right_pos;
  left_pos = query.find("[");
  if (left_pos == query.npos) {
    return nullptr;
  }
  // find from left_pos+1
  right_pos = query.rfind("]");
  if (right_pos == query.npos) {
    return nullptr;
  }

  // ok, let's find it.
  *query_cache_key = query.substr(0, left_pos);
  query_cache_key->append(query.begin() + right_pos + 1, query.end());
  std::string vector_text = query.substr(left_pos, right_pos - left_pos + 1);

  SQLInfo::Ptr cached_sql_info = nullptr;
  SQLInfo::Ptr copied_sql_info = nullptr;
  {  // lock only in this block. after sql_info is copied, just unlock.
    auto guard = cache_reclaimer().lock_for_lookup();
    auto iter = sql_info_map_.find(*query_cache_key);
    if (iter == sql_info_map_.end()) {
      ++miss;
      LOG_DEBUG("cache miss. key: [%s]", query_cache_key->c_str());
      return nullptr;
    }

    cached_sql_info = iter->second;
    // copy cached_sql_info
    copied_sql_info = std::make_shared<SQLInfo>(*cached_sql_info);
  }

  // parse vector part
  Node::Ptr vector_node = parse_vector_text(&vector_text);
  if (vector_node == nullptr) {
    LOG_DEBUG("wrong vector format: [%s]", vector_text.c_str());
    return nullptr;
  }
  // replace vector in copied_sql_info
  if (replace_vector_node(copied_sql_info, vector_node) != 0) {
    LOG_WARN("replace_vector_node failed. [%s][%s]", query.c_str(),
             vector_text.c_str());
    return nullptr;
  }

  ++hit;
  LOG_DEBUG("cache hit. key: [%s] sql_info: [%s]", query_cache_key->c_str(),
            copied_sql_info->to_string().c_str());
  return copied_sql_info;
}

int ZVecCachedSQLParser::replace_vector_node(SQLInfo::Ptr cached_sql_info,
                                             Node::Ptr vector_node) {
  SelectInfo::Ptr cached_select_info =
      std::dynamic_pointer_cast<SelectInfo>(cached_sql_info->base_info());
  if (cached_select_info == nullptr) {
    LOG_WARN("wrong select_info in cache. [%s]",
             cached_sql_info->to_string().c_str());
    return -1;
  }

  Node::Ptr search_cond = cached_select_info->mutable_search_cond();
  if (search_cond == nullptr) {
    LOG_WARN("wrong search_cond in cache. [%s]",
             cached_sql_info->to_string().c_str());
    return -1;
  }

  replace_flag_ = false;
  if (traverse_to_replace(search_cond, vector_node) != 0 ||
      replace_flag_ == false) {
    LOG_WARN("replace search_cond in cache failed. [%s]",
             cached_sql_info->to_string().c_str());
    return -1;
  }

  return 0;
}

int ZVecCachedSQLParser::traverse_to_replace(Node::Ptr ptr,
                                             Node::Ptr vector_node) {
  if (ptr->op() == NodeOp::T_VECTOR_MATRIX_VALUE) {
    Node *parent = dynamic_cast<Node *>(ptr->parent());
    if (parent == nullptr) {
      LOG_WARN("wrong parent node in cache. [%s]", ptr->to_string().c_str());
      return -1;
    }
    if (parent->left() == ptr) {
      parent->set_left(vector_node);
      replace_flag_ = true;
    } else if (parent->right() == ptr) {
      parent->set_right(vector_node);
      replace_flag_ = true;
    } else {
      LOG_WARN("wrong node in cache. [%s]", ptr->to_string().c_str());
      return -1;
    }
    return 0;
  }

  if (ptr->left() != nullptr) {
    if (traverse_to_replace(ptr->left(), vector_node) < 0) {
      return -1;
    }
    if (replace_flag_) {
      return 0;
    }
  }
  if (ptr->right() != nullptr) {
    if (traverse_to_replace(ptr->right(), vector_node) != 0) {
      return -1;
    }
    if (replace_flag_) {
      return 0;
    }
  }

  return 0;
}

Node::Ptr ZVecCachedSQLParser::parse_filter(const std::string &filter,
                                            bool need_formatted_tree) {
  if (cache_count_ && filter.size() <= kMaxCachedSqlBytes) {
    auto guard = cache_reclaimer().lock_for_lookup();
    auto iter = filter_map_.find(filter);
    if (iter != filter_map_.end()) {
      ++hit;
      return iter->second;
    }
    ++miss;
  }
  auto node = real_parser_.parse_filter(filter, need_formatted_tree);
  err_msg_ = real_parser_.err_msg();
  formatted_tree_ = real_parser_.formatted_tree();
  return put_into_cache(filter_map_, filter, node, filter.size());
}

}  // namespace zvec::sqlengine
