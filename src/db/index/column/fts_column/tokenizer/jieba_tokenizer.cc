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

#include "jieba_tokenizer.h"
#include <utf8proc.h>
#include <array>
#include <atomic>
#include <cstdlib>
#include <fstream>
#include <map>
#include <mutex>
#include <zvec/ailego/logger/logger.h>
#include "jieba_embedded_dict.h"

namespace zvec::fts {

static std::atomic<size_t> model_input_peak{0};

size_t JiebaModelPeakInputBytes() {
  return model_input_peak.load(std::memory_order_relaxed);
}

static std::string get_string_or_default(const ailego::JsonObject &config,
                                         const char *key,
                                         const std::string &default_value) {
  auto val = config[key];
  if (val.is_string()) {
    std::string result = val.as_string().c_str();
    if (!result.empty()) {
      return result;
    }
  }
  return default_value;
}

// Priority: per-field config > ZVEC_JIEBA_DICT_DIR > embedded defaults.
static std::string resolve_jieba_dict_dir(const ailego::JsonObject &config) {
  std::string dir = get_string_or_default(config, "jieba_dict_dir", "");
  if (!dir.empty()) {
    return dir;
  }
  if (const char *env = std::getenv("ZVEC_JIEBA_DICT_DIR"); env && *env) {
    return env;
  }
  return {};
}

Result<std::shared_ptr<void>> JiebaTokenizer::reserve_model(
    const std::string &key, const ailego::JsonObject &config) {
  // Admission units are model source bytes, independent of document memory.
  // cppjieba builds at most one trie node/map edge per input rune, one record
  // per dictionary line and one probability per HMM input entry. A fixed
  // charge bounds the count of tiny pipeline configurations.
  constexpr size_t limit = 64u << 20;
  constexpr size_t entry_charge = 64u << 10;
  struct Entry {
    std::weak_ptr<void> owner;
    size_t bytes;
  };
  static std::mutex mutex;
  static std::map<std::string, Entry> live;
  static const size_t permanent =
      embedded_jieba_dict_input_bytes() + embedded_jieba_hmm_input_bytes();
  std::lock_guard lock(mutex);
  auto found = live.find(key);
  if (found != live.end()) {
    if (auto pin = found->second.owner.lock()) {
      return pin;
    }
  }
  size_t used = permanent;
  for (auto it = live.begin(); it != live.end();) {
    if (it->second.owner.expired()) {
      it = live.erase(it);
    } else {
      used += it->second.bytes;
      ++it;
    }
  }
  auto full = [] {
    return Status{StatusCode::RESOURCE_EXHAUSTED,
                  "FTS Jieba model input budget exhausted"};
  };
  if (key.size() > entry_charge || entry_charge > limit - used) {
    return tl::make_unexpected(full());
  }
  size_t charge = entry_charge;
  auto append = [&](size_t bytes) {
    if (bytes > limit - used - charge) {
      return false;
    }
    charge += bytes;
    return true;
  };
  auto file_size = [&](const std::string &path) -> Result<size_t> {
    std::ifstream stream;
    cppjieba::OpenInputFile(stream, path);
    stream.seekg(0, std::ios::end);
    const std::streamoff bytes = stream.tellg();
    if (bytes < 0) {
      return tl::make_unexpected(Status::InvalidArgument(
          "Cannot measure FTS Jieba model '", path, "'"));
    }
    if (static_cast<uint64_t>(bytes) > limit) {
      return tl::make_unexpected(full());
    }
    return static_cast<size_t>(bytes);
  };
  const auto dir = resolve_jieba_dict_dir(config);
  const auto mode = get_string_or_default(config, "cut_mode", "search");
  if (mode != "hmm") {
    const auto users = get_string_or_default(config, "user_dict_path", "");
    if (!dir.empty()) {
      auto bytes = file_size(dir + "/jieba.dict.utf8");
      if (!bytes) {
        return tl::make_unexpected(bytes.error());
      }
      // External dictionary records and their trie are owned by this
      // pipeline. Neither survives a failed load or the final release.
      if (!append(*bytes) || !append(*bytes)) {
        return tl::make_unexpected(full());
      }
    } else if (!users.empty() && !append(embedded_jieba_dict_input_bytes())) {
      // A user dictionary overlays the shared records with a private trie.
      return tl::make_unexpected(full());
    }
    if (!users.empty()) {
      for (const auto &path : limonp::Split(users, "|;")) {
        auto bytes = file_size(path);
        if (!bytes) {
          return tl::make_unexpected(bytes.error());
        }
        if (!append(*bytes)) {
          return tl::make_unexpected(full());
        }
      }
    }
  }
  if (mode != "full" && !dir.empty()) {
    auto bytes = file_size(dir + "/hmm_model.utf8");
    if (!bytes) {
      return tl::make_unexpected(bytes.error());
    }
    if (!append(*bytes)) {
      return tl::make_unexpected(full());
    }
  }
  auto pin = std::make_shared<char>();
  live.emplace(key, Entry{pin, charge});
  model_input_peak.store(std::max(used + charge, JiebaModelPeakInputBytes()),
                         std::memory_order_relaxed);
  return std::shared_ptr<void>(std::move(pin));
}

// cppjieba aborts when a file cannot be opened. Validate configured paths
// before constructing its dictionary or model, preserving UTF-8 path support.
static Status check_jieba_file(const std::string &path, bool allow_empty) {
  std::ifstream stream;
  cppjieba::OpenInputFile(stream, path);
  if (!stream.is_open()) {
    return Status::InvalidArgument("JiebaTokenizer: cannot read file '", path,
                                   "'");
  }
  auto first = stream.peek();
  if (stream.bad() ||
      (!allow_empty && first == std::ifstream::traits_type::eof())) {
    return Status::InvalidArgument(
        "JiebaTokenizer: cannot read nonempty file '", path, "'");
  }
  return Status::OK();
}

Status JiebaTokenizer::validate_config(const ailego::JsonObject &config) {
  JiebaTokenizer tokenizer;
  return tokenizer.configure(config, false);
}

Status JiebaTokenizer::init(const ailego::JsonObject &config) {
  auto status = configure(config);
  if (!status.ok() || initialized_) {
    return status;
  }
  return load_resources({}, {});
}

Status JiebaTokenizer::configure(const ailego::JsonObject &config, bool load) {
  reset();
  longest_word_ = cppjieba::MAX_WORD_LENGTH;

  std::string user_dict_path =
      get_string_or_default(config, "user_dict_path", "");

  std::string mode_str = get_string_or_default(config, "cut_mode", "search");
  if (mode_str == "search") {
    cut_mode_ = CutMode::kSearch;
  } else if (mode_str == "mix") {
    cut_mode_ = CutMode::kMix;
  } else if (mode_str == "full") {
    cut_mode_ = CutMode::kFull;
  } else if (mode_str == "hmm") {
    cut_mode_ = CutMode::kHmm;
  } else {
    return Status::InvalidArgument("JiebaTokenizer: unknown cut_mode '",
                                   mode_str, "'");
  }

  bool needs_dict = cut_mode_ != CutMode::kHmm;

  std::string dict_dir = resolve_jieba_dict_dir(config);
  if (dict_dir.empty() && (!needs_dict || user_dict_path.empty())) {
    return Status::OK();
  }
  return load_resources(dict_dir, user_dict_path, load);
}

Status JiebaTokenizer::load_resources(const std::string &dict_dir,
                                      const std::string &user_dict_path,
                                      bool load) {
  bool needs_dict = cut_mode_ != CutMode::kHmm;
  bool needs_model = cut_mode_ != CutMode::kFull;
  std::string dict_path = needs_dict ? dict_dir + "/jieba.dict.utf8" : "";
  std::string model_path = needs_model ? dict_dir + "/hmm_model.utf8" : "";

  if (!dict_dir.empty()) {
    if (needs_dict) {
      auto status = check_jieba_file(dict_path, false);
      if (!status.ok()) {
        return status;
      }
    }
    if (needs_model) {
      auto status = check_jieba_file(model_path, false);
      if (!status.ok()) {
        return status;
      }
    }
  }
  if (needs_dict && !user_dict_path.empty()) {
    for (const auto &path : limonp::Split(user_dict_path, "|;")) {
      auto status = check_jieba_file(path, true);
      if (!status.ok()) {
        return status;
      }
    }
  }

  if (!load) {
    return Status::OK();
  }

  try {
    if (needs_dict) {
      if (dict_dir.empty() && user_dict_path.empty()) {
        auto trie = get_embedded_jieba_trie();
        if (!trie) {
          return trie.error();
        }
        dict_trie_ = *trie;
        // The shared trie has already loaded this immutable dictionary.
        static const size_t longest = [] {
          const auto dict = get_embedded_jieba_dict();
          size_t length = 1;
          for (const auto &entry : *(*dict)->node_infos) {
            length = std::max(length, entry.word.size());
          }
          return std::min(length, cppjieba::MAX_WORD_LENGTH);
        }();
        longest_word_ = longest;
      } else if (dict_dir.empty()) {
        auto dict = get_embedded_jieba_dict();
        if (!dict) {
          return dict.error();
        }
        dict_trie_ =
            std::make_shared<const cppjieba::DictTrie>(**dict, user_dict_path);
      } else {
        std::ifstream stream;
        cppjieba::OpenInputFile(stream, dict_path);
        if (!stream) {
          return Status::InvalidArgument("Cannot open Jieba dictionary '",
                                         dict_path, "'");
        }
        auto dict = cppjieba::DictTrie::LoadDict(stream);
        if (user_dict_path.empty()) {
          size_t longest = 1;
          for (const auto &entry : *dict.node_infos) {
            longest = std::max(longest, entry.word.size());
          }
          longest_word_ = std::min(longest, cppjieba::MAX_WORD_LENGTH);
        }
        dict_trie_ =
            std::make_shared<const cppjieba::DictTrie>(dict, user_dict_path);
      }
    }
    if (needs_model) {
      if (dict_dir.empty()) {
        auto model = get_embedded_jieba_hmm_model();
        if (!model) {
          reset();
          return model.error();
        }
        hmm_model_ = *model;
      } else {
        hmm_model_ = std::make_shared<const cppjieba::HMMModel>(model_path);
      }
    }
    switch (cut_mode_) {
      case CutMode::kSearch:
        query_seg_ = std::make_unique<cppjieba::QuerySegment>(dict_trie_.get(),
                                                              hmm_model_.get());
        break;
      case CutMode::kMix:
        mix_seg_ = std::make_unique<cppjieba::MixSegment>(dict_trie_.get(),
                                                          hmm_model_.get());
        break;
      case CutMode::kFull:
        full_seg_ = std::make_unique<cppjieba::FullSegment>(dict_trie_.get());
        break;
      case CutMode::kHmm:
        hmm_seg_ = std::make_unique<cppjieba::HMMSegment>(hmm_model_.get());
        break;
    }
  } catch (const std::exception &e) {
    LOG_ERROR("JiebaTokenizer init failed: %s", e.what());
    reset();
    return Status::InvalidArgument("JiebaTokenizer init failed: ", e.what());
  }

  initialized_ = true;
  LOG_INFO("JiebaTokenizer init success. dict_dir[%s]", dict_dir.c_str());
  return Status::OK();
}

JiebaTokenizer::~JiebaTokenizer() = default;

void JiebaTokenizer::reset() {
  query_seg_.reset();
  mix_seg_.reset();
  full_seg_.reset();
  hmm_seg_.reset();
  dict_trie_.reset();
  hmm_model_.reset();
  initialized_ = false;
}

static bool is_whitespace_only(std::string_view word) {
  const auto *it = reinterpret_cast<const utf8proc_uint8_t *>(word.data());
  const auto *end = it + word.size();
  while (it < end) {
    utf8proc_int32_t cp;
    const auto bytes = utf8proc_iterate(it, end - it, &cp);
    if (bytes <= 0) {
      return false;
    }
    // Unicode White_Space consists of separators plus TAB..CR and NEL.
    const auto category = utf8proc_category(cp);
    const bool separator = category == UTF8PROC_CATEGORY_ZS ||
                           category == UTF8PROC_CATEGORY_ZL ||
                           category == UTF8PROC_CATEGORY_ZP;
    const bool whitespace_control = (cp >= '\t' && cp <= '\r') || cp == 0x85;
    if (!separator && !whitespace_control) {
      return false;
    }
    it += bytes;
  }
  return true;
}

std::vector<Token> JiebaTokenizer::tokenize(const std::string &text) const {
  std::vector<Token> tokens;
  if (!initialized_ || text.empty()) {
    return tokens;
  }

  std::vector<cppjieba::Word> words;
  switch (cut_mode_) {
    case CutMode::kSearch:
      query_seg_->Cut(text, words, true);
      break;
    case CutMode::kMix:
      mix_seg_->Cut(text, words, true);
      break;
    case CutMode::kFull:
      full_seg_->Cut(text, words);
      break;
    case CutMode::kHmm:
      hmm_seg_->Cut(text, words);
      break;
  }

  tokens.reserve(words.size());
  // Position = output sequence index, not cppjieba's unicode_offset:
  // overlapping sub-words emitted after long parents share unicode_offset,
  // which breaks PhraseDocIterator's strict anchor+1 adjacency check.
  uint32_t seq = 0;
  for (const auto &word : words) {
    if (is_whitespace_only(word.word)) {
      continue;
    }
    Token token;
    token.text = word.word;
    token.offset = word.offset;
    token.position = seq++;
    tokens.push_back(std::move(token));
  }

  return tokens;
}

namespace {
size_t DagEdgeBytes(size_t edges) {
  using Edge = std::pair<size_t, const cppjieba::DictUnit *>;
  return edges > limonp::LOCAL_VECTOR_BUFFER_SIZE ? 3 * edges * sizeof(Edge)
                                                  : 0;
}

// Walk right-to-left so the lookahead of each probe has already been measured.
// Unknown starting positions assume every dictionary prefix is present. The
// probe always fits its own reservation, even for a dense custom dictionary.
template <typename Charge>
bool AdmitJiebaPrefixes(const cppjieba::DictTrie &dict,
                        const cppjieba::RuneStrArray &runes, size_t longest,
                        size_t scratch, size_t remaining, Charge charge) {
  std::array<uint16_t, cppjieba::MAX_WORD_LENGTH> known{};
  auto lookahead_bytes = [&](size_t first, size_t end) {
    size_t bytes = (end - first) * sizeof(cppjieba::Dag);
    for (size_t i = first; i < end; ++i) {
      bytes += DagEdgeBytes(std::min<size_t>(known[i % known.size()], end - i));
    }
    return bytes;
  };
  size_t pending = runes.size();
  while (pending) {
    const size_t end = pending + std::min(longest - 1, runes.size() - pending);
    size_t bytes = lookahead_bytes(pending, end);
    size_t first = pending;
    while (first && pending - first < longest) {
      const size_t edges = std::min(longest, end - first + 1);
      const size_t extra = sizeof(cppjieba::Dag) + DagEdgeBytes(edges);
      if (bytes + extra > scratch) {
        break;
      }
      bytes += extra;
      --first;
    }
    std::vector<cppjieba::Dag> probe;
    if (first != pending) {
      dict.Find(runes.begin() + first, runes.begin() + end, probe, longest);
    } else {
      --first;
      size_t measured = 1, edges = 1;
      const size_t length = end - first;
      // A tight budget can hold the actual first DAG but not all hypothetical
      // prefixes. Extend the known prefix while bounding only the added edges.
      do {
        if (charge(edges) > remaining) {
          return false;
        }
        size_t length_to_probe = length;
        for (;;) {
          const auto cap = sizeof(cppjieba::Dag) +
                           DagEdgeBytes(edges + length_to_probe - measured) +
                           lookahead_bytes(first + 1, first + length_to_probe);
          if (cap <= scratch) {
            break;
          }
          // A one-edge extension fits in the extra probe allowance, including
          // the first allocation after LocalVector's inline slots fill up.
          if (length_to_probe <= measured + 1) {
            return false;
          }
          length_to_probe = measured + (length_to_probe - measured) / 2;
        }
        std::vector<cppjieba::Dag>{}.swap(probe);
        dict.Find(runes.begin() + first,
                  runes.begin() + first + length_to_probe, probe, longest);
        measured = length_to_probe;
        edges = probe.front().nexts.size();
      } while (measured != length);
    }
    for (size_t i = first; i < pending; ++i) {
      const auto edges = probe[i - first].nexts.size();
      const auto needed = charge(edges);
      if (needed > remaining) {
        return false;
      }
      remaining -= needed;
      known[i % known.size()] = static_cast<uint16_t>(edges);
    }
    pending = first;
  }
  return true;
}
}  // namespace

Status JiebaTokenizer::analyze_to(std::string_view text, const TokenSink &sink,
                                  size_t workspace_bytes) const {
  if (!initialized_ || text.size() > UINT32_MAX) {
    return Status::InvalidArgument("Invalid Jieba analyzer input");
  }
  auto decode = [&](size_t i) {
    return cppjieba::DecodeUTF8ToRune(text.data() + i, text.size() - i);
  };
  // PreFilter clears its entire rune array on a malformed trailing sequence.
  // Validate the input once before emitting earlier units to the sink.
  for (size_t i = 0; i < text.size();) {
    auto rune = decode(i);
    if (rune.len == 0) {
      return Status::OK();
    }
    i += rune.len;
  }
  auto separator = [](uint32_t cp) {
    // cppjieba::SPECIAL_SEPARATORS (space, tab, newline, Chinese comma/stop).
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == 0xff0c ||
           cp == 0x3002;
  };
  auto exhausted = [] {
    return Status{StatusCode::RESOURCE_EXHAUSTED,
                  "Jieba natural segment exceeds analyzer workspace"};
  };
  using Range = cppjieba::WordRange;
  // MP's DAG is released before Mix constructs its HMM/backtrace and
  // Query expands the Mix results. Charge their peak, not their sum.
  constexpr size_t hmm = 4 * (sizeof(int) + sizeof(double)) + sizeof(size_t);
  constexpr size_t mix =
      std::max(sizeof(cppjieba::Dag) + sizeof(Range), hmm + 5 * sizeof(Range));
  constexpr size_t search = std::max(mix, 11 * sizeof(Range));
  size_t per_rune = sizeof(cppjieba::RuneStr);
  switch (cut_mode_) {
    case CutMode::kHmm:
      per_rune += hmm + 3 * sizeof(Range);
      break;
    case CutMode::kFull:
      per_rune += sizeof(cppjieba::Dag);
      break;
    case CutMode::kMix:
      per_rune += mix;
      break;
    case CutMode::kSearch:
      per_rune += search;
      break;
  }
  cppjieba::RuneStrArray runes;
  std::vector<Range> words;
  uint64_t position = 0;
  size_t offset = 0;
  while (offset < text.size()) {
    size_t count = 0, end = offset;
    while (end < text.size()) {
      auto rune = decode(end);
      if (separator(rune.rune)) {
        if (count == 0) {
          end += rune.len;
          ++count;
        }
        break;
      }
      ++count;
      end += rune.len;
    }
    // Release old geometrically sized buffers before a larger allocation.
    // Cap retained capacity between units at the current unit's size.
    if (runes.capacity() != count) {
      cppjieba::RuneStrArray{}.swap(runes);
    }
    std::vector<Range>{}.swap(words);
    if (workspace_bytes < 4096 || count > (workspace_bytes - 4096) / per_rune) {
      return exhausted();
    }
    runes.clear();
    runes.reserve(count);
    for (size_t i = offset; i < end;) {
      auto r = decode(i);
      runes.emplace_back(r.rune, static_cast<uint32_t>(i), r.len,
                         static_cast<uint32_t>(runes.size()), 1);
      i += r.len;
    }
    if (dict_trie_) {
      // LocalVector doubles after its inline 16 edges. Include the old and
      // new capacities; full-mode ranges also grow geometrically. Use a
      // cheap upper bound for short sentences. For long sentences count
      // actual dictionary prefixes before cppjieba allocates its DAG.
      auto extra = [&](size_t edges) {
        size_t bytes = DagEdgeBytes(edges);
        if (cut_mode_ == CutMode::kFull) {
          bytes += 3 * edges * sizeof(Range);
        }
        return bytes;
      };
      size_t remaining = workspace_bytes - 4096 - count * per_rune;
      if (extra(std::min(count, longest_word_)) > remaining / count) {
        // During preflight the segmenter's result vectors are absent. The
        // 2 KiB fixed allowance includes the 512-entry prefix-count ring.
        const size_t scratch =
            workspace_bytes - 2048 - count * sizeof(cppjieba::RuneStr);
        if (!AdmitJiebaPrefixes(*dict_trie_, runes,
                                std::min(count, longest_word_), scratch,
                                remaining, extra)) {
          return exhausted();
        }
      }
    }
    switch (cut_mode_) {
      case CutMode::kSearch:
        query_seg_->Cut(runes.begin(), runes.end(), words, true);
        break;
      case CutMode::kMix:
        mix_seg_->Cut(runes.begin(), runes.end(), words, true);
        break;
      case CutMode::kFull:
        full_seg_->Cut(runes.begin(), runes.end(), words);
        break;
      case CutMode::kHmm:
        hmm_seg_->Cut(runes.begin(), runes.end(), words);
        break;
    }
    for (const auto &word : words) {
      const auto begin = word.left->offset;
      const size_t bytes = size_t{word.right->offset} + word.right->len - begin;
      const auto token = text.substr(begin, bytes);
      if (is_whitespace_only(token)) {
        continue;
      }
      if (position > UINT32_MAX) {
        return Status::InvalidArgument("Jieba token position exceeds uint32");
      }
      auto status = sink(token, begin, static_cast<uint32_t>(position++));
      if (!status.ok()) {
        return status;
      }
    }
    offset = end;
  }
  return Status::OK();
}

}  // namespace zvec::fts
