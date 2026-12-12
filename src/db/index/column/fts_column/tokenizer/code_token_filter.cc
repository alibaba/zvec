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

#include "code_token_filter.h"
#include <utf8proc.h>
#include <algorithm>
#include <limits>
#include <sstream>
#include <string_view>
#include <zvec/ailego/logger/logger.h>
#include "unicode_utils.h"

namespace zvec::fts {
namespace {

enum class CharacterType {
  Delimiter,
  Lower,
  Upper,
  Letter,
  Number,
  Connector,
  Ignorable
};

CharacterType character_type(const UnicodeCodepoint &ch) {
  if (!ch.valid) {
    return CharacterType::Delimiter;
  }
  // ASCII needs only the identifier classes below, without Unicode lookup.
  if (ch.cp < 0x80) {
    if (ch.cp >= 'a' && ch.cp <= 'z') return CharacterType::Lower;
    if (ch.cp >= 'A' && ch.cp <= 'Z') return CharacterType::Upper;
    if (ch.cp >= '0' && ch.cp <= '9') return CharacterType::Number;
    if (ch.cp == '_') return CharacterType::Connector;
    return CharacterType::Delimiter;
  }
  const auto type = utf8proc_category(ch.cp);
  if (type == UTF8PROC_CATEGORY_LL) return CharacterType::Lower;
  if (type == UTF8PROC_CATEGORY_LU) return CharacterType::Upper;
  if (type >= UTF8PROC_CATEGORY_LU && type <= UTF8PROC_CATEGORY_LO)
    return CharacterType::Letter;
  if (type >= UTF8PROC_CATEGORY_ND && type <= UTF8PROC_CATEGORY_NO)
    return CharacterType::Number;
  if (type == UTF8PROC_CATEGORY_PC) return CharacterType::Connector;
  if ((type >= UTF8PROC_CATEGORY_MN && type <= UTF8PROC_CATEGORY_ME) ||
      type == UTF8PROC_CATEGORY_CF)
    return CharacterType::Ignorable;
  return CharacterType::Delimiter;
}

bool is_letter(CharacterType type) {
  return type == CharacterType::Lower || type == CharacterType::Upper ||
         type == CharacterType::Letter;
}

bool is_number(CharacterType type) {
  return type == CharacterType::Number;
}

bool can_end_possessive_base(CharacterType type) {
  return is_letter(type) || is_number(type) || type == CharacterType::Connector;
}

bool is_ignorable(CharacterType type) {
  return type == CharacterType::Ignorable;
}

bool is_identifier_char(const UnicodeCodepoint &ch) {
  return character_type(ch) != CharacterType::Delimiter;
}

// Present ASCII bytes through the same interface as decoded Unicode codepoints.
// Both paths share boundary rules, while ASCII avoids a codepoint allocation.
class AsciiCodepoints {
 public:
  explicit AsciiCodepoints(std::string_view text) : text_(text) {}
  size_t size() const {
    return text_.size();
  }
  bool empty() const {
    return text_.empty();
  }
  UnicodeCodepoint operator[](size_t i) const {
    return {static_cast<unsigned char>(text_[i]), static_cast<uint32_t>(i),
            static_cast<uint32_t>(i + 1), true};
  }

 private:
  std::string_view text_;
};

template <typename Characters>
bool starts_subword(const Characters &chars, size_t begin, size_t end,
                    size_t i) {
  if (i == begin || character_type(chars[i]) != CharacterType::Upper) {
    return false;
  }
  size_t previous = i;
  do {
    --previous;
  } while (previous > begin && is_ignorable(character_type(chars[previous])));
  size_t next = i + 1;
  while (next < end && is_ignorable(character_type(chars[next]))) {
    ++next;
  }
  const auto prev = character_type(chars[previous]);
  // A capital starts a word after a lowercase letter or digit (getValue),
  // or at the end of an acronym followed by a lowercase letter (HTTPServer).
  return prev == CharacterType::Lower || is_number(prev) ||
         (prev == CharacterType::Upper && next < end &&
          character_type(chars[next]) == CharacterType::Lower);
}

bool append_part(std::string_view part, uint64_t offset, bool auxiliary,
                 uint32_t *next_position, std::vector<Token> *output) {
  if (part.empty()) {
    return true;
  }
  constexpr auto limit = std::numeric_limits<uint32_t>::max();
  if (offset > limit || output->size() >= limit ||
      (!auxiliary && *next_position == limit)) {
    LOG_ERROR(
        "CodeTokenFilter: output exceeds the token offset or count limit");
    return false;
  }
  output->push_back({std::string(part), static_cast<uint32_t>(offset),
                     auxiliary ? limit : *next_position});
  if (!auxiliary) {
    ++*next_position;
  }
  return true;
}

template <typename Characters>
bool split_segment(const Token &token, const Characters &chars, size_t begin,
                   size_t end, uint32_t *next_position,
                   std::vector<Token> *output,
                   std::vector<std::pair<size_t, size_t>> *scratch_parts) {
  if (begin == end) {
    return true;
  }
  auto &parts = *scratch_parts;
  parts.clear();
  size_t start = begin;
  bool has_text = false;
  auto finish = [&](size_t stop) {
    // Marks and format characters may stay inside words, but are not terms
    // on their own. Byte ranges always refer to the unchanged input text.
    if (start < stop && has_text) {
      parts.emplace_back(chars[start].start, chars[stop - 1].end);
    }
    has_text = false;
  };
  for (size_t i = begin; i < end; ++i) {
    const auto type = character_type(chars[i]);
    if (type == CharacterType::Connector ||
        starts_subword(chars, begin, end, i)) {
      finish(i);
      start = type == CharacterType::Connector ? i + 1 : i;
    }
    has_text = has_text || is_letter(type) || is_number(type);
  }
  finish(end);
  if (parts.empty()) {
    return true;
  }
  const size_t first = chars[begin].start;
  const size_t last = chars[end - 1].end;
  const std::string_view text(token.text);
  const bool emit_original = parts.size() > 1;
  if (emit_original) {
    // Concatenate subwords so snake_case and camelCase share a complete term.
    // Single-part identifiers already emit this term below without duplication.
    std::string complete;
    complete.reserve(last - first);
    for (const auto &part : parts) {
      complete.append(text.substr(part.first, part.second - part.first));
    }
    // Experimental lexical expansion: auxiliary subwords use UINT32_MAX and
    // do not advance the primary token sequence. Phrase parsing and matching
    // still need follow-up support for this sentinel.
    if (!append_part(complete, static_cast<uint64_t>(token.offset) + first,
                     false, next_position, output)) {
      return false;
    }
  }
  for (const auto &part : parts) {
    if (!append_part(text.substr(part.first, part.second - part.first),
                     static_cast<uint64_t>(token.offset) + part.first,
                     emit_original, next_position, output)) {
      return false;
    }
  }
  return true;
}

template <typename Characters>
bool is_possessive(const Characters &chars, size_t begin, size_t i) {
  const auto cp = chars[i].cp;
  if (i == begin || i + 1 >= chars.size() ||
      !(cp == '\'' || cp == 0x2018 || cp == 0x2019 || cp == 0xFF07) ||
      !(chars[i + 1].cp == 's' || chars[i + 1].cp == 'S')) {
    return false;
  }
  size_t previous = i;
  do {
    --previous;
  } while (previous > begin && is_ignorable(character_type(chars[previous])));
  return can_end_possessive_base(character_type(chars[previous])) &&
         (i + 2 == chars.size() || !is_identifier_char(chars[i + 2]));
}

template <typename Characters>
bool filter_token(const std::vector<Token> &tokens, size_t *index,
                  const Characters &chars, uint32_t *next_position,
                  std::vector<Token> *output,
                  std::vector<std::pair<size_t, size_t>> *scratch_parts) {
  auto &token_index = *index;
  const auto &token = tokens[token_index];
  // Some upstream tokenizers emit the apostrophe and possessive s as
  // separate tokens. Only remove an adjacent suffix; never cross spaces
  // or reconstruct unrelated upstream word boundaries.
  if (token_index > 0 && !chars.empty() &&
      (chars[0].cp == '\'' || chars[0].cp == 0x2018 || chars[0].cp == 0x2019 ||
       chars[0].cp == 0xFF07)) {
    const auto &previous = tokens[token_index - 1];
    const auto previous_chars = decode_utf8_codepoints(previous.text);
    size_t last = previous_chars.size();
    while (last > 0 && is_ignorable(character_type(previous_chars[last - 1]))) {
      --last;
    }
    if (last > 0 &&
        can_end_possessive_base(character_type(previous_chars[last - 1])) &&
        static_cast<uint64_t>(previous.offset) + previous.text.size() ==
            token.offset) {
      size_t suffix_end = token_index;
      bool suffix =
          chars.size() == 2 && (chars[1].cp == 's' || chars[1].cp == 'S');
      if (chars.size() == 1 && token_index + 1 < tokens.size()) {
        const auto &next = tokens[token_index + 1];
        suffix = (next.text == "s" || next.text == "S") &&
                 static_cast<uint64_t>(token.offset) + token.text.size() ==
                     next.offset;
        if (suffix) {
          suffix_end = token_index + 1;
        }
      }
      if (suffix && suffix_end + 1 < tokens.size()) {
        const auto &next = tokens[suffix_end + 1];
        const auto &end = tokens[suffix_end];
        const auto next_chars = decode_utf8_codepoints(next.text);
        if (static_cast<uint64_t>(end.offset) + end.text.size() ==
                next.offset &&
            !next_chars.empty() && is_identifier_char(next_chars.front())) {
          suffix = false;
        }
      }
      if (suffix) {
        token_index = suffix_end;
        return true;
      }
    }
  }
  size_t begin = 0;
  for (size_t i = 0; i < chars.size(); ++i) {
    if (is_identifier_char(chars[i])) {
      continue;
    }
    const bool possessive = is_possessive(chars, begin, i);
    if (!split_segment(token, chars, begin, i, next_position, output,
                       scratch_parts)) {
      return false;
    }
    if (possessive) {
      ++i;
    }
    begin = i + 1;
  }
  if (!split_segment(token, chars, begin, chars.size(), next_position, output,
                     scratch_parts)) {
    return false;
  }
  return true;
}

}  // namespace

std::vector<Token> CodeTokenFilter::filter(std::vector<Token> tokens) const {
  std::vector<Token> output;
  output.reserve(tokens.size());
  // Reuse part boundaries across segments and tokens in this invocation.
  std::vector<std::pair<size_t, size_t>> scratch_parts;
  uint32_t next_position = 0;
  for (size_t token_index = 0; token_index < tokens.size(); ++token_index) {
    const auto &text = tokens[token_index].text;
    const bool ascii = std::all_of(text.begin(), text.end(),
                                   [](unsigned char ch) { return ch < 0x80; });
    if (ascii) {
      if (!filter_token(tokens, &token_index, AsciiCodepoints(text),
                        &next_position, &output, &scratch_parts)) {
        return output;
      }
    } else {
      const auto chars = decode_utf8_codepoints(text);
      if (!filter_token(tokens, &token_index, chars, &next_position, &output,
                        &scratch_parts)) {
        return output;
      }
    }
  }
  return output;
}

namespace {

constexpr uint32_t kAux = std::numeric_limits<uint32_t>::max();

bool english_word(std::string_view word) {
  return std::all_of(word.begin(), word.end(),
                     [](char c) { return c >= 'a' && c <= 'z'; });
}

// A primary term owns all following auxiliary terms up to the next primary.
template <typename Expand>
std::vector<Token> expand_groups(std::vector<Token> tokens, Expand expand) {
  std::vector<Token> output;
  output.reserve(tokens.size());
  for (size_t i = 0; i < tokens.size();) {
    const size_t first = output.size();
    output.push_back(std::move(tokens[i++]));
    while (i < tokens.size() && tokens[i].position == kAux) {
      output.push_back(std::move(tokens[i++]));
    }
    expand(output, first);
  }
  return output;
}

}  // namespace

std::vector<Token> CodeNgramsFilter::filter(std::vector<Token> tokens) const {
  return expand_groups(std::move(tokens), [](auto &out, size_t first) {
    const auto end = out.size();
    const auto count = end - first - 1;
    // Bound expansion on generated names. Whole identifiers already exist.
    if (count < 3 || count > 8) return;
    for (size_t start = first + 1; start + 1 < end; ++start) {
      std::string gram = out[start].text;
      for (size_t size = 2; size <= 3 && size < count && start + size <= end;
           ++size) {
        gram += out[start + size - 1].text;
        if (gram.size() < 5 || gram.size() > 48) continue;
        const auto duplicate =
            std::any_of(out.begin() + first, out.end(),
                        [&](const Token &token) { return token.text == gram; });
        if (!duplicate) out.push_back({gram, out[start].offset, kAux});
      }
    }
  });
}

bool CodeCompoundFilter::init(const ailego::JsonObject &config) {
  // Persist the vocabulary with the analyzer so reopen, refresh and query
  // never depend on document order or a mutable external dictionary.
  std::string vocabulary;
  if (!config.get("code_compound_words", &vocabulary) ||
      vocabulary.size() > 65536) {
    return false;
  }
  std::istringstream input(vocabulary);
  words_.clear();
  for (std::string word; input >> word;) {
    if (word.size() < 3 || word.size() > 16 || !english_word(word)) {
      return false;
    }
    words_.insert(std::move(word));
  }
  return !words_.empty();
}

std::vector<Token> CodeCompoundFilter::filter_with_source(
    std::vector<Token> tokens, std::string_view source) const {
  return expand_groups(std::move(tokens), [&](auto &out, size_t first) {
    if (out.size() != first + 1) return;
    const auto &word = out[first].text;
    if (word.size() < 7 || word.size() > 32 || !english_word(word)) return;
    // Only accept a unique two-word decomposition. No substring indexing.
    size_t split = 0;
    for (size_t i = 3; i + 3 <= word.size(); ++i) {
      if (words_.count(word.substr(0, i)) && words_.count(word.substr(i))) {
        if (split != 0) return;
        split = i;
      }
    }
    if (split == 0) return;

    // This is a contiguous, unsplit word. Lowercase maps one codepoint to
    // one codepoint, but may change byte widths (e.g. U+212A becomes k).
    const auto offset = out[first].offset;
    size_t prefix_bytes = split;
    if (!source.empty()) {
      if (offset >= source.size()) return;
      const auto raw = source.substr(offset);
      const auto *data = reinterpret_cast<const uint8_t *>(raw.data());
      prefix_bytes = 0;
      for (size_t i = 0; i < split; ++i) {
        int32_t cp;
        size_t width;
        if (prefix_bytes >= raw.size() ||
            !decode_utf8_codepoint(data, raw.size(), prefix_bytes, &cp,
                                   &width)) {
          return;
        }
        prefix_bytes += width;
      }
      if (prefix_bytes >= raw.size()) return;
    }
    if (prefix_bytes > kAux - offset) return;
    auto suffix = word.substr(split);
    out.push_back({word.substr(0, split), offset, kAux});
    out.push_back({std::move(suffix),
                   static_cast<uint32_t>(offset + prefix_bytes), kAux});
  });
}

}  // namespace zvec::fts
