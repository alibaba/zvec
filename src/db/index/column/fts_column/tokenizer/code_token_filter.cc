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

bool expand_token(const std::vector<Token> &tokens, size_t *index,
                  uint32_t *position, std::vector<Token> *output,
                  std::vector<std::pair<size_t, size_t>> *parts) {
  const auto &text = tokens[*index].text;
  const bool ascii = std::all_of(text.begin(), text.end(),
                                 [](unsigned char ch) { return ch < 0x80; });
  if (ascii) {
    return filter_token(tokens, index, AsciiCodepoints(text), position, output,
                        parts);
  }
  return filter_token(tokens, index, decode_utf8_codepoints(text), position,
                      output, parts);
}

}  // namespace

std::vector<Token> CodeTokenFilter::filter(std::vector<Token> tokens) const {
  std::vector<Token> output;
  output.reserve(tokens.size());
  // Reuse part boundaries across segments and tokens in this invocation.
  std::vector<std::pair<size_t, size_t>> scratch_parts;
  uint32_t next_position = 0;
  for (size_t token_index = 0; token_index < tokens.size(); ++token_index) {
    if (!expand_token(tokens, &token_index, &next_position, &output,
                      &scratch_parts)) {
      return output;
    }
  }
  return output;
}

Status CodeTokenFilter::analyze_to(const Producer &produce,
                                   const TokenSink &sink,
                                   size_t workspace) const {
  std::vector<Token> window, output;
  std::vector<std::pair<size_t, size_t>> parts;
  window.reserve(4);
  size_t current = 0;
  uint32_t position = 0;
  auto emit = [&]() {
    output.clear();
    if (!expand_token(window, &current, &position, &output, &parts)) {
      return Status::InvalidArgument("Code token position exceeds uint32");
    }
    for (const auto &token : output) {
      auto status = sink(token.text, token.offset, token.position);
      if (!status.ok()) {
        return status;
      }
    }
    window.erase(window.begin(), window.begin() + current);
    current = 1;
    return Status::OK();
  };
  auto status =
      produce([&](std::string_view word, uint32_t offset, uint32_t pos) {
        if (workspace <= 4096 || word.size() > (workspace - 4096) / 256) {
          return Status{StatusCode::RESOURCE_EXHAUSTED,
                        "Code token exceeds workspace"};
        }
        window.push_back({std::string(word), offset, pos});
        return window.size() == current + 3 ? emit() : Status::OK();
      });
  while (status.ok() && current < window.size()) {
    status = emit();
  }
  return status;
}

}  // namespace zvec::fts
