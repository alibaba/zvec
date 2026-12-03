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
#include <limits>
#include <string_view>
#include <zvec/ailego/logger/logger.h>
#include "unicode_utils.h"

namespace zvec::fts {
namespace {

utf8proc_category_t category(const UnicodeCodepoint &ch) {
  return ch.valid ? utf8proc_category(ch.cp) : UTF8PROC_CATEGORY_CN;
}

bool is_letter(utf8proc_category_t type) {
  return type >= UTF8PROC_CATEGORY_LU && type <= UTF8PROC_CATEGORY_LO;
}

bool is_number(utf8proc_category_t type) {
  return type >= UTF8PROC_CATEGORY_ND && type <= UTF8PROC_CATEGORY_NO;
}

bool can_end_possessive_base(utf8proc_category_t type) {
  return is_letter(type) || is_number(type) || type == UTF8PROC_CATEGORY_PC;
}

bool is_ignorable(utf8proc_category_t type) {
  return (type >= UTF8PROC_CATEGORY_MN && type <= UTF8PROC_CATEGORY_ME) ||
         type == UTF8PROC_CATEGORY_CF;
}

bool is_identifier_char(const UnicodeCodepoint &ch) {
  const auto type = category(ch);
  return is_letter(type) || is_number(type) || is_ignorable(type) ||
         type == UTF8PROC_CATEGORY_PC;
}

bool starts_subword(const std::vector<UnicodeCodepoint> &chars, size_t begin,
                    size_t end, size_t i) {
  if (i == begin || category(chars[i]) != UTF8PROC_CATEGORY_LU) {
    return false;
  }
  size_t previous = i;
  do {
    --previous;
  } while (previous > begin && is_ignorable(category(chars[previous])));
  size_t next = i + 1;
  while (next < end && is_ignorable(category(chars[next]))) {
    ++next;
  }
  const auto prev = category(chars[previous]);
  // A capital starts a word after a lowercase letter or digit (getValue),
  // or at the end of an acronym followed by a lowercase letter (HTTPServer).
  return prev == UTF8PROC_CATEGORY_LL || is_number(prev) ||
         (prev == UTF8PROC_CATEGORY_LU && next < end &&
          category(chars[next]) == UTF8PROC_CATEGORY_LL);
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

bool split_segment(const Token &token,
                   const std::vector<UnicodeCodepoint> &chars, size_t begin,
                   size_t end, uint32_t *next_position,
                   std::vector<Token> *output) {
  if (begin == end) {
    return true;
  }
  std::vector<std::pair<size_t, size_t>> parts;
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
    const auto type = category(chars[i]);
    if (type == UTF8PROC_CATEGORY_PC || starts_subword(chars, begin, end, i)) {
      finish(i);
      start = type == UTF8PROC_CATEGORY_PC ? i + 1 : i;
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

bool is_possessive(const std::vector<UnicodeCodepoint> &chars, size_t begin,
                   size_t i) {
  const auto cp = chars[i].cp;
  if (i == begin || i + 1 >= chars.size() ||
      !(cp == '\'' || cp == 0x2018 || cp == 0x2019 || cp == 0xFF07) ||
      !(chars[i + 1].cp == 's' || chars[i + 1].cp == 'S')) {
    return false;
  }
  size_t previous = i;
  do {
    --previous;
  } while (previous > begin && is_ignorable(category(chars[previous])));
  return can_end_possessive_base(category(chars[previous])) &&
         (i + 2 == chars.size() || !is_identifier_char(chars[i + 2]));
}

}  // namespace

std::vector<Token> CodeTokenFilter::filter(std::vector<Token> tokens) const {
  std::vector<Token> output;
  output.reserve(tokens.size());
  uint32_t next_position = 0;
  for (size_t token_index = 0; token_index < tokens.size(); ++token_index) {
    const auto &token = tokens[token_index];
    const auto chars = decode_utf8_codepoints(token.text);
    // Some upstream tokenizers emit the apostrophe and possessive s as
    // separate tokens. Only remove an adjacent suffix; never cross spaces
    // or reconstruct unrelated upstream word boundaries.
    if (token_index > 0 && !chars.empty() &&
        (chars[0].cp == '\'' || chars[0].cp == 0x2018 ||
         chars[0].cp == 0x2019 || chars[0].cp == 0xFF07)) {
      const auto &previous = tokens[token_index - 1];
      const auto previous_chars = decode_utf8_codepoints(previous.text);
      size_t last = previous_chars.size();
      while (last > 0 && is_ignorable(category(previous_chars[last - 1]))) {
        --last;
      }
      if (last > 0 &&
          can_end_possessive_base(category(previous_chars[last - 1])) &&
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
          continue;
        }
      }
    }
    size_t begin = 0;
    for (size_t i = 0; i < chars.size(); ++i) {
      if (is_identifier_char(chars[i])) {
        continue;
      }
      const bool possessive = is_possessive(chars, begin, i);
      if (!split_segment(token, chars, begin, i, &next_position, &output)) {
        return output;
      }
      if (possessive) {
        ++i;
      }
      begin = i + 1;
    }
    if (!split_segment(token, chars, begin, chars.size(), &next_position,
                       &output)) {
      return output;
    }
  }
  return output;
}

}  // namespace zvec::fts
