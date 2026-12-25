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

#include <memory>
#include <arrow/acero/api.h>
#include <arrow/api.h>
#include "db/index/column/common/index_results.h"
#include "db/index/segment/segment.h"
#include "db/sqlengine/analyzer/query_info.h"

namespace zvec::sqlengine {

class InvertRecallNode : public std::enable_shared_from_this<InvertRecallNode> {
 public:
  InvertRecallNode(Segment::Ptr segment, QueryInfo::Ptr query_info,
                   int batch_size, bool need_extra_columns = true)
      : segment_(std::move(segment)),
        query_info_(std::move(query_info)),
        fetched_columns_(need_extra_columns
                             ? query_info_->get_all_fetched_scalar_field_names()
                             : query_info_->get_selected_scalar_field_names()),
        seg_filter_(segment_->get_filter()),
        batch_size_(batch_size) {
    auto table = segment_->fetch(fetched_columns_, std::vector<int>{});
    if (!table.ok()) {
      schema_status_ = table.status();
      return;
    }
    schema_ = (*table)->schema();
  }

  const arrow::Status &schema_status() const {
    return schema_status_;
  }

  //! get schema
  std::shared_ptr<arrow::Schema> schema() const {
    return schema_;
  }

  arrow::AsyncGenerator<std::optional<cp::ExecBatch>> gen();

 private:
  Result<InvertedSearchResult::Ptr> prepare();

 private:
  struct State {
    InvertedSearchResult::Ptr invert_result_;
    IndexResults::IteratorUPtr iter_;
    size_t remaining{0};
  };

  Segment::Ptr segment_;
  QueryInfo::Ptr query_info_;
  const std::vector<std::string> &fetched_columns_;
  IndexFilter::Ptr seg_filter_;
  int batch_size_;
  arrow::Status schema_status_;
  std::shared_ptr<arrow::Schema> schema_;
};

}  // namespace zvec::sqlengine
