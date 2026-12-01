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

#include <algorithm>
#include <filesystem>
#include <set>
#include <rocksdb/env.h>
#include <zvec/core/framework/index_factory.h>
#include "db/common/file_helper.h"
#include "db/common/typedef.h"
#include "db/index/common/manifest_codec.h"
#include "fts_indexer.h"
#include "fts_mutable_snapshot.h"
#include "fts_run.h"

namespace zvec {
namespace {

using Identity = fts::format::Identity;

Result<Identity> NewIdentity() {
  // Reuse RocksDB's portable UUID provider. Hash to fixed-width opaque bytes;
  // the exclusive reservation below also prevents accidental path reuse.
  fts::format::Sha256 hash;
  auto status = hash.update(rocksdb::Env::Default()->GenerateUniqueId());
  if (!status.ok()) {
    return tl::make_unexpected(status);
  }
  Identity identity;
  const auto digest = hash.digest();
  std::copy_n(digest.begin(), identity.size(), identity.begin());
  return identity;
}

std::string AnalysisIdentity(const FieldSchema &field) {
  std::string bytes;
  ManifestCodec::EncodeIndexParams(field.index_params().get(), &bytes);
  return bytes;
}

Status ValidateFields(const FtsIndexer::CustomTarget &target,
                      const FieldSchemaPtrList &fields) {
  if (target.segment_path.empty() ||
      target.block.type() != BlockType::FTS_INDEX || fields.empty() ||
      fields.size() > fts::format::kMaxFields ||
      fields.size() != target.block.columns().size()) {
    return Status::InvalidArgument("Invalid custom FTS target");
  }
  std::set<std::string> names;
  // Preflight all retained identities before serializing or creating files.
  // Reserve fixed base/field/section records, then charge protobuf string
  // framing as well as contents (many empty filters still consume space).
  size_t remaining = fts::format::kMetadataBudget - 256;
  auto charge = [&](size_t bytes) {
    if (bytes > remaining) {
      return false;
    }
    remaining -= bytes;
    return true;
  };
  auto charge_string = [&](const std::string &value) {
    return charge(20) && charge(value.size());
  };
  auto budget_error = []() {
    return Status{StatusCode::RESOURCE_EXHAUSTED,
                  "Custom FTS configuration exceeds metadata budget"};
  };
  for (const auto &field : fields) {
    if (!field || field->index_type() != IndexType::FTS ||
        field->name().empty()) {
      return Status::InvalidArgument("Custom FTS fields disagree with block");
    }
    const auto *params =
        dynamic_cast<const FtsIndexParams *>(field->index_params().get());
    if (!params) {
      return Status::InvalidArgument("Missing FTS analysis configuration");
    }
    if (!charge(1024) || !charge_string(field->name()) ||
        !charge_string(params->tokenizer_name()) ||
        !charge_string(params->extra_params())) {
      return budget_error();
    }
    for (const auto &filter : params->filters()) {
      if (!charge_string(filter)) {
        return budget_error();
      }
    }
    if (!target.block.contain_column(field->name()) ||
        !names.insert(field->name()).second) {
      return Status::InvalidArgument("Custom FTS fields disagree with block");
    }
  }
  return Status::OK();
}

std::string CustomPath(const FtsIndexer::CustomTarget &target) {
  const auto &base = *target.block.fts_base_;
  return FileHelper::MakeCustomFtsPath(target.segment_path, target.block.id(),
                                       base.generation, base.base_id);
}

}  // namespace

Result<std::unique_ptr<fts::FtsMutableSnapshot>> FtsIndexer::capture_mutable(
    const CustomTarget &target, const FieldSchemaPtrList &fields) const {
  auto status = ValidateFields(target, fields);
  if (!status.ok()) {
    return tl::make_unexpected(status);
  }
  if (!fts_ctx_ || custom_block_ || fields.size() != indexers_.size() ||
      target.block.fts_base_) {
    return tl::make_unexpected(Status::InvalidArgument(
        "Custom seal requires the complete mutable source"));
  }
  for (const auto &field : fields) {
    auto source = get(field->name());
    if (!source || !source->field_schema() ||
        !source->field_schema()->index_params() ||
        !(*source->field_schema()->index_params() == *field->index_params())) {
      return tl::make_unexpected(
          Status::InvalidArgument("Custom seal source schema changed"));
    }
  }
  return fts::FtsMutableSnapshot::Capture(fts_ctx_, target.block.doc_count());
}

Result<FtsIndexer::Ptr> FtsIndexer::prepare_custom(
    const CustomTarget &target, const FieldSchemaPtrList &fields,
    const fts::FtsRetirementQueue::Pointer &retirement,
    const DurableFile::Hook &hook) const {
  auto snapshot = capture_mutable(target, fields);
  if (!snapshot) {
    return tl::make_unexpected(snapshot.error());
  }
  return PrepareGeneration(
      target, fields, retirement,
      [&](fts::format::FieldMetadata identity, fts::FtsContainerWriter *writer,
          uint32_t ordinal) {
        return (*snapshot)->write_field(std::move(identity), {}, writer,
                                        ordinal);
      },
      hook);
}

Result<FtsIndexer::Ptr> FtsIndexer::PrepareGeneration(
    const CustomTarget &target, const FieldSchemaPtrList &fields,
    const fts::FtsRetirementQueue::Pointer &retirement,
    const FieldBuilder &build, const DurableFile::Hook &hook,
    std::optional<uint64_t> temporary_bytes) {
  auto status = ValidateFields(target, fields);
  if (!status.ok()) {
    return tl::make_unexpected(status);
  }
  if (!retirement || !build || target.block.fts_base_) {
    return tl::make_unexpected(
        Status::InvalidArgument("Invalid FTS generation target"));
  }
  auto identity = NewIdentity();
  if (!identity) {
    return tl::make_unexpected(identity.error());
  }
  CustomTarget candidate = target;
  FtsBaseDescriptor base;
  base.base_id = *identity;
  base.generation = 1;
  base.row_count = target.block.doc_count();
  candidate.block.fts_base_ = base;
  const auto final_path = CustomPath(candidate);
  const auto pending_path = final_path + ".pending";
  const auto reservation_path = final_path + ".reserved";
  std::error_code error;
  if (!std::filesystem::create_directory(
          ailego::FileHelper::PathFromUtf8(reservation_path), error)) {
    return tl::make_unexpected(
        Status{StatusCode::UNAVAILABLE, "Cannot reserve unique FTS path"});
  }
  auto reservation = retirement->track(reservation_path, true, true);
  for (const auto &path : {final_path, pending_path}) {
    const bool exists =
        std::filesystem::exists(ailego::FileHelper::PathFromUtf8(path), error);
    if (error || exists) {
      return tl::make_unexpected(
          Status{StatusCode::UNAVAILABLE, "FTS candidate path already exists"});
    }
  }
  auto pending_owner = retirement->track(pending_path, false, true);
  auto final_owner = retirement->track(final_path, false, true);
  if (hook) {
    status = hook(DurableFile::Stage::kWrite, final_path);
    if (!status.ok()) {
      return tl::make_unexpected(status);
    }
  }
  // Keep the writer's native handle inside this scope so failure cleanup and
  // publication only run after it closes (including on Windows).
  auto scratch = fts::FtsSpoolWorkspace::Create(
      reservation_path, temporary_bytes.value_or(UINT64_MAX), UINT32_MAX);
  if (!scratch) {
    return tl::make_unexpected(scratch.error());
  }
  auto workspace = std::move(*scratch);
  {
    auto dumper = core::IndexFactory::CreateDumper("FileDumper");
    if (!dumper || dumper->create(pending_path) != 0) {
      return tl::make_unexpected(
          Status{StatusCode::UNAVAILABLE, "Cannot create FTS candidate"});
    }
    auto writer = fts::FtsContainerWriter::Create(dumper, 4096, workspace);
    if (!writer) {
      return tl::make_unexpected(writer.error());
    }
    fts::format::Metadata metadata;
    metadata.base_id = base.base_id;
    metadata.base_generation = base.generation;
    metadata.block_id = target.block.id();
    metadata.source_segment_id = target.segment_id;
    metadata.row_count = base.row_count;
    for (const auto &field : fields) {
      fts::format::FieldMetadata field_identity;
      auto id = NewIdentity();
      auto incarnation = NewIdentity();
      if (!id || !incarnation) {
        return tl::make_unexpected(!id ? id.error() : incarnation.error());
      }
      field_identity.id = *id;
      field_identity.incarnation = *incarnation;
      field_identity.name = field->name();
      field_identity.analysis_identity = AnalysisIdentity(*field);
      field_identity.dictionary_generation = 1;
      auto result = build(std::move(field_identity), writer->get(),
                          static_cast<uint32_t>(metadata.fields.size()));
      if (!result) {
        return tl::make_unexpected(result.error());
      }
      metadata.fields.push_back(std::move(*result));
    }
    status = (*writer)->finish(metadata);
    if (!status.ok()) {
      return tl::make_unexpected(status);
    }
  }
  // The generation is private until its descriptor reaches the manifest.
  // Open readers on the final name after closing the writer and renaming it.
  auto published = DurableFile::PublishPrepared(pending_path, final_path, hook);
  if (!published.status.ok()) {
    // No manifest can reference this private candidate yet. Even a data-file
    // rename with uncertain directory sync is safe to discard here.
    return tl::make_unexpected(published.status);
  }
  auto prepared = OpenCustomFile(candidate, fields, final_path, final_owner,
                                 retirement->read_budget(), true);
  if (prepared) {
    (*prepared)->spool_stats_ = workspace->stats();
  }
  return prepared;
}

Result<fts::FtsFieldSource::Ptr> FtsIndexer::open_source(
    const std::string &field, uint64_t rows,
    const fts::FtsPresenceSource &presence,
    const std::shared_ptr<fts::FtsSpoolWorkspace> &workspace) const {
  if (!custom_block_) {
    return fts::OpenLegacyFtsFieldSource(get(field), rows, presence,
                                         fts::kFtsLegacyValueBudget, workspace);
  }
  if (rows != container_->metadata().row_count) {
    return tl::make_unexpected(
        Status::InvalidArgument("Custom source row domain mismatch"));
  }
  const auto &fields = container_->metadata().fields;
  for (size_t i = 0; i < fields.size(); ++i) {
    if (fields[i].name == field) {
      auto reader =
          fts::FtsFieldReader::Open(container_, static_cast<uint32_t>(i));
      if (!reader) {
        return tl::make_unexpected(reader.error());
      }
      return fts::OpenCustomFtsFieldSource(std::move(*reader));
    }
  }
  return tl::make_unexpected(Status::NotFound("Missing custom FTS field"));
}

Result<fts::format::FieldMetadata> FtsIndexer::RewriteField(
    const fts::FtsFieldSource::Ptr &source, uint32_t rows,
    fts::format::FieldMetadata identity, fts::FtsContainerWriter *writer,
    uint32_t ordinal) {
  if (!source || source->statistics().rows != rows ||
      source->metadata().name != identity.name ||
      source->metadata().analysis_identity != identity.analysis_identity) {
    return tl::make_unexpected(
        Status::InvalidArgument("Incompatible FTS rewrite source"));
  }
  // Unchanged custom fields keep their logical incarnation. A legacy field
  // has no persisted identity and gets a fresh one.
  if (source->metadata().id != Identity{}) {
    identity.id = source->metadata().id;
    identity.incarnation = source->metadata().incarnation;
  }
  return fts::MergeFtsField({source}, {}, fts::FtsMergePolicy::kRewrite,
                            std::move(identity), writer, ordinal);
}

Result<FtsIndexer::Ptr> FtsIndexer::PrepareMerged(
    const CustomTarget &target, const FieldSchemaPtrList &fields,
    size_t segment_count, const OpenMergeSource &open_source,
    const roaring::Roaring &deletions, fts::FtsMergePolicy policy,
    const fts::FtsRetirementQueue::Pointer &retirement,
    const DurableFile::Hook &hook, uint64_t temporary_bytes) {
  if (!open_source || segment_count == 0 ||
      (policy == fts::FtsMergePolicy::kRewrite &&
       (segment_count != 1 || !deletions.isEmpty()))) {
    return tl::make_unexpected(Status::InvalidArgument("Invalid FTS merge"));
  }
  std::vector<uint64_t> segment_rows(segment_count);
  return PrepareGeneration(
      target, fields, retirement,
      [&](fts::format::FieldMetadata identity, fts::FtsContainerWriter *writer,
          uint32_t ordinal) -> Result<fts::format::FieldMetadata> {
        if (policy == fts::FtsMergePolicy::kRewrite) {
          auto source = open_source(0, fields[ordinal], writer->workspace());
          if (!source) {
            return tl::make_unexpected(source.error());
          }
          return RewriteField(*source, target.block.doc_count(),
                              std::move(identity), writer, ordinal);
        }
        std::vector<fts::FtsFieldSource::Ptr> sources;
        uint64_t rows = 0;
        for (size_t i = 0; i < segment_count; ++i) {
          auto source = open_source(i, fields[ordinal], writer->workspace());
          if (!source) {
            return tl::make_unexpected(source.error());
          }
          if (!*source || (*source)->metadata().name != identity.name ||
              (*source)->metadata().analysis_identity !=
                  identity.analysis_identity) {
            return tl::make_unexpected(
                Status::InvalidArgument("Incompatible FTS merge source"));
          }
          const auto count = (*source)->statistics().rows;
          if (!fts::format::ValidRange(rows, count, UINT32_MAX) ||
              (ordinal != 0 && count != segment_rows[i])) {
            return tl::make_unexpected(
                Status::InvalidArgument("Incompatible FTS source row count"));
          }
          if (policy == fts::FtsMergePolicy::kCoalesceRuns &&
              target.block.doc_count() != 0) {
            const auto &metadata = (*source)->metadata();
            if (!fts::FtsRun::SourceMatches(**source, target.segment_id,
                                            target.block.id(), rows, ordinal) ||
                (!sources.empty() &&
                 (sources.front()->metadata().id != metadata.id ||
                  sources.front()->metadata().incarnation !=
                      metadata.incarnation))) {
              return tl::make_unexpected(
                  Status::InvalidArgument("Incompatible FTS seal run"));
            }
          }
          segment_rows[i] = count;
          rows += count;
          sources.push_back(std::move(*source));
        }
        if ((!deletions.isEmpty() && deletions.maximum() >= rows) ||
            rows - deletions.cardinality() != target.block.doc_count()) {
          return tl::make_unexpected(Status::InvalidArgument(
              "FTS target disagrees with forward rows"));
        }
        if (policy != fts::FtsMergePolicy::kCompact) {
          const auto &source = sources.front()->metadata();
          // Preserve the logical incarnation shared by the input runs.
          if (source.id != Identity{}) {
            identity.id = source.id;
            identity.incarnation = source.incarnation;
          }
        }
        return fts::MergeFtsField(sources, deletions, policy,
                                  std::move(identity), writer, ordinal);
      },
      hook,
      policy == fts::FtsMergePolicy::kCoalesceRuns
          ? std::optional<uint64_t>{temporary_bytes}
          : std::nullopt);
}

Result<FtsIndexer::Ptr> FtsIndexer::PrepareRunSeal(
    const CustomTarget &target, const FieldSchemaPtrList &fields,
    const fts::FtsRun &run, const fts::format::Identity &writer_id,
    const fts::FtsRetirementQueue::Pointer &retirement,
    const DurableFile::Hook &hook, uint64_t temporary_bytes) {
  auto status = ValidateFields(target, fields);
  if (!status.ok()) {
    return tl::make_unexpected(status);
  }
  const auto &container = run.container();
  const auto &meta = container->metadata();
  if (run.begin() != 0 || run.rows() != target.block.doc_count() ||
      meta.source_segment_id != target.segment_id ||
      meta.block_id != target.block.id() ||
      meta.fields.size() != fields.size() ||
      meta.sections.size() != 8 * fields.size() ||
      meta.optional_features != 0 || meta.layout_granule != 4096) {
    return tl::make_unexpected(
        Status::InvalidArgument("Incompatible single-run seal target"));
  }
  for (uint32_t f = 0; f < fields.size(); ++f) {
    if (!run.matches_field(f, fields[f]->name(), AnalysisIdentity(*fields[f]),
                           writer_id) ||
        meta.fields[f].dictionary_generation == UINT64_MAX) {
      return tl::make_unexpected(
          Status::InvalidArgument("Incompatible single-run seal field"));
    }
  }
  return PrepareGeneration(
      target, fields, retirement,
      [&](fts::format::FieldMetadata, fts::FtsContainerWriter *out,
          uint32_t ordinal) -> Result<fts::format::FieldMetadata> {
        const auto prefix = "field." + std::to_string(ordinal) + ".";
        for (const auto &section : meta.sections) {
          if (section.name.compare(0, prefix.size(), prefix) != 0) {
            continue;
          }
          auto copied = out->begin_section(section.name);
          CHECK_RETURN_STATUS_EXPECTED(copied);
          for (uint64_t offset = 0; offset < section.length;) {
            auto bytes = container->read_verified_chunk(section, offset);
            if (!bytes) {
              return tl::make_unexpected(bytes.error());
            }
            copied = out->append(bytes->view());
            CHECK_RETURN_STATUS_EXPECTED(copied);
            offset += bytes->view().size();
          }
          copied = out->end_section();
          CHECK_RETURN_STATUS_EXPECTED(copied);
        }
        auto field = meta.fields[ordinal];
        ++field.dictionary_generation;
        return field;
      },
      hook, temporary_bytes);
}

Result<FtsIndexer::Ptr> FtsIndexer::OpenCustom(
    const CustomTarget &target, const FieldSchemaPtrList &fields,
    const fts::FtsRetirementQueue::Pointer &retirement) {
  if (!retirement || !target.block.fts_base_) {
    return tl::make_unexpected(
        Status::InvalidArgument("Missing custom FTS reference"));
  }
  const auto path = CustomPath(target);
  return OpenCustomFile(target, fields, path,
                        retirement->track(path, false, false),
                        retirement->read_budget(), false);
}

Result<FtsIndexer::Ptr> FtsIndexer::OpenCustomFile(
    const CustomTarget &target, const FieldSchemaPtrList &fields,
    const std::string &path, fts::FtsFileOwner::Pointer owner,
    const std::shared_ptr<fts::FtsReadBudget> &budget, bool candidate) {
  auto status = ValidateFields(target, fields);
  if (!status.ok() || !target.block.fts_base_) {
    return tl::make_unexpected(
        status.ok() ? Status::InvalidArgument("Missing custom FTS descriptor")
                    : status);
  }
  const auto &base = *target.block.fts_base_;
  if (base.format_version != fts::format::kContainerVersion ||
      base.minimum_reader_version != fts::format::kContainerVersion ||
      base.required_features != 0) {
    return tl::make_unexpected(
        Status::NotSupported("Unsupported custom FTS descriptor"));
  }
  auto container =
      fts::FtsContainerReader::Open(path, target.enable_mmap, budget, owner);
  if (!container) {
    return tl::make_unexpected(container.error());
  }
  const auto &metadata = (*container)->metadata();
  if (metadata.parent_row_begin || base.generation == 0 ||
      base.row_count != target.block.doc_count() ||
      metadata.base_id != base.base_id ||
      metadata.base_generation != base.generation ||
      metadata.block_id != target.block.id() ||
      metadata.source_segment_id != target.segment_id ||
      metadata.row_count != base.row_count ||
      metadata.fields.size() != fields.size() ||
      (!candidate && (*container)->metadata_digest() != base.metadata_digest)) {
    return tl::make_unexpected(
        Status::InternalError("Custom FTS identity mismatch"));
  }
  // Candidates have just been encoded by the writer; committed files bind
  // their metadata digest in the descriptor. Both use bounded open checks,
  // without a second complete pass over postings, positions and doc lengths.
  auto result = std::make_shared<FtsIndexer>(path);
  result->file_owner_ = std::move(owner);
  result->container_ = *container;
  result->custom_block_ = target.block;
  result->custom_block_->fts_base_->metadata_digest =
      (*container)->metadata_digest();
  for (size_t ordinal = 0; ordinal < metadata.fields.size(); ++ordinal) {
    const auto &persisted = metadata.fields[ordinal];
    auto field = std::find_if(
        fields.begin(), fields.end(),
        [&](const auto &item) { return item->name() == persisted.name; });
    if (field == fields.end() ||
        AnalysisIdentity(**field) != persisted.analysis_identity) {
      return tl::make_unexpected(
          Status::InternalError("Custom FTS analysis identity mismatch"));
    }
    auto reader = fts::FtsFieldReader::Open(*container, ordinal);
    if (!reader) {
      return tl::make_unexpected(reader.error());
    }
    auto indexer = std::make_shared<fts::FtsColumnIndexer>();
    auto opened = indexer->open_reader(*reader);
    if (!opened) {
      return tl::make_unexpected(opened.error());
    }
    result->indexers_.emplace(persisted.name, std::move(indexer));
  }
  return result;
}

}  // namespace zvec
