// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "fts_container_publication.h"
#include <filesystem>
#include <new>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/framework/index_factory.h>

namespace zvec::fts {

Result<PublishedFtsContainer> PublishFtsContainer(
    const std::string &path, bool mmap,
    const FtsRetirementQueue::Pointer &retirement,
    const std::shared_ptr<FtsReadBudget> &read_budget, uint64_t temporary_bytes,
    uint32_t max_spools,
    const std::function<Status(FtsContainerWriter *)> &encode,
    const DurableFile::Hook &hook, size_t memory_bytes) {
  const auto final_path = ailego::FileHelper::PathFromUtf8(path);
  const size_t spool_memory =
      static_cast<size_t>(std::min<uint64_t>(memory_bytes, temporary_bytes));
  auto workspace =
      FtsSpoolWorkspace::Create(final_path.parent_path().u8string(),
                                temporary_bytes, max_spools, spool_memory);
  if (!workspace) {
    return tl::make_unexpected(workspace.error());
  }
  const auto pending = (*workspace)->directory() + "/container.pending";
  if (hook) {
    auto status = hook(DurableFile::Stage::kWrite, path);
    if (!status.ok()) {
      return tl::make_unexpected(status);
    }
  }
  // Keep the write handle open so DurableFile::PublishNew syncs and closes the
  // original descriptor before renaming or opening the published name.
  ailego::File writer_file;
  {
    auto dumper = core::IndexFactory::CreateDumper("FileDumper");
    if (!dumper || dumper->create(pending) != 0) {
      return tl::make_unexpected(
          Status{StatusCode::UNAVAILABLE, "Cannot create FTS candidate"});
    }
    auto writer =
        FtsContainerWriter::Create(std::move(dumper), 4096, *workspace, true);
    if (!writer) {
      return tl::make_unexpected(writer.error());
    }
    auto status = encode(writer->get());
    if (!status.ok()) {
      return tl::make_unexpected(status);
    }
    if (!(*writer)->finished()) {
      return tl::make_unexpected(
          Status::FailedPrecondition("FTS container encoder did not finish"));
    }
    writer_file = (*writer)->take_file();
  }
  auto published =
      writer_file.is_valid()
          ? DurableFile::PublishNew(std::move(writer_file), pending, path, hook)
          : DurableFile::PublishNew(pending, path, hook);
  if (!published.renamed) {
    return tl::make_unexpected(published.status);
  }
  // Even an uncertain directory sync leaves a private, unreferenced file.
  // Acquire ownership only after exclusive publication has claimed the name.
  FtsFileOwner::Pointer owner;
  try {
    owner = retirement->track(path, false, true);
  } catch (const std::bad_alloc &) {
    std::error_code error;
    std::filesystem::remove(final_path, error);
    return tl::make_unexpected(
        Status{StatusCode::RESOURCE_EXHAUSTED, "FTS owner OOM"});
  }
  // A preparation failure must discard its private output on the writer.
  auto discard = [&](const Status &error) {
    owner->retire_from_disk();
    owner.reset();
    retirement->retry();
    return tl::make_unexpected(error);
  };
  if (!published.status.ok()) {
    return discard(published.status);
  }
  auto reader = FtsContainerReader::Open(path, mmap, read_budget, owner);
  if (!reader) {
    return discard(reader.error());
  }
  return PublishedFtsContainer{std::move(owner), std::move(*reader),
                               (*workspace)->stats()};
}

}  // namespace zvec::fts
