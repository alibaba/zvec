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

#include "concurrent_roaring_bitmap.h"
#include <cstring>
#include <zvec/ailego/hash/crc32c.h>


namespace zvec {


Status ConcurrentRoaringBitmap32::serialize(std::string *out) {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  size_t bitmap_size = roaring_bitmap_portable_size_in_bytes(bitmap_);
  out->resize(bitmap_size);
  size_t written_size = roaring_bitmap_portable_serialize(bitmap_, out->data());
  if (written_size == bitmap_size) {
    return Status::OK();
  } else {
    LOG_ERROR("Failed to serialize bitmap");
    return Status::InternalError();
  }
}


Status ConcurrentRoaringBitmap32::deserialize(const std::string &in) {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  roaring_bitmap_free(bitmap_);
  bitmap_ = nullptr;
  bitmap_ = roaring_bitmap_portable_deserialize_safe(in.data(), in.size());
  if (bitmap_) {
    return Status::OK();
  } else {
    LOG_ERROR("Failed to deserialize bitmap");
    return Status::InternalError();
  }
}


Status ConcurrentRoaringBitmap64::serialize_impl(
    const std::string &file_path, bool overwrite,
    const DurableFile::Hook &hook) {
  std::lock_guard snapshot_lock(snapshot_mutex_);
  std::shared_lock lock(mutex_);
  if (FILE::IsExist(file_path)) {
    if (!FILE::IsRegular(file_path)) {
      return Status::InvalidArgument(
          debug_str(file_path, " is not a regular file"));
    }
    if (!overwrite) {
      return Status::AlreadyExists(debug_str(file_path, " already exists"));
    }
  }

  // Serialize bitmap to buffer, reserving space for the existing header.
  BitmapMetaHeader header{};
  const size_t bitmap_size =
      is_32bit_ ? bitmap32_->getSizeInBytes() : bitmap64_->getSizeInBytes();
  std::string snapshot(sizeof(header) + bitmap_size, '\0');
  char *data = snapshot.data() + sizeof(header);
  const size_t written =
      is_32bit_ ? bitmap32_->write(data) : bitmap64_->write(data);
  if (written != bitmap_size) {
    return Status::InternalError(
        debug_str("failed to serialize bitmap to buffer"));
  }
  header.magic = roaring_magic_number;
  header.is_32bit = is_32bit_;
  const auto identifier = identifier_;
  header.timestamp = time(nullptr);
  lock.unlock();

  // The buffer owns the captured state. Keep concurrent publications ordered
  // without blocking readers during checksum calculation or disk sync.
  header.checksum = ailego::Crc32c::Hash(data, bitmap_size);

  // Write the meta header and serialized bitmap as a single snapshot.
  std::memcpy(snapshot.data(), &header, sizeof(header));
  auto outcome = overwrite ? DurableFile::Replace(file_path, snapshot, hook)
                           : DurableFile::CreateNew(file_path, snapshot, hook);
  if (!outcome.status.ok()) {
    // A directory sync failure can leave a complete candidate on disk. Never
    // remove it here or let the caller commit a manifest referencing it.
    LOG_ERROR("%s: failed to publish bitmap [%s]: %s", identifier.c_str(),
              file_path.c_str(), outcome.status.message().c_str());
    return outcome.status;
  }

  LOG_DEBUG("%s: serialized bitmap to file[%s], checksum[%u], timestamp[%zu]",
            identifier.c_str(), file_path.c_str(), header.checksum,
            (size_t)header.timestamp);
  return Status::OK();
}


Status ConcurrentRoaringBitmap64::deserialize(const std::string &file_path) {
  std::lock_guard snapshot_lock(snapshot_mutex_);
  std::unique_lock<std::shared_mutex> lock(mutex_);
  FILE file;
  const std::string file_str = "[" + file_path + "]";

  if (!FILE::IsExist(file_path)) {
    auto msg = debug_str(file_str, " does not exist");
    LOG_ERROR("%s", msg.c_str());
    return Status::NotFound(msg);
  }
  if (!FILE::IsRegular(file_path)) {
    auto msg = debug_str(file_str, " is not a regular file");
    LOG_ERROR("%s", msg.c_str());
    return Status::InvalidArgument(msg);
  }
  if (!file.open(file_path.c_str(), true, false)) {
    auto msg = debug_str("failed to open ", file_str);
    LOG_ERROR("%s", msg.c_str());
    return Status::InternalError(msg);
  }

  // Deserialize and verify the meta header
  BitmapMetaHeader header;
  if (file.size() < sizeof(BitmapMetaHeader)) {
    auto msg =
        debug_str(file_str, " is too small to to contain a valid bitmap");
    LOG_ERROR("%s", msg.c_str());
    return Status::InternalError(msg);
  }
  if (file.read(&header, sizeof(header)) != sizeof(header)) {
    auto msg = debug_str("failed to read meta header from ", file_str);
    LOG_ERROR("%s", msg.c_str());
    return Status::InternalError(msg);
  }
  if (header.magic != roaring_magic_number) {
    auto msg = debug_str("magic number mismatch, ", file_str);
    LOG_ERROR("%s", msg.c_str());
    return Status::InternalError(msg);
  }
  if (header.is_32bit != 0 && header.is_32bit != 1) {
    auto msg = debug_str("bitmap type mismatch, ", file_str);
    LOG_ERROR("%s", msg.c_str());
    return Status::InternalError(msg);
  }

  // Read from file to buffer
  size_t bitmap_size = file.size() - sizeof(BitmapMetaHeader);
  std::vector<char> bitmap_buffer(bitmap_size);
  if (file.read(bitmap_buffer.data(), bitmap_size) != bitmap_size) {
    auto msg = debug_str("failed to read bitmap data from ", file_str);
    LOG_ERROR("%s", msg.c_str());
    return Status::InternalError(msg);
  }
  if (header.checksum !=
      ailego::Crc32c::Hash(bitmap_buffer.data(), bitmap_size)) {
    auto msg = debug_str("checksum mismatch, ", file_str);
    LOG_ERROR("%s", msg.c_str());
    return Status::InternalError(msg);
  }

  // Deserialize from buffer
  try {
    if (header.is_32bit) {
      bitmap32_ = std::make_unique<roaring::Roaring>(
          roaring::Roaring::readSafe(bitmap_buffer.data(), bitmap_size));
    } else {
      bitmap64_ = std::make_unique<roaring::Roaring64Map>(
          roaring::Roaring64Map::readSafe(bitmap_buffer.data(), bitmap_size));
    }
  } catch (...) {
    auto msg = debug_str("failed to deserialize bitmap from ", file_str);
    LOG_ERROR("%s", msg.c_str());
    return Status::InternalError(msg);
  }

  is_32bit_ = header.is_32bit;
  build_lookup();
  LOG_DEBUG(
      "%s: deserialized bitmap from file[%s], checksum[%u], timestamp[%zu]",
      identifier_.c_str(), file_path.c_str(), header.checksum,
      (size_t)header.timestamp);
  return Status::OK();
}


// Called on the first add or after deserialization, under the bitmap lock.
// Populate the latest window privately. Readers see either a fully initialized
// table or the locked Roaring fallback, including on allocation failure.
void ConcurrentRoaringBitmap64::build_lookup() {
  if (!can_publish_lookup_) {
    disable_lookup();
    return;
  }
  if (is_32bit_ ? bitmap32_->isEmpty() : bitmap64_->isEmpty()) return;
  can_publish_lookup_ = false;
  const auto maximum = is_32bit_ ? bitmap32_->maximum() : bitmap64_->maximum();
  if (maximum >= AtomicBitmapLookup::kLimit) return;
  lookup_.reset(new (std::nothrow) AtomicBitmapLookup(maximum));
  if (!lookup_) return;
  const auto first = lookup_->first();
  if (is_32bit_) {
    auto it = bitmap32_->begin();
    it.equalorlarger(static_cast<uint32_t>(first));
    for (auto end = bitmap32_->end(); it != end; ++it) {
      if (!lookup_->add(*it)) return;
    }
  } else {
    auto it = bitmap64_->begin();
    if (!it.move(first)) return;
    for (auto end = bitmap64_->end(); it != end; ++it) {
      if (!lookup_->add(*it)) return;
    }
  }
  active_lookup_.store(lookup_.get(), std::memory_order_release);
}

}  // namespace zvec
