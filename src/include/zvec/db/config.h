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

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <zvec/db/status.h>
#include <zvec/export.h>

namespace zvec {

const uint32_t MIN_LOG_FILE_SIZE = 128;
const uint32_t DEFAULT_LOG_FILE_SIZE = 2048;
const uint32_t DEFAULT_LOG_OVERDUE_DAYS = 7;
const std::string CONSOLE_LOG_TYPE_NAME = "ConsoleLogger";
const std::string FILE_LOG_TYPE_NAME = "AppendLogger";
const std::string DEFAULT_LOG_DIR = "./logs";
const std::string DEFAULT_LOG_BASENAME = "zvec.log";

class ZVEC_API GlobalConfig {
 public:
  /// Retrieves the process-wide instance.
  ///
  /// This replaces the `ailego::Singleton<GlobalConfig>` CRTP base so the
  /// published header no longer reaches into the engine's ailego layer.  The
  /// semantics are the ones that base provided: a thread-safe C++11 function
  /// local static, and a non-copyable, non-movable type.
  ///
  /// Deliberately not spelled `noexcept(std::is_nothrow_constructible<
  /// GlobalConfig>::value)` as the CRTP base did.  In a base class the trait
  /// names a template parameter, so it stays dependent and is instantiated at
  /// the call site, where the derived class is complete.  Here it would name
  /// GlobalConfig itself and be instantiated while GlobalConfig is still
  /// incomplete, which GCC 10 rejects ("template argument must be a complete
  /// class"); clang, MSVC and GCC 13 accept it.  Nothing is lost by dropping
  /// it: ConfigData's constructor is not noexcept, so the trait already
  /// evaluated to false and this function was already potentially-throwing.
  static GlobalConfig &Instance() {
    static GlobalConfig instance;
    return instance;
  }

  // Explicit because the deleted copy/move operations below would otherwise
  // suppress it.  Public, matching the implicit constructor the CRTP base left
  // in place.
  GlobalConfig() = default;
  GlobalConfig(GlobalConfig const &) = delete;
  GlobalConfig(GlobalConfig &&) = delete;
  GlobalConfig &operator=(GlobalConfig const &) = delete;
  GlobalConfig &operator=(GlobalConfig &&) = delete;

  enum class LogLevel : uint8_t {
    kDebug = 0,
    kInfo,
    kWarn,
    kError,
    kFatal,
  };

  struct LogConfig {
    LogLevel level;

    LogConfig(LogLevel level) : level(level) {}
    virtual ~LogConfig() = default;
    virtual std::string get_logger_type() const = 0;
  };

  // Console log configuration
  struct ConsoleLogConfig : LogConfig {
    ConsoleLogConfig(LogLevel level = LogLevel::kWarn) : LogConfig{level} {}

    std::string get_logger_type() const override {
      return CONSOLE_LOG_TYPE_NAME;
    }
  };

  // File log configuration
  struct FileLogConfig : LogConfig {
    std::string dir;
    std::string basename;
    uint32_t file_size;  // MB
    uint32_t overdue_days;

    FileLogConfig(LogLevel level = LogLevel::kWarn,
                  std::string dir = DEFAULT_LOG_DIR,
                  std::string basename = DEFAULT_LOG_BASENAME,
                  uint32_t file_size = DEFAULT_LOG_FILE_SIZE,
                  uint32_t overdue_days = DEFAULT_LOG_OVERDUE_DAYS)
        : LogConfig{level},
          dir{dir},
          basename{basename},
          file_size{file_size},
          overdue_days(overdue_days) {}

    std::string get_logger_type() const override {
      return FILE_LOG_TYPE_NAME;
    }
  };

  // Configuration data structure
  struct ConfigData {
    uint64_t memory_limit_bytes;

    // log
    std::shared_ptr<LogConfig> log_config;

    // query
    uint32_t query_thread_count;
    // CPU binding is opt-in at the DB layer.
    bool query_thread_binding;
    float invert_to_forward_scan_ratio;
    float brute_force_by_keys_ratio;
    // Independent from brute_force_by_keys_ratio: per-candidate FTS cost
    // (phrase phase-2 IO, BM25) is higher, so a tighter default fits.
    float fts_brute_force_by_keys_ratio;

    // optimize
    uint32_t optimize_thread_count;
    // CPU binding is opt-in at the DB layer.
    bool optimize_thread_binding;

    ConfigData();
  };

  // initialize the configuration (can only be called once)
  Status initialize(const ConfigData &config);

  Status validate(const ConfigData &config) const;

  // Read-only accessors
  uint64_t memory_limit_bytes() const noexcept;

  const LogConfig &log_config() const noexcept {
    return *config_.log_config;
  }

  std::string log_type() const noexcept {
    return config_.log_config->get_logger_type();
  }

  LogLevel log_level() const noexcept {
    return config_.log_config->level;
  }

  // File log specific accessors (only valid when using FileLogConfig)
  const std::string &log_dir() const noexcept {
    const FileLogConfig *file_config =
        dynamic_cast<const FileLogConfig *>(config_.log_config.get());
    static const std::string empty_string = "";
    return file_config ? file_config->dir : empty_string;
  }

  const std::string &log_file_basename() const noexcept {
    const FileLogConfig *file_config =
        dynamic_cast<const FileLogConfig *>(config_.log_config.get());
    static const std::string empty_string = "";
    return file_config ? file_config->basename : empty_string;
  }

  uint32_t log_file_size() const noexcept {
    const FileLogConfig *file_config =
        dynamic_cast<const FileLogConfig *>(config_.log_config.get());
    return file_config ? file_config->file_size : 0;
  }

  uint32_t log_overdue_days() const noexcept {
    const FileLogConfig *file_config =
        dynamic_cast<const FileLogConfig *>(config_.log_config.get());
    return file_config ? file_config->overdue_days : 0;
  }

  //! Query thread count
  uint32_t query_thread_count() const noexcept {
    return config_.query_thread_count;
  }

  //! Query thread binding
  bool query_thread_binding() const noexcept {
    return config_.query_thread_binding;
  }

  //! Invert to forward scan ratio
  float invert_to_forward_scan_ratio() const noexcept {
    return config_.invert_to_forward_scan_ratio;
  }

  //! Brute force by keys ratio
  float brute_force_by_keys_ratio() const noexcept {
    return config_.brute_force_by_keys_ratio;
  }

  //! FTS brute force by keys ratio (independent from brute_force_by_keys_ratio
  //! because FTS per-candidate cost is higher).
  float fts_brute_force_by_keys_ratio() const noexcept {
    return config_.fts_brute_force_by_keys_ratio;
  }

  //! Optimize thread count
  uint32_t optimize_thread_count() const noexcept {
    return config_.optimize_thread_count;
  }

  //! Optimize thread binding
  bool optimize_thread_binding() const noexcept {
    return config_.optimize_thread_binding;
  }

 private:
  // Configuration data
  ConfigData config_;

  // Atomic flag to ensure initialization happens only once
  std::atomic<bool> initialized_{false};
};

}  // namespace zvec
