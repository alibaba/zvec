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

#ifndef ZVEC_C_API_H
#define ZVEC_C_API_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

// =============================================================================
// API Export Control
// =============================================================================

#if defined(_WIN32) || defined(__CYGWIN__)
#ifdef ZVEC_BUILD_SHARED
#define ZVEC_EXPORT __declspec(dllexport)
#elif defined(ZVEC_USE_SHARED)
#define ZVEC_EXPORT __declspec(dllimport)
#else
#define ZVEC_EXPORT
#endif
#define ZVEC_CALL __cdecl
#else
#if __GNUC__ >= 4
#define ZVEC_EXPORT __attribute__((visibility("default")))
#else
#define ZVEC_EXPORT
#endif
#define ZVEC_CALL
#endif

#ifdef __cplusplus
extern "C" {
#endif


// =============================================================================
// Version Information
// =============================================================================

/**
 * @brief Get library version information
 *
 * Return format: "{base_version}[-{git_info}] (built {build_time})"
 * Example: "0.3.0-g3f8a2b1 (built 2025-05-13 10:30:45)"
 *
 * @return const char* Version string, managed internally by the library, caller
 * should not free
 */
ZVEC_EXPORT const char *ZVEC_CALL zvec_get_version(void);

/**
 * @brief Check API version compatibility
 *
 * Check if the current library version meets the specified minimum version
 * requirements Following semantic versioning specification: MAJOR.MINOR.PATCH
 *
 * @param major Required major version number
 * @param minor Required minor version number
 * @param patch Required patch version number
 * @return bool Returns true if compatible, false otherwise
 */
ZVEC_EXPORT bool ZVEC_CALL zvec_check_version(int major, int minor, int patch);

/**
 * @brief Get major version number
 *
 * @return int Major version number
 */
ZVEC_EXPORT int ZVEC_CALL zvec_get_version_major(void);

/**
 * @brief Get minor version number
 *
 * @return int Minor version number
 */
ZVEC_EXPORT int ZVEC_CALL zvec_get_version_minor(void);


/**
 * @brief Get patch version number
 *
 * @return int Patch version number
 */
ZVEC_EXPORT int ZVEC_CALL zvec_get_version_patch(void);


// =============================================================================
// Error Code Definitions
// =============================================================================

/**
 * @brief ZVec C API error code enumeration
 */
typedef enum {
  ZVEC_OK = 0,                        /**< Success */
  ZVEC_ERROR_NOT_FOUND = 1,           /**< Resource not found */
  ZVEC_ERROR_ALREADY_EXISTS = 2,      /**< Resource already exists */
  ZVEC_ERROR_INVALID_ARGUMENT = 3,    /**< Invalid argument */
  ZVEC_ERROR_PERMISSION_DENIED = 4,   /**< Permission denied */
  ZVEC_ERROR_FAILED_PRECONDITION = 5, /**< Failed precondition */
  ZVEC_ERROR_RESOURCE_EXHAUSTED = 6,  /**< Resource exhausted */
  ZVEC_ERROR_UNAVAILABLE = 7,         /**< Unavailable */
  ZVEC_ERROR_INTERNAL_ERROR = 8,      /**< Internal error */
  ZVEC_ERROR_NOT_SUPPORTED = 9,       /**< Unsupported operation */
  ZVEC_ERROR_UNKNOWN = 10,            /**< Unknown error */
  ZVEC_ERROR_CANCELLED = 11           /**< Operation cancelled */
} zvec_error_code_t;

/**
 * @brief Error details structure
 */
typedef struct {
  zvec_error_code_t code; /**< Error code */
  const char *message;    /**< Error message */
  const char *file;       /**< File where error occurred */
  int line;               /**< Line number where error occurred */
  const char *function;   /**< Function where error occurred */
} zvec_error_details_t;

/**
 * @brief Get detailed information of the last error
 * @param[out] error_details Pointer to error details structure
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_get_last_error_details(zvec_error_details_t *error_details);

/**
 * @brief Get last error message
 * @param[out] error_msg Returned error message string (needs to be freed by
 * calling free)
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_get_last_error(char **error_msg);

/**
 * @brief Clear error status
 */
ZVEC_EXPORT void ZVEC_CALL zvec_clear_error(void);


// =============================================================================
// Basic Data Structures
// =============================================================================

/**
 * @brief String view structure (does not own memory)
 */
typedef struct {
  const char *data; /**< String data pointer */
  size_t length;    /**< String length */
} zvec_string_view_t;

/**
 * @brief Mutable string structure (owns memory)
 */
typedef struct {
  char *data;      /**< String data pointer */
  size_t length;   /**< String length */
  size_t capacity; /**< Allocated capacity */
} zvec_string_t;

/**
 * @brief String array structure
 */
typedef struct {
  zvec_string_t *strings; /**< String array */
  size_t count;           /**< String count */
} zvec_string_array_t;

/**
 * @brief Float array structure
 */
typedef struct {
  const float *data;
  size_t length;
} zvec_float_array_t;

/**
 * @brief Integer array structure
 */
typedef struct {
  const int64_t *data;
  size_t length;
} zvec_int64_array_t;

/**
 * @brief Byte array structure
 */
typedef struct {
  const uint8_t *data; /**< Byte data pointer */
  size_t length;       /**< Array length */
} zvec_byte_array_t;

/**
 * @brief Mutable byte array structure
 */
typedef struct {
  uint8_t *data;   /**< Byte data pointer */
  size_t length;   /**< Current length */
  size_t capacity; /**< Allocated capacity */
} zvec_mutable_byte_array_t;

// =============================================================================
// String management functions
// =============================================================================

/**
 * @brief Create string from C string
 * @param str C string
 * @return zvec_string_t* Pointer to the newly created string
 */
ZVEC_EXPORT zvec_string_t *ZVEC_CALL zvec_string_create(const char *str);

/**
 * @brief Create string from string view
 *
 * Creates a new zvec_string_t by copying data from a zvec_string_view_t.
 * The created string owns its memory and must be freed with zvec_free_string().
 *
 * @param view Pointer to source string view (must not be NULL)
 * @return zvec_string_t* New string instance on success, NULL on error
 * @note Caller is responsible for freeing the returned string
 */
ZVEC_EXPORT zvec_string_t *ZVEC_CALL
zvec_string_create_from_view(const zvec_string_view_t *view);

/**
 * @brief Create binary-safe string from raw data
 *
 * Creates a new zvec_string_t from raw binary data that may contain null bytes.
 * Unlike zvec_string_create(), this function takes explicit length parameter
 * and doesn't rely on null-termination.
 * The created string owns its memory and must be freed with zvec_free_string().
 *
 * @param data Raw binary data pointer (must not be NULL)
 * @param length Length of data in bytes
 * @return zvec_string_t* New string instance on success, NULL on error
 * @note Caller is responsible for freeing the returned string
 * @note This function is suitable for binary data containing null bytes
 */
ZVEC_EXPORT zvec_string_t *ZVEC_CALL zvec_bin_create(const uint8_t *data,
                                                     size_t length);

/**
 * @brief Copy string
 *
 * Creates a new zvec_string_t by copying an existing string.
 * The created string owns its memory and must be freed with zvec_free_string().
 *
 * @param str Pointer to source string (must not be NULL)
 * @return zvec_string_t* New string instance on success, NULL on error
 * @note Caller is responsible for freeing the returned string
 */
ZVEC_EXPORT zvec_string_t *ZVEC_CALL zvec_string_copy(const zvec_string_t *str);

/**
 * @brief Get C string from zvec_string_t
 * @param str zvec_string_t pointer
 * @return const char* C string
 */
ZVEC_EXPORT const char *ZVEC_CALL zvec_string_c_str(const zvec_string_t *str);

/**
 * @brief Get string length
 * @param str zvec_string_t pointer
 * @return size_t String length
 */
ZVEC_EXPORT size_t ZVEC_CALL zvec_string_length(const zvec_string_t *str);

/**
 * @brief Compare two strings
 * @param str1 First string
 * @param str2 Second string
 * @return int Comparison result (-1, 0, or 1)
 */
ZVEC_EXPORT int ZVEC_CALL zvec_string_compare(const zvec_string_t *str1,
                                              const zvec_string_t *str2);

/**
 * @brief Free string memory
 * @param str String pointer to free
 */
ZVEC_EXPORT void ZVEC_CALL zvec_free_string(zvec_string_t *str);


// =============================================================================
// Array Memory management functions
// =============================================================================

/**
 * @brief Create a new string array
 * @param count Initial number of strings to allocate space for
 * @return Pointer to the newly created string array, or NULL on failure
 */
ZVEC_EXPORT zvec_string_array_t *ZVEC_CALL
zvec_string_array_create(size_t count);

/**
 * @brief Add a string to the string array at specified index
 * @param array String array pointer
 * @param idx Index position where the string should be added
 * @param str Null-terminated C string to add
 */
ZVEC_EXPORT void ZVEC_CALL zvec_string_array_add(zvec_string_array_t *array,
                                                 size_t idx, const char *str);

/**
 * @brief Destroy string array and free all associated memory
 * @param array String array pointer to destroy
 */
ZVEC_EXPORT void ZVEC_CALL
zvec_string_array_destroy(zvec_string_array_t *array);

/**
 * @brief Create a new mutable byte array
 * @param capacity Initial capacity in bytes
 * @return Pointer to the newly created byte array, or NULL on failure
 */
ZVEC_EXPORT zvec_mutable_byte_array_t *ZVEC_CALL
zvec_byte_array_create(size_t capacity);


/**
 * @brief Destroy byte array and free all associated memory
 * @param array Byte array pointer to destroy
 */
ZVEC_EXPORT void ZVEC_CALL
zvec_byte_array_destroy(zvec_mutable_byte_array_t *array);

/**
 * @brief Create a new float array
 * @param count Number of floats to allocate space for
 * @return Pointer to the newly created float array, or NULL on failure
 */
ZVEC_EXPORT zvec_float_array_t *ZVEC_CALL zvec_float_array_create(size_t count);

/**
 * @brief Destroy float array and free all associated memory
 * @param array Float array pointer to destroy
 */
ZVEC_EXPORT void ZVEC_CALL zvec_float_array_destroy(zvec_float_array_t *array);

/**
 * @brief Create a new int64 array
 * @param count Number of int64 values to allocate space for
 * @return Pointer to the newly created int64 array, or NULL on failure
 */
ZVEC_EXPORT zvec_int64_array_t *ZVEC_CALL zvec_int64_array_create(size_t count);

/**
 * @brief Destroy int64 array and free all associated memory
 * @param array Int64 array pointer to destroy
 */
ZVEC_EXPORT void ZVEC_CALL zvec_int64_array_destroy(zvec_int64_array_t *array);

/**
 * @brief Release uint8_t array memory
 *
 * @param array uint8_t array pointer
 */
ZVEC_EXPORT void ZVEC_CALL zvec_free_uint8_array(uint8_t *array);

/**
 * @brief Allocate memory within the zvec library
 *
 * Use this function instead of malloc to ensure memory is managed consistently
 * within the library. All memory allocated with zvec_malloc should be freed
 * with zvec_free.
 *
 * @param size Number of bytes to allocate
 * @return Pointer to allocated memory, or NULL on failure
 *
 * @see zvec_free
 */
ZVEC_EXPORT void *ZVEC_CALL zvec_malloc(size_t size);

/**
 * @brief Free memory allocated by zvec_malloc or zvec library functions
 *
 * Use this function instead of free to ensure memory is managed consistently
 * within the library. This should be used to free any memory allocated with
 * zvec_malloc or returned by library functions that document they return
 * library-allocated memory.
 *
 * @param ptr Pointer to memory to free (can be NULL)
 *
 * @see zvec_malloc
 */
ZVEC_EXPORT void ZVEC_CALL zvec_free(void *ptr);


// =============================================================================
// Configuration and Options Structures
// =============================================================================

/**
 * @brief Log level enumeration
 */
typedef enum {
  ZVEC_LOG_LEVEL_DEBUG = 0,
  ZVEC_LOG_LEVEL_INFO = 1,
  ZVEC_LOG_LEVEL_WARN = 2,
  ZVEC_LOG_LEVEL_ERROR = 3,
  ZVEC_LOG_LEVEL_FATAL = 4
} zvec_log_level_t;

/**
 * @brief Log type enumeration
 */
typedef enum {
  ZVEC_LOG_TYPE_CONSOLE = 0,
  ZVEC_LOG_TYPE_FILE = 1
} zvec_log_type_t;

// =============================================================================
// Configuration Structures (Opaque Pointer Pattern)
// =============================================================================

/**
 * @brief Log configuration base type (opaque pointer)
 * Corresponds to zvec::GlobalConfig::LogConfig
 * Use factory functions to create specific log configurations:
 * - zvec_config_log_create_console() for console logging
 * - zvec_config_log_create_file() for file logging
 */
typedef struct zvec_log_config_t zvec_log_config_t;

/**
 * @brief Configuration data (opaque pointer)
 * Corresponds to zvec::GlobalConfig::ConfigData
 * Use zvec_config_data_create() to create and
 * zvec_config_data_destroy() to destroy
 */
typedef struct zvec_config_data_t zvec_config_data_t;

// =============================================================================
// Log Configuration Management Functions
// =============================================================================

/**
 * @brief Create console log configuration
 * @param level Log level
 * @return zvec_log_config_t* Pointer to the newly created log configuration
 */
ZVEC_EXPORT zvec_log_config_t *ZVEC_CALL
zvec_config_log_create_console(zvec_log_level_t level);

/**
 * @brief Create file log configuration
 * @param level Log level
 * @param dir Log directory
 * @param basename Log file base name
 * @param file_size Log file size (MB)
 * @param overdue_days Log expiration days
 * @return zvec_log_config_t* Pointer to the newly created log configuration
 */
ZVEC_EXPORT zvec_log_config_t *ZVEC_CALL zvec_config_log_create_file(
    zvec_log_level_t level, const char *dir, const char *basename,
    uint32_t file_size, uint32_t overdue_days);

/**
 * @brief Destroy log configuration
 * @param config Log configuration pointer
 */
ZVEC_EXPORT void ZVEC_CALL zvec_config_log_destroy(zvec_log_config_t *config);

/**
 * @brief Get log level from log config
 * @param config Log configuration pointer
 * @return zvec_log_level_t Log level
 */
ZVEC_EXPORT zvec_log_level_t ZVEC_CALL
zvec_config_log_get_level(const zvec_log_config_t *config);

/**
 * @brief Set log level in log config
 * @param config Log configuration pointer
 * @param level Log level
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_config_log_set_level(zvec_log_config_t *config, zvec_log_level_t level);

/**
 * @brief Check if log config is file type
 * @param config Log configuration pointer
 * @return true if file type, false if console type
 */
ZVEC_EXPORT bool ZVEC_CALL
zvec_config_log_is_file_type(const zvec_log_config_t *config);

/**
 * @brief Get log directory from file log config
 * @param config Log configuration pointer (must be file type)
 * @return const char* Log directory (owned by config, do not free)
 * @note Only valid for file log config, returns NULL for console config
 */
ZVEC_EXPORT const char *ZVEC_CALL
zvec_config_log_get_dir(const zvec_log_config_t *config);

/**
 * @brief Set log directory in file log config
 * @param config Log configuration pointer (must be file type)
 * @param dir Log directory
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_config_log_set_dir(zvec_log_config_t *config, const char *dir);

/**
 * @brief Get log file basename from file log config
 * @param config Log configuration pointer (must be file type)
 * @return const char* Log file basename (owned by config, do not free)
 * @note Only valid for file log config, returns NULL for console config
 */
ZVEC_EXPORT const char *ZVEC_CALL
zvec_config_log_get_basename(const zvec_log_config_t *config);

/**
 * @brief Set log file basename in file log config
 * @param config Log configuration pointer (must be file type)
 * @param basename Log file basename
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_config_log_set_basename(zvec_log_config_t *config, const char *basename);

/**
 * @brief Get log file size from file log config
 * @param config Log configuration pointer (must be file type)
 * @return uint32_t Log file size in MB
 * @note Only valid for file log config, returns 0 for console config
 */
ZVEC_EXPORT uint32_t ZVEC_CALL
zvec_config_log_get_file_size(const zvec_log_config_t *config);

/**
 * @brief Set log file size in file log config
 * @param config Log configuration pointer (must be file type)
 * @param file_size Log file size in MB
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_config_log_set_file_size(zvec_log_config_t *config, uint32_t file_size);

/**
 * @brief Get log overdue days from file log config
 * @param config Log configuration pointer (must be file type)
 * @return uint32_t Log overdue days
 * @note Only valid for file log config, returns 0 for console config
 */
ZVEC_EXPORT uint32_t ZVEC_CALL
zvec_config_log_get_overdue_days(const zvec_log_config_t *config);

/**
 * @brief Set log overdue days in file log config
 * @param config Log configuration pointer (must be file type)
 * @param days Log overdue days
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_config_log_set_overdue_days(zvec_log_config_t *config, uint32_t days);

// =============================================================================
// Configuration Data Management Functions
// =============================================================================

/**
 * @brief Create configuration data
 * @return zvec_config_data_t* Pointer to the newly created configuration data
 */
ZVEC_EXPORT zvec_config_data_t *ZVEC_CALL zvec_config_data_create(void);

/**
 * @brief Destroy configuration data
 * @param config Configuration data pointer
 */
ZVEC_EXPORT void ZVEC_CALL zvec_config_data_destroy(zvec_config_data_t *config);

/**
 * @brief Set memory limit in configuration data
 * @param config Configuration data pointer
 * @param memory_limit_bytes Memory limit in bytes
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_config_data_set_memory_limit(
    zvec_config_data_t *config, uint64_t memory_limit_bytes);

/**
 * @brief Get memory limit from configuration data
 * @param config Configuration data pointer
 * @return uint64_t Memory limit in bytes
 */
ZVEC_EXPORT uint64_t ZVEC_CALL
zvec_config_data_get_memory_limit(const zvec_config_data_t *config);

/**
 * @brief Set log configuration in configuration data
 * @param config Configuration data pointer
 * @param log_config Log configuration pointer (ownership is transferred to
 * config, do not free separately)
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_config_data_set_log_config(
    zvec_config_data_t *config, zvec_log_config_t *log_config);

/**
 * @brief Get log type from configuration data
 * @param config Configuration data pointer
 * @return zvec_log_type_t Log type
 */
ZVEC_EXPORT zvec_log_type_t ZVEC_CALL
zvec_config_data_get_log_type(const zvec_config_data_t *config);

/**
 * @brief Set query thread count in configuration data
 * @param config Configuration data pointer
 * @param thread_count Query thread count
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_config_data_set_query_thread_count(
    zvec_config_data_t *config, uint32_t thread_count);

/**
 * @brief Get query thread count from configuration data
 * @param config Configuration data pointer
 * @return uint32_t Query thread count
 */
ZVEC_EXPORT uint32_t ZVEC_CALL
zvec_config_data_get_query_thread_count(const zvec_config_data_t *config);

/**
 * @brief Set invert to forward scan ratio in configuration data
 * @param config Configuration data pointer
 * @param ratio Invert to forward scan ratio
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_config_data_set_invert_to_forward_scan_ratio(zvec_config_data_t *config,
                                                  float ratio);

/**
 * @brief Get invert to forward scan ratio from configuration data
 * @param config Configuration data pointer
 * @return float Invert to forward scan ratio
 */
ZVEC_EXPORT float ZVEC_CALL zvec_config_data_get_invert_to_forward_scan_ratio(
    const zvec_config_data_t *config);

/**
 * @brief Set brute force by keys ratio in configuration data
 * @param config Configuration data pointer
 * @param ratio Brute force by keys ratio
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_config_data_set_brute_force_by_keys_ratio(zvec_config_data_t *config,
                                               float ratio);

/**
 * @brief Get brute force by keys ratio from configuration data
 * @param config Configuration data pointer
 * @return float Brute force by keys ratio
 */
ZVEC_EXPORT float ZVEC_CALL zvec_config_data_get_brute_force_by_keys_ratio(
    const zvec_config_data_t *config);

/**
 * @brief Set FTS brute force by keys ratio in configuration data
 * @param config Configuration data pointer
 * @param ratio FTS brute force by keys ratio
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_config_data_set_fts_brute_force_by_keys_ratio(zvec_config_data_t *config,
                                                   float ratio);

/**
 * @brief Get FTS brute force by keys ratio from configuration data
 * @param config Configuration data pointer
 * @return float FTS brute force by keys ratio
 */
ZVEC_EXPORT float ZVEC_CALL zvec_config_data_get_fts_brute_force_by_keys_ratio(
    const zvec_config_data_t *config);

/**
 * @brief Set optimize thread count in configuration data
 * @param config Configuration data pointer
 * @param thread_count Optimize thread count
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_config_data_set_optimize_thread_count(zvec_config_data_t *config,
                                           uint32_t thread_count);

/**
 * @brief Get optimize thread count from configuration data
 * @param config Configuration data pointer
 * @return uint32_t Optimize thread count
 */
ZVEC_EXPORT uint32_t ZVEC_CALL
zvec_config_data_get_optimize_thread_count(const zvec_config_data_t *config);

// =============================================================================
// Initialization and Cleanup Interface
// =============================================================================

/**
 * @brief Initialize ZVec library
 * @param config Configuration data (optional, NULL means using default
 * configuration)
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_initialize(const zvec_config_data_t *config);

/**
 * @brief Clean up ZVec library resources
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_shutdown(void);

/**
 * @brief Check if library is initialized
 * @return true if initialized, false otherwise
 */
ZVEC_EXPORT bool ZVEC_CALL zvec_is_initialized(void);

// =============================================================================
// I/O Backend Introspection
// =============================================================================

/**
 * @brief I/O backend type codes for DiskAnn disk reads.
 *
 * Defined as uint32_t constants for consistent binary representation
 * across C and C++ boundaries.
 */
typedef uint32_t zvec_io_backend_type_t;
#define ZVEC_IO_BACKEND_TYPE_PREAD 0 /**< Synchronous pread(); no async I/O */
#define ZVEC_IO_BACKEND_TYPE_LIBAIO \
  1 /**< libaio loaded at runtime via dlopen() */
#define ZVEC_IO_BACKEND_TYPE_IO_URING \
  2 /**< io_uring via raw Linux kernel syscalls (zero dependency) */
#define ZVEC_IO_BACKEND_TYPE_WINDOWS_OVERLAPPED \
  3 /**< Windows overlapped I/O using per-context IOCP */

/**
 * @brief Get the current I/O backend type for DiskAnn disk reads.
 *
 * Linux selects the first usable backend in this order: io_uring, libaio,
 * then synchronous pread. macOS ARM64 uses synchronous pread. Windows uses
 * unbuffered overlapped I/O with a per-context completion port.
 *
 * @return zvec_io_backend_type_t The loaded backend type
 *         ZVEC_IO_BACKEND_TYPE_IO_URING, ZVEC_IO_BACKEND_TYPE_LIBAIO,
 *         ZVEC_IO_BACKEND_TYPE_PREAD, or
 *         ZVEC_IO_BACKEND_TYPE_WINDOWS_OVERLAPPED.
 */
ZVEC_EXPORT zvec_io_backend_type_t ZVEC_CALL zvec_get_io_backend_type(void);

/**
 * @brief Get a human-readable name for the given I/O backend type.
 *
 * @param type The backend type code.
 * @return Thread-local string valid until the next call on this thread;
 *         "io_uring", "libaio", "pread", "windows_overlapped", or
 *         "unknown".
 */
ZVEC_EXPORT const char *ZVEC_CALL
zvec_get_io_backend_type_name(zvec_io_backend_type_t type);

/**
 * @brief Get a human-readable description of the current I/O backend.
 *
 * The description identifies io_uring, libaio, or pread. On Linux, the pread
 * description also explains that io_uring and libaio were unavailable and
 * provides guidance for enabling an asynchronous backend. Windows reports its
 * overlapped-I/O backend.
 *
 * @return Thread-local string valid until the next call on this thread.
 */
ZVEC_EXPORT const char *ZVEC_CALL zvec_get_io_backend_description(void);

// =============================================================================
// Data Type Enumerations
// =============================================================================

/**
 * @brief Data type codes (must match zvec::DataType in zvec/db/type.h)
 *
 * These are defined as uint32_t constants instead of C enums to ensure
 * consistent binary representation across C and C++ boundaries.
 */
typedef uint32_t zvec_data_type_t;
#define ZVEC_DATA_TYPE_UNDEFINED 0
#define ZVEC_DATA_TYPE_BINARY 1
#define ZVEC_DATA_TYPE_STRING 2
#define ZVEC_DATA_TYPE_BOOL 3
#define ZVEC_DATA_TYPE_INT32 4
#define ZVEC_DATA_TYPE_INT64 5
#define ZVEC_DATA_TYPE_UINT32 6
#define ZVEC_DATA_TYPE_UINT64 7
#define ZVEC_DATA_TYPE_FLOAT 8
#define ZVEC_DATA_TYPE_DOUBLE 9
#define ZVEC_DATA_TYPE_VECTOR_BINARY32 20
#define ZVEC_DATA_TYPE_VECTOR_BINARY64 21
#define ZVEC_DATA_TYPE_VECTOR_FP16 22
#define ZVEC_DATA_TYPE_VECTOR_FP32 23
#define ZVEC_DATA_TYPE_VECTOR_FP64 24
#define ZVEC_DATA_TYPE_VECTOR_INT4 25
#define ZVEC_DATA_TYPE_VECTOR_INT8 26
#define ZVEC_DATA_TYPE_VECTOR_INT16 27
#define ZVEC_DATA_TYPE_VECTOR_UINT8 28
#define ZVEC_DATA_TYPE_SPARSE_VECTOR_FP16 30
#define ZVEC_DATA_TYPE_SPARSE_VECTOR_FP32 31
#define ZVEC_DATA_TYPE_ARRAY_BINARY 40
#define ZVEC_DATA_TYPE_ARRAY_STRING 41
#define ZVEC_DATA_TYPE_ARRAY_BOOL 42
#define ZVEC_DATA_TYPE_ARRAY_INT32 43
#define ZVEC_DATA_TYPE_ARRAY_INT64 44
#define ZVEC_DATA_TYPE_ARRAY_UINT32 45
#define ZVEC_DATA_TYPE_ARRAY_UINT64 46
#define ZVEC_DATA_TYPE_ARRAY_FLOAT 47
#define ZVEC_DATA_TYPE_ARRAY_DOUBLE 48

/**
 * @brief Index type codes (must match zvec::IndexType in zvec/db/type.h)
 *
 * These are defined as uint32_t constants instead of C enums to ensure
 * consistent binary representation across C and C++ boundaries.
 */
typedef uint32_t zvec_index_type_t;
#define ZVEC_INDEX_TYPE_UNDEFINED 0
#define ZVEC_INDEX_TYPE_HNSW 1
#define ZVEC_INDEX_TYPE_IVF 2
#define ZVEC_INDEX_TYPE_FLAT 3
#define ZVEC_INDEX_TYPE_HNSW_RABITQ 4
#define ZVEC_INDEX_TYPE_DISKANN 5
#define ZVEC_INDEX_TYPE_VAMANA 6
#define ZVEC_INDEX_TYPE_IVF_RABITQ 7
#define ZVEC_INDEX_TYPE_INVERT 10
#define ZVEC_INDEX_TYPE_FTS 11

/**
 * @brief Distance metric type codes (must match zvec::MetricType in
 * zvec/db/type.h)
 *
 * These are defined as uint32_t constants instead of C enums to ensure
 * consistent binary representation across C and C++ boundaries.
 */
typedef uint32_t zvec_metric_type_t;
#define ZVEC_METRIC_TYPE_UNDEFINED 0
#define ZVEC_METRIC_TYPE_L2 1
#define ZVEC_METRIC_TYPE_IP 2
#define ZVEC_METRIC_TYPE_COSINE 3
#define ZVEC_METRIC_TYPE_MIPSL2 4

/**
 * @brief Quantization type codes (must match zvec::QuantizeType in
 * zvec/db/type.h)
 *
 * These are defined as uint32_t constants instead of C enums to ensure
 * consistent binary representation across C and C++ boundaries.
 */
typedef uint32_t zvec_quantize_type_t;
#define ZVEC_QUANTIZE_TYPE_UNDEFINED 0
#define ZVEC_QUANTIZE_TYPE_FP16 1
#define ZVEC_QUANTIZE_TYPE_INT8 2
#define ZVEC_QUANTIZE_TYPE_INT4 3
#define ZVEC_QUANTIZE_TYPE_RABITQ 4
#define ZVEC_QUANTIZE_TYPE_PQ 8

// =============================================================================
// Collection Structures (Opaque Pointer Pattern)
// =============================================================================

/**
 * @brief Collection handle (opaque pointer)
 *
 * Internally owns a std::shared_ptr<zvec::Collection>.
 * Managed by zvec_collection_create/open() and zvec_collection_close().
 */
// The struct is defined in c_api.cc and keeps the C API's snake_case name.
// NOLINTNEXTLINE(readability-identifier-naming)
typedef struct zvec_collection_t zvec_collection_t;

// =============================================================================
// Index Parameters Structures (Opaque Pointer Pattern)
// =============================================================================

/**
 * @brief Index parameters (opaque pointer)
 *
 * Use zvec_index_params_create() to create and zvec_index_params_destroy() to
 * destroy. Specific parameters are set via type-specific setter functions.
 */
typedef struct zvec_index_params_t zvec_index_params_t;

// =============================================================================
// Field Schema Structures (Opaque Pointer Pattern)
// =============================================================================

/**
 * @brief Field schema handle (opaque pointer)
 *
 * Internally maps to zvec::FieldSchema* (raw pointer).
 * Created by zvec_field_schema_create() and destroyed by
 * zvec_field_schema_destroy(). Caller owns the pointer and must explicitly
 * destroy it.
 */
typedef struct zvec_field_schema_t zvec_field_schema_t;


// =============================================================================
// Index Parameters Functions
// =============================================================================

/**
 * @brief Create index parameters
 * @param index_type Index type
 * @return Pointer to newly created zvec_index_params_t, or NULL on error
 */
ZVEC_EXPORT zvec_index_params_t *ZVEC_CALL
zvec_index_params_create(zvec_index_type_t index_type);

/**
 * @brief Destroy index parameters
 * @param params Index parameters to destroy
 */
ZVEC_EXPORT void ZVEC_CALL
zvec_index_params_destroy(zvec_index_params_t *params);

// =============================================================================
// Collection Schema Structures (Opaque Pointer Pattern)
// =============================================================================

/**
 * @brief Get index type
 * @param params Index parameters (must not be NULL)
 * @return Index type
 */
ZVEC_EXPORT zvec_index_type_t ZVEC_CALL
zvec_index_params_get_type(const zvec_index_params_t *params);

/**
 * @brief Set metric type (for vector indexes)
 * @param params Index parameters (must be vector index type)
 * @param metric_type Metric type
 * @return ZVEC_OK on success, error code on failure
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_index_params_set_metric_type(
    zvec_index_params_t *params, zvec_metric_type_t metric_type);

/**
 * @brief Get metric type
 * @param params Index parameters (must not be NULL)
 * @return Metric type
 */
ZVEC_EXPORT zvec_metric_type_t ZVEC_CALL
zvec_index_params_get_metric_type(const zvec_index_params_t *params);

/**
 * @brief Set quantize type (for vector indexes)
 * @param params Index parameters (must be vector index type)
 * @param quantize_type Quantize type
 * @return ZVEC_OK on success, error code on failure
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_index_params_set_quantize_type(
    zvec_index_params_t *params, zvec_quantize_type_t quantize_type);

/**
 * @brief Get quantize type
 * @param params Index parameters (must not be NULL)
 * @return Quantize type
 */
ZVEC_EXPORT zvec_quantize_type_t ZVEC_CALL
zvec_index_params_get_quantize_type(const zvec_index_params_t *params);

/**
 * @brief Set enable_rotate for quantizer (random rotation for INT8/INT4; OPQ
 * for PQ, quantize type)
 *
 * When enabled, vectors are randomly rotated before INT8/INT4 quantization to
 * reduce quantization error. With PQ, learned OPQ is used instead.
 * The rotation matrix is stored with the index
 * and automatically applied to query vectors at search time.
 *
 * @param params Index parameters (must be vector index type)
 * @param enable_rotate Whether to enable rotation (learned OPQ with PQ)
 * @return ZVEC_OK on success, error code on failure
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_index_params_set_quantizer_enable_rotate(zvec_index_params_t *params,
                                              bool enable_rotate);

/**
 * @brief Get enable_rotate setting from quantizer parameters
 * @param params Index parameters (must not be NULL)
 * @return true if rotation is enabled, false otherwise (default)
 */
ZVEC_EXPORT bool ZVEC_CALL zvec_index_params_get_quantizer_enable_rotate(
    const zvec_index_params_t *params);

/** IVF PQ configuration. Set the index quantize type to ZVEC_QUANTIZE_TYPE_PQ.
 * PQ supports FP32 IVF fields with L2, IP or COSINE metrics. num_chunk must be
 * positive and num_bits must be 4 or 8. PQ4 requires dimension divisible by
 * num_chunk; FastScan requires PQ4. enable_rotate selects learned OPQ.
 */
typedef struct {
  int num_chunk;
  int num_bits;
  bool enable_rotate;
  bool fast_scan;
  uint32_t opq_iter;
  uint32_t opq_pq_iter;
} zvec_pq_quantizer_params_t;

#define ZVEC_PQ_QUANTIZER_PARAMS_DEFAULT {8, 8, false, false, 5, 4}

/** Set IVF PQ configuration.
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_index_params_set_quantizer_pq(
    zvec_index_params_t *params, const zvec_pq_quantizer_params_t *pq);

/** Read IVF PQ configuration. Returns INVALID_ARGUMENT for null/non-IVF params.
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_index_params_get_quantizer_pq(
    const zvec_index_params_t *params, zvec_pq_quantizer_params_t *pq);


/**
 * @brief Set HNSW specific parameters
 * @param params Index parameters (must be HNSW type)
 * @param m Graph connectivity parameter
 * @param ef_construction Construction exploration factor
 * @return ZVEC_OK on success, error code on failure
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_index_params_set_hnsw_params(
    zvec_index_params_t *params, int m, int ef_construction);

/**
 * @brief Get HNSW m parameter
 * @param params Index parameters (must not be NULL)
 * @return m parameter
 */
ZVEC_EXPORT int ZVEC_CALL
zvec_index_params_get_hnsw_m(const zvec_index_params_t *params);

/**
 * @brief Get HNSW ef_construction parameter
 * @param params Index parameters (must not be NULL)
 * @return ef_construction parameter
 */
ZVEC_EXPORT int ZVEC_CALL
zvec_index_params_get_hnsw_ef_construction(const zvec_index_params_t *params);

/**
 * @brief Set Vamana specific parameters
 * @param params Index parameters (must be VAMANA type)
 * @param max_degree Maximum out-degree (R) of every node (default: 64)
 * @param search_list_size Candidate list size during construction (default:
 * 100)
 * @param alpha RobustPrune alpha factor (default: 1.2)
 * @param saturate_graph Force every node to reach max_degree (default: false)
 * @param use_contiguous_memory Allocate contiguous memory arena (default:
 * false)
 * @return ZVEC_OK on success, error code on failure
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_index_params_set_vamana_params(
    zvec_index_params_t *params, int max_degree, int search_list_size,
    float alpha, bool saturate_graph, bool use_contiguous_memory);

/**
 * @brief Get Vamana parameters (all at once)
 * @param params Index parameters (must be VAMANA type)
 * @param[out] out_max_degree Maximum out-degree
 * @param[out] out_search_list_size Construction candidate list size
 * @param[out] out_alpha RobustPrune alpha factor
 * @param[out] out_saturate_graph Whether saturate graph is enabled
 * @param[out] out_use_contiguous_memory Whether contiguous memory is enabled
 * @return ZVEC_OK on success, error code on failure
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_index_params_get_vamana_params(
    const zvec_index_params_t *params, int *out_max_degree,
    int *out_search_list_size, float *out_alpha, bool *out_saturate_graph,
    bool *out_use_contiguous_memory);

/**
 * @brief Enable or disable Vamana two-pass graph construction
 * @param params Index parameters (must be VAMANA type)
 * @param two_pass_build Whether to run the full-graph second construction pass
 * @return ZVEC_OK on success, error code on failure
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_index_params_set_vamana_two_pass_build(zvec_index_params_t *params,
                                            bool two_pass_build);

/**
 * @brief Get whether Vamana two-pass graph construction is enabled
 * @param params Index parameters (must be VAMANA type)
 * @return true if two-pass construction is enabled, false otherwise
 */
ZVEC_EXPORT bool ZVEC_CALL
zvec_index_params_get_vamana_two_pass_build(const zvec_index_params_t *params);

/**
 * @brief Set DiskANN specific parameters
 * @param params Index parameters (must be DiskANN type)
 * @param max_degree Graph connectivity (max degree of Vamana graph)
 * @param list_size Build-time list size (candidate list during construction)
 * @param pq_chunk_num PQ chunk count (0 selects the count automatically)
 * @return ZVEC_OK on success, error code on failure
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_index_params_set_diskann_params(
    zvec_index_params_t *params, int max_degree, int list_size,
    int pq_chunk_num);

/**
 * @brief Get DiskANN max_degree parameter
 * @param params Index parameters (must not be NULL)
 * @return max_degree parameter
 */
ZVEC_EXPORT int ZVEC_CALL
zvec_index_params_get_diskann_max_degree(const zvec_index_params_t *params);

/**
 * @brief Get DiskANN list_size parameter
 * @param params Index parameters (must not be NULL)
 * @return list_size parameter
 */
ZVEC_EXPORT int ZVEC_CALL
zvec_index_params_get_diskann_list_size(const zvec_index_params_t *params);

/**
 * @brief Get DiskANN pq_chunk_num parameter
 * @param params Index parameters (must not be NULL)
 * @return pq_chunk_num parameter
 */
ZVEC_EXPORT int ZVEC_CALL
zvec_index_params_get_diskann_pq_chunk_num(const zvec_index_params_t *params);

/**
 * @brief Set IVF specific parameters
 * @param params Index parameters (must be IVF type)
 * @param n_list Number of cluster centers
 * @param n_iters Number of iterations
 * @param use_soar Whether to use SOAR algorithm
 * @return ZVEC_OK on success, error code on failure
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_index_params_set_ivf_params(
    zvec_index_params_t *params, int n_list, int n_iters, bool use_soar);

/**
 * @brief Get IVF parameters (all at once)
 * @param params Index parameters (must not be NULL)
 * @param out_n_list Output parameter for n_list
 * @param out_n_iters Output parameter for n_iters
 * @param out_use_soar Output parameter for use_soar
 * @return ZVEC_OK on success, error code on failure
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_index_params_get_ivf_params(
    const zvec_index_params_t *params, int *out_n_list, int *out_n_iters,
    bool *out_use_soar);

/**
 * @brief Set IVF RaBitQ specific parameters
 * @param params Index parameters (must be IVF_RABITQ type)
 * @param nlist Number of cluster centers
 * @param total_bits Total bits for RaBitQ (1-9; 0 selects the default)
 * @param sample_count Sample count for training, 0 means use all vectors
 * @return ZVEC_OK on success, error code on failure
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_index_params_set_ivf_rabitq_params(
    zvec_index_params_t *params, int nlist, int total_bits, int sample_count);

/**
 * @brief Get IVF RaBitQ parameters (all at once)
 * @param params Index parameters (must be IVF_RABITQ type)
 * @param out_nlist Output parameter for nlist
 * @param out_total_bits Output parameter for total_bits
 * @param out_sample_count Output parameter for sample_count
 * @return ZVEC_OK on success, error code on failure
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_index_params_get_ivf_rabitq_params(
    const zvec_index_params_t *params, int *out_nlist, int *out_total_bits,
    int *out_sample_count);

/**
 * @brief Get invert index parameters (all at once)
 * @param params Index parameters (must not be NULL)
 * @param out_enable_range_opt Output parameter for enable_range_optimization
 * @param out_enable_wildcard Output parameter for enable_extended_wildcard
 * @return ZVEC_OK on success, error code on failure
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_index_params_get_invert_params(
    const zvec_index_params_t *params, bool *out_enable_range_opt,
    bool *out_enable_wildcard);

/**
 * @brief Set invert index specific parameters
 * @param params Index parameters (must be INVERT type)
 * @param enable_range_opt Whether to enable range optimization
 * @param enable_wildcard Whether to enable extended wildcard
 * @return ZVEC_OK on success, error code on failure
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_index_params_set_invert_params(
    zvec_index_params_t *params, bool enable_range_opt, bool enable_wildcard);

/**
 * @brief Set FTS index specific parameters
 * @param params Index parameters (must be FTS type)
 * @param tokenizer_name Tokenizer pipeline name (NULL keeps current value).
 * Supported values are "standard", "ngram", "jieba", and "whitespace".
 * @param filters Token filter names (NULL keeps current value). Supported
 * values are "code", "lowercase", "ascii_folding", and "stemmer".
 * @param extra_params Additional tokenizer/filter parameters (NULL keeps
 * current value). Must be empty or a JSON object string. Supported keys by
 * tokenizer/filter:
 * Tokenizers:
 *   standard:
 *     - "max_token_length" (positive integer).
 *   ngram:
 *     - "ngram_min" (positive integer, default 2).
 *     - "ngram_max" (positive integer, default 2).
 *     - "token_chars" (array of "letter", "digit", "whitespace",
 *       "punctuation", "symbol"; default [] keeps all valid UTF-8
 *       characters). custom_token_chars is not supported.
 *   jieba:
 *     - "jieba_dict_dir" (optional external directory containing
 *       jieba.dict.utf8 and hmm_model.utf8; priority: field value >
 *       ZVEC_JIEBA_DICT_DIR > embedded defaults).
 *     - "user_dict_path" (user dictionary path; augments the selected
 *       dictionary, including the embedded default).
 *     - "cut_mode" ("search", "mix", "full", or "hmm"; default "search").
 *   whitespace:
 *     - no extra_params.
 * Filters:
 *   lowercase:
 *     - no extra_params.
 *   ascii_folding:
 *     - no extra_params.
 *   stemmer:
 *     - "stemmer_lang" (Snowball language/algorithm; default "english"),
 *       for example {"stemmer_lang":"porter"} for ES behaviour.
 * @return ZVEC_OK on success, error code on failure
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_index_params_set_fts_params(
    zvec_index_params_t *params, const char *tokenizer_name,
    const zvec_string_array_t *filters, const char *extra_params);

/**
 * @brief Get FTS index parameters (all at once)
 * @param params Index parameters (must be FTS type)
 * @param out_tokenizer_name Output parameter for tokenizer name (can be NULL,
 *                           owned by params, do not free)
 * @param out_filters Output parameter for filter list (can be NULL); caller
 *                    must call zvec_string_array_destroy() to free
 * @param out_extra_params Output parameter for extra params (can be NULL,
 *                         owned by params, do not free)
 * @return ZVEC_OK on success, error code on failure
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_index_params_get_fts_params(
    const zvec_index_params_t *params, const char **out_tokenizer_name,
    zvec_string_array_t **out_filters, const char **out_extra_params);

// =============================================================================
// Query Parameters Structures (Opaque Pointer Pattern)
// =============================================================================

/**
 * @brief HNSW query parameters handle (opaque pointer)
 *
 * Internally maps to zvec::HnswQueryParams* (raw pointer).
 * Created by zvec_query_params_hnsw_create() and destroyed by
 * zvec_query_params_hnsw_destroy(). Caller owns the pointer and must explicitly
 * destroy it.
 */
typedef struct zvec_hnsw_query_params_t zvec_hnsw_query_params_t;

/**
 * @brief IVF query parameters handle (opaque pointer)
 *
 * Internally maps to zvec::IVFQueryParams* (raw pointer).
 * Created by zvec_query_params_ivf_create() and destroyed by
 * zvec_query_params_ivf_destroy(). Caller owns the pointer and must explicitly
 * destroy it.
 */
typedef struct zvec_ivf_query_params_t zvec_ivf_query_params_t;

/**
 * @brief IVF RaBitQ query parameters handle (opaque pointer)
 *
 * Internally maps to zvec::IvfRabitqQueryParams* (raw pointer).
 * Created by zvec_query_params_ivf_rabitq_create() and destroyed by
 * zvec_query_params_ivf_rabitq_destroy(). Caller owns the pointer and must
 * explicitly destroy it.
 */
typedef struct zvec_ivf_rabitq_query_params_t zvec_ivf_rabitq_query_params_t;

/**
 * @brief Flat query parameters handle (opaque pointer)
 *
 * Internally maps to zvec::FlatQueryParams* (raw pointer).
 * Created by zvec_query_params_flat_create() and destroyed by
 * zvec_query_params_flat_destroy(). Caller owns the pointer and must explicitly
 * destroy it.
 */
typedef struct zvec_flat_query_params_t zvec_flat_query_params_t;

/**
 * @brief FTS query parameters handle (opaque pointer)
 *
 * Internally maps to zvec::FtsQueryParams* (raw pointer).
 * Created by zvec_query_params_fts_create() and destroyed by
 * zvec_query_params_fts_destroy(). Caller owns the pointer and must explicitly
 * destroy it.
 */
typedef struct zvec_fts_query_params_t zvec_fts_query_params_t;

/**
 * @brief Vamana query parameters handle (opaque pointer)
 *
 * Internally maps to zvec::VamanaQueryParams* (raw pointer).
 * Created by zvec_query_params_vamana_create() and destroyed by
 * zvec_query_params_vamana_destroy(). Caller owns the pointer and must
 * explicitly destroy it.
 */
typedef struct zvec_vamana_query_params_t zvec_vamana_query_params_t;

/**
 * @brief DiskANN query parameters handle (opaque pointer)
 *
 * Internally maps to zvec::DiskAnnQueryParams* (raw pointer).
 * Created by zvec_query_params_diskann_create() and destroyed by
 * zvec_query_params_diskann_destroy(). Caller owns the pointer and must
 * explicitly destroy it.
 */
typedef struct zvec_diskann_query_params_t zvec_diskann_query_params_t;


// =============================================================================
// Query Structures (Opaque Pointer Pattern)
// =============================================================================

/**
 * @brief Vector query structure (opaque pointer)
 * Backed by zvec::SearchQuery internally; the C symbol name is kept for
 * backward compatibility.
 * Use zvec_vector_query_create() to create and zvec_vector_query_destroy() to
 * destroy.
 */
typedef struct zvec_vector_query_t zvec_vector_query_t;

/**
 * @brief Grouped vector query structure (opaque pointer)
 * Aligned with zvec::GroupByVectorQuery
 * Use zvec_group_by_vector_query_create() to create and
 * zvec_group_by_vector_query_destroy() to destroy.
 * Execute with zvec_collection_group_by_query().
 */
typedef struct zvec_group_by_vector_query_t zvec_group_by_vector_query_t;

/**
 * @brief FTS query payload structure (opaque pointer)
 * Aligned with zvec::Fts
 * Use zvec_fts_create() to create and zvec_fts_destroy() to destroy
 */
typedef struct zvec_fts_t zvec_fts_t;

/**
 * @brief Document object (opaque pointer, forward declaration for reranker
 * callback)
 */
typedef struct zvec_doc_t zvec_doc_t;

typedef struct zvec_collection_schema_t zvec_collection_schema_t;

/**
 * @brief Multi-query query structure (opaque pointer)
 * Aligned with zvec::MultiQuery
 * Use zvec_multi_query_create() to create and
 * zvec_multi_query_destroy() to destroy
 */
typedef struct zvec_multi_query_t zvec_multi_query_t;

/**
 * @brief Sub-query structure for multi-query (opaque pointer)
 * Aligned with zvec::SubQuery
 * Use zvec_sub_query_create() to create and
 * zvec_sub_query_destroy() to destroy
 */
typedef struct zvec_sub_query_t zvec_sub_query_t;


// =============================================================================
// Query Parameters Management Functions
// =============================================================================

// -----------------------------------------------------------------------------
// zvec_hnsw_query_params_t (HNSW Query Parameters)
// -----------------------------------------------------------------------------

/**
 * @brief Create HNSW query parameters
 * @param ef Exploration factor during search (default: 300)
 * @param radius Search radius (default: 0.0)
 * @param is_linear Whether linear search (default: false)
 * @param is_using_refiner Whether using refiner (default: false)
 * @return zvec_hnsw_query_params_t* Pointer to the newly created HNSW query
 * parameters
 */
ZVEC_EXPORT zvec_hnsw_query_params_t *ZVEC_CALL zvec_query_params_hnsw_create(
    int ef, float radius, bool is_linear, bool is_using_refiner);

/**
 * @brief Destroy HNSW query parameters
 * @param params HNSW query parameters pointer
 */
ZVEC_EXPORT void ZVEC_CALL
zvec_query_params_hnsw_destroy(zvec_hnsw_query_params_t *params);

/**
 * @brief Set exploration factor
 * @param params HNSW query parameters pointer
 * @param ef Exploration factor
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_query_params_hnsw_set_ef(zvec_hnsw_query_params_t *params, int ef);

/**
 * @brief Get exploration factor
 * @param params HNSW query parameters pointer
 * @return int Exploration factor
 */
ZVEC_EXPORT int ZVEC_CALL
zvec_query_params_hnsw_get_ef(const zvec_hnsw_query_params_t *params);

/**
 * @brief Set search radius (common parameter from QueryParams base)
 * @param params HNSW query parameters pointer
 * @param radius Search radius
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_query_params_hnsw_set_radius(
    zvec_hnsw_query_params_t *params, float radius);

/**
 * @brief Get search radius (common parameter from QueryParams base)
 * @param params HNSW query parameters pointer
 * @return float Search radius
 */
ZVEC_EXPORT float ZVEC_CALL
zvec_query_params_hnsw_get_radius(const zvec_hnsw_query_params_t *params);

/**
 * @brief Set linear search mode (common parameter from QueryParams base)
 * @param params HNSW query parameters pointer
 * @param is_linear Whether linear search
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_query_params_hnsw_set_is_linear(
    zvec_hnsw_query_params_t *params, bool is_linear);

/**
 * @brief Get linear search mode (common parameter from QueryParams base)
 * @param params HNSW query parameters pointer
 * @return bool Whether linear search
 */
ZVEC_EXPORT bool ZVEC_CALL
zvec_query_params_hnsw_get_is_linear(const zvec_hnsw_query_params_t *params);

/**
 * @brief Set whether to use refiner (common parameter from QueryParams base)
 * @param params HNSW query parameters pointer
 * @param is_using_refiner Whether to use refiner
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_query_params_hnsw_set_is_using_refiner(zvec_hnsw_query_params_t *params,
                                            bool is_using_refiner);

/**
 * @brief Get whether to use refiner (common parameter from QueryParams base)
 * @param params HNSW query parameters pointer
 * @return bool Whether to use refiner
 */
ZVEC_EXPORT bool ZVEC_CALL zvec_query_params_hnsw_get_is_using_refiner(
    const zvec_hnsw_query_params_t *params);

// -----------------------------------------------------------------------------
// zvec_ivf_query_params_t (IVF Query Parameters)
// -----------------------------------------------------------------------------

/**
 * @brief Create IVF query parameters
 * @param nprobe Number of clusters to probe (default: 10)
 * @param is_using_refiner Whether using refiner (default: false)
 * @param scale_factor Scale factor (default: 10.0)
 * @return zvec_ivf_query_params_t* Pointer to the newly created IVF query
 * parameters
 */
ZVEC_EXPORT zvec_ivf_query_params_t *ZVEC_CALL zvec_query_params_ivf_create(
    int nprobe, bool is_using_refiner, float scale_factor);

/**
 * @brief Destroy IVF query parameters
 * @param params IVF query parameters pointer
 */
ZVEC_EXPORT void ZVEC_CALL
zvec_query_params_ivf_destroy(zvec_ivf_query_params_t *params);

/**
 * @brief Set number of probe clusters
 * @param params IVF query parameters pointer
 * @param nprobe Number of probe clusters
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_query_params_ivf_set_nprobe(zvec_ivf_query_params_t *params, int nprobe);

/**
 * @brief Get number of probe clusters
 * @param params IVF query parameters pointer
 * @return int Number of probe clusters
 */
ZVEC_EXPORT int ZVEC_CALL
zvec_query_params_ivf_get_nprobe(const zvec_ivf_query_params_t *params);

/**
 * @brief Set scale factor
 * @param params IVF query parameters pointer
 * @param scale_factor Scale factor
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_query_params_ivf_set_scale_factor(
    zvec_ivf_query_params_t *params, float scale_factor);

/**
 * @brief Get scale factor
 * @param params IVF query parameters pointer
 * @return float Scale factor
 */
ZVEC_EXPORT float ZVEC_CALL
zvec_query_params_ivf_get_scale_factor(const zvec_ivf_query_params_t *params);

/**
 * @brief Set search radius (common parameter from QueryParams base)
 * @param params IVF query parameters pointer
 * @param radius Search radius
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_query_params_ivf_set_radius(zvec_ivf_query_params_t *params, float radius);

/**
 * @brief Get search radius (common parameter from QueryParams base)
 * @param params IVF query parameters pointer
 * @return float Search radius
 */
ZVEC_EXPORT float ZVEC_CALL
zvec_query_params_ivf_get_radius(const zvec_ivf_query_params_t *params);

/**
 * @brief Set linear search mode (common parameter from QueryParams base)
 * @param params IVF query parameters pointer
 * @param is_linear Whether linear search
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_query_params_ivf_set_is_linear(
    zvec_ivf_query_params_t *params, bool is_linear);

/**
 * @brief Get linear search mode (common parameter from QueryParams base)
 * @param params IVF query parameters pointer
 * @return bool Whether linear search
 */
ZVEC_EXPORT bool ZVEC_CALL
zvec_query_params_ivf_get_is_linear(const zvec_ivf_query_params_t *params);

/**
 * @brief Set whether to use refiner (common parameter from QueryParams base)
 * @param params IVF query parameters pointer
 * @param is_using_refiner Whether to use refiner
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_query_params_ivf_set_is_using_refiner(zvec_ivf_query_params_t *params,
                                           bool is_using_refiner);

/**
 * @brief Get whether to use refiner (common parameter from QueryParams base)
 * @param params IVF query parameters pointer
 * @return bool Whether to use refiner
 */
ZVEC_EXPORT bool ZVEC_CALL zvec_query_params_ivf_get_is_using_refiner(
    const zvec_ivf_query_params_t *params);

// -----------------------------------------------------------------------------
// zvec_ivf_rabitq_query_params_t (IVF RaBitQ Query Parameters)
// -----------------------------------------------------------------------------

/**
 * @brief Create IVF RaBitQ query parameters
 * @param nprobe Number of clusters to probe (default: 10)
 * @param radius Search radius (default: 0.0)
 * @param is_linear Whether linear search (default: false)
 * @param is_using_refiner Whether using refiner (default: false)
 * @return zvec_ivf_rabitq_query_params_t* Pointer to the newly created IVF
 * RaBitQ query parameters
 */
ZVEC_EXPORT zvec_ivf_rabitq_query_params_t *ZVEC_CALL
zvec_query_params_ivf_rabitq_create(int nprobe, float radius, bool is_linear,
                                    bool is_using_refiner);

/**
 * @brief Destroy IVF RaBitQ query parameters
 * @param params IVF RaBitQ query parameters pointer
 */
ZVEC_EXPORT void ZVEC_CALL
zvec_query_params_ivf_rabitq_destroy(zvec_ivf_rabitq_query_params_t *params);

/**
 * @brief Set number of probe clusters
 * @param params IVF RaBitQ query parameters pointer
 * @param nprobe Number of probe clusters
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_query_params_ivf_rabitq_set_nprobe(
    zvec_ivf_rabitq_query_params_t *params, int nprobe);

/**
 * @brief Get number of probe clusters
 * @param params IVF RaBitQ query parameters pointer
 * @return int Number of probe clusters
 */
ZVEC_EXPORT int ZVEC_CALL zvec_query_params_ivf_rabitq_get_nprobe(
    const zvec_ivf_rabitq_query_params_t *params);

/**
 * @brief Set candidate expansion factor used by the refiner
 * @param params IVF RaBitQ query parameters pointer
 * @param scale_factor Candidate expansion factor
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_query_params_ivf_rabitq_set_scale_factor(
    zvec_ivf_rabitq_query_params_t *params, float scale_factor);

/**
 * @brief Get candidate expansion factor used by the refiner
 * @param params IVF RaBitQ query parameters pointer
 * @return float Candidate expansion factor
 */
ZVEC_EXPORT float ZVEC_CALL zvec_query_params_ivf_rabitq_get_scale_factor(
    const zvec_ivf_rabitq_query_params_t *params);

/**
 * @brief Set search radius
 * @param params IVF RaBitQ query parameters pointer
 * @param radius Search radius
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_query_params_ivf_rabitq_set_radius(
    zvec_ivf_rabitq_query_params_t *params, float radius);

/**
 * @brief Get search radius
 * @param params IVF RaBitQ query parameters pointer
 * @return float Search radius
 */
ZVEC_EXPORT float ZVEC_CALL zvec_query_params_ivf_rabitq_get_radius(
    const zvec_ivf_rabitq_query_params_t *params);

/**
 * @brief Set linear search mode
 * @param params IVF RaBitQ query parameters pointer
 * @param is_linear Whether linear search
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_query_params_ivf_rabitq_set_is_linear(
    zvec_ivf_rabitq_query_params_t *params, bool is_linear);

/**
 * @brief Get linear search mode
 * @param params IVF RaBitQ query parameters pointer
 * @return bool Whether linear search
 */
ZVEC_EXPORT bool ZVEC_CALL zvec_query_params_ivf_rabitq_get_is_linear(
    const zvec_ivf_rabitq_query_params_t *params);

/**
 * @brief Set whether to use refiner
 * @param params IVF RaBitQ query parameters pointer
 * @param is_using_refiner Whether to use refiner
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_query_params_ivf_rabitq_set_is_using_refiner(
    zvec_ivf_rabitq_query_params_t *params, bool is_using_refiner);

/**
 * @brief Get whether to use refiner
 * @param params IVF RaBitQ query parameters pointer
 * @return bool Whether to use refiner
 */
ZVEC_EXPORT bool ZVEC_CALL zvec_query_params_ivf_rabitq_get_is_using_refiner(
    const zvec_ivf_rabitq_query_params_t *params);

// -----------------------------------------------------------------------------
// zvec_flat_query_params_t (Flat Query Parameters)
// -----------------------------------------------------------------------------

/**
 * @brief Create Flat query parameters
 * @param is_using_refiner Whether using refiner (default: false)
 * @param scale_factor Scale factor (default: 10.0)
 * @return zvec_flat_query_params_t* Pointer to the newly created Flat query
 * parameters
 */
ZVEC_EXPORT zvec_flat_query_params_t *ZVEC_CALL
zvec_query_params_flat_create(bool is_using_refiner, float scale_factor);

/**
 * @brief Destroy Flat query parameters
 * @param params Flat query parameters pointer
 */
ZVEC_EXPORT void ZVEC_CALL
zvec_query_params_flat_destroy(zvec_flat_query_params_t *params);

/**
 * @brief Set scale factor
 * @param params Flat query parameters pointer
 * @param scale_factor Scale factor
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_query_params_flat_set_scale_factor(
    zvec_flat_query_params_t *params, float scale_factor);

/**
 * @brief Get scale factor
 * @param params Flat query parameters pointer
 * @return float Scale factor
 */
ZVEC_EXPORT float ZVEC_CALL
zvec_query_params_flat_get_scale_factor(const zvec_flat_query_params_t *params);

/**
 * @brief Set search radius (common parameter from QueryParams base)
 * @param params Flat query parameters pointer
 * @param radius Search radius
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_query_params_flat_set_radius(
    zvec_flat_query_params_t *params, float radius);

/**
 * @brief Get search radius (common parameter from QueryParams base)
 * @param params Flat query parameters pointer
 * @return float Search radius
 */
ZVEC_EXPORT float ZVEC_CALL
zvec_query_params_flat_get_radius(const zvec_flat_query_params_t *params);

/**
 * @brief Set linear search mode (common parameter from QueryParams base)
 * @param params Flat query parameters pointer
 * @param is_linear Whether linear search
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_query_params_flat_set_is_linear(
    zvec_flat_query_params_t *params, bool is_linear);

/**
 * @brief Get linear search mode (common parameter from QueryParams base)
 * @param params Flat query parameters pointer
 * @return bool Whether linear search
 */
ZVEC_EXPORT bool ZVEC_CALL
zvec_query_params_flat_get_is_linear(const zvec_flat_query_params_t *params);

/**
 * @brief Set whether to use refiner (common parameter from QueryParams base)
 * @param params Flat query parameters pointer
 * @param is_using_refiner Whether to use refiner
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_query_params_flat_set_is_using_refiner(zvec_flat_query_params_t *params,
                                            bool is_using_refiner);

/**
 * @brief Get whether to use refiner (common parameter from QueryParams base)
 * @param params Flat query parameters pointer
 * @return bool Whether to use refiner
 */
ZVEC_EXPORT bool ZVEC_CALL zvec_query_params_flat_get_is_using_refiner(
    const zvec_flat_query_params_t *params);

// -----------------------------------------------------------------------------
// zvec_fts_query_params_t (FTS Query Parameters)
// -----------------------------------------------------------------------------

/**
 * @brief Create FTS query parameters
 * @param default_operator Default boolean operator for adjacent bare terms:
 *                         "OR" / "AND" (case-insensitive); NULL or "" keeps
 *                         the built-in default
 * @return zvec_fts_query_params_t* Pointer to the newly created FTS query
 * parameters
 */
ZVEC_EXPORT zvec_fts_query_params_t *ZVEC_CALL
zvec_query_params_fts_create(const char *default_operator);

/**
 * @brief Destroy FTS query parameters
 * @param params FTS query parameters pointer
 */
ZVEC_EXPORT void ZVEC_CALL
zvec_query_params_fts_destroy(zvec_fts_query_params_t *params);

/**
 * @brief Set default boolean operator
 * @param params FTS query parameters pointer
 * @param default_operator Default boolean operator
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_query_params_fts_set_default_operator(zvec_fts_query_params_t *params,
                                           const char *default_operator);

/**
 * @brief Get default boolean operator
 * @param params FTS query parameters pointer
 * @return const char* Default boolean operator (owned by params, do not free)
 */
ZVEC_EXPORT const char *ZVEC_CALL zvec_query_params_fts_get_default_operator(
    const zvec_fts_query_params_t *params);

// -----------------------------------------------------------------------------
// zvec_vamana_query_params_t (Vamana Query Parameters)
// -----------------------------------------------------------------------------

/**
 * @brief Create Vamana query parameters
 * @param ef_search Search-time candidate list size (default: 200)
 * @param radius Search radius (default: 0.0)
 * @param is_linear Whether linear search (default: false)
 * @param is_using_refiner Whether using refiner (default: false)
 * @return zvec_vamana_query_params_t* Pointer to the newly created Vamana
 *         query parameters
 */
ZVEC_EXPORT zvec_vamana_query_params_t *ZVEC_CALL
zvec_query_params_vamana_create(int ef_search, float radius, bool is_linear,
                                bool is_using_refiner);

/**
 * @brief Destroy Vamana query parameters
 * @param params Vamana query parameters pointer
 */
ZVEC_EXPORT void ZVEC_CALL
zvec_query_params_vamana_destroy(zvec_vamana_query_params_t *params);

/**
 * @brief Set search-time candidate list size
 * @param params Vamana query parameters pointer
 * @param ef_search Candidate list size
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_query_params_vamana_set_ef_search(
    zvec_vamana_query_params_t *params, int ef_search);

/**
 * @brief Get search-time candidate list size
 * @param params Vamana query parameters pointer
 * @return int Candidate list size
 */
ZVEC_EXPORT int ZVEC_CALL zvec_query_params_vamana_get_ef_search(
    const zvec_vamana_query_params_t *params);

/**
 * @brief Set search radius
 * @param params Vamana query parameters pointer
 * @param radius Search radius
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_query_params_vamana_set_radius(
    zvec_vamana_query_params_t *params, float radius);

/**
 * @brief Get search radius
 * @param params Vamana query parameters pointer
 * @return float Search radius
 */
ZVEC_EXPORT float ZVEC_CALL
zvec_query_params_vamana_get_radius(const zvec_vamana_query_params_t *params);

/**
 * @brief Set linear search mode
 * @param params Vamana query parameters pointer
 * @param is_linear Whether linear search
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_query_params_vamana_set_is_linear(
    zvec_vamana_query_params_t *params, bool is_linear);

/**
 * @brief Get linear search mode
 * @param params Vamana query parameters pointer
 * @return bool Whether linear search
 */
ZVEC_EXPORT bool ZVEC_CALL zvec_query_params_vamana_get_is_linear(
    const zvec_vamana_query_params_t *params);

/**
 * @brief Set whether to use refiner
 * @param params Vamana query parameters pointer
 * @param is_using_refiner Whether to use refiner
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_query_params_vamana_set_is_using_refiner(
    zvec_vamana_query_params_t *params, bool is_using_refiner);

/**
 * @brief Get whether to use refiner
 * @param params Vamana query parameters pointer
 * @return bool Whether to use refiner
 */
ZVEC_EXPORT bool ZVEC_CALL zvec_query_params_vamana_get_is_using_refiner(
    const zvec_vamana_query_params_t *params);

// -----------------------------------------------------------------------------
// zvec_diskann_query_params_t (DiskANN Query Parameters)
// -----------------------------------------------------------------------------

/**
 * @brief Create DiskANN query parameters
 * @param list_size Search frontier size (default: 300)
 * @return zvec_diskann_query_params_t* Pointer to the newly created DiskANN
 * query parameters
 */
ZVEC_EXPORT zvec_diskann_query_params_t *ZVEC_CALL
zvec_query_params_diskann_create(int list_size);

/**
 * @brief Destroy DiskANN query parameters
 * @param params DiskANN query parameters pointer
 */
ZVEC_EXPORT void ZVEC_CALL
zvec_query_params_diskann_destroy(zvec_diskann_query_params_t *params);

/**
 * @brief Set search frontier size
 * @param params DiskANN query parameters pointer
 * @param list_size Search frontier size
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_query_params_diskann_set_list_size(
    zvec_diskann_query_params_t *params, int list_size);

/**
 * @brief Get search frontier size
 * @param params DiskANN query parameters pointer
 * @return int Search frontier size
 */
ZVEC_EXPORT int ZVEC_CALL zvec_query_params_diskann_get_list_size(
    const zvec_diskann_query_params_t *params);

/**
 * @brief Set search radius (common parameter from QueryParams base)
 * @param params DiskANN query parameters pointer
 * @param radius Search radius
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_query_params_diskann_set_radius(
    zvec_diskann_query_params_t *params, float radius);

/**
 * @brief Get search radius (common parameter from QueryParams base)
 * @param params DiskANN query parameters pointer
 * @return float Search radius
 */
ZVEC_EXPORT float ZVEC_CALL
zvec_query_params_diskann_get_radius(const zvec_diskann_query_params_t *params);

/**
 * @brief Set linear search mode (common parameter from QueryParams base)
 * @param params DiskANN query parameters pointer
 * @param is_linear Whether linear search
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_query_params_diskann_set_is_linear(
    zvec_diskann_query_params_t *params, bool is_linear);

/**
 * @brief Get linear search mode (common parameter from QueryParams base)
 * @param params DiskANN query parameters pointer
 * @return bool Whether linear search
 */
ZVEC_EXPORT bool ZVEC_CALL zvec_query_params_diskann_get_is_linear(
    const zvec_diskann_query_params_t *params);

/**
 * @brief Set whether to use refiner (common parameter from QueryParams base)
 * @param params DiskANN query parameters pointer
 * @param is_using_refiner Whether to use refiner
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_query_params_diskann_set_is_using_refiner(
    zvec_diskann_query_params_t *params, bool is_using_refiner);

/**
 * @brief Get whether to use refiner (common parameter from QueryParams base)
 * @param params DiskANN query parameters pointer
 * @return bool Whether to use refiner
 */
ZVEC_EXPORT bool ZVEC_CALL zvec_query_params_diskann_get_is_using_refiner(
    const zvec_diskann_query_params_t *params);

// -----------------------------------------------------------------------------
// zvec_vector_query_t (Vector Query)
// -----------------------------------------------------------------------------

/**
 * @brief Create vector query
 * @return zvec_vector_query_t* Pointer to the newly created vector query
 */
ZVEC_EXPORT zvec_vector_query_t *ZVEC_CALL zvec_vector_query_create(void);

/**
 * @brief Destroy vector query
 * @param query Vector query pointer
 */
ZVEC_EXPORT void ZVEC_CALL
zvec_vector_query_destroy(zvec_vector_query_t *query);

/**
 * @brief Set topk (number of results to return)
 * @param query Vector query pointer
 * @param topk Number of results
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_vector_query_set_topk(zvec_vector_query_t *query, int topk);

/**
 * @brief Get topk
 * @param query Vector query pointer
 * @return int Number of results
 */
ZVEC_EXPORT int ZVEC_CALL
zvec_vector_query_get_topk(const zvec_vector_query_t *query);

/**
 * @brief Set field name
 * @param query Vector query pointer
 * @param field_name Field name
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_vector_query_set_field_name(
    zvec_vector_query_t *query, const char *field_name);

/**
 * @brief Get field name
 * @param query Vector query pointer
 * @return const char* Field name (owned by query, do not free)
 */
ZVEC_EXPORT const char *ZVEC_CALL
zvec_vector_query_get_field_name(const zvec_vector_query_t *query);

/**
 * @brief Set query vector data
 * @param query Vector query pointer
 * @param data Vector data pointer
 * @param size Data size in bytes
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_vector_query_set_query_vector(
    zvec_vector_query_t *query, const void *data, size_t size);

/**
 * @brief Set sparse vector indices and values
 *
 * Both arrays are copied, so `indices` and `values` may be released as soon as
 * this call returns. Only ZVEC_DATA_TYPE_SPARSE_VECTOR_FP32 fields are
 * supported. Passing `count == 0` clears a previously set sparse vector.
 *
 * @param query Vector query pointer
 * @param indices Array of uint32_t indices
 * @param values Array of float values
 * @param count Number of sparse vector entries
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_vector_query_set_sparse_vector(
    zvec_vector_query_t *query, const uint32_t *indices, const float *values,
    size_t count);

/**
 * @brief Set filter expression
 * @param query Vector query pointer
 * @param filter Filter expression string
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_vector_query_set_filter(zvec_vector_query_t *query, const char *filter);

/**
 * @brief Get filter expression
 * @param query Vector query pointer
 * @return const char* Filter expression (owned by query, do not free)
 */
ZVEC_EXPORT const char *ZVEC_CALL
zvec_vector_query_get_filter(const zvec_vector_query_t *query);

/**
 * @brief Set whether to include vector data in results
 * @param query Vector query pointer
 * @param include Whether to include vector
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_vector_query_set_include_vector(zvec_vector_query_t *query, bool include);

/**
 * @brief Get whether to include vector data in results
 * @param query Vector query pointer
 * @return bool Whether to include vector
 */
ZVEC_EXPORT bool ZVEC_CALL
zvec_vector_query_get_include_vector(const zvec_vector_query_t *query);

/**
 * @brief Set whether to include doc ID in results
 * @param query Vector query pointer
 * @param include Whether to include doc ID
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_vector_query_set_include_doc_id(zvec_vector_query_t *query, bool include);

/**
 * @brief Get whether to include doc ID in results
 * @param query Vector query pointer
 * @return bool Whether to include doc ID
 */
ZVEC_EXPORT bool ZVEC_CALL
zvec_vector_query_get_include_doc_id(const zvec_vector_query_t *query);

/**
 * @brief Set output fields
 * @param query Vector query pointer
 * @param fields Array of field names
 * @param count Number of fields
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_vector_query_set_output_fields(
    zvec_vector_query_t *query, const char **fields, size_t count);

/**
 * @brief Get output fields
 * @param query Vector query pointer
 * @param[out] fields Output array of field names (allocated by library)
 * @param[out] count Number of fields
 * @return zvec_error_code_t Error code
 *
 * @note The returned array is allocated by the library and should be freed
 *       using zvec_free() when no longer needed. The individual string pointers
 *       are owned by the query and must NOT be freed.
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_vector_query_get_output_fields(
    const zvec_vector_query_t *query, const char ***fields, size_t *count);

/**
 * @brief Set query parameters (takes ownership)
 * @param query Vector query pointer
 * @param params Query parameters pointer (type-specific:
 * zvec_hnsw_query_params_t*, etc.)
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_vector_query_set_query_params(zvec_vector_query_t *query, void *params);

/**
 * @brief Set HNSW query parameters (takes ownership)
 * @param query Vector query pointer
 * @param hnsw_params HNSW query parameters pointer
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_vector_query_set_hnsw_params(
    zvec_vector_query_t *query, zvec_hnsw_query_params_t *hnsw_params);

/**
 * @brief Set IVF query parameters (takes ownership)
 * @param query Vector query pointer
 * @param ivf_params IVF query parameters pointer
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_vector_query_set_ivf_params(
    zvec_vector_query_t *query, zvec_ivf_query_params_t *ivf_params);

/**
 * @brief Set IVF RaBitQ query parameters (takes ownership)
 * @param query Vector query pointer
 * @param ivf_rabitq_params IVF RaBitQ query parameters pointer
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_vector_query_set_ivf_rabitq_params(
    zvec_vector_query_t *query,
    zvec_ivf_rabitq_query_params_t *ivf_rabitq_params);

/**
 * @brief Set Flat query parameters (takes ownership)
 * @param query Vector query pointer
 * @param flat_params Flat query parameters pointer
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_vector_query_set_flat_params(
    zvec_vector_query_t *query, zvec_flat_query_params_t *flat_params);

/**
 * @brief Set FTS query parameters (takes ownership)
 * @param query Vector query pointer
 * @param fts_params FTS query parameters pointer
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_vector_query_set_fts_params(
    zvec_vector_query_t *query, zvec_fts_query_params_t *fts_params);

/**
 * @brief Set Vamana query parameters for vector query
 * @param query Vector query pointer
 * @param vamana_params Vamana query parameters pointer
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_vector_query_set_vamana_params(
    zvec_vector_query_t *query, zvec_vamana_query_params_t *vamana_params);

/**
 * @brief Set DiskANN query parameters (takes ownership)
 * @param query Vector query pointer
 * @param diskann_params DiskANN query parameters pointer
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_vector_query_set_diskann_params(
    zvec_vector_query_t *query, zvec_diskann_query_params_t *diskann_params);

// -----------------------------------------------------------------------------
// zvec_fts_t (FTS query payload)
// -----------------------------------------------------------------------------

/**
 * @brief Create FTS query payload
 * @return zvec_fts_t* Pointer to the newly created FTS query payload
 */
ZVEC_EXPORT zvec_fts_t *ZVEC_CALL zvec_fts_create(void);

/**
 * @brief Destroy FTS query payload
 * @param fts FTS query payload pointer
 */
ZVEC_EXPORT void ZVEC_CALL zvec_fts_destroy(zvec_fts_t *fts);

/**
 * @brief Set FTS boolean / advanced query expression
 * @param fts FTS query payload pointer
 * @param query_string Query expression (NULL is treated as empty string)
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_fts_set_query_string(zvec_fts_t *fts, const char *query_string);

/**
 * @brief Set FTS natural-language match string
 * @param fts FTS query payload pointer
 * @param match_string Match string (NULL is treated as empty string)
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_fts_set_match_string(zvec_fts_t *fts, const char *match_string);

/**
 * @brief Get FTS query expression
 * @param fts FTS query payload pointer
 * @return const char* Query expression (owned by fts, do not free)
 */
ZVEC_EXPORT const char *ZVEC_CALL
zvec_fts_get_query_string(const zvec_fts_t *fts);

/**
 * @brief Get FTS match string
 * @param fts FTS query payload pointer
 * @return const char* Match string (owned by fts, do not free)
 */
ZVEC_EXPORT const char *ZVEC_CALL
zvec_fts_get_match_string(const zvec_fts_t *fts);

/**
 * @brief Set FTS payload on a vector query (payload is copied)
 * @param query Vector query pointer
 * @param fts FTS query payload pointer (NULL clears the payload)
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_vector_query_set_fts(zvec_vector_query_t *query, const zvec_fts_t *fts);

/**
 * @brief Get FTS payload attached to a vector query
 * @param query Vector query pointer
 * @return const zvec_fts_t* FTS payload (owned by query, do not free), or
 *         NULL if no payload is attached
 */
ZVEC_EXPORT const zvec_fts_t *ZVEC_CALL
zvec_vector_query_get_fts(const zvec_vector_query_t *query);

// -----------------------------------------------------------------------------
// zvec_group_by_vector_query_t (Group By Vector Query)
// -----------------------------------------------------------------------------

/**
 * @brief Create group by vector query
 * Defaults to at most 2 groups and 3 documents per group.
 * @return zvec_group_by_vector_query_t* Pointer to the newly created group by
 * vector query
 */
ZVEC_EXPORT zvec_group_by_vector_query_t *ZVEC_CALL
zvec_group_by_vector_query_create(void);

/**
 * @brief Destroy group by vector query
 * @param query Group by vector query pointer
 */
ZVEC_EXPORT void ZVEC_CALL
zvec_group_by_vector_query_destroy(zvec_group_by_vector_query_t *query);

/**
 * @brief Set field name
 * @param query Group by vector query pointer
 * @param field_name Field name
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_group_by_vector_query_set_field_name(zvec_group_by_vector_query_t *query,
                                          const char *field_name);

/**
 * @brief Get field name
 * @param query Group by vector query pointer
 * @return const char* Field name (owned by query, do not free)
 */
ZVEC_EXPORT const char *ZVEC_CALL zvec_group_by_vector_query_get_field_name(
    const zvec_group_by_vector_query_t *query);

/**
 * @brief Set group by field name
 * @param query Group by vector query pointer
 * @param field_name Group by field name
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_group_by_vector_query_set_group_by_field_name(
    zvec_group_by_vector_query_t *query, const char *field_name);

/**
 * @brief Get group by field name
 * @param query Group by vector query pointer
 * @return const char* Group by field name (owned by query, do not free)
 */
ZVEC_EXPORT const char *ZVEC_CALL
zvec_group_by_vector_query_get_group_by_field_name(
    const zvec_group_by_vector_query_t *query);

/**
 * @brief Set group count
 * @param query Group by vector query pointer
 * @param count Number of groups
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_group_by_vector_query_set_group_count(zvec_group_by_vector_query_t *query,
                                           uint32_t count);

/**
 * @brief Get group count
 * @param query Group by vector query pointer
 * @return uint32_t Number of groups
 */
ZVEC_EXPORT uint32_t ZVEC_CALL zvec_group_by_vector_query_get_group_count(
    const zvec_group_by_vector_query_t *query);

/**
 * @brief Set the maximum number of results per group
 * @param query Group by vector query pointer
 * @param topk_per_group Number of results per group
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_group_by_vector_query_set_topk_per_group(
    zvec_group_by_vector_query_t *query, uint32_t topk_per_group);

/**
 * @brief Get the maximum number of results per group
 * @param query Group by vector query pointer
 * @return uint32_t Number of results per group
 */
ZVEC_EXPORT uint32_t ZVEC_CALL zvec_group_by_vector_query_get_topk_per_group(
    const zvec_group_by_vector_query_t *query);

/**
 * @brief Set query vector data
 * @param query Group by vector query pointer
 * @param data Vector data pointer
 * @param size Data size in bytes
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_group_by_vector_query_set_query_vector(zvec_group_by_vector_query_t *query,
                                            const void *data, size_t size);

/**
 * @brief Set sparse vector indices and values
 *
 * Both arrays are copied, so `indices` and `values` may be released as soon as
 * this call returns. Only ZVEC_DATA_TYPE_SPARSE_VECTOR_FP32 fields are
 * supported. Passing `count == 0` clears a previously set sparse vector.
 *
 * @param query Group by vector query pointer
 * @param indices Array of uint32_t indices
 * @param values Array of float values
 * @param count Number of sparse vector entries
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_group_by_vector_query_set_sparse_vector(
    zvec_group_by_vector_query_t *query, const uint32_t *indices,
    const float *values, size_t count);

/**
 * @brief Set filter expression
 * @param query Group by vector query pointer
 * @param filter Filter expression string
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_group_by_vector_query_set_filter(
    zvec_group_by_vector_query_t *query, const char *filter);

/**
 * @brief Get filter expression
 * @param query Group by vector query pointer
 * @return const char* Filter expression (owned by query, do not free)
 */
ZVEC_EXPORT const char *ZVEC_CALL zvec_group_by_vector_query_get_filter(
    const zvec_group_by_vector_query_t *query);

/**
 * @brief Set whether to include vector data in results
 * @param query Group by vector query pointer
 * @param include Whether to include vectors
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_group_by_vector_query_set_include_vector(
    zvec_group_by_vector_query_t *query, bool include);

/**
 * @brief Get whether to include vector data in results
 * @param query Group by vector query pointer
 * @return bool Whether to include vectors
 */
ZVEC_EXPORT bool ZVEC_CALL zvec_group_by_vector_query_get_include_vector(
    const zvec_group_by_vector_query_t *query);

/**
 * @brief Set output fields
 * @param query Group by vector query pointer
 * @param fields Array of field names
 * @param count Number of fields
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_group_by_vector_query_set_output_fields(
    zvec_group_by_vector_query_t *query, const char **fields, size_t count);

/**
 * @brief Get output fields
 * @param query Group by vector query pointer
 * @param[out] fields Output array of field names (allocated by library)
 * @param[out] count Number of fields
 * @return zvec_error_code_t Error code
 *
 * @note The returned array is allocated by the library and should be freed
 *       using zvec_free() when no longer needed. The individual string pointers
 *       are owned by the query and must NOT be freed.
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_group_by_vector_query_get_output_fields(
    zvec_group_by_vector_query_t *query, const char ***fields, size_t *count);

/**
 * @brief Set query parameters (takes ownership)
 * @param query Group by vector query pointer
 * @param params Query parameters pointer
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_group_by_vector_query_set_query_params(zvec_group_by_vector_query_t *query,
                                            void *params);

/**
 * @brief Set HNSW query parameters (takes ownership)
 * @param query Group by vector query pointer
 * @param hnsw_params HNSW query parameters pointer
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_group_by_vector_query_set_hnsw_params(
    zvec_group_by_vector_query_t *query, zvec_hnsw_query_params_t *hnsw_params);

/**
 * @brief Set IVF query parameters (takes ownership)
 * @param query Group by vector query pointer
 * @param ivf_params IVF query parameters pointer
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_group_by_vector_query_set_ivf_params(zvec_group_by_vector_query_t *query,
                                          zvec_ivf_query_params_t *ivf_params);

/**
 * @brief Set IVF RaBitQ query parameters (takes ownership)
 * @param query Group by vector query pointer
 * @param ivf_rabitq_params IVF RaBitQ query parameters pointer
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_group_by_vector_query_set_ivf_rabitq_params(
    zvec_group_by_vector_query_t *query,
    zvec_ivf_rabitq_query_params_t *ivf_rabitq_params);

/**
 * @brief Set Flat query parameters (takes ownership)
 * @param query Group by vector query pointer
 * @param flat_params Flat query parameters pointer
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_group_by_vector_query_set_flat_params(
    zvec_group_by_vector_query_t *query, zvec_flat_query_params_t *flat_params);

/**
 * @brief Set Vamana query parameters (takes ownership)
 * @param query Group by vector query pointer
 * @param vamana_params Vamana query parameters pointer
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_group_by_vector_query_set_vamana_params(
    zvec_group_by_vector_query_t *query,
    zvec_vamana_query_params_t *vamana_params);

/**
 * @brief Set DiskANN query parameters (takes ownership)
 * @param query Group by vector query pointer
 * @param diskann_params DiskANN query parameters pointer
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_group_by_vector_query_set_diskann_params(
    zvec_group_by_vector_query_t *query,
    zvec_diskann_query_params_t *diskann_params);

// -----------------------------------------------------------------------------
// Rerank Strategy (set on MultiQuery)
// -----------------------------------------------------------------------------

/**
 * @brief Set RRF rerank strategy on a multi-query.
 * @param query Multi-query pointer
 * @param rank_constant RRF rank constant (default: 60)
 * @return Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_multi_query_set_rerank_rrf(zvec_multi_query_t *query, int rank_constant);

/**
 * @brief Set Weighted rerank strategy on a multi-query.
 * @param query Multi-query pointer
 * @param weights Array of per-sub-query weights
 * @param weight_count Number of weights
 * @return Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_multi_query_set_rerank_weighted(
    zvec_multi_query_t *query, const double *weights, size_t weight_count);

// -----------------------------------------------------------------------------
// zvec_multi_query_t (Multi Query)
// -----------------------------------------------------------------------------

/**
 * @brief Create multi-query query
 * @return zvec_multi_query_t* Pointer to the newly created multi query
 */
ZVEC_EXPORT zvec_multi_query_t *ZVEC_CALL zvec_multi_query_create(void);

/**
 * @brief Destroy multi-query query
 * @param query Multi query pointer
 */
ZVEC_EXPORT void ZVEC_CALL zvec_multi_query_destroy(zvec_multi_query_t *query);

/**
 * @brief Add a sub-query to the multi-query query
 * @param query Multi query pointer
 * @param sub_query Sub-query to add (copied, caller retains ownership)
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_multi_query_add_sub_query(
    zvec_multi_query_t *query, const zvec_sub_query_t *sub_query);

/**
 * @brief Get number of sub-queries
 * @param query Multi query pointer
 * @return size_t Number of sub-queries
 */
ZVEC_EXPORT size_t ZVEC_CALL
zvec_multi_query_get_sub_query_count(const zvec_multi_query_t *query);

/**
 * @brief Set topk
 * @param query Multi-vector query pointer
 * @param topk Number of results
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_multi_query_set_topk(zvec_multi_query_t *query, int topk);

/**
 * @brief Get topk
 * @param query Multi-vector query pointer
 * @return int Number of results
 */
ZVEC_EXPORT int ZVEC_CALL
zvec_multi_query_get_topk(const zvec_multi_query_t *query);

/**
 * @brief Set filter expression
 * @param query Multi-vector query pointer
 * @param filter Filter expression string
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_multi_query_set_filter(zvec_multi_query_t *query, const char *filter);

/**
 * @brief Get filter expression
 * @param query Multi-vector query pointer
 * @return const char* Filter expression (owned by query, do not free)
 */
ZVEC_EXPORT const char *ZVEC_CALL
zvec_multi_query_get_filter(const zvec_multi_query_t *query);

/**
 * @brief Set whether to include vector data in results
 * @param query Multi-vector query pointer
 * @param include Whether to include vectors
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_multi_query_set_include_vector(zvec_multi_query_t *query, bool include);

/**
 * @brief Get whether to include vector data in results
 * @param query Multi-vector query pointer
 * @return bool Whether to include vectors
 */
ZVEC_EXPORT bool ZVEC_CALL
zvec_multi_query_get_include_vector(const zvec_multi_query_t *query);

/**
 * @brief Set output fields
 * @param query Multi-vector query pointer
 * @param fields Array of field names
 * @param count Number of fields
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_multi_query_set_output_fields(
    zvec_multi_query_t *query, const char **fields, size_t count);

/**
 * @brief Get output fields
 * @param query Multi-vector query pointer
 * @param[out] fields Output array of field names (allocated by library)
 * @param[out] count Number of fields
 * @return zvec_error_code_t Error code
 *
 * @note The returned array is allocated by the library and should be freed
 *       using zvec_free() when no longer needed. The individual string pointers
 *       are owned by the query and must NOT be freed.
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_multi_query_get_output_fields(
    zvec_multi_query_t *query, const char ***fields, size_t *count);

// -----------------------------------------------------------------------------
// zvec_sub_query_t (Sub-Query for Multi Query)
// -----------------------------------------------------------------------------

/**
 * @brief Create sub-query
 * @return zvec_sub_query_t* Pointer to the newly created
 * sub-query
 */
ZVEC_EXPORT zvec_sub_query_t *ZVEC_CALL zvec_sub_query_create(void);

/**
 * @brief Destroy sub-query
 * @param query Sub-query pointer
 */
ZVEC_EXPORT void ZVEC_CALL zvec_sub_query_destroy(zvec_sub_query_t *query);

/**
 * @brief Set number of candidates to retrieve per field
 * @param query Sub-query pointer
 * @param num_candidates Number of candidates
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_sub_query_set_num_candidates(zvec_sub_query_t *query, int num_candidates);

/**
 * @brief Get number of candidates
 * @param query Sub-query pointer
 * @return int Number of candidates
 */
ZVEC_EXPORT int ZVEC_CALL
zvec_sub_query_get_num_candidates(const zvec_sub_query_t *query);

/**
 * @brief Set field name
 * @param query Sub-query pointer
 * @param field_name Field name
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_sub_query_set_field_name(zvec_sub_query_t *query, const char *field_name);

/**
 * @brief Get field name
 * @param query Sub-query pointer
 * @return const char* Field name (owned by query, do not free)
 */
ZVEC_EXPORT const char *ZVEC_CALL
zvec_sub_query_get_field_name(const zvec_sub_query_t *query);

/**
 * @brief Set query vector data
 * @param query Sub-query pointer
 * @param data Vector data pointer
 * @param size Data size in bytes
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_sub_query_set_query_vector(
    zvec_sub_query_t *query, const void *data, size_t size);

/**
 * @brief Set sparse vector indices and values
 * @param query Sub-query pointer
 * @param indices Array of uint32_t indices
 * @param values Array of float values
 * @param count Number of sparse vector entries
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_sub_query_set_sparse_vector(
    zvec_sub_query_t *query, const uint32_t *indices, const float *values,
    size_t count);

/**
 * @brief Set sparse vector indices
 * @param query Sub-query pointer
 * @param indices Array of uint32_t indices
 * @param count Number of indices
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_sub_query_set_sparse_indices(
    zvec_sub_query_t *query, const uint32_t *indices, size_t count);

/**
 * @brief Set sparse vector values
 * @param query Sub-query pointer
 * @param values Array of float values
 * @param count Number of values
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_sub_query_set_sparse_values(
    zvec_sub_query_t *query, const float *values, size_t count);

/**
 * @brief Set HNSW query parameters (takes ownership)
 * @param query Sub-query pointer
 * @param hnsw_params HNSW query parameters pointer
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_sub_query_set_hnsw_params(
    zvec_sub_query_t *query, zvec_hnsw_query_params_t *hnsw_params);

/**
 * @brief Set IVF query parameters (takes ownership)
 * @param query Sub-query pointer
 * @param ivf_params IVF query parameters pointer
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_sub_query_set_ivf_params(
    zvec_sub_query_t *query, zvec_ivf_query_params_t *ivf_params);

/**
 * @brief Set IVF RaBitQ query parameters (takes ownership)
 * @param query Sub-query pointer
 * @param ivf_rabitq_params IVF RaBitQ query parameters pointer
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_sub_query_set_ivf_rabitq_params(
    zvec_sub_query_t *query, zvec_ivf_rabitq_query_params_t *ivf_rabitq_params);

/**
 * @brief Set Flat query parameters (takes ownership)
 * @param query Sub-query pointer
 * @param flat_params Flat query parameters pointer
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_sub_query_set_flat_params(
    zvec_sub_query_t *query, zvec_flat_query_params_t *flat_params);

/**
 * @brief Set Vamana query parameters (takes ownership)
 * @param query Sub-query pointer
 * @param vamana_params Vamana query parameters pointer
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_sub_query_set_vamana_params(
    zvec_sub_query_t *query, zvec_vamana_query_params_t *vamana_params);

/**
 * @brief Set FTS query parameters on a sub-query (takes ownership)
 * @param query Sub-query pointer
 * @param fts_params FTS query parameters pointer
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_sub_query_set_fts_params(
    zvec_sub_query_t *query, zvec_fts_query_params_t *fts_params);

/**
 * @brief Set FTS clause on a sub-query (copies the FTS clause)
 * @param query Sub-query pointer
 * @param fts FTS clause pointer, or NULL to clear
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_sub_query_set_fts(zvec_sub_query_t *query, const zvec_fts_t *fts);

/**
 * @brief Set DiskANN query parameters (takes ownership)
 * @param query Sub-query pointer
 * @param diskann_params DiskANN query parameters pointer
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_sub_query_set_diskann_params(
    zvec_sub_query_t *query, zvec_diskann_query_params_t *diskann_params);

// =============================================================================
// Collection Options and Statistics (Opaque Pointer Pattern)
// =============================================================================

/**
 * @brief Collection options (opaque pointer)
 * Use zvec_collection_options_create() to create and
 * zvec_collection_options_destroy() to destroy
 */
typedef struct zvec_collection_options_t zvec_collection_options_t;

/**
 * @brief Collection statistics (opaque pointer)
 * Use zvec_collection_stats_get functions to access fields
 */
typedef struct zvec_collection_stats_t zvec_collection_stats_t;

// =============================================================================
// Collection Options Management Functions
// =============================================================================

/**
 * @brief Create collection options
 * @return zvec_collection_options_t* Pointer to the newly created collection
 * options
 */
ZVEC_EXPORT zvec_collection_options_t *ZVEC_CALL
zvec_collection_options_create(void);

/**
 * @brief Destroy collection options
 * @param options Collection options pointer
 */
ZVEC_EXPORT void ZVEC_CALL
zvec_collection_options_destroy(zvec_collection_options_t *options);

/**
 * @brief Set whether to enable memory mapping
 * @param options Collection options pointer
 * @param enable Whether to enable mmap
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_options_set_enable_mmap(
    zvec_collection_options_t *options, bool enable);

/**
 * @brief Get whether to enable memory mapping
 * @param options Collection options pointer
 * @return bool Whether mmap is enabled
 */
ZVEC_EXPORT bool ZVEC_CALL zvec_collection_options_get_enable_mmap(
    const zvec_collection_options_t *options);

/**
 * @brief Set maximum buffer size
 * @param options Collection options pointer
 * @param size Maximum buffer size in bytes
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_collection_options_set_max_buffer_size(zvec_collection_options_t *options,
                                            size_t size);

/**
 * @brief Get maximum buffer size
 * @param options Collection options pointer
 * @return size_t Maximum buffer size in bytes
 */
ZVEC_EXPORT size_t ZVEC_CALL zvec_collection_options_get_max_buffer_size(
    const zvec_collection_options_t *options);

/** Set the periodic WAL sync interval in milliseconds (default 1000, zero
 * disables it). */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_collection_options_set_wal_sync_interval_ms(
    zvec_collection_options_t *options, uint32_t interval_ms);

/** Get the periodic WAL sync interval in milliseconds. */
ZVEC_EXPORT uint32_t ZVEC_CALL zvec_collection_options_get_wal_sync_interval_ms(
    const zvec_collection_options_t *options);

/**
 * @brief Set whether read-only mode
 * @param options Collection options pointer
 * @param read_only Whether read-only
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_options_set_read_only(
    zvec_collection_options_t *options, bool read_only);

/**
 * @brief Get whether read-only mode
 * @param options Collection options pointer
 * @return bool Whether read-only mode
 */
ZVEC_EXPORT bool ZVEC_CALL
zvec_collection_options_get_read_only(const zvec_collection_options_t *options);

// =============================================================================
// Collection Statistics Management Functions
// =============================================================================

/**
 * @brief Get document count from collection stats
 * @param stats Collection statistics pointer
 * @return uint64_t Document count
 */
ZVEC_EXPORT uint64_t ZVEC_CALL
zvec_collection_stats_get_doc_count(const zvec_collection_stats_t *stats);

/**
 * @brief Get index count from collection stats
 * @param stats Collection statistics pointer
 * @return size_t Number of indexes
 */
ZVEC_EXPORT size_t ZVEC_CALL
zvec_collection_stats_get_index_count(const zvec_collection_stats_t *stats);

/**
 * @brief Get index name at specified index
 * @param stats Collection statistics pointer
 * @param index Index of the index name
 * @return const char* Index name (owned by stats, do not free)
 */
ZVEC_EXPORT const char *ZVEC_CALL zvec_collection_stats_get_index_name(
    const zvec_collection_stats_t *stats, size_t index);

/**
 * @brief Get index completeness at specified index
 * @param stats Collection statistics pointer
 * @param index Index of the completeness value
 * @return float Index completeness
 */
ZVEC_EXPORT float ZVEC_CALL zvec_collection_stats_get_index_completeness(
    const zvec_collection_stats_t *stats, size_t index);

/**
 * @brief Create field schema
 * @param name Field name
 * @param data_type Data type
 * @param nullable Whether nullable
 * @param dimension Vector dimension
 * @return zvec_field_schema_t* Pointer to the newly created field schema
 */
ZVEC_EXPORT zvec_field_schema_t *ZVEC_CALL
zvec_field_schema_create(const char *name, zvec_data_type_t data_type,
                         bool nullable, uint32_t dimension);

/**
 * @brief Destroy field schema
 * @param schema Field schema pointer
 */
ZVEC_EXPORT void ZVEC_CALL
zvec_field_schema_destroy(zvec_field_schema_t *schema);

/**
 * @brief Set field name
 * @param schema Field schema pointer
 * @param name New field name
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_field_schema_set_name(zvec_field_schema_t *schema, const char *name);

/**
 * @brief Get field name
 * @param schema Field schema pointer (must not be NULL)
 * @return const char* Field name (owned by schema, do not free)
 */
ZVEC_EXPORT const char *ZVEC_CALL
zvec_field_schema_get_name(const zvec_field_schema_t *schema);

/**
 * @brief Get field data type
 * @param schema Field schema pointer (must not be NULL)
 * @return zvec_data_type_t Data type
 */
ZVEC_EXPORT zvec_data_type_t ZVEC_CALL
zvec_field_schema_get_data_type(const zvec_field_schema_t *schema);

/**
 * @brief Set field data type
 * @param schema Field schema pointer
 * @param data_type New data type
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_field_schema_set_data_type(
    zvec_field_schema_t *schema, zvec_data_type_t data_type);

/**
 * @brief Get element data type for array fields
 * @param schema Field schema pointer (must not be NULL)
 * @return zvec_data_type_t Element data type, or original type if not array
 */
ZVEC_EXPORT zvec_data_type_t ZVEC_CALL
zvec_field_schema_get_element_data_type(const zvec_field_schema_t *schema);

/**
 * @brief Get element data size for the field
 * @param schema Field schema pointer (must not be NULL)
 * @return size_t Element data size in bytes, or 0 for variable-size types
 */
ZVEC_EXPORT size_t ZVEC_CALL
zvec_field_schema_get_element_data_size(const zvec_field_schema_t *schema);

/**
 * @brief Check if field is a vector field (dense or sparse)
 * @param schema Field schema pointer (must not be NULL)
 * @return bool true if vector field, false otherwise
 */
ZVEC_EXPORT bool ZVEC_CALL
zvec_field_schema_is_vector_field(const zvec_field_schema_t *schema);

/**
 * @brief Check if field is a dense vector field
 * @param schema Field schema pointer (must not be NULL)
 * @return bool true if dense vector field, false otherwise
 */
ZVEC_EXPORT bool ZVEC_CALL
zvec_field_schema_is_dense_vector(const zvec_field_schema_t *schema);

/**
 * @brief Check if field is a sparse vector field
 * @param schema Field schema pointer (must not be NULL)
 * @return bool true if sparse vector field, false otherwise
 */
ZVEC_EXPORT bool ZVEC_CALL
zvec_field_schema_is_sparse_vector(const zvec_field_schema_t *schema);

/**
 * @brief Check if field is nullable
 * @param schema Field schema pointer (must not be NULL)
 * @return bool true if nullable, false otherwise
 */
ZVEC_EXPORT bool ZVEC_CALL
zvec_field_schema_is_nullable(const zvec_field_schema_t *schema);

/**
 * @brief Set field nullable
 * @param schema Field schema pointer
 * @param nullable Whether nullable
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_field_schema_set_nullable(zvec_field_schema_t *schema, bool nullable);

/**
 * @brief Check if field has inverted index (for scalar fields)
 * @param schema Field schema pointer (must not be NULL)
 * @return bool true if has inverted index, false otherwise
 */
ZVEC_EXPORT bool ZVEC_CALL
zvec_field_schema_has_invert_index(const zvec_field_schema_t *schema);

/**
 * @brief Check if field is an array type
 * @param schema Field schema pointer (must not be NULL)
 * @return bool true if array type, false otherwise
 */
ZVEC_EXPORT bool ZVEC_CALL
zvec_field_schema_is_array_type(const zvec_field_schema_t *schema);

/**
 * @brief Get field dimension (for vector fields)
 * @param schema Field schema pointer (must not be NULL)
 * @return uint32_t Dimension value
 */
ZVEC_EXPORT uint32_t ZVEC_CALL
zvec_field_schema_get_dimension(const zvec_field_schema_t *schema);

/**
 * @brief Set field dimension (for vector fields)
 * @param schema Field schema pointer
 * @param dimension Dimension value
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_field_schema_set_dimension(
    zvec_field_schema_t *schema, uint32_t dimension);

/**
 * @brief Check whether the field uses contiguous memory for its raw Flat index
 * @param schema Field schema pointer
 * @return bool Whether contiguous Flat memory is enabled
 */
ZVEC_EXPORT bool ZVEC_CALL
zvec_field_schema_get_flat_contiguous_memory(const zvec_field_schema_t *schema);

/**
 * @brief Configure contiguous memory for the raw Flat index of a dense vector
 * field
 * @param schema Field schema pointer
 * @param enabled Whether to use contiguous Flat memory
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_field_schema_set_flat_contiguous_memory(zvec_field_schema_t *schema,
                                             bool enabled);

/**
 * @brief Get index type of the field
 * @param schema Field schema pointer (must not be NULL)
 * @return zvec_index_type_t Index type, ZVEC_INDEX_TYPE_UNDEFINED if no index
 */
ZVEC_EXPORT zvec_index_type_t ZVEC_CALL
zvec_field_schema_get_index_type(const zvec_field_schema_t *schema);

/**
 * @brief Check if field has index
 * @param schema Field schema pointer (must not be NULL)
 * @return bool true if field has index, false otherwise
 */
ZVEC_EXPORT bool ZVEC_CALL
zvec_field_schema_has_index(const zvec_field_schema_t *schema);

/**
 * @brief Get index params of the field (returns pointer owned by the field
 * schema, do not destroy. Pointer becomes invalid if schema is modified or
 * destroyed)
 * @param schema Field schema pointer (must not be NULL)
 * @return zvec_index_params_t* Index params pointer, NULL if no index
 */
ZVEC_EXPORT const zvec_index_params_t *ZVEC_CALL
zvec_field_schema_get_index_params(const zvec_field_schema_t *schema);

/**
 * @brief Set index parameters for field
 * @param schema Field schema pointer
 * @param index_params Index parameters pointer (deep-copied internally, caller
 *                     retains ownership and must call zvec_index_params_destroy
 *                     after the call)
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_field_schema_set_index_params(
    zvec_field_schema_t *schema, const zvec_index_params_t *index_params);

/**
 * @brief Validate field schema
 * @param schema Field schema pointer
 * @param[out] error_msg Error message (needs to be freed by calling
 * zvec_free_string)
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_field_schema_validate(
    const zvec_field_schema_t *schema, zvec_string_t **error_msg);

// =============================================================================
// Collection Schema Structures (Opaque Pointer Pattern)
// =============================================================================

/**
 * @brief Create collection schema
 * @param name Collection name
 * @return zvec_collection_schema_t* Pointer to the newly created collection
 * schema
 */
ZVEC_EXPORT zvec_collection_schema_t *ZVEC_CALL
zvec_collection_schema_create(const char *name);

/**
 * @brief Destroy collection schema
 * @param schema Collection schema pointer
 */
ZVEC_EXPORT void ZVEC_CALL
zvec_collection_schema_destroy(zvec_collection_schema_t *schema);

/**
 * @brief Get collection schema name
 * @param schema Collection schema pointer (must not be NULL)
 * @return const char* Collection name string pointer
 *
 * @note Returns a pointer to internal memory. Caller does NOT own the memory
 *       and should NOT free it. The pointer is valid as long as the schema
 *       exists.
 */
ZVEC_EXPORT const char *ZVEC_CALL
zvec_collection_schema_get_name(const zvec_collection_schema_t *schema);

/**
 * @brief Set collection schema name
 * @param schema Collection schema pointer
 * @param name New collection name
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_schema_set_name(
    zvec_collection_schema_t *schema, const char *name);

/**
 * @brief Add field to collection schema
 * @param schema Collection schema pointer
 * @param field Field schema pointer (will be cloned, caller retains ownership)
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_schema_add_field(
    zvec_collection_schema_t *schema, const zvec_field_schema_t *field);

/**
 * @brief Alter field schema
 * @param schema Collection schema pointer
 * @param field_name Name of field to alter
 * @param new_field New field schema with updated properties
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_schema_alter_field(
    zvec_collection_schema_t *schema, const char *field_name,
    const zvec_field_schema_t *new_field);

/**
 * @brief Drop field from schema
 * @param schema Collection schema pointer
 * @param field_name Field name to drop
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_schema_drop_field(
    zvec_collection_schema_t *schema, const char *field_name);

/**
 * @brief Check if field exists in schema
 * @param schema Collection schema pointer
 * @param field_name Field name to check
 * @return true if field exists, false otherwise
 */
ZVEC_EXPORT bool ZVEC_CALL zvec_collection_schema_has_field(
    const zvec_collection_schema_t *schema, const char *field_name);

/**
 * @brief Get field by name
 * @param schema Collection schema pointer
 * @param field_name Field name
 * @return zvec_field_schema_t* Field schema pointer (non-owning, do not
 * destroy), NULL if not found
 */
ZVEC_EXPORT zvec_field_schema_t *ZVEC_CALL zvec_collection_schema_get_field(
    const zvec_collection_schema_t *schema, const char *field_name);

/**
 * @brief Get forward (scalar) field by name
 * @param schema Collection schema pointer
 * @param field_name Field name
 * @return zvec_field_schema_t* Field schema pointer (non-owning, do not
 * destroy), NULL if not found or not scalar
 */
ZVEC_EXPORT zvec_field_schema_t *ZVEC_CALL
zvec_collection_schema_get_forward_field(const zvec_collection_schema_t *schema,
                                         const char *field_name);

/**
 * @brief Get vector field by name
 * @param schema Collection schema pointer
 * @param field_name Field name
 * @return zvec_field_schema_t* Field schema pointer (non-owning, do not
 * destroy), NULL if not found or not vector
 */
ZVEC_EXPORT zvec_field_schema_t *ZVEC_CALL
zvec_collection_schema_get_vector_field(const zvec_collection_schema_t *schema,
                                        const char *field_name);

/**
 * @brief Get all forward (scalar) fields
 * @param schema Collection schema pointer
 * @param[out] fields Receives a newly allocated array of pointers to field
 *             schemas. The array is allocated by the library and should be
 *             freed using zvec_free() when no longer needed.
 * @param[out] count Number of fields
 * @return zvec_error_code_t Error code
 *
 * @note The returned array is allocated by the library and should be freed
 *       using zvec_free() when no longer needed. The individual field pointers
 *       are owned by the schema and must NOT be freed.
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_collection_schema_get_forward_fields(
    const zvec_collection_schema_t *schema, zvec_field_schema_t ***fields,
    size_t *count);

/**
 * @brief Get all forward fields with index
 * @param schema Collection schema pointer
 * @param[out] fields Receives a newly allocated array of pointers to field
 *             schemas. The array is allocated by the library and should be
 *             freed using zvec_free() when no longer needed.
 * @param[out] count Number of fields
 * @return zvec_error_code_t Error code
 *
 * @note The returned array is allocated by the library and should be freed
 *       using zvec_free() when no longer needed. The individual field pointers
 *       are owned by the schema and must NOT be freed.
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_collection_schema_get_forward_fields_with_index(
    const zvec_collection_schema_t *schema, zvec_field_schema_t ***fields,
    size_t *count);

/**
 * @brief Get all forward (scalar) field names
 * @param schema Collection schema pointer
 * @param[out] names Output array of field names (allocated by library)
 * @param[out] count Number of field names
 * @return zvec_error_code_t Error code
 *
 * @note The returned array is allocated by the library and should be freed
 *       using zvec_free() when no longer needed. The individual string pointers
 *       are owned by the schema and must NOT be freed.
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_collection_schema_get_forward_field_names(
    const zvec_collection_schema_t *schema, const char ***names, size_t *count);

/**
 * @brief Get all forward field names with index
 * @param schema Collection schema pointer
 * @param[out] names Output array of field names (allocated by library)
 * @param[out] count Number of field names
 * @return zvec_error_code_t Error code
 *
 * @note The returned array is allocated by the library and should be freed
 *       using zvec_free() when no longer needed. The individual string pointers
 *       are owned by the schema and must NOT be freed.
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_collection_schema_get_forward_field_names_with_index(
    const zvec_collection_schema_t *schema, const char ***names, size_t *count);

/**
 * @brief Get all field names
 * @param schema Collection schema pointer
 * @param[out] names Output array of field names (allocated by library)
 * @param[out] count Number of field names
 * @return zvec_error_code_t Error code
 *
 * @note The returned array is allocated by the library and should be freed
 *       using zvec_free() when no longer needed. The individual string pointers
 *       are owned by the schema and must NOT be freed.
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_collection_schema_get_all_field_names(
    const zvec_collection_schema_t *schema, const char ***names, size_t *count);

/**
 * @brief Get all vector fields
 * @param schema Collection schema pointer
 * @param[out] fields Receives a newly allocated array of pointers to field
 *             schemas. The array is allocated by the library and should be
 *             freed using zvec_free() when no longer needed.
 * @param[out] count Number of fields
 * @return zvec_error_code_t Error code
 *
 * @note The returned array is allocated by the library and should be freed
 *       using zvec_free() when no longer needed. The individual field pointers
 *       are owned by the schema and must NOT be freed.
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_collection_schema_get_vector_fields(const zvec_collection_schema_t *schema,
                                         zvec_field_schema_t ***fields,
                                         size_t *count);

/**
 * @brief Get maximum document count per segment of collection schema
 *
 * @param schema Collection schema pointer
 * @return uint64_t Maximum document count per segment
 */
ZVEC_EXPORT uint64_t ZVEC_CALL
zvec_collection_schema_get_max_doc_count_per_segment(
    const zvec_collection_schema_t *schema);

/**
 * @brief Set maximum document count per segment
 * @param schema Collection schema pointer
 * @param max_doc_count Maximum document count
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_collection_schema_set_max_doc_count_per_segment(
    zvec_collection_schema_t *schema, uint64_t max_doc_count);

/**
 * @brief Validate collection schema
 * @param schema Collection schema pointer
 * @param[out] error_msg Error message (needs to be freed by calling
 * zvec_free_string)
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_schema_validate(
    const zvec_collection_schema_t *schema, zvec_string_t **error_msg);

/**
 * @brief Add index to field
 * @param schema Collection schema pointer
 * @param field_name Field name to add index to
 * @param index_params Index parameters
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_schema_add_index(
    zvec_collection_schema_t *schema, const char *field_name,
    const zvec_index_params_t *index_params);

/**
 * @brief Drop index from field
 * @param schema Collection schema pointer
 * @param field_name Field name to drop index from
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_schema_drop_index(
    zvec_collection_schema_t *schema, const char *field_name);

/**
 * @brief Check if field has index
 * @param schema Collection schema pointer
 * @param field_name Field name
 * @return true if field has index, false otherwise
 */
ZVEC_EXPORT bool ZVEC_CALL zvec_collection_schema_has_index(
    const zvec_collection_schema_t *schema, const char *field_name);

// =============================================================================
// Collection Management Functions
// =============================================================================

/**
 * @brief Create and open collection
 * @param path Collection path
 * @param schema Collection schema pointer
 * @param options Collection options pointer (NULL uses default options)
 * @param[out] collection Returned collection handle
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_create_and_open(
    const char *path, const zvec_collection_schema_t *schema,
    const zvec_collection_options_t *options, zvec_collection_t **collection);


/**
 * @brief Open existing collection
 * @param path Collection path
 * @param options Collection options pointer (NULL uses default options)
 * @param[out] collection Returned collection handle
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_collection_open(const char *path, const zvec_collection_options_t *options,
                     zvec_collection_t **collection);

/**
 * @brief Close collection
 *
 * Only releases this handle; the collection itself closes once the last
 * handle is released, waiting for any open iterators first.
 * @param collection Collection handle
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_collection_close(zvec_collection_t *collection);

/**
 * @brief Destroy collection
 *
 * @param collection Collection handle
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_collection_destroy(zvec_collection_t *collection);

/**
 * @brief Flush collection data to disk
 * @param collection Collection handle
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_collection_flush(zvec_collection_t *collection);

/** Sync pending records in the active WAL file without creating a checkpoint.
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_collection_sync_wal(zvec_collection_t *collection);

/**
 * @brief Get collection schema
 * @param collection Collection handle
 * @param[out] schema
 * Returned collection schema pointer (needs to be freed by calling
 * zvec_collection_schema_destroy)
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_get_schema(
    const zvec_collection_t *collection, zvec_collection_schema_t **schema);

/**
 * @brief Get collection options
 * @param collection Collection handle
 * @param[out] options
 * Returned collection options pointer (needs to be freed by calling
 * zvec_collection_options_destroy)
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_get_options(
    const zvec_collection_t *collection, zvec_collection_options_t **options);

/**
 * @brief Get collection statistics
 * @param collection Collection handle
 * @param[out] stats
 * Returned statistics pointer (needs to be freed by calling
 * zvec_collection_stats_destroy)
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_get_stats(
    const zvec_collection_t *collection, zvec_collection_stats_t **stats);

/**
 * @brief Destroy collection statistics
 * @param stats Statistics pointer
 */
ZVEC_EXPORT void ZVEC_CALL
zvec_collection_stats_destroy(zvec_collection_stats_t *stats);

/**
 * @brief Free field schema memory
 *
 * @param field_schema Field schema pointer to be freed
 */
ZVEC_EXPORT void ZVEC_CALL
zvec_free_field_schema(zvec_field_schema_t *field_schema);

// =============================================================================
// Index Management Interface
// =============================================================================

/**
 * @brief Create index for a collection field
 *
 * @param collection Collection handle
 * @param field_name Field name to create index on
 * @param index_params Index parameters. The function will make an internal copy
 *                     of the parameters, so the caller retains ownership and
 *                     should call zvec_index_params_destroy() after the call.
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_create_index(
    zvec_collection_t *collection, const char *field_name,
    const zvec_index_params_t *index_params);

/**
 * @brief Drop index
 * @param collection Collection handle
 * @param field_name Field name
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_drop_index(
    zvec_collection_t *collection, const char *field_name);

/**
 * @brief Optimize collection (rebuild indexes, merge segments, etc.)
 * @param collection Collection handle
 * @return ZVEC_OK on success, ZVEC_ERROR_FAILED_PRECONDITION immediately if
 *         another optimize on this handle is waiting, running or cleaning up,
 *         ZVEC_ERROR_CANCELLED after an accepted
 *         cancellation has finished cleaning up, or another error code.
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_collection_optimize(zvec_collection_t *collection);

/**
 * @brief Request cancellation of an active optimize on this handle.
 * @param collection Collection handle, kept open through both calls.
 * @return true if this call requested cancellation before commit, false if
 *         optimize is idle, already cancelling, or past its cancellation point.
 *         An optimize still waiting for another maintenance operation counts
 *         as idle and is not affected. A NULL handle also returns false.
 * @note Optimize finishes any in-progress seal and attempts cleanup before
 *       returning ZVEC_ERROR_CANCELLED. A later optimize or writable open
 *       retries removal of unpublished vector index files left by this build.
 * @note Some steps notice the request only when they finish: synchronous I/O,
 *       training or building an IVF, IVF_RABITQ or DiskANN index, and training
 *       the HNSW_RABITQ quantizer. Build tasks queued behind other work in the
 *       shared optimize thread pool can also delay the return.
 * @note This function can be called from another thread or a POSIX signal
 *       handler. Make the handle available to the handler before enabling the
 *       signal, and keep it alive until all handler invocations have finished.
 */
ZVEC_EXPORT bool ZVEC_CALL
zvec_collection_cancel_optimize(zvec_collection_t *collection);

// =============================================================================
// Column Management Interface (DDL)
// =============================================================================

/**
 * @brief Add column
 * @param collection Collection handle
 * @param field_schema Field schema pointer (deep-copied internally, caller
 *                     retains ownership and must call zvec_field_schema_destroy
 *                     after the call)
 * @param expression Default value expression (can be NULL)
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_add_column(
    zvec_collection_t *collection, const zvec_field_schema_t *field_schema,
    const char *expression);

/**
 * @brief Drop column
 * @param collection Collection handle
 * @param column_name Field name
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_drop_column(
    zvec_collection_t *collection, const char *column_name);

/**
 * @brief Alter column
 * @param collection Collection handle
 * @param column_name Column/field name to alter
 * @param new_name New field name (can be NULL to indicate no renaming)
 * @param new_schema New field schema (can be NULL to indicate no schema
 * modification). The schema is deep-copied internally, caller retains
 *               ownership and must call zvec_field_schema_destroy after the
 * call.
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_alter_column(
    zvec_collection_t *collection, const char *column_name,
    const char *new_name, const zvec_field_schema_t *new_schema);

/**
 * @brief Per-document status returned by detailed DML APIs.
 * @note Uses ordered style: result index corresponds to input document index.
 *       Caller should access pk by index from the original input array.
 */
typedef struct {
  zvec_error_code_t code; /**< Per-document status code */
  const char *message;    /**< Per-document status message (allocated by API) */
} zvec_write_result_t;

// =============================================================================
// Data Manipulation Interface (DML)
// =============================================================================

/**
 * @brief Insert documents into collection
 * @param collection Collection handle
 * @param docs Document array
 * @param doc_count Document count
 * @param[out] success_count Number of successfully inserted documents
 * @param[out] error_count Number of failed insertions
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_insert(
    zvec_collection_t *collection, const zvec_doc_t **docs, size_t doc_count,
    size_t *success_count, size_t *error_count);

/**
 * @brief Insert documents and return per-document statuses.
 *
 * @param collection Collection handle
 * @param docs Document array
 * @param doc_count Document count
 * @param[out] results Per-document result array (free with
 * zvec_write_results_free)
 * @param[out] result_count Number of result entries
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_insert_with_results(
    zvec_collection_t *collection, const zvec_doc_t **docs, size_t doc_count,
    zvec_write_result_t **results, size_t *result_count);

/**
 * @brief Update documents in collection
 * @param collection Collection handle
 * @param docs Document array
 * @param doc_count Document count
 * @param[out] success_count Number of successfully updated documents
 * @param[out] error_count Number of failed updates
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_update(
    zvec_collection_t *collection, const zvec_doc_t **docs, size_t doc_count,
    size_t *success_count, size_t *error_count);

/**
 * @brief Update documents and return per-document statuses.
 *
 * @param collection Collection handle
 * @param docs Document array
 * @param doc_count Document count
 * @param[out] results Per-document result array (free with
 * zvec_write_results_free)
 * @param[out] result_count Number of result entries
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_update_with_results(
    zvec_collection_t *collection, const zvec_doc_t **docs, size_t doc_count,
    zvec_write_result_t **results, size_t *result_count);

/**
 * @brief Insert or update documents in collection (upsert operation)
 * @param collection Collection handle
 * @param docs Document array
 * @param doc_count Document count
 * @param[out] success_count Number of successful operations
 * @param[out] error_count Number of failed operations
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_upsert(
    zvec_collection_t *collection, const zvec_doc_t **docs, size_t doc_count,
    size_t *success_count, size_t *error_count);

/**
 * @brief Upsert documents and return per-document statuses.
 *
 * @param collection Collection handle
 * @param docs Document array
 * @param doc_count Document count
 * @param[out] results Per-document result array (free with
 * zvec_write_results_free)
 * @param[out] result_count Number of result entries
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_upsert_with_results(
    zvec_collection_t *collection, const zvec_doc_t **docs, size_t doc_count,
    zvec_write_result_t **results, size_t *result_count);

/**
 * @brief Delete documents from collection
 * @param collection Collection handle
 * @param pks Primary key array
 * @param pk_count Primary key count
 * @param[out] success_count Number of successfully deleted documents
 * @param[out] error_count Number of failed deletions
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_delete(
    zvec_collection_t *collection, const char *const *pks, size_t pk_count,
    size_t *success_count, size_t *error_count);

/**
 * @brief Delete documents by PK and return per-document statuses.
 *
 * @param collection Collection handle
 * @param pks Primary key array
 * @param pk_count Primary key count
 * @param[out] results Per-document result array (free with
 * zvec_write_results_free)
 * @param[out] result_count Number of result entries
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_delete_with_results(
    zvec_collection_t *collection, const char *const *pks, size_t pk_count,
    zvec_write_result_t **results, size_t *result_count);

/**
 * @brief Free result arrays returned by detailed DML APIs.
 *
 * @param results Result array pointer
 * @param result_count Number of entries in result array
 */
ZVEC_EXPORT void ZVEC_CALL zvec_write_results_free(zvec_write_result_t *results,
                                                   size_t result_count);

/**
 * @brief Delete documents by filter condition
 * @param collection Collection handle
 * @param filter Filter expression
 * @param[out] deleted_count Number of deleted documents
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_delete_by_filter(
    zvec_collection_t *collection, const char *filter);

// =============================================================================
// Data Query Interface (DQL)
// =============================================================================

/**
 * @brief Vector similarity search
 * @param collection Collection handle
 * @param query Query parameters pointer
 * @param[out] results Returned document array (needs to be freed by calling
 * zvec_docs_free); NULL when no documents match
 * @param[out] result_count Number of returned results; zero when no documents
 * match
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_query(
    const zvec_collection_t *collection, const zvec_vector_query_t *query,
    zvec_doc_t ***results, size_t *result_count);

/**
 * @brief One group of vector search results
 * All members are owned by the result array. Release the entire array with
 * zvec_group_results_free; do not free individual members separately.
 */
typedef struct {
  char *group_by_value; /**< String representation of the grouping value */
  zvec_doc_t **docs;    /**< Documents ordered by vector similarity */
  size_t doc_count;     /**< Number of documents in this group */
} zvec_group_result_t;

/**
 * @brief Vector similarity search grouped by a scalar field
 * @param collection Collection handle
 * @param query Grouped query specifying the vector, grouping field, maximum
 * group count and maximum results per group
 * @param[out] results Owned result array; release with zvec_group_results_free.
 * NULL on failure or when no groups match. Results remain valid after the query
 * or collection is destroyed.
 * @param[out] result_count Number of groups; zero on failure or no matches
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_group_by_query(
    const zvec_collection_t *collection,
    const zvec_group_by_vector_query_t *query, zvec_group_result_t **results,
    size_t *result_count);

/**
 * @brief Free grouped results, including grouping values and documents
 * @param results Result array returned by zvec_collection_group_by_query;
 * NULL is allowed
 * @param result_count Number of groups in the array
 */
ZVEC_EXPORT void ZVEC_CALL zvec_group_results_free(zvec_group_result_t *results,
                                                   size_t result_count);

/**
 * @brief Multi-query with multiple sub-queries and re-ranking
 * @param collection Collection handle
 * @param query Multi-query query parameters pointer
 * @param[out] results Returned document array (needs to be freed by calling
 * zvec_docs_free); NULL when no documents match
 * @param[out] result_count Number of returned results; zero when no documents
 * match
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_multi_query(
    const zvec_collection_t *collection, const zvec_multi_query_t *query,
    zvec_doc_t ***results, size_t *result_count);

/**
 * @brief Fetch documents by primary keys
 * @param collection Collection handle
 * @param primary_keys Primary key array
 * @param count Number of primary keys
 * @param output_fields Array of field names to return; NULL means return all
 * fields
 * @param output_field_count Number of output_fields entries; 0 if
 * output_fields is NULL
 * @param include_vector Whether to include vector data in results
 * @param[out] documents Returned document array (needs to be freed by calling
 * zvec_docs_free)
 * @param[out] found_count Number of found documents
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_fetch(
    zvec_collection_t *collection, const char *const *primary_keys,
    size_t count, const char *const *output_fields, size_t output_field_count,
    bool include_vector, zvec_doc_t ***documents, size_t *found_count);

// =============================================================================
// Document Iterator Interface (full traversal)
// =============================================================================

/**
 * @brief Opaque handle for a document iterator.
 *
 * Created by zvec_collection_create_iterator, released by
 * zvec_doc_iterator_close. Iterates over all documents in a collection using
 * an isolated snapshot (data written after creation is not visible).
 */
typedef struct zvec_doc_iterator_t zvec_doc_iterator_t;

/**
 * @brief Opaque handle for iterator options.
 */
typedef struct zvec_iterator_options_t zvec_iterator_options_t;

/**
 * @brief Create an iterator options object with default values
 *        (output_fields = all, include_vector = true).
 * @return Options handle, or NULL on allocation failure.
 */
ZVEC_EXPORT zvec_iterator_options_t *ZVEC_CALL
zvec_iterator_options_create(void);

/**
 * @brief Destroy an iterator options object.
 * @param options Options handle (may be NULL).
 */
ZVEC_EXPORT void ZVEC_CALL
zvec_iterator_options_destroy(zvec_iterator_options_t *options);

/**
 * @brief Set the scalar fields to return.
 * @param options Options handle
 * @param output_fields Array of field names; NULL means return all fields
 * @param count Number of entries in output_fields. If output_fields is
 *              non-NULL and count is 0, no scalar fields are returned (only
 *              the primary key / system columns).
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_iterator_options_set_output_fields(
    zvec_iterator_options_t *options, const char *const *output_fields,
    size_t count);

/**
 * @brief Set whether to include vector fields in the returned documents.
 * @param options Options handle
 * @param include true to include vectors, false to skip them
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_iterator_options_set_include_vector(zvec_iterator_options_t *options,
                                         bool include);

/**
 * @brief Create a document iterator over the collection.
 *
 * Takes an isolated snapshot at call time. On a writable collection this
 * seals the current writing segment (each call may produce a new small
 * segment); read-only collections are scanned without any write.
 * While any iterator is open, schema changes (create/drop index,
 * add/alter/drop column) and destroy return an error, and optimize fails
 * at its start; conversely this call fails while a maintenance operation
 * (optimize, schema DDL or destroy) is running. Flush, writes and queries
 * are not affected.
 * zvec_collection_close() only releases the handle: the collection
 * itself closes when the last handle is released, waiting for any open
 * iterators first, so close every iterator (zvec_doc_iterator_close)
 * before releasing the last collection handle.
 * @param collection Collection handle
 * @param options Iterator options (may be NULL to use defaults)
 * @param[out] out_iter Returned iterator handle (release with
 *             zvec_doc_iterator_close)
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_collection_create_iterator(
    zvec_collection_t *collection, const zvec_iterator_options_t *options,
    zvec_doc_iterator_t **out_iter);

/**
 * @brief Advance the iterator and return the next document.
 * @param iter Iterator handle
 * @param[out] out_doc Returned document (release with zvec_doc_destroy).
 *             Set to NULL when iteration reaches the end (EOF).
 * @return zvec_error_code_t ZVEC_OK on success or EOF; error code otherwise.
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_doc_iterator_next(zvec_doc_iterator_t *iter, zvec_doc_t **out_doc);

/**
 * @brief Close the iterator and release all its resources.
 * @param iter Iterator handle (may be NULL).
 */
ZVEC_EXPORT void ZVEC_CALL zvec_doc_iterator_close(zvec_doc_iterator_t *iter);

// =============================================================================
// Document Related Structures
// =============================================================================

/**
 * @brief Document field value union
 */
typedef union {
  bool bool_value;
  int32_t int32_value;
  int64_t int64_value;
  uint32_t uint32_value;
  uint64_t uint64_value;
  float float_value;
  double double_value;
  zvec_string_t string_value;
  zvec_float_array_t vector_value;
  zvec_byte_array_t binary_value; /**< Binary data value */
} zvec_field_value_t;

/**
 * @brief Document field structure
 */
typedef struct {
  zvec_string_t name;          ///< Field name
  zvec_data_type_t data_type;  ///< Data type
  zvec_field_value_t value;    ///< Field value
} zvec_doc_field_t;

/**
 * @brief Document operator enumeration
 */
typedef enum {
  ZVEC_DOC_OP_INSERT = 0,  ///< Insert operation
  ZVEC_DOC_OP_UPDATE = 1,  ///< Update operation
  ZVEC_DOC_OP_UPSERT = 2,  ///< Insert or update operation
  ZVEC_DOC_OP_DELETE = 3   ///< Delete operation
} zvec_doc_operator_t;

// =============================================================================
// Data Manipulation Interface (DML)
// =============================================================================

/**
 * @brief Create a new document object
 *
 * @return zvec_doc_t* Pointer to the newly created document object, returns
 * NULL on failure
 */
ZVEC_EXPORT zvec_doc_t *ZVEC_CALL zvec_doc_create(void);

/**
 * @brief Destroy the document object and release all resources
 *
 * @param doc Pointer to the document object
 */
ZVEC_EXPORT void ZVEC_CALL zvec_doc_destroy(zvec_doc_t *doc);

/**
 * @brief Clear the document object
 *
 * @param doc Pointer to the document object
 */
ZVEC_EXPORT void ZVEC_CALL zvec_doc_clear(zvec_doc_t *doc);

/**
 * @brief Add field to document by value
 *
 * @param doc Document object pointer
 * @param field_name Field name
 * @param data_type Data type
 * @param value Value pointer
 * @param value_size Value size
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_doc_add_field_by_value(
    zvec_doc_t *doc, const char *field_name, zvec_data_type_t data_type,
    const void *value, size_t value_size);

/**
 * @brief Add field to document by structure
 *
 * @param doc Document object pointer
 * @param field Field structure pointer
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_doc_add_field_by_struct(zvec_doc_t *doc, const zvec_doc_field_t *field);

/**
 * @brief Remove field from document
 *
 * @param doc Document structure pointer
 * @param field_name Field name
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_doc_remove_field(zvec_doc_t *doc, const char *field_name);

/**
 * @brief Batch release document array
 *
 * @param documents Document pointer array
 * @param count Document count
 */
ZVEC_EXPORT void ZVEC_CALL zvec_docs_free(zvec_doc_t **documents, size_t count);

/**
 * @brief Set document primary key
 *
 * @param doc Pointer to the document structure
 * @param pk Primary key string
 */
ZVEC_EXPORT void ZVEC_CALL zvec_doc_set_pk(zvec_doc_t *doc, const char *pk);

/**
 * @brief Set document ID
 *
 * @param doc Document structure pointer
 * @param doc_id Document ID
 */
ZVEC_EXPORT void ZVEC_CALL zvec_doc_set_doc_id(zvec_doc_t *doc,
                                               uint64_t doc_id);

/**
 * @brief Set document score
 *
 * @param doc Document structure pointer
 * @param score Score value
 */
ZVEC_EXPORT void ZVEC_CALL zvec_doc_set_score(zvec_doc_t *doc, float score);

/**
 * @brief Set document operator
 *
 * @param doc Document structure pointer
 * @param op Operator
 */
ZVEC_EXPORT void ZVEC_CALL zvec_doc_set_operator(zvec_doc_t *doc,
                                                 zvec_doc_operator_t op);

/**
 * @brief Explicitly mark a document field as null.
 *
 * @param doc Document structure pointer
 * @param field_name Field name
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_doc_set_field_null(zvec_doc_t *doc, const char *field_name);

/**
 * @brief Get document ID
 *
 * @param doc Document structure pointer
 * @return uint64_t Document ID
 */
ZVEC_EXPORT uint64_t ZVEC_CALL zvec_doc_get_doc_id(const zvec_doc_t *doc);

/**
 * @brief Get document score
 *
 * @param doc Document structure pointer
 * @return float Score value
 */
ZVEC_EXPORT float ZVEC_CALL zvec_doc_get_score(const zvec_doc_t *doc);

/**
 * @brief Get document operator
 *
 * @param doc Document structure pointer
 * @return zvec_doc_operator_t Operator
 */
ZVEC_EXPORT zvec_doc_operator_t ZVEC_CALL
zvec_doc_get_operator(const zvec_doc_t *doc);

/**
 * @brief Get document field count
 *
 * @param doc Document structure pointer
 * @return size_t Field count
 */
ZVEC_EXPORT size_t ZVEC_CALL zvec_doc_get_field_count(const zvec_doc_t *doc);

/**
 * @brief Get document primary key pointer (no copy)
 *
 * @param doc Document object pointer
 * @return const char* Primary key string pointer, returns NULL if not set
 */
ZVEC_EXPORT const char *ZVEC_CALL
zvec_doc_get_pk_pointer(const zvec_doc_t *doc);

/**
 * @brief Get document primary key copy (needs manual release)
 *
 * @param doc Document object pointer
 * @return const char* Primary key string copy, needs to call zvec_free() to
 *         release, returns NULL if not set
 *
 * @note The returned string is allocated by the library and must be freed
 *       using zvec_free() when no longer needed.
 */
ZVEC_EXPORT const char *ZVEC_CALL zvec_doc_get_pk_copy(const zvec_doc_t *doc);

/**
 * @brief Get field value (basic type returned directly)
 *
 * Supports basic numeric data types: BOOL, INT32, INT64, UINT32, UINT64,
 * FLOAT, DOUBLE. The value is copied directly into the provided buffer.
 * For STRING, BINARY, and VECTOR types, use zvec_doc_get_field_value_copy
 * or zvec_doc_get_field_value_pointer instead.
 *
 * @param doc Document object pointer
 * @param field_name Field name
 * @param field_type Field type (must be a basic numeric type)
 * @param value_buffer Output buffer to receive the value
 * @param buffer_size Size of the output buffer
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_doc_get_field_value_basic(
    const zvec_doc_t *doc, const char *field_name, zvec_data_type_t field_type,
    void *value_buffer, size_t buffer_size);

/**
 * @brief Get field value copy (allocate new memory)
 *
 * Supports all data types including:
 * - Basic types: BOOL, INT32, INT64, UINT32, UINT64, FLOAT, DOUBLE
 * - String types: STRING, BINARY
 * - Vector types: VECTOR_FP32, VECTOR_FP64, VECTOR_FP16, VECTOR_INT4,
 *   VECTOR_INT8, VECTOR_INT16, VECTOR_BINARY32, VECTOR_BINARY64
 * - Sparse vector types: SPARSE_VECTOR_FP32, SPARSE_VECTOR_FP16
 * - Array types: ARRAY_STRING, ARRAY_BINARY, ARRAY_BOOL, ARRAY_INT32,
 *   ARRAY_INT64, ARRAY_UINT32, ARRAY_UINT64, ARRAY_FLOAT, ARRAY_DOUBLE
 *
 * The returned value pointer must be manually freed using appropriate
 * deallocation functions (zvec_free() for basic types and strings,
 * zvec_free_uint8_array() for binary data).
 *
 * @param doc Document object pointer
 * @param field_name Field name
 * @param field_type Field type
 * @param[out] value Returned value pointer (needs manual release)
 * @param[out] value_size Returned value size
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_doc_get_field_value_copy(
    const zvec_doc_t *doc, const char *field_name, zvec_data_type_t field_type,
    void **value, size_t *value_size);

/**
 * @brief Get field value pointer (data remains in document)
 *
 * Supports data types where direct pointer access is safe:
 * - Basic types: BOOL, INT32, INT64, UINT32, UINT64, FLOAT, DOUBLE
 * - String types: STRING (returns null-terminated C string), BINARY
 * - Vector types: VECTOR_FP32, VECTOR_FP64, VECTOR_FP16, VECTOR_INT4,
 *   VECTOR_INT8, VECTOR_INT16, VECTOR_BINARY32, VECTOR_BINARY64
 * - Array types: ARRAY_INT32, ARRAY_INT64, ARRAY_UINT32, ARRAY_UINT64,
 *   ARRAY_FLOAT, ARRAY_DOUBLE
 *
 * The returned pointer points to data within the document object and
 * does not require manual memory management. The pointer remains valid
 * as long as the document exists.
 *
 * @param doc Document object pointer
 * @param field_name Field name
 * @param field_type Field type
 * @param[out] value Returned value pointer (points to document-internal data)
 * @param[out] value_size Returned value size
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_doc_get_field_value_pointer(
    const zvec_doc_t *doc, const char *field_name, zvec_data_type_t field_type,
    const void **value, size_t *value_size);

/**
 * @brief Check if document is empty
 *
 * @param doc Document object pointer
 * @return bool Returns true if document is empty, otherwise returns false
 */
ZVEC_EXPORT bool ZVEC_CALL zvec_doc_is_empty(const zvec_doc_t *doc);

/**
 * @brief Check if document contains specified field
 *
 * @param doc Document object pointer
 * @param field_name Field name
 * @return bool Returns true if field exists, otherwise returns false
 */
ZVEC_EXPORT bool ZVEC_CALL zvec_doc_has_field(const zvec_doc_t *doc,
                                              const char *field_name);

/**
 * @brief Check if document field has value
 *
 * @param doc Document object pointer
 * @param field_name Field name
 * @return bool Returns true if field has value, otherwise returns false
 */
ZVEC_EXPORT bool ZVEC_CALL zvec_doc_has_field_value(const zvec_doc_t *doc,
                                                    const char *field_name);

/**
 * @brief Check if document field is null
 *
 * @param doc Document object pointer
 * @param field_name Field name
 * @return bool Returns true if field is null, otherwise returns false
 */
ZVEC_EXPORT bool ZVEC_CALL zvec_doc_is_field_null(const zvec_doc_t *doc,
                                                  const char *field_name);

/**
 * @brief Get all field names of document
 *
 * @param doc Document object pointer
 * @param[out] field_names
 * Returned field name array (needs to call zvec_free_str_array to release)
 * @param[out] count Returned field count
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL zvec_doc_get_field_names(
    const zvec_doc_t *doc, char ***field_names, size_t *count);

/**
 * @brief Release string array memory
 *
 * @param array String array pointer
 * @param count Array element count
 */
ZVEC_EXPORT void ZVEC_CALL zvec_free_str_array(char **array, size_t count);

/**
 * @brief Serialize document
 *
 * @param doc Document object pointer
 * @param[out] data Returned serialized data (needs to call
 * zvec_free_uint8_array to release)
 * @param[out] size Returned data size
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_doc_serialize(const zvec_doc_t *doc, uint8_t **data, size_t *size);

/**
 * @brief Deserialize document
 *
 * @param data Serialized data
 * @param size Data size
 * @param[out] doc Returned document object pointer (needs to call
 * zvec_doc_destroy to release)
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_doc_deserialize(const uint8_t *data, size_t size, zvec_doc_t **doc);

/**
 * @brief Merge two documents
 *
 * @param doc Target document object pointer
 * @param other Source document object pointer
 */
ZVEC_EXPORT void ZVEC_CALL zvec_doc_merge(zvec_doc_t *doc,
                                          const zvec_doc_t *other);

/**
 * @brief Get document memory usage
 *
 * @param doc Document object pointer
 * @return size_t Memory usage (bytes)
 */
ZVEC_EXPORT size_t ZVEC_CALL zvec_doc_memory_usage(const zvec_doc_t *doc);


/**
 * @brief Get detailed string representation of document
 *
 * @param doc Document object pointer
 * @param[out] detail_str Returned detailed string (needs manual release)
 * @return zvec_error_code_t Error code
 */
ZVEC_EXPORT zvec_error_code_t ZVEC_CALL
zvec_doc_to_detail_string(const zvec_doc_t *doc, char **detail_str);

// =============================================================================
// Utility Functions
// =============================================================================

/**
 * @brief Convert error code to description string
 * @param error_code Error code
 * @return const char* Error description string
 */
ZVEC_EXPORT const char *ZVEC_CALL
zvec_error_code_to_string(zvec_error_code_t error_code);

/**
 * @brief Convert data type to string
 * @param data_type Data type
 * @return const char* Data type string
 */
ZVEC_EXPORT const char *ZVEC_CALL
zvec_data_type_to_string(zvec_data_type_t data_type);

/**
 * @brief Convert index type to string
 * @param index_type Index type
 * @return const char* Index type string
 */
ZVEC_EXPORT const char *ZVEC_CALL
zvec_index_type_to_string(zvec_index_type_t index_type);

/**
 * @brief Convert metric type to string
 * @param metric_type Metric type
 * @return const char* Metric type string
 */
ZVEC_EXPORT const char *ZVEC_CALL
zvec_metric_type_to_string(zvec_metric_type_t metric_type);

// =============================================================================
// Helper Functions
// =============================================================================

/**
 * @brief Simplified HNSW index parameters initialization macro
 * @param _metric Distance metric type
 * @param _m Connectivity parameter
 * @param _ef_construction Exploration factor during construction
 * @param _ef_search Exploration factor during search
 * @param _quant Quantization type
 *
 * Usage example:
 * @code
 * zvec_index_params_t params = ZVEC_HNSW_PARAMS(
 *     ZVEC_METRIC_TYPE_COSINE, 16, 200, 50, ZVEC_QUANTIZE_TYPE_UNDEFINED);
 * @endcode
 */
// clang-format off
#define ZVEC_HNSW_PARAMS(_metric, _m, _ef_construction, _ef_search, _quant) \
  ((zvec_index_params_t){                                                       \
    .index_type = ZVEC_INDEX_TYPE_HNSW,                                     \
    .metric_type = (_metric),                                               \
    .quantize_type = (_quant),                                              \
    .hnsw.m = (_m),                                                         \
    .hnsw.ef_construction = (_ef_construction),                             \
    .hnsw.ef_search = (_ef_search) })
// clang-format on

/**
 * @brief Simplified inverted index parameters initialization macro
 * @param range_opt Whether to enable range optimization
 * @param wildcard Whether to enable wildcard expansion
 *
 * Usage example:
 * zvec_index_params_t params = ZVEC_INVERT_PARAMS(true, false);
 */
// clang-format off
#define ZVEC_INVERT_PARAMS(_range_opt, _wildcard) \
  ((zvec_index_params_t){                               \
    .index_type = ZVEC_INDEX_TYPE_INVERT,           \
    .invert.enable_range_optimization = (_range_opt), \
    .invert.enable_extended_wildcard = (_wildcard) })
// clang-format on

/**
 * @brief Simplified Flat index parameters initialization macro
 * @param metric Distance metric type
 * @param quant Quantization type
 */
// clang-format off
#define ZVEC_FLAT_PARAMS(_metric, _quant) \
  ((zvec_index_params_t){                     \
    .index_type = ZVEC_INDEX_TYPE_FLAT,   \
    .metric_type = (_metric),             \
    .quantize_type = (_quant) })
// clang-format on

/**
 * @brief Simplified IVF index parameters initialization macro
 * @param metric Distance metric type
 * @param nlist Number of cluster centers
 * @param niters Number of iterations
 * @param soar Whether to use SOAR algorithm
 * @param nprobe Number of clusters to probe during search
 * @param quant Quantization type
 */
// clang-format off
#define ZVEC_IVF_PARAMS(_metric, _nlist, _niters, _soar, _nprobe, _quant)  \
  ((zvec_index_params_t){                                                      \
    .index_type = ZVEC_INDEX_TYPE_IVF,                                     \
    .metric_type = (_metric),                                              \
    .quantize_type = (_quant),                                             \
    .ivf.n_list = (_nlist),                                                \
    .ivf.n_iters = (_niters),                                              \
    .ivf.use_soar = (_soar),                                               \
    .ivf.n_probe = (_nprobe) })
// clang-format on

/**
 * @brief Simplified DiskANN index parameters initialization macro
 * @param _metric Distance metric type
 * @param _max_degree Graph connectivity (max degree)
 * @param _list_size Build-time list size
 * @param _pq_chunk_num PQ chunk count
 * @param _quant Quantization type
 *
 * Usage example:
 * @code
 * zvec_index_params_t params = ZVEC_DISKANN_PARAMS(
 *     ZVEC_METRIC_TYPE_L2, 100, 50, 16, ZVEC_QUANTIZE_TYPE_UNDEFINED);
 * @endcode
 */
// clang-format off
#define ZVEC_DISKANN_PARAMS(_metric, _max_degree, _list_size, _pq_chunk_num, _quant) \
  ((zvec_index_params_t){                                                               \
    .index_type = ZVEC_INDEX_TYPE_DISKANN,                                          \
    .metric_type = (_metric),                                                       \
    .quantize_type = (_quant),                                                      \
    .diskann.max_degree = (_max_degree),                                            \
    .diskann.list_size = (_list_size),                                              \
    .diskann.pq_chunk_num = (_pq_chunk_num) })
// clang-format on

/**
 * @brief Simplified string initialization macro
 * @param str String content
 *
 * Usage example:
 * zvec_string_t name = ZVEC_STRING("my_collection");
 */
#define ZVEC_STRING(str)               \
  (zvec_string_t) {                    \
    .data = str, .length = strlen(str) \
  }

/**
 * @brief Simplified string view initialization macro
 * @param str String content
 *
 * Usage example:
 * zvec_string_view_t name = ZVEC_STRING_VIEW("my_collection");
 */
#define ZVEC_STRING_VIEW(str)          \
  (zvec_string_view_t) {               \
    .data = str, .length = strlen(str) \
  }

// Has been replaced by the new ZVEC_STRING_VIEW macro

/**
 * @brief Simplified float array initialization macro
 * @param data_ptr Float array pointer
 * @param len Array length
 *
 * Usage example:
 * float vectors[] = {0.1f, 0.2f, 0.3f};
 * zvec_float_array_t vec_array = ZVEC_FLOAT_ARRAY(vectors, 3);
 */
#define ZVEC_FLOAT_ARRAY(data_ptr, len) \
  (zvec_float_array_t) {                \
    .data = data_ptr, .length = len     \
  }

/**
 * @brief Simplified integer array initialization macro
 * @param data_ptr Integer array pointer
 * @param len Array length
 */
#define ZVEC_INT64_ARRAY(data_ptr, len) \
  (zvec_int64_array_t) {                \
    .data = data_ptr, .length = len     \
  }

/**
 * @brief Simplified document field initialization macro
 * @param name_str Field name
 * @param type Data type
 * @param value_union Field value union
 *
 * Usage example:
 * zvec_doc_field_t field = ZVEC_DOC_FIELD("id", ZVEC_DATA_TYPE_STRING,
 *     {.string_value = ZVEC_STRING("doc1")});
 */
#define ZVEC_DOC_FIELD(name_str, type, value_union)                        \
  (zvec_doc_field_t) {                                                     \
    .name = ZVEC_STRING(name_str), .data_type = type, .value = value_union \
  }

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // ZVEC_C_API_H
