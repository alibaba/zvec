## Merge several static archives into the single archive that is installed.
##
## The merge runs through `cmake -P` rather than straight from
## add_custom_command for two reasons: the input list is generated per
## configuration, and Apple's libtool output has to be filtered (below).
##
## Inputs, all required:
##   ZVEC_MODE    MRI       `<tool> -M` reading ZVEC_INPUTS on stdin.  GNU ar
##                          and llvm-ar (Android NDK, musl) both take an MRI
##                          script, and add_custom_command has no portable way
##                          to redirect a file into a command.
##               FILELIST   Apple `<tool> -static -o <out> -filelist <inputs>`.
##                          cctools ar has no MRI mode, and libtool is the only
##                          Apple tool that keeps members whose basenames
##                          collide.
##   ZVEC_TOOL    merge tool (CMAKE_AR, or Apple libtool)
##   ZVEC_INPUTS  generated file naming the archives to merge
##   ZVEC_OUT     archive to produce

if(NOT DEFINED ZVEC_MODE OR NOT DEFINED ZVEC_TOOL OR NOT DEFINED ZVEC_INPUTS
   OR NOT DEFINED ZVEC_OUT)
  message(FATAL_ERROR
    "ZVEC_MODE, ZVEC_TOOL, ZVEC_INPUTS and ZVEC_OUT are all required")
endif()

# Both tools overwrite an existing archive, so a stale file left behind by an
# interrupted run would survive a failing merge and read as success.
if(EXISTS "${ZVEC_OUT}")
  file(REMOVE "${ZVEC_OUT}")
endif()

if(ZVEC_MODE STREQUAL "MRI")
  execute_process(
    COMMAND "${ZVEC_TOOL}" -M
    INPUT_FILE "${ZVEC_INPUTS}"
    RESULT_VARIABLE ZVEC_MERGE_STATUS
    OUTPUT_VARIABLE ZVEC_MERGE_OUT
    ERROR_VARIABLE ZVEC_MERGE_ERR)
elseif(ZVEC_MODE STREQUAL "FILELIST")
  execute_process(
    COMMAND "${ZVEC_TOOL}" -static -o "${ZVEC_OUT}" -filelist "${ZVEC_INPUTS}"
    RESULT_VARIABLE ZVEC_MERGE_STATUS
    OUTPUT_VARIABLE ZVEC_MERGE_OUT
    ERROR_VARIABLE ZVEC_MERGE_ERR)
else()
  message(FATAL_ERROR "ZVEC_MODE must be MRI or FILELIST, not '${ZVEC_MODE}'")
endif()

if(NOT ZVEC_MERGE_STATUS EQUAL 0)
  message(FATAL_ERROR
    "${ZVEC_TOOL} (${ZVEC_MODE}) failed (${ZVEC_MERGE_STATUS}):\n"
    "${ZVEC_MERGE_OUT}\n${ZVEC_MERGE_ERR}")
endif()

if(NOT EXISTS "${ZVEC_OUT}")
  message(FATAL_ERROR
    "${ZVEC_TOOL} reported success but ${ZVEC_OUT} was not produced:\n"
    "${ZVEC_MERGE_OUT}\n${ZVEC_MERGE_ERR}")
endif()

# Apple libtool warns once per *pair* of members sharing a basename, and the
# component archives do share them: cosine.cc.o, pq_distance.cc.o and friends
# live in more than one directory, and an archive stores the basename only.
# The warning describes that layout rather than a lost object -- libtool keeps
# every member -- but it is ~90 lines per macOS build, so collapse it to one
# summary line and pass everything else through untouched.
#
# Only after the failure checks above: those report the tool's output verbatim,
# and a merge that failed *and* warned about duplicate members is exactly the
# case where the filtered lines are the interesting ones.
set(ZVEC_MERGE_DUP_COUNT 0)
if(ZVEC_MERGE_ERR MATCHES "duplicate member name")
  string(REGEX MATCHALL "[^\n]*duplicate member name[^\n]*" ZVEC_MERGE_DUP
    "${ZVEC_MERGE_ERR}")
  list(LENGTH ZVEC_MERGE_DUP ZVEC_MERGE_DUP_COUNT)
  string(REGEX REPLACE "[^\n]*duplicate member name[^\n]*\n?" ""
    ZVEC_MERGE_ERR "${ZVEC_MERGE_ERR}")
endif()

if(ZVEC_MERGE_DUP_COUNT GREATER 0)
  message(NOTICE
    "suppressed ${ZVEC_MERGE_DUP_COUNT} 'duplicate member name' warning(s) "
    "from ${ZVEC_TOOL}: colliding basenames are kept, not dropped")
endif()
if(ZVEC_MERGE_OUT OR ZVEC_MERGE_ERR)
  message(NOTICE "${ZVEC_MERGE_OUT}${ZVEC_MERGE_ERR}")
endif()
