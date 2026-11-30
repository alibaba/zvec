# Sealed full-text indexes

A collection records its FTS format policy in the manifest. New collections select the immutable V1 format for sealed segments. A collection created by an older release keeps its RocksDB writer and sealed format until optimize converts its FTS segments. Recovery opens each segment using its committed descriptor. The [writing segment](fts-writing.md) uses the writer selected by the committed collection format.

## Storage and queries

Each immutable generation contains field statistics, exact document lengths, a term dictionary, postings and token positions. Both mmap and BufferPool use the same row domain and scoring statistics. Term, Boolean and phrase queries preserve the order of FP32 score accumulation.

V1 includes a digest of the metadata and SHA-256 checksums for data chunks. Ordinary queries read the sections they need. Full verification can identify a damaged chunk. The outer directory CRC covers structural metadata and cannot replace data verification. Changing the checksum layout requires a separately versioned format.

## Publication and recovery

Sealing and compaction prepare a private candidate in the segment directory. Writers close their handles before publication renames the file. Readers open the final path before the collection commits its descriptor. An unsuccessful prepare can discard that private generation. After a successful replacement, existing readers pin the old generation until they release it.

The manifest commit and the WAL checkpoint must agree on the active writer and row frontier. If publication is uncertain, reopen resolves the committed generation before the next write. The format tests cover both storage backends, and the publication tests exercise failures before and after the rename.
