# Sealed full-text indexes

A collection records its FTS format policy in the manifest. New collections select the immutable container format for sealed segments. A collection created by an older release keeps its RocksDB writer and sealed format until optimize converts its FTS segments. Recovery opens each segment using its committed descriptor. The [writing segment](fts-writing.md) uses the writer selected by the committed collection format.

## Storage and queries

Each immutable generation contains field statistics, exact document lengths, a term dictionary, postings and token positions. Both mmap and BufferPool use the same row domain and scoring statistics. Term, Boolean and phrase queries preserve the order of FP32 score accumulation.

Sealed files and writing runs use container major version 5. Each dictionary leaf stores prefix-compressed terms and their variable-length posting metadata. A two-byte end offset per entry locates its metadata. A term occurring once stores its DocID and position inline. Packed postings store the first DocID and encode subsequent gaps minus one. Position blocks contain delta varints and take their count from the posting TF or the long-document seek directory.

Each posting block records its document count, length encoding and position byte range. Equal-length documents need no length stream. Other blocks pack length minus one in 1, 2, 4 or 8 bits per document when all lengths fit in 256 bytes. Larger lengths use 64-bit varints. Every 32 documents a varint checkpoint gives the offset into the position bytes. The varint-length encoding also records the offset into its length stream. A random lookup reads at most 31 preceding lengths. Documents with more than 128 positions retain a separate seek entry per 128 positions.

The SHA-256 digest binds the metadata. Each logical data chunk (normally 4 KiB) has a little-endian CRC32C computed with seed zero. In section order, these four-byte values form the flat `checksums` table. A final little-endian CRC32C protects the entire table, including the zero-length table. Mainline RocksDB collections continue to use the RocksDB reader.

Opening a container checks the table length against its section descriptors. Ordinary queries read the sections they need. A rewrite or full verification streams the checksum table before comparing the CRC32C of each chunk with its entry. The verifier keeps one verified table page and a running CRC per 4 KiB of table data so it can check a page fetched later. An explicit full verification also rereads the table. The outer directory CRC covers the container structure.

Block-Max WAND requires an upper bound on every score in a skipped block. A valid checksum can also cover a bound underestimated by a writer, and the scoring identities describe the BM25 parameters and statistics only. On ordinary reopen, a shallow probe reads the skip directory and uses a conservative term bound. Once traversal decodes a block, its term frequencies give a tighter bound. This can reduce pruning on long posting lists. A field reader uses persisted maxima at unit boost only after verifying them against the postings with the same scorer. A writing reader that joins several runs computes its bounds with the combined statistics.

## Publication and recovery

Each encoding, spill or rebuild job owns a private directory under the segment’s `.fts-tmp/`. Its intermediate streams and candidate file are removed when the job ends. Publication closes the writer, syncs the candidate, atomically installs a fresh final name and syncs the destination directory. Readers open the final path before the collection commits its descriptor. An unsuccessful prepare can discard that private generation. After a successful replacement, existing readers pin the old generation. Releasing the last pin queues the file for deletion. Writer maintenance drains the queue during flush, checkpoint, DDL and writable close. An idle collection can retain the file and its disk charge until the next maintenance pass.

When a segment also has a scalar inverted index, sealing prepares its RocksDB snapshot in `fts.scalar.<block_id>/db`. A manifest block flag selects this layout. Older blocks resolve to `scalar.index.<block_id>.rocksdb`. The writer exclusively creates the new parent and syncs its ownership marker before building the snapshot. Writable recovery can then reclaim an unpublished copy even if the collection still has its legacy manifest. Recovery leaves unmarked directories alone, including an empty directory left by interruption between directory creation and marking.

On writable reopen, the collection clears abandoned scratch before replay starts. Recovery uses the committed manifest to find unreferenced published files.

The manifest commit and the WAL checkpoint must agree on the active writer and row frontier. If publication is uncertain, reopen resolves the committed generation before the next write. The format tests cover both storage backends, and the publication tests exercise failures before and after the rename.
