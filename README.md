<p align="right">
  English | <a href="./README_CN.md">中文</a>
</p>

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://zvec.oss-cn-hongkong.aliyuncs.com/logo/github_log_2.svg" />
    <img src="https://zvec.oss-cn-hongkong.aliyuncs.com/logo/github_logo_1.svg" width="400" alt="zvec logo" />
  </picture>
</div>

<p align="center">
  <a href="https://codecov.io/github/alibaba/zvec"><img src="https://codecov.io/github/alibaba/zvec/graph/badge.svg?token=O81CT45B66" alt="Code Coverage"/></a>
  <a href="https://github.com/alibaba/zvec/actions/workflows/01-ci-pipeline.yml"><img src="https://github.com/alibaba/zvec/actions/workflows/01-ci-pipeline.yml/badge.svg?branch=main" alt="Main"/></a>
  <a href="https://github.com/alibaba/zvec/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License"/></a>
  <a href="https://github.com/alibaba/zvec/releases/latest"><img src="https://img.shields.io/github/v/release/alibaba/zvec?label=release" alt="Latest Release"/></a>
</p>

<p align="center">
  <a href="https://trendshift.io/repositories/20830" target="_blank"><img src="https://trendshift.io/api/badge/repositories/20830" alt="alibaba%2Fzvec | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

<p align="center">
  <a href="https://zvec.org/en/docs/db/quickstart/">🚀 <strong>Quickstart</strong> </a> |
  <a href="https://zvec.org/en/">🏠 <strong>Home</strong> </a> |
  <a href="https://zvec.org/en/docs/db/">📚 <strong>Docs</strong> </a> |
  <a href="https://zvec.org/en/docs/db/benchmarks/">📊 <strong>Benchmarks</strong> </a> |
  <a href="https://deepwiki.com/alibaba/zvec">🔎 <strong>DeepWiki</strong> </a> |
  <a href="https://discord.gg/rKddFBBu9z">🎮 <strong>Discord</strong> </a> |
  <a href="https://x.com/ZvecAI">🐦 <strong>X (Twitter)</strong> </a>
</p>

**Zvec** is an open-source, in-process vector database — lightweight, lightning-fast, and designed to embed directly into applications. Battle-tested within Alibaba Group, it delivers production-grade, low-latency and scalable similarity search with minimal setup.

> [!Important]
> 🚀 **v0.9.0 Highlights**
>
> - **Broader platform support**: **RaBitQ** supports ARM64 on Linux, macOS, Android, and iOS, plus Intel Mac; **DiskANN** supports Intel Mac and Windows ARM64.
> - **Faster filtered search**: Accelerated range filtering and per-candidate predicate evaluation, reducing repeated reads, locking, and computation. Cached-prefix range-query benchmarks show approximately **6×** speedups.
> - **Lower build and query overhead**: Reduced memory usage during **DiskANN / IVF** builds and merges and selected **HNSW** builds, reducing peak memory by about **half** in tested workloads. Queries returning only IDs or a few fields are leaner, with improved cache and DiskANN query-memory management.
> - **Faster vector search and construction**: Accelerated eligible read-only **HNSW / Vamana** queries, **IVF** queries, and **Flat** batch queries, with roughly **2×** throughput in SIFT ID-and-score-only query benchmarks. Also optimized HNSW construction, FP16 / ARM NEON computation, and graph-search candidate management.
> - **Better code search**: Added the optional **`code` token filter**, which splits camelCase, acronyms, and snake_case identifiers so you can search by full names or component words.
> - **Leaner, more accurate Chinese search**: Reduced **Jieba** initialization time and memory usage, and fixed false matches caused by whitespace tokens.
> - **Richer features, stronger reliability**: **HNSW / IVF** support **PQ4/PQ8** with optional **OPQ**, the C API adds grouped vector queries, and Python offers more flexible segment and query configuration. Fixed issues with index maintenance, PQ / RaBitQ scores, concurrent reads, WAL recovery, and cross-platform compatibility.
>
> 👉 [Read the Release Notes](https://github.com/alibaba/zvec/releases/tag/v0.9.0)

[^query-performance]: Measured on GIST 1M with L2 distance, INT8 quantization, and HNSW on a 16-core Linux ARM64 system.

## 💫 Features

- **Blazing Fast**: Searches billions of vectors in milliseconds.
- **Simple, Just Works**: [Install](#-installation) and start searching in seconds. Pure local, no servers, no config, no fuss.
- **Dense + Sparse Vectors**: Support dense and sparse embeddings, multi-vector queries, and a rich selection of [vector index types](https://zvec.org/en/docs/db/concepts/vector-index/#vector-index-types) that scale from memory to disk.
- **Full-Text Search (FTS)**: Native keyword-based full-text search — query string fields with natural-language or structured expressions.
- **Hybrid Search**: Fuse vector similarity, full-text search, and structured filters in a single query for precise results.
- **Durable Storage**: Zvec syncs pending WAL records in the background every second by default. Set `CollectionOption(wal_sync_interval_ms=250)` for a 250 ms interval, or use `0` to disable periodic sync. Call `collection.sync_wal()` to sync the active WAL file immediately. On POSIX systems, the first sync with pending records after opening a WAL for writing also syncs its parent directory. A power failure can lose writes that are still waiting for sync.
  - If a WAL sync fails, further writes and syncs on that handle fail. Calling `close()` or `destroy()` reports the error and preserves the WAL. Close the collection if still open, fix the storage issue, then reopen it in read-write mode to replay the WAL. Only remove the collection directory manually if all handles are closed and you intend to discard all data.
- **Concurrent Access**: Multiple processes can read the same collection simultaneously; writes are single-process exclusive.
- **Runs Anywhere**: As an in-process library, Zvec runs wherever your code runs — notebooks, servers, CLI tools, or even edge devices.

## 📦 Installation

Zvec offers SDKs in multiple languages. The Zvec team maintains the official ones; community projects maintain theirs independently, so check their release notes before upgrading:

| Language | Install / Dependency | Source | Maintainer |
| --- | --- | --- | --- |
| [C / C++](https://github.com/alibaba/zvec/releases) | `#include <zvec/c_api.h>` | [c_api.h](https://github.com/alibaba/zvec/blob/main/src/include/zvec/c_api.h) | Zvec team |
| [Python](https://pypi.org/project/zvec/) | `pip install zvec` | [python/zvec](https://github.com/alibaba/zvec/tree/main/python/zvec) | Zvec team |
| [Node.js](https://www.npmjs.com/package/@zvec/zvec) | `npm install @zvec/zvec` | [zvec-node](https://github.com/zvec-ai/zvec-node) | Zvec team |
| [Go](https://pkg.go.dev/github.com/zvec-ai/zvec-go) | [Installation guide](https://github.com/zvec-ai/zvec-go#installation) | [zvec-go](https://github.com/zvec-ai/zvec-go) | Zvec team |
| [Rust](https://crates.io/crates/zvec-rust) | `cargo add zvec-rust` | [zvec-rust](https://github.com/zvec-ai/zvec-rust) | Zvec team |
| [Java](https://central.sonatype.com/artifact/org.zvec/zvec-java) | `org.zvec:zvec-java` (Maven) | [zvec-java](https://github.com/zvec-ai/zvec-java) | Zvec team |
| [Dart / Flutter](https://pub.dev/packages/zvec) | `flutter pub add zvec` | [zvec-dart](https://github.com/zvec-ai/zvec-dart) | Zvec team |
| [.NET / C#](https://www.nuget.org/packages/Zvec) | `dotnet add package Zvec` | [zvec-dotnet](https://github.com/thebitbrine/zvec-dotnet) | Community · [@thebitbrine](https://github.com/thebitbrine) |
| [.NET / C#](https://www.nuget.org/packages/ZVec.NET) | `dotnet add package ZVec.NET --prerelease` | [AdamSystems.ZVec.NET](https://github.com/ahmedSamir50/AdamSystems.ZVec.NET) | Community · [@ahmedSamir50](https://github.com/ahmedSamir50) |
| [Elixir](https://hex.pm/packages/zvex) | `{:zvex, "~> 0.4"}` | [zvex](https://github.com/edlontech/zvex) | Community · [@ycastorium](https://github.com/ycastorium) |

Building a binding for another language? Start from the C API above and open an issue — bindings live in their own repositories, and we will list yours here.

Searching code or documents? Try **[zvec-grep](https://github.com/zvec-ai/zvec-grep)** (`zg`) — a local-first search CLI that unifies ripgrep, BM25, and vector search, built for humans and AI agents.

Prefer a visual tool? Try **[Zvec Studio](https://github.com/zvec-ai/zvec-studio)** to browse data and debug queries — no code required.

### ✅ Cross-Platform Support

**Linux · macOS · Windows · Android · iOS**

Zvec supports all major platforms — from servers and desktops to mobile devices.<br>
For more details, please see the [platform support documentation](https://zvec.org/en/docs/db/platforms/).

### 🛠️ Building from Source

If you prefer to build Zvec from source, please check the [Building from Source](https://zvec.org/en/docs/db/build/) guide.

## ⚡ One-Minute Python Example

```python
import zvec

# Define collection schema
schema = zvec.CollectionSchema(
    name="example",
    vectors=zvec.VectorSchema("embedding", zvec.DataType.VECTOR_FP32, 4),
)

# Create collection
collection = zvec.create_and_open(path="./zvec_example", schema=schema)

# Insert documents
collection.insert([
    zvec.Doc(id="doc_1", vectors={"embedding": [0.1, 0.2, 0.3, 0.4]}),
    zvec.Doc(id="doc_2", vectors={"embedding": [0.2, 0.3, 0.4, 0.1]}),
])

# Search by vector similarity
results = collection.query(
    zvec.Query(field_name="embedding", vector=[0.4, 0.3, 0.3, 0.1]),
    topk=10
)

# Results: list of {'id': str, 'score': float, ...}, sorted by relevance
print(results)
```

## 📈 Performance at Scale

Zvec delivers exceptional speed and efficiency, making it ideal for demanding production workloads.

<img src="https://zvec.oss-cn-hongkong.aliyuncs.com/qps_10M.svg" width="800" alt="Zvec Performance Benchmarks" />

For detailed benchmark methodology, configurations, and complete results, please see our [Benchmarks documentation](https://zvec.org/en/docs/db/benchmarks/).

## 🤝 Join Our Community

<div align="center">

<div align="center">

| 💬 DingTalk | 📱 WeChat | 🎮 Discord | X (Twitter) |
| :---: | :---: | :---: | :---: |
| <img src="https://zvec.oss-cn-hongkong.aliyuncs.com/qrcode/dingding.png" width="150" alt="DingTalk QR Code"/> | <img src="https://zvec.oss-cn-hongkong.aliyuncs.com/qrcode/wechat.png?v3" width="150" alt="WeChat QR Code"/> | [![Discord](https://img.shields.io/badge/Discord-Join%20Server-5865F2?style=for-the-badge&logo=discord&logoColor=white)](https://discord.gg/rKddFBBu9z) | [![X (formerly Twitter) Follow](https://img.shields.io/twitter/follow/ZvecAI)](<https://x.com/ZvecAI>) |
| Scan to join | Scan to join | Click to join | Click to follow |

</div>

</div>

## ❤️ Contributing

We welcome and appreciate contributions from the community! Whether you're fixing a bug, adding a feature, or improving documentation, your help makes Zvec better for everyone.

Check out our [Contributing Guide](./CONTRIBUTING.md) to get started!
