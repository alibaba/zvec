<p align="right">
  <a href="./README.md">English</a> | 中文
</p>

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://zvec.oss-cn-hongkong.aliyuncs.com/logo/github_log_2.svg" />
    <img src="https://zvec.oss-cn-hongkong.aliyuncs.com/logo/github_logo_1.svg" width="400" alt="zvec logo" />
  </picture>
</div>

<p align="center">
  <a href="https://codecov.io/github/alibaba/zvec"><img src="https://codecov.io/github/alibaba/zvec/graph/badge.svg?token=O81CT45B66" alt="代码覆盖率"/></a>
  <a href="https://github.com/alibaba/zvec/actions/workflows/01-ci-pipeline.yml"><img src="https://github.com/alibaba/zvec/actions/workflows/01-ci-pipeline.yml/badge.svg?branch=main" alt="Main"/></a>
  <a href="https://github.com/alibaba/zvec/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="许可证"/></a>
  <a href="https://github.com/alibaba/zvec/releases/latest"><img src="https://img.shields.io/github/v/release/alibaba/zvec?label=release" alt="最新版本"/></a>
</p>

<p align="center">
  <a href="https://trendshift.io/repositories/20830" target="_blank"><img src="https://trendshift.io/api/badge/repositories/20830" alt="alibaba%2Fzvec | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

<p align="center">
  <a href="https://zvec.org/zh/docs/db/quickstart/">🚀 <strong>快速开始</strong> </a> |
  <a href="https://zvec.org/zh/">🏠 <strong>主页</strong> </a> |
  <a href="https://zvec.org/zh/docs/db/">📚 <strong>文档</strong> </a> |
  <a href="https://zvec.org/zh/docs/db/benchmarks/">📊 <strong>性能报告</strong> </a> |
  <a href="https://deepwiki.com/alibaba/zvec">🔎 <strong>DeepWiki</strong> </a> |
  <a href="https://discord.gg/rKddFBBu9z">🎮 <strong>Discord</strong> </a> |
  <a href="https://x.com/ZvecAI">🐦 <strong>X (Twitter)</strong> </a>
</p>

**Zvec** 是一款开源的嵌入式(进程内)向量数据库 — 轻量、极速，可直接嵌入应用程序。以极简的配置提供生产级、低延迟、可扩展的向量检索能力。

> [!IMPORTANT]
> 🚀 **v0.9.0 更新亮点**
>
> - **平台支持更广**：**RaBitQ** 支持 Linux、macOS、Android、iOS 的 ARM64 平台及 Intel Mac；**DiskANN** 支持 Intel Mac 和 Windows ARM64。
> - **Filter 性能重点升级**：范围筛选与逐候选过滤双线提速，减少重复读取、加锁和条件计算。累计前缀范围查询基准中提速约 **6 倍**。
> - **建图与查询开销更低**：降低 **DiskANN / IVF** 建图与合并、部分 **HNSW** 建图的内存开销，测试场景下峰值内存降低约 **一半**；仅需 ID 或少量字段的查询更轻量，并改善缓存与 DiskANN 查询内存管理。
> - **向量检索与建图更快**：加速只读 **HNSW / Vamana** 查询、**IVF** 查询和 **Flat** 批量查询，SIFT 数据上仅返回 ID 与分数的查询基准中吞吐约翻倍；优化 HNSW 建图与 FP16 / ARM NEON 计算，减少图搜索中的候选管理开销。
> - **代码搜索更好用**：新增可选的 **`code` 分词过滤器**，支持拆分驼峰、缩写和下划线标识符，既能搜完整名称，也能搜组成词。
> - **中文搜索更轻、更准确**：降低 **Jieba** 初始化时间与内存占用，修复空格造成的错误匹配。
> - **功能更丰富，运行更稳定**：**HNSW / IVF** 支持 **PQ4、PQ8** 和可选 **OPQ**，C API 新增分组向量查询，Python 提供更灵活的分段与查询配置；修复索引维护、PQ / RaBitQ 分数、并发读取、WAL 恢复及跨平台兼容问题。
>
> 👉 [查看更新日志](https://github.com/alibaba/zvec/releases/tag/v0.9.0)


## 💫 核心特性

- **极致性能**：毫秒级响应，轻松检索数十亿级向量。
- **开箱即用**：[安装](#-安装)后即刻开始搜索，纯本地运行，无需服务器、无需配置、零门槛。
- **稠密 + 稀疏向量**：支持稠密向量、稀疏向量与多向量查询，以及从内存到磁盘、丰富多样的[向量索引类型](https://zvec.org/zh/docs/db/concepts/vector-index/#向量索引类型)。
- **全文检索（FTS）**：原生的基于关键词的全文检索——使用自然语言或结构化表达式检索字符串字段。
- **混合检索**：在单次查询中融合向量语义、全文检索与标量过滤，获得精确结果。
- **持久化存储**：默认每秒在后台同步待落盘的 WAL 记录。可用 `CollectionOption(wal_sync_interval_ms=250)` 将间隔设为 250 毫秒，设为 `0` 可关闭定时同步。调用 `collection.sync_wal()` 可立即同步当前 WAL 文件。在 POSIX 系统上，每次以可写方式打开 WAL 后，首次同步待落盘记录时也会同步其父目录。断电可能导致尚未同步的写入丢失。
  - WAL 同步失败后，当前句柄上的后续写入和同步都会失败。调用 `close()` 或 `destroy()` 会返回错误并保留 WAL。若集合仍处于打开状态，请先关闭集合，排除存储故障后再以读写模式重新打开，回放 WAL。仅在已关闭所有句柄且确定要丢弃全部数据时，才可手动删除集合目录。
- **并发访问**：支持多进程同时读取同一个 Collection；写入为单进程独占模式。
- **进程内运行**：无需单独部署服务，纯进程内运行。Notebook、高性能服务器、CLI 工具、边缘设备 — 随处可用。

## 📦 安装

Zvec 提供多语言 SDK。官方 SDK 由 Zvec 团队维护；社区 SDK 由各项目独立维护，升级前请查看对应仓库的发布说明：

| 语言 | 安装 / 依赖 | 源码 | 维护方 |
| --- | --- | --- | --- |
| [C / C++](https://github.com/alibaba/zvec/releases) | `#include <zvec/c_api.h>` | [c_api.h](https://github.com/alibaba/zvec/blob/main/src/include/zvec/c_api.h) | Zvec 团队 |
| [Python](https://pypi.org/project/zvec/) | `pip install zvec` | [python/zvec](https://github.com/alibaba/zvec/tree/main/python/zvec) | Zvec 团队 |
| [Node.js](https://www.npmjs.com/package/@zvec/zvec) | `npm install @zvec/zvec` | [zvec-node](https://github.com/zvec-ai/zvec-node) | Zvec 团队 |
| [Go](https://pkg.go.dev/github.com/zvec-ai/zvec-go) | [安装指南](https://github.com/zvec-ai/zvec-go/blob/main/README_CN.md#安装) | [zvec-go](https://github.com/zvec-ai/zvec-go) | Zvec 团队 |
| [Rust](https://crates.io/crates/zvec-rust) | `cargo add zvec-rust` | [zvec-rust](https://github.com/zvec-ai/zvec-rust) | Zvec 团队 |
| [Java](https://central.sonatype.com/artifact/org.zvec/zvec-java) | `org.zvec:zvec-java`（Maven） | [zvec-java](https://github.com/zvec-ai/zvec-java) | Zvec 团队 |
| [Dart / Flutter](https://pub.dev/packages/zvec) | `flutter pub add zvec` | [zvec-dart](https://github.com/zvec-ai/zvec-dart) | Zvec 团队 |
| [.NET / C#](https://www.nuget.org/packages/Zvec) | `dotnet add package Zvec` | [zvec-dotnet](https://github.com/thebitbrine/zvec-dotnet) | 社区 · [@thebitbrine](https://github.com/thebitbrine) |
| [.NET / C#](https://www.nuget.org/packages/ZVec.NET) | `dotnet add package ZVec.NET --prerelease` | [AdamSystems.ZVec.NET](https://github.com/ahmedSamir50/AdamSystems.ZVec.NET) | 社区 · [@ahmedSamir50](https://github.com/ahmedSamir50) |
| [Elixir](https://hex.pm/packages/zvex) | `{:zvex, "~> 0.4"}` | [zvex](https://github.com/edlontech/zvex) | 社区 · [@ycastorium](https://github.com/ycastorium) |

想为其他语言做绑定？从上面的 C API 入手并提个 issue——绑定放在各自仓库维护，我们会把你的项目收录到这里。

想搜索代码或文档？试试 **[zvec-grep](https://github.com/zvec-ai/zvec-grep)**（`zg`）— 本地优先的搜索 CLI，统一 ripgrep、BM25 与向量检索，为人类与 AI Agent 而设计。

想要图形界面？试试 **[Zvec Studio](https://github.com/zvec-ai/zvec-studio)**，零代码浏览数据与调试查询。

### ✅ 全平台支持

**Linux · macOS · Windows · Android · iOS**

Zvec 提供全平台支持，覆盖服务器、桌面和移动设备。<br>
如需了解更多细节，请查阅[平台支持文档](https://zvec.org/zh/docs/db/platforms/)。

### 🛠️ 源码构建

如需从源码构建 Zvec，请参考[源码构建指南](https://zvec.org/zh/docs/db/build/)。

## ⚡ 一分钟上手（Python）

```python
import zvec

# 定义 collection schema
schema = zvec.CollectionSchema(
    name="example",
    vectors=zvec.VectorSchema("embedding", zvec.DataType.VECTOR_FP32, 4),
)

# 创建 collection
collection = zvec.create_and_open(path="./zvec_example", schema=schema)

# 插入 documents
collection.insert([
    zvec.Doc(id="doc_1", vectors={"embedding": [0.1, 0.2, 0.3, 0.4]}),
    zvec.Doc(id="doc_2", vectors={"embedding": [0.2, 0.3, 0.4, 0.1]}),
])

# 向量相似度检索
results = collection.query(
    zvec.Query(field_name="embedding", vector=[0.4, 0.3, 0.3, 0.1]),
    topk=10
)

# 查询结果：按相关性排序的 {'id': str, 'score': float, ...} 列表
print(results)
```

## 📈 极致性能

Zvec 提供极致的速度和效率，能够轻松应对高要求的生产环境负载。

<img src="https://zvec.oss-cn-hongkong.aliyuncs.com/qps_10M.svg" width="800" alt="Zvec 性能基准测试" />

有关具体的测试方法、配置及完整结果，请参阅[性能报告](https://zvec.org/zh/docs/db/benchmarks/)。

## 🤝 加入社区

<div align="center">

| 💬 钉钉群 | 📱 微信群 | 🎮 Discord | X (Twitter) |
| :---: | :---: | :---: | :---: |
| <img src="https://zvec.oss-cn-hongkong.aliyuncs.com/qrcode/dingding.png" width="150" alt="钉钉二维码"/> | <img src="https://zvec.oss-cn-hongkong.aliyuncs.com/qrcode/wechat.png?v3" width="150" alt="微信二维码"/> | [![Discord](https://img.shields.io/badge/Discord-Join%20Server-5865F2?style=for-the-badge&logo=discord&logoColor=white)](https://discord.gg/rKddFBBu9z) | [![X (formerly Twitter) Follow](https://img.shields.io/twitter/follow/ZvecAI)](<https://x.com/ZvecAI>) |
| 扫码加入 | 扫码加入 | 点击加入 | 点击关注 |

</div>

## ❤️ 参与贡献

非常欢迎来自社区的每一份贡献！无论是修复 Bug、新增功能，还是完善文档，都将让 Zvec 变得更好。

请查阅我们的[贡献指南](./CONTRIBUTING.md)开始参与！
