# 可检索的 FTS 写入段

## 格式选择

新集合首次拥有 FTS 字段时启用 run writer，包括通过 DDL 给普通列创建第一个 FTS 索引的情况。旧集合重开、写入和切段时沿用已提交的 RocksDB 格式。首次 optimize 从 RocksDB 快照逐字段生成 run，提交新 writer 和 WAL epoch，并将已有的 RocksDB 封存段转换为 V1 格式。重开时按 manifest 中每个段的描述符选择 reader。

run 与封存文件使用相同的字段编码。run 保存局部行号及其在父段中的起点，封存文件则覆盖完整段。打开文件时校验身份及行域。Windows 发布使用 NTFS 的目录同步能力。

## 写入与检索

writer 在追加数据库 WAL 前完成整行所有 FTS 字段的分词和资源准入。成功应用后即可检索。字段缺失或分词结果为空也会推进行号。单个文档超过活动缓冲容量时，writer 在段目录内进行有界外排。

查询按父段行号顺序读取 active、尚在编码的 frozen 和不可变 run。BM25 使用父段汇总的文档数、词元总数和文档频率。每个 run 的词典首尾键限定可出现的首字节，检索一个词时可以跳过范围不相交的 run。范围完全重叠时仍需查询全部 run。posting 游标根据父段统计计算分数上界，在不含该词的行域返回零上界。短语查询直接复用已定位的子游标读取位置。

Collection 查询在读取 run 格式写段期间持有共享写锁。一次查询可能同时持有轮换前的 active 和 frozen。共享预算容纳这两份缓冲及编码中的下一份冻结缓冲。多个快照同时持有更多缓冲、耗尽额度时会返回资源错误。

## Flush、checkpoint 与封存

flush 轮换 active 后，将冻结的数据提交给进程共享的 optimize 线程池。每个集合分别限制一个 flush 和一个 merge 作业。run 数达到硬上限时，前台等待合并完成。关闭 writer 会等待未完成的文件操作。

checkpoint 提交的 manifest 绑定 run 列表、行号上界、schema 和下一代 WAL。提交成功后才退休旧 epoch 与 run，已有读者可以继续使用原文件。准备失败时保留上一版 checkpoint。提交结果不确定时，通过重开解析已生效的版本。

单个 run 封存时复制经过校验的 section。多个 run 封存时按字段校验并合并输入，保留文档长度、位置和父段统计量。不可变文件的发布与验证见[封存索引说明](fts-custom-index-v1-implementation.md)。
