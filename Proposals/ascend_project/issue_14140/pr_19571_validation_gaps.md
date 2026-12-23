# PR #19571 现有验证、完整验证缺口及 MTP/Layerwise 范围分析

> 分析对象：[PR #19571](https://github.com/vllm-project/vllm-ascend/pull/19571)

## 一、#19571 已经验证了什么

先承认已有覆盖，避免把已有工作误判为空白：

- CPU 测试覆盖同步、异步、空分片、不均匀分片、部分失败和非法返回。
- Ascend 950PR 上做过真实 HCCL + Memcache worker 测试。
- 覆盖了单层合成 MLA、device SDMA、TP2/TP4。
- 验证了字节一致性、key 归属、缺失 key 和 backend 异常。
- 给出了 worker 读路径的 P50 性能数据。

这些足以证明**原型可行**，不足以证明**完整功能可交付**。

## 二、距离完整验证还缺什么

| 维度 | 当前证据 | 还需要补充 |
| --- | --- | --- |
| 池化后端 | Memcache 真机 | Mooncake 真机读写、命中、性能和失败回归；其他被排除后端至少验证 guard 和原路径 |
| 模型 | 单层合成 MLA | 真实 MLA 模型的端到端推理、长序列和多并发；非 MLA 回归 |
| 读取路径 | 同步、异步 non-layerwise | layerwise、shared-pool 等路径的功能回归；若宣称支持去重，还要重新实现和测收益 |
| TP | TP2、TP4 | TP8，并补齐 Issue 指定的完整 TP=2/4/8 对照 |
| 并行拓扑 | 基本限定 PCP=DCP=1 | PP、PCP、DCP、TP mismatch，以及这些配置下不误进新路径、原池化正常 |
| 部署形态 | 单 worker 读路径 | 单机池化、PD 分离、producer/consumer、P/D 同 TP 和不同 TP、跨机场景 |
| MTP | 没有专门证据 | target/draft KV、lookahead hash、draft 层存取、MTP 开关前后精度和池命中 |
| 正确性 | KV 字节对拍 | 全模型输出、精度集、logprob/答案检查，以及 preemption、chunked prefill、partial hit |
| 池化语义 | 合成数据读写 | 真实请求下的 PUT 成功、外部 hit > 0、重复请求命中、失效与重算、lease 生命周期 |
| 性能 | worker P50 | `start_load_kv` 分段成本、端到端 TTFT、吞吐、p50/p90、不同并发及 HBM 开销 |
| 稳定性 | 两轮 worker 测试 | 多请求压力、异步 group 重复创建/销毁、异常后恢复、长时间运行 |

### 特别需要注意组合场景

完整验证不能只把每个开关单独测一次，还要覆盖高风险组合，例如：

- MLA + MTP + Memcache/Mooncake；
- MLA + MTP + layerwise + prefetch；
- PD 分离 + 同 TP / TP mismatch；
- layerwise + 多 cache group / draft cache；
- 异步加载 + 多请求连续调度 + 异常注入；
- TP8 + 16K/64K + 多并发；
- DCP/PCP/KVPP/shared-pool 下确认走原路径且读写正常。

不一定需要所有维度做无差别全排列，但**改动影响到的组合必须有明确覆盖关系**，不能只测最简单的单维场景。

### 当前性能结果也没有满足“无劣化”

#19571 自报结果中：

- TP2 的 32K/64K 等场景明显退化；
- TP4 的短序列也存在退化；
- 只有部分 TP4、中长序列场景收益比较稳定。

所以现有结果只能说明“找到了部分有益区间”。如果验收要求开启后没有劣化，还需要：

1. 继续降低固定开销；或者
2. 明确按 TP、长度、backend 等条件限制启用范围，并证明禁用场景精确回到原路径。

“增加一个默认关闭的开关”可以控制风险，但不能替代对目标场景的收益证明。

## 三、MTP、layerwise 和去重是什么关系

可以把三者理解为三个正交维度：

| 概念 | 决定什么 |
| --- | --- |
| MTP | 计算和缓存哪些内容：target/draft、lookahead、draft KV |
| layerwise | 什么时候、以什么粒度搬数据：逐层、prefetch、与计算 overlap |
| 读侧去重 | 谁负责从池里读，以及如何分发到各 TP rank |

因此：

- MTP 不决定是否能去重；
- layerwise 也不决定是否能去重；
- 真正决定能否去重的是：**这份 KV 是否在各 rank 间复制，以及各 rank 是否需要相同的完整数据。**

如果 MTP 的 draft KV 也是 TP 复制的，原则上同样可以去重；如果 draft 使用不同的 cache 类型、所有权或 key 结构，就必须单独判断，不能因为它跟 MLA target 一起运行就直接合并。

## 四、为什么当前都只考虑 non-layerwise

因为 non-layerwise 的实现相对直接：

```text
一个请求
  → 一次构造多层 key/address 列表
  → 一次分片 GET
  → 一次或少数几次 all-gather
  → 回写后统一完成
```

而当前 layerwise 的实现不同：

- `LayerwiseKVPoolWorker.start_load_kv()` 本身是 no-op；
- 实际任务在 metadata bind 阶段准备；
- 在逐层 hook 和接收线程中提交；
- 还包含首层/滚动 prefetch、相邻层合并、事件等待和 buffer 复用。

如果做 layerwise 去重，需要额外解决：

1. 每层各 rank 是否有相同 key 计划和集合并顺序；
2. 多层 prefetch 时，多个 all-gather 如何排序；
3. 接收 buffer 在前一层未消费时能否复用；
4. HCCL stream 与 attention、backend 拷贝 stream 怎样衔接；
5. 每层都增加集合并是否会抵消去重收益；
6. MTP target/draft 的层范围和 cache group 是否一致。

所以作者先将 layerwise 排除，是为了控制实现复杂度，**不是证明 layerwise 不需要或不能做去重**。

最终验收应区分两句话：

- **“layerwise 保持原路径且无回归”**：这是兼容性验证。
- **“layerwise 也完成了读侧去重并有性能收益”**：这是另一项功能与性能验证。

当前两个 PR 都没有完成第二项；第一项也需要通过完整回归证据确认，不能只依据 guard 代码就默认成立。
