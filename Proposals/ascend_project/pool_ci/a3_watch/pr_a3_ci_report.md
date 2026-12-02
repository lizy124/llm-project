# PR #20757 A3 KV Pool 看护 CI 问题定位报告

- PR: https://github.com/vllm-project/vllm-ascend/pull/20757
- 分支: `feat/pool-watch-pr-full`
- 当前 head: `f2dfeb0d6`（6 个 commit：`befc68ee2` helpers、`3fcc62b79` 五条四卡接入、`17efd8968` DP acceptance、`59f8a7312` 32K/16 并发性能口径、`4efcc1fff` A/B 命中与 token diff 诊断、`f2dfeb0d6` 6 号改为 4 卡 DSA-PCP 并删除 8 卡用例）
- 基线: rebase 到 upstream/main `03f69b977`（PR 只改 11 个测试/CI 文件，未改 `vllm_ascend/**`、未改 P6 原用例）
- 报告时间: 2026-11-21（UTC）
- 结论适用范围: `vllm@c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15`（main pin）与 `vllm@v0.33.0`（release pin）

## 1. 结论摘要

| 用例 | 场景 | 标签 | 现象 |
| --- | --- | --- | --- |
| P1 `test_deepseek_v4_w4a8_tp4_basic_greedy` | TP4+EP，mooncake layerwise，MTP1 | H3 已关闭；A/B token 对照已关闭（诊断完成） | 冷/热在第 14 个生成 token 分叉，无池对照腿完全复现；A/B 诊断：两腿命中均 16,384，但 16 个生成 token 中 13 个确定性不同（`first_diff=16396`），prompt 段完全一致 → MTP 命中路径不可 bitwise 比较（§3.1） |
| P3 `test_deepseek_v4_dspark_spec_decoding_dp4_full_graph` | DP2×TP2，memcache，DSpark | POOL_DEFECT | R2 正确、R3 两个 DP 副本同时退化为 `5`、额外一轮 R5 又恢复 `7391` |
| P5 `test_deepseek_v4_dspark_pp_accuracy` | PP2×TP2，mooncake | PASS（非 layerwise） | 非 layerwise 双 pin PASS（main +6.98%、v0.33 +7.58%，命中 16,384）；开 layerwise 后两 pin 均 H1 `hits Δ0`，已回退（§3.9） |
| P6 `test_deepseek_v4_dsa_pcp_mtp_full_decode_only` | TP2×PCP2，MTP | 由 6 号新用例取代（原文件不改） | acceptance 门槛在 `max_num_seqs=4` 标定，提并发后不能做门禁；改为本项目自写 A/B 的 4 卡 DSA-PCP 池化用例，非 layerwise 双 pin PASS（§3.8、§3.9） |
| P10 `test_qwen38_pp_mtp_prefix_cache` | PP2×TP2，memcache，hybrid align | POOL_DEFECT（根因已确认） | Mamba align group 从不落池 + attention group 保存延迟，二者叠加导致 R2/R3 命中恒为 0 |
| P11 `test_glm53flash_tp4_pool` | TP4+EP dummy，memcache，hybrid align | 未取得结论 | 所在分片被 P1 的 mooncake TE 启动失败 hang 挤占，尚未跑完 |

P1/P3/P10 的失败值在 main pin 与 v0.33.0 上逐 token 一致，属确定性失败；本 PR 的改动只有测试与耗时估算。其中：

- **P1 已通过 B 腿对照排除池的嫌疑**（无池的本地 prefix cache 也出现完全相同的分叉），属 H3 口径与 MTP 不兼容；
- **P3、P10 仍然指向 `vllm_ascend` 的池路径**（P3 间歇性加载损坏；P10 hybrid align 保存/查询 0 命中）。

## 2. 看护口径（硬约束，未改动）

- 精度：R1 冷写 → R2/R3 池命中 → R4 异 key 不命中；H1 有命中、H2 精确命中 token、H3 冷/热逐 token 一致。
- 性能：预热 2 轮 × 2 条 + 1s settle + 正式 32 条（并发 16、2 波、`max_num_seqs=32`）；单前缀、90% 部分命中（DSV4 命中 32,768 / prompt 36,408；P10 28,672 / 31,857；P11 28,800 / 32,000）；只算 input throughput = `32 × prompt_tokens / 正式段墙钟`；A 腿吞吐 ≥ 0.85×B，否则 POOL_DEFECT。2026-11-20 起不再统计 TTFT，也不再做 16 轮采样/去 3 对 3/离散度过滤。
- 标签：A 断言失败 → POOL_DEFECT；B 控制组失败 → CONTROL_DEFECT；引擎/Store/性能离散 → ENV_BLOCKED；B 共享 accuracy 失败 → TEST_DEFECT。
- 只改本 PR 的测试文件与 `estimated_times`；不改 `tests/ut/**`、`vllm_ascend/**`、A5/Nightly 与 CI workflow；不加 skip/xfail。P6 的 MTP acceptance 用例文件保持基线，由新增的 4 卡 DSA-PCP 池化用例取代其看护职责。
- 精度 prompt（2026-11-20 起）：事实句 `The secret number is 8.` 在被缓存前缀内均匀出现 10 次（11 段等长 padding，最后一次事实与问题之间仍隔一段 padding），总 token 数保持各用例目标值；R1/R2/R3 答案均为 `8`。§3 中的历史日志仍是旧 prompt（7391）的产物，保留作为证据。

## 3. 逐用例证据与判断

### 3.1 P1：layerwise 命中后尾 token 分叉（确定性）

```
[dsv4-tp4-layerwise R2 replica0] H3 failed: silent data corruption
len(cold)=16417 len(hit)=16417 num_diff=3 first_diff=16414
cold_tail=[8817, 418, 270, 8613, 1167, 28, 223, 30793]
hit_tail =[8817, 418, 270, 8613, 1167, 16, 539, 7805]
```

- 16417 = 16401 prompt + 16 生成；前 16414 个 token（含 13 个生成 token）完全一致，仅最后 3 个生成 token 不同。
- H1/H2 通过（命中 16384 token 符合 `expected_hit_token_count`），说明池内数据“存在且完整”。
- 两个 vLLM pin 上 `num_diff/first_diff/tail` 完全相同 → 不是随机抖动，而是确定性的数值路径差异。

**对照实验结果（决定性证据）**：B 腿（**无池**，仅本地 prefix cache）的冷启动 vs 本地命中同样分叉，且分叉位置与尾部 token 完全一致：

```
[kv_control] B-leg cold != local-hit outputs: replica0 len=16417/16417 first_diff=16414
left_tail=[8817, 418, 270, 8613, 1167, 28, 223, 30793]
right_tail=[8817, 418, 270, 8613, 1167, 16, 539, 7805]
```

结论：**分叉与 KV 池无关**，是“前缀复用（本地或池）+ MTP”在当前产品代码上的固有行为——命中路径只重算最后 17 个 prompt token，attention kernel 的 tiling/累加顺序与整段 prefill 不同，13 步后遇到近 tie 的 argmax 翻转，且完全确定。同目录 P3 已因同样原因关闭 H3（`check_output=False`，注释写明 “DSpark cold/hit outputs differ deterministically”）。

因此 P1 的正确归属是 **TEST_DEFECT 性质**（H3 的逐 token 口径与 MTP 不兼容），不是 POOL_DEFECT。

**口径决策（2026-11-20）**：P1 关闭 H3（`check_output=False`），保留 H1/H2（精确命中 16384）、R4、答案 7391，以及 **A 命中轮 vs B 本地命中轮的逐 token 对照**（`token_identity=True`）。后者仍是能抓池污染的判据：如果池加载坏了，A 的命中输出会与 B 的本地命中输出不同。该改动已写入测试与 `pr_a3.md`。

**附带发现：P1 的“hang”根因**——A 腿 EngineCore 启动时 mooncake `TransferEngine initialization failed with ret_value: -1`（`mooncake_backend._setup_store_kwargs`），EngineCore 死亡后 pytest 进程不退出，直到 job 120 分钟取消。3 个“hang”job 全部是该错误（见 §3.6）。

### 3.2 P3：R3 命中数据瞬时损坏（间歇）

```
[kv_control] B-leg cold == local-hit outputs
[kv_pool_diag] extra_round answers=['7391','7391'] diff_vs_cold=replica0 len=16417/16417 first_diff=16405 ...
[dsv4-dp2-memcache R3] answer mismatch: ['5','5'] != '7391'
texts=[' 5. \nAnswer: The secret number is 5. \nThe secret', ' 5. \nAnswer: The secret number is 5. \nThe secret']
```

- B 腿（无池、本地 prefix cache）冷启动与本地命中的输出 **逐 token 完全一致**，证明本地前缀缓存路径没有数值问题。
- A 腿 R1/R2 答案正确；R3 两个 DP 副本同时输出相同的退化重复文本（`5`）；R4（异 key）之后追加的第 5 轮又恢复正确 `7391`。
- 说明：池内数据并未被永久破坏（R5 正确），也不是“第一次加载就坏”（R2 正确）。这是加载路径上的**间歇性**数据损坏，且两个 DP 副本读到同样坏数据 → 更像共享 store/加载时序问题，而不是单卡随机错误。
- Memcache `put/get` 均无 error code、无 “Failed to get/put” 日志；H1/H2 在 R2、R3 均通过（命中 token 数正确），说明调度器侧计数正常，坏在 **拷贝后的内容**或 **DSpark draft 侧状态**。

判断：POOL_DEFECT（非 layerwise memcache + DSpark 的加载路径间歇损坏）。下一步需要在 `KVTransferThread._handle_request`（`m_store.get` 前后）与 DSpark draft 的 KV 恢复点做插桩，确认坏的是 target KV 还是 draft KV。

### 3.3 P10：hybrid align 命中数为 0（确定性）

```
[qwen38-pp2-mtp-memcache R2] H1 failed: no external hit (hits Δ0, queries Δ16403); expected 16128
[pool-debug] groups=[FullAttentionSpec 896x8, MambaSpec 896x8, MambaSpec 896x8, MambaSpec 896x8]
```

- `queries` 非 0 说明调度器确实发起了外部查询；`hits=0` 说明 `lookup_scheduler`（coordinator 路径）判定所有 group 均未命中。
- 历史诊断已确认：4 个 group 的 `block_size` 都是 896，`lcm=896`，`expected_hit_token_count=16128` 正确；本地 prefix cache（B 腿）正常；`mamba_cache_mode="align"`、`load_async=False`。
- 关键结构：`lookup_scheduler` 的 `_max_intersection_hit_position` / coordinator 的 `find_reachable_hit_tokens` 要求 **所有 cacheable group 在同一位置都命中**。只要 3 个 Mamba group 一条 key 都没写进去，即使 FullAttention group 的 18 条 key 都在，最终命中也会是 0。
- 因此最可能的分支是：**R1 保存时 Mamba（align）group 的 block id 全为 0 / 被 `skip_null_blocks` 或 `store_mask` 过滤，导致 Mamba group 未落池**；这也解释了“存在性正常但命中 0”和“两个 vLLM 版本一致”。

**运行时探针证据（已确认根因）**：在 P10 测试模块加临时探针（包装 `m_store.put/exists/get` 与 `lookup_scheduler`，打印每组 key 数与首个 key），并对 §3.7 的 upstream 回归加签名 shim 后，main pin 与 v0.33.0 两个 leg 结果完全一致：

```
# R2（R1 刚返回）
EXISTS keys=72 ...@group:0... hit=0
EXISTS keys=72 ...@group:1... hit=0
EXISTS keys=72 ...@group:2... hit=0
EXISTS keys=72 ...@group:3... hit=0
LOOKUP token_len=16128 groups=[0,1,2,3] hashes=18 hbm=0 -> 0
# 随后才出现 R1 的异步保存（注意：全部是 group:0）
PUT keys=4 ...@group:0...@eb35d9...
...
# R3（约 7 秒后）
EXISTS keys=72 ...@group:0... hit=72
EXISTS keys=72 ...@group:1... hit=0
EXISTS keys=72 ...@group:2... hit=0
EXISTS keys=72 ...@group:3... hit=0
LOOKUP token_len=16128 groups=[0,1,2,3] hashes=18 hbm=0 -> 0
```

两个 leg 的 PUT 统计完全一致：**48 次 PUT 全部是 `@group:0`，group 1/2/3（三个 Mamba align group）一次都没有**。

结论（两项产品侧问题）：

1. **Mamba align group 从不落池**（主因）：`_handle_stored_request` 中 Mamba group 的候选 block 全部被 `if block_id <= 0: continue` 丢弃（align 模式下 prefill 结束时 Mamba block table 仍是 null block），因此池里只有 FullAttention 的 key；而 `lookup_scheduler`/coordinator 要求所有 group 在同一位置都命中，最终永远返回 0。两个 vLLM pin 一致。
2. **Attention group 的保存是延迟的**（次因）：R1 返回后、R2 查询时 group 0 还是 `hit=0`，PUT 发生在 R2 的 step 期间；到 R3 才变成 72/72。即 prompt 保存没有在 `generate()` 返回前完成可见性（`wait_for_save` 没有 fence 住该保存）。这也解释了此前“2s settle”为什么无效——保存请求是在下一轮 step 才被发送线程处理，而不是按时间延迟。

### 3.4 P5：无池控制组双峰（ENV_BLOCKED）

```
B=perf samples unstable: (max-min)/mean=30.28% ...
samples_ms=[597.7, 592.2, 593.9, 587.0, 776.9, 777.5, 592.1, 780.4, 588.5, 780.5, 593.0, 583.7, 778.0, 593.4, 584.5, 584.5]
```

B 腿无池，仍出现 5 个 ~780ms 慢轮；按吞吐去掉 3 快 3 慢后仍保留 2 个慢轮 → 30.28%。属机器/调度周期性抖动，非池引入。已多次复现，按 ENV_BLOCKED 上报。

### 3.5 P6：边界噪声（ENV_BLOCKED）

三次结果：5.22%（A 腿）、5.97%（A 腿）、7.97%（v0.33 B 腿），当时按 5% 离散度门禁判 ENV_BLOCKED。事后分析确认是时间漂移噪声而非池化问题；性能口径现为“单前缀 + 预热 2 轮 × 2 条 + 正式 32 条（并发 16）+ 只比吞吐 0.85”，离散度检查已取消，本节数据仅作历史记录。

### 3.6 “hang”根因：mooncake TransferEngine 初始化失败，不是 P11

三个卡死 job 都是 **P1**（`test_deepseek_v4_w4a8_tp4_basic_greedy`）的分片，日志末尾一致：

```
(EngineCore pid=...) ERROR ... RuntimeError: TransferEngine initialization failed with ret_value: -1.
Restart the process before retrying.
  at mooncake_backend._setup_store_kwargs -> global_te.get_transfer_engine(local_hostname, device_name=None)
##[error]Executing the custom container implementation failed.
```

- job 135564666665（v0.33，12:53:48 起）、135604407137（main，14:04:29 起）、135610309525（诊断 run，14:18:14 起）都是在 P1 的 **A 腿 EngineCore 启动**阶段报 TransferEngine -1，之后 pytest 进程不退出，直到 120 分钟 job 取消。
- 这不是池 load 路径 hang，而是 1) mooncake/RoCE 的 TransferEngine 在本机间歇初始化失败（`ret_value: -1`），2) EngineCore 初始化失败后驱动侧没有 fail-fast，导致用例挂死并长期占用 A3 runner。
- 同一 job 内 P1 的 B 腿（无池）在 14:10:22 前已完成全部 perf 采样（22 轮 ~0.35s/轮），进一步证明 hang 发生在 A 腿引擎启动而非生成阶段。
- 三个 job 最终都在 **恰好 120 分钟** 被取消（14:45:51 / 15:56:57 / 16:15:31），说明 job 超时是生效的，只是 120 分钟太长。

### 3.7 新发现的 upstream 回归：`dummy_inputs_embeds` 签名不匹配（所有 MRV2 用例在 engine init 失败）

CI 的 `git rebase "$BASE_SHA"` 实际把 PR head rebase 到 **当前 main tip**（本次 job 的 `FIXED_BASE_SHA=2f41be5d8`），而不是 PR 的 rebase 基线 `03f69b977`。`2f41be5d8` 包含 2026-11-19 20:24 (+0800) 合入的：

```
9408a39a0 [BugFix] Fix fine-grained embedding TP hangs with idle DP ranks (#22200)
```

该 commit 给 `vllm_ascend/worker/v2/model_states/default.py` 新增了

```python
def dummy_inputs_embeds(self, num_tokens: int) -> torch.Tensor:
```

而固定 pin `vllm@c410543d9` 的 `vllm/v1/worker/gpu/model_runner.py:2080` 是这么调用的：

```python
inputs_embeds = self.model_state.dummy_inputs_embeds(
    input_batch.num_tokens_after_padding,
    input_ids if randomize_inputs else None,
)
```

两个位置参数 → 引擎初始化 `determine_available_memory` 的 dummy run 直接抛：

```
TypeError: AscendModelState.dummy_inputs_embeds() takes 2 positional arguments but 3 were given
RuntimeError: Engine core initialization failed.
```

影响：任何走 `AscendModelState`（含 `AscendMambaHybridModelState`）的 MRV2 用例在 engine init 就失败，**与 KV 池无关**。P10 本轮 ENV_BLOCKED、以及 P11 一直没机会独立开跑，都是这个回归导致的；此前（12:49/13:39/14:29）P10 的 H1=0 证据是在该 commit 进入 CI snapshot 之前采集的，仍然有效。

修复（main 侧一行）：`def dummy_inputs_embeds(self, num_tokens: int, input_ids: torch.Tensor | None = None)`，并把 `input_ids` 传给 `super().dummy_inputs_embeds(num_tokens, input_ids)`。诊断期间在 P10 测试模块 import 时加了临时 shim 绕过（会随诊断 commit 一起回退）。

### 3.8 6 号：4 卡 DSA-PCP MTP 池化用例（原 P6 文件保持基线）

最终用例：`tests/e2e/pull_request/four_card/context_parallel/pool/test_deepseek_v4_pool.py::test_deepseek_v4_dsa_pcp_mtp_pool_watch`

- 模型 `gdydems/DeepSeek-V4-Flash-w4a8-mtp`（W4A8），拓扑 **TP2×PCP2+EP（4 卡）**，memcache **非 layerwise**（`dram.size=5GB`/die，4 die → 20GB），MTP=3，`FULL_DECODE_ONLY` + capture `[16, 32]`；
- **A/B 两腿都由新文件自己构造**（A 带池、B 裸引擎），不把线上 `context_parallel/test_deepseek_v4.py` 当 B 腿；原文件一行不改；
- acceptance：绝对下限 `[0.52, 0.26, 0.12]`（两腿都查，基于 2 pin × A/B 实测：pos0 0.609–0.622、pos1 0.315–0.350、pos2 0.150–0.164，留 15–20% 余量）；池化相对判据 A 每位置 ≥ 0.90 × B（实测最差 0.945）；输出前缀、R2/R3 精确命中、R4=0、A/B 吞吐 0.85 照常门禁；
- 性能段统一 32K 级单前缀 90% 命中（命中 32,768 / prompt 36,408），预热 2 轮 × 2 条 + sleep 1s，正式 32 条 / 16 并发；
- 沿用 `four_card → a3-4` 路由，`estimated_times` 1500 s。

2026-11-21 曾按 8 卡 DP2×TP4 做过一版 DSV4-Flash 用例（memcache layerwise、5GB/die），A 腿在 `Capturing CUDA graphs (PIECEWISE): 0/44` 失步（HCCL `ALLREDUCE/ALLGATHER dispatch timeout`，算子 `aclnnVllmAscendQuantLightningIndexerV2Metadata`），且用户要求 6 号保持 TP2×PCP2 形态，8 卡文件、`a3-8` 路由与耗时项已删除。

历史证据（DSV4.1，已放弃）：

1. **DSV4.1 / 8 die 必然 OOM**（已放弃该模型）：552B W8A8 在 8 die 的 `create_weights` 阶段触顶，B 腿直接失败，A 腿 skipped；main pin 与 v0.33.0 一致（18/22/542 MiB，60.4–61.0 GiB 已分配）。模型 552 GB，即使完美均分 552/8 ≈ 69 GB/die > 61.28 GiB，任何 8-die 拓扑都放不下。
2. **DSV4.1 / 16 die 太慢且 A 腿挂起**（已放弃 16 die）：B 腿约 60 分钟（552 GB 权重加载），A 腿启动后 memcache config store 中途退出，worker 无限重连 `127.0.0.1:44689`（`result: -1`），最终 120 分钟超时。16 rank × `dram.size=10GB` = 160 GB 主机内存是主要嫌疑。

改回 DSV4-Flash 8 die 后：模型是 W4A8、8 die 可放，单腿加载分钟级；`dram.size=5GB`/die（8 die → 40GB 总池），按用户确认的 standalone per-LocalService 口径。

### 3.9 layerwise 试验与回退（P5 / 6 号）

2026-11-21 按“所有用例都开 layerwise”做过一轮试验（run `44885655455`，四个文件：P5、6 号、P10、P11），结论是 **P5 与 6 号不适合 layerwise，已回退**：

- **P5**（mooncake block-key layerwise）：main 与 v0.33 两 pin 的 part2 均失败，失败点是 H1 `hits Δ0`（`queries` 正常增长），即 layerwise 下调度器查不到池内 key；同一用例非 layerwise 时曾双 pin PASS（main +6.98%、v0.33 +7.58%，命中 16,384）。回退内容：`use_layerwise=False`、恢复 `enforce_eager=True`（`graph_mode="eager"`）。
- **6 号**（memcache GVA layerwise）：main `136790794556`、v0.33 `136790794487` 两个 job 从 08:39 UTC 启动，测试段超过 20 分钟仍未收尾（同形态非 layerwise 两 pin 分别 10m42s / 11m43s，且双 pin PASS：main A 64,334/B 59,412 +8.28%，v0.33 A 62,696/B 56,111 +11.74%，acceptance bad=0）。回退内容：`use_layerwise=False`，保留 `FULL_DECODE_ONLY` + capture `[16, 32]`。
- **P10**（hybrid align layerwise）：layerwise 下 R2 命中 15,232 ≠ 16,128（18 个 896 块只命中 17 个），比非 layerwise 的 H1=0 有改善，但仍不满足精确命中；P10/P11 是否保留 layerwise 待定。

## 4. 已排除项

- `cpu-ut`：最新 E2E run（head `055adc428`）两个 vLLM pin 的 `cpu-ut` 均通过；此前 `tests/ut/spec_decode/test_dflash_model_loading.py` 的 `get_pp_group` 失败已不再阻塞。
- `pre-commit`、`select-tests`、`Recommend tests`、`Merge Conflict Labeler`：通过。
- 2s settle（等待 deferred pool save 生效）与 P10 粒度 dump 两个假设：均已证伪，相关 commit 已 revert。
- P10 的粒度/公式假设：groups 全为 896、lcm=896、expected=16128，计算无误。

## 5. 未完成项

- P11：所在分片一直被 P1 的 mooncake TE 启动失败 hang 挤占，尚无独立结果；等 upstream 修好 §3.7 的签名回归并释放 runner 后单跑一次即可。
- P3 的“R3 间歇损坏”仍需在 `m_store.get` 前后加 block checksum（区分 target KV 与 DSpark draft KV）进一步定位到具体数据面。

## 6. 时间线与 CI 状态

- 11:20 / 11:46 / 12:28 / 12:59 / 13:44 / 13:54 UTC：多轮 `/e2e`。
- 13:43 UTC：推送 revert 后的 head `055adc428`（去掉无效 settle 与 debug），`/run` + 六用例 `/e2e`。
- 13:54 UTC：推送诊断 commit `533d7112f`，触发 P1/P3/P10 `/e2e`。
- 14:04-14:26 UTC：诊断 run 结果：
  - P3：`B-leg cold == local-hit`、R5 恢复 `7391`、R3 仍 `5`（见 §3.2）。
  - P10：B 腿 HCCL 资源错误 → ENV_BLOCKED，未拿到探针输出。
  - P1：分片 hang。
- 14:38 UTC：重触发 P10 单用例探针（dispatch 44545923441）。
- 14:39 UTC：分支整理为单个 sign-off commit `675b17b44` 并强推；DCO/PR create/Merge Conflict Labeler/Post Coverage Comment 全部 pass。
- 14:47-15:05 UTC：全量 run 复测，P6 再次 ENV_BLOCKED（5.97%）；P1/P3 仍 POOL_DEFECT；v0.33 part4 P1 的 H3 数值与 main 完全一致；part4（P5/P11）hang。
- 15:10-16:00 UTC：三个 A3 job 持续 hang（135564666665、135604407137、135610309525），P10 探针与新一轮 E2E 均无法拿到 runner，队列被阻塞。这是本窗口未拿到探针对照和 P1 B 腿对照的直接原因。
- 16:15 UTC：拿到 P1 诊断日志，确认 B 腿本地缓存同样分叉、以及 hang 的 mooncake TE 根因。
- 2026-11-20 01:23 UTC：P10 探针重跑，撞上 main `9408a39a0` 的 `dummy_inputs_embeds` 签名回归（engine init 失败）。
- 01:40 UTC：加临时签名 shim 后重跑 P10 探针；01:55 UTC 拿到关键证据（group 0 延迟落池、Mamba group 从未落池），两个 leg 一致。
- 02:00 UTC：回退全部诊断改动，分支恢复为单个 sign-off commit。

## 7. 建议

1. **P10**（最高优先级，根因已确认）：保存路径必须覆盖 Mamba align group。具体：`_handle_stored_request` 里 Mamba group 的候选 block 全被 `block_id <= 0` 丢弃；应在保存前用 align 内核的 `aligned_state_indices` / state block table 解析出真实 state block，或在 `ReqMeta` 里携带 align 后的 block ids。同时补上 attention group 保存的可见性 fence（`wait_for_save` 目前不等 prompt 保存）。修好前 hybrid align 的池命中恒为 0。
2. **P3**：在 `KVCacheStoreRecvingThread._handle_request`/`KVPoolWorker` 的 `m_store.get` 前后加 block checksum（临时诊断），并同时校验 DSpark draft KV，定位间歇损坏发生在 target 还是 draft。
3. **P1**：B 腿对照已证明分叉与池无关（本地 prefix cache 同样分叉，token 完全一致）。建议按 P3 的先例关闭 P1 的 H3（`check_output=False`）或改为“命中序列与冷启动只在尾部允许数值差异”的口径；这是精度口径变更，需与看护负责人确认。
4. **mooncake TE 启动失败**：`TransferEngine initialization failed with ret_value: -1` 会让 EngineCore 初始化失败，而 pytest 进程不退出（120 分钟才被取消）。建议 1) 查 runner 上 mooncake/RoCE 的 TE 初始化失败原因（segments/端口/驱动残留）；2) 给 pool e2e 加单用例超时（pytest-timeout 或 `timeout` 包裹），让引擎启动失败快速 fail。另：P11 的分片一直被 P1 的 hang 挤占，修完后才能拿到独立结论。
5. **P5/P6**：保持 ENV_BLOCKED 上报；P6 可再重跑 1-2 次（5.22%/5.97% 属边界）。
6. **CI**：`cpu-ut` 已恢复；分支曾整理为单个带 sign-off 的 commit `675b17b44` 并强推（DCO/PR create/coverage comment 均 pass）。当前 head `15a7204e9` 是临时的 P10 诊断提交，拿到探针结果后会再 squash 回单 commit。
7. **runner 占用**：job 超时 120 分钟是生效的（三次都在整 120 分钟被取消），但一次 TE 启动失败就会占用 A3 runner 2 小时；建议 pool 用例加单测级超时（如 15 分钟）并在引擎启动失败时 fail-fast。
