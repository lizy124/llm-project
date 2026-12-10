# vLLM-Ascend KV Cache 池化看护进展

> 更新时间：2026-12-10 ｜ 范围：A2、A3、A5

## 整体目标

A2/A3/A5 三平台池化看护全量落地：PR 层做合入门禁，Nightly 层做回归；覆盖 memcache/mooncake、bulk/layerwise、DRAM/SSD、单机/PD、多前缀，以及精度/命中/性能三类断言。

## 一句话进展

- **A2**：8 条用例（PR 4 + Nightly 4）的代码与本地验证均已完成，全部 PASS；#21844 已于 11.28 合入 P12/P13 两条 Qwen mooncake 用例；A2-N2/N3（DSV4）已随 #24036 合入（`kv-pool-deepseek-v41-flash-a2-tp8-ab`，tier2/tier3 同文件）；P14/P15（#23289）与 A2-N1/N4（#23741）已提交，受 CI 基础设施阻塞：需统一升级 HDK、配置 SSD loop 盘与大页，完成后可直接合入，预计下周。
- **A3**：7 条 PR 用例已全部合入（#22849：P1/P5/P6；#23589，11.30：P3/P10/P11；#24503，12.09：P16），e2e 全 PASS；P10/P11 各有 1 个 lcm block 尾块缺口，属已知正常现象（`[kv_pool_gap]`），详见用例表；Nightly-A3 共 6 条（N1/N2/N3/N7/N12/N13）：#22099 已于 12.03 合入 3 条单机 nightly（N3/N7/N12）；#24873 已于 12.09 合入 N2 首版（GLM-5.3 双节点 128K PD + mooncake 池）；#23069 仍承载 N1/N13 两条双节点 PD 128K nightly，待合入。A3 共 13 条，已合入 11/13。
- **A5**：#22953 承载 P2/P4/P7/P8/P9（A5 单机 8 die）：P4（DP4×PP2×TP1，4-rank 子组）与 P9（TP2）仍被 HCCL 子组建链缺陷阻塞；P2（TP8）、P7/P8（memcache）可用 `PEER2PEER`/full-mesh 绕过默认传输选路通过。PR #24804 承载 4 条 Nightly（N5/N10/N11/N14），N10/N11/N14 已 CI 验证通过；N5：DSV4.1-Flash 双机 1P1D + mooncake 池，proxy 路径 R1–R4 CI 验证通过。Nightly-A5 由此接入 nightly harness；CI 的 nightly 机器于 2026-12-10 接入线上，12.11 起 N5/N10/N11/N14 逐步合入。

## 关键风险

1. A2：P14/P15（#23289）与 A2-N1/N4（#23741）均已有承载 PR，当前阻塞于 CI 基础设施：线上 CI 机器需统一升级 HDK、配置 SSD loop 盘并预留大页；上述项完成后两个 PR 可直接合入，预计下周环境就绪，合入后需实机验证 A2-N4 的 SSD 淘汰/回读。
2. A3 Nightly 6 条中，N3/N7/N12 已随 #22099 合入首版，尚无 nightly 结果；N2 已随 #24873 合入首版（12.09），待首次 nightly 验证；N1/N13 随 #23069 待合入；目标口径（layerwise/SSD/MTP/offload、N2 的 SSD 与 TP8/TP2 mismatch）仍需后续补齐。
3. A5：HCCL 对 4/2 rank 子组的 dual-link `all_gather` 建链缺陷，阻塞 P4（DP4×PP2×TP1）、P9（TP2，EI0006）与 mooncake TP2/TP4；无绕过，只能改 DP8×TP1/DP 拓扑或等 HCCL 修复。
4. A5：双机参数面可用；但 die0 的出框 CLOS（超平面）不通，默认传输选路仍需绕过：memcache 用 full-mesh、mooncake 用 HIXL `PEER2PEER`。两个旧症状各有独立根因——mooncake `-800` 是容器内 `hccn_tool` 不可用（runbook 4.1），memcache `register_buffer` 挂起是 MetaService rank 域污染 / `device_urma` 单机选路不成立（runbook 8.8），不是"超平面不通"。新 nightly 用例全部使用 8 rank 组（DP8×TP1/EP8 或 TP8），绕开 4/2 rank 缺陷。

## 详细进展

### A2 用例

共 8 条（PR 4 + Nightly 4）：

| 编号    | 层级      | 用例 / 条目                                      | 具体事项                                                                | 验证 / 最新进展                                                                                             | 承载 PR / Issue   | 计划闭环        | 是否合入 |
| ----- | ------- | -------------------------------------------- | ------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- | --------------- | ----------- | ---- |
| P12 | PR | `mooncake_bulk_tier2` | Qwen3.8-27B W8A8 / A2 TP2 / mooncake / bulk / tier2 DRAM | 本地：命中 16128；TTFT 1.16x；吞吐 0.86x；PASS。线上：大页穿刺成功，已验证通过 | #21844（已合） | 11.28 | √ |
| P13 | PR | `mooncake_layerwise_tier3` | Qwen3.8-27B W8A8 / A2 TP2 / mooncake / layerwise / tier3（SSD armed） | 本地：命中 16128；TTFT 1.17x；吞吐 0.86x；PASS。线上：大页穿刺成功，已验证通过 | #21844（已合） | 11.28 | √ |
| P14 | PR | `memcache_bulk_tier2` | Qwen3.8-27B W8A8 / A2 TP1 / memcache / bulk / tier2 DRAM | 本地：命中 16128；TTFT 1.08x；吞吐 0.92x；PASS。线上：已随 #23289 提交（a2-loop-1 单卡，含 loop 设备/hugepage 探测），待合入 | #23289（已提交，待合入） | 下周（环境就绪后） | X |
| P15 | PR | `memcache_layerwise_tier3` | Qwen3.8-27B W8A8 / A2 TP1 / memcache / layerwise / tier3（SSD armed） | 本地：命中 16128；TTFT 1.17x；吞吐 0.47x；PASS。线上：已随 #23289 提交（a2-loop-1 单卡，DRAM+SSD），待合入 | #23289（已提交，待合入） | 下周（环境就绪后） | X |
| A2-N1 | Nightly | `kv-pool-glm53-flash-w8a8-a2-tp8-ab` | GLM-5.3-Flash W8A8 / A2 TP8 / memcache `device_rdma` / bulk / tier2 DRAM | 本地：命中 16000/16000；TTFT 1.08x/1.04x；吞吐 0.97x；PASS。线上：已随 #23741 提交（与 tier3 同文件），待合入 | #23741（已提交，待合入） | 下周（环境就绪后） | X |
| A2-N2 | Nightly | `kv-pool-deepseek-v41-flash-a2-tp8-ab` | DSV4.1-Flash W4A8 / A2 TP8 / mooncake / bulk / tier2 DRAM | 本地：命中 16384/16384；TTFT 1.09x/1.14x；吞吐 0.92x；PASS。线上：已合入；R2/R3 以每轮语义答案为准（token identity 默认关），保留 H1/H2 精确命中、R4 隔离与 TTFT/吞吐门禁；待首次 nightly 验证 | #24036（已合） | 已合入 | √ |
| A2-N3 | Nightly | `kv-pool-deepseek-v41-flash-a2-tp8-ab` tier3（同文件） | DSV4.1-Flash W4A8 / A2 TP8 / mooncake + SSD offload / bulk / tier3 | 本地：命中 16384/16384；TTFT 1.07x/1.10x；吞吐 0.93x；PASS。线上：已合入；R2/R3 以每轮语义答案为准（token identity 默认关），保留 H1/H2 精确命中、R4 隔离与 TTFT/吞吐门禁；待首次 nightly 验证 | #24036（已合） | 已合入 | √ |
| A2-N4 | Nightly | `kv-pool-glm53-flash-w8a8-a2-tp8-ab` tier3（同文件） | GLM-5.3-Flash W8A8 / A2 TP8 / memcache `device_rdma` + SSD / bulk / tier3 | 本地：命中 16000/16000；TTFT 1.09x/1.08x；吞吐 0.92x；PASS。线上：已随 #23741 提交（与 tier2 同文件），待合入 | #23741（已提交，待合入） | 下周（环境就绪后） | X |

**合入计划**：P12/P13 已由 #21844 于 11.28 合入；A2-N2/N3 已随 #24036 合入；P14/P15（#23289）与 A2-N1/N4（#23741）待 CI 基础设施（HDK 升级、SSD loop 盘、大页）就绪后直接合入，预计下周。

> 本地 TTFT/吞吐均为相对本地 prefix-cache 对照腿的倍数；命中数为 R2/R3 每轮池化命中 token 数。

### A3 用例

共 13 条（PR 7 + Nightly 6）：

| 编号  | 层级      | 用例 / 条目                         | 具体事项                                                             | 验证 / 最新进展                                                                                                                                                                          | 承载 PR / Issue       | 计划闭环     | 是否合入 |
| --- | ------- | ------------------------------- | ---------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------- | -------- | ---- |
| P1  | PR      | TP4 mooncake layerwise          | DSV4-Flash TP4+EP / MTP1 / mooncake block-key layerwise          | CI E2E 通过，已合入                                                                                                                                                                      | #22849（已合）          | 11.23    | √    |
| P5  | PR      | PP2×TP2 DSpark mooncake         | DSV4-Flash DSpark / PP2×TP2 / mooncake 非 layerwise               | CI E2E 通过，已合入                                                                                                                                                                      | #22849（已合）          | 11.23    | √    |
| P6  | PR      | TP2×PCP2 memcache               | DSV4-Flash DSA-PCP MTP / TP2×PCP2+EP / memcache 非 layerwise      | CI E2E 通过，已合入                                                                                                                                                                      | #22849（已合）          | 11.23    | √    |
| P3  | PR      | DP2×TP2 memcache                | DSV4-Flash DP2×TP2 + DSpark / memcache 非 layerwise               | CI E2E 通过：A/B 命中 32,768/32,768（2 副本 × 16,384），精度/性能 PASS，A/B +24.42%；已随 #23589 合入（11.30） | #23589（已合） | 11.30（已合） | √ |
| P10 | PR      | Qwen3.8-27B PP2×TP2 hybrid      | Qwen3.8-27B PP2×TP2 + MTP / memcache 非 layerwise / align         | CI E2E 通过：hit 15,232（池 checkpoint），本地 16,128，差 1 个 lcm block（已知正常现象，`[kv_pool_gap]` 记录）；纯池 A/B -5.1%~-6.2%（计时两波 external 均 129,024），旧 0.9763 为混合口径作废 | #23589（已合） | 11.30（已合）；尾块为已知正常现象 | √ |
| P11 | PR      | GLM-5.3-Flash dummy TP4         | GLM-5.3-Flash dummy TP4+EP / memcache 非 layerwise / hybrid       | CI E2E 通过：池命中 14,976/16,388=91.4%，本地 16,128，差 1 个 1152 lcm block（`[kv_pool_gap]` 记录）；dummy A/B +240.9%（计时两波 external 均 165,888，不作门禁），旧 +2.401 为混合口径作废；test_glm5_3_flash 9 passed | #23589（已合） | 11.30（已合） | √ |
| P16 | PR      | Qwen3.8-27B W8A8 单机 PD pool A/B | Qwen3.8-27B W8A8 / A3 四卡单机 PD 分离（P TP2 + D TP2）/ mooncake 池（MooncakeConnectorV2 layerwise + AscendStore）/ MTP3 / 16K 精度 + 8.9K 性能 | CI E2E 通过并在 a3-4 分组实际执行（`test_qwen38_w8a8_pd_mooncake_pool_ab`，该 part 约 30 min）；A/B 口径：两腿保留本地缓存、每请求 reset P 本地缓存 + D 两侧 reset，`perf_assert_equal_hits` 保证 A 只命中池、B 只命中本地 | #24503（已合，12.09） | 12.09（已合） | √ |
| N1  | Nightly | A3 / DSV4.1-Flash 双节点 PD-DSpark | memcache / layerwise；叠加 SSD；双节点 PD、DSpark、PCP4（当前见证为非 layerwise） | 已随 #23069 提交（`dsv41-pd-memcache-128k`：P DP4×CP4 / D DP16、DSpark、memcache、128K），待 CI/合入；此前 #23112 已取得非 layerwise 见证：P 侧 CP4 池写读、HIXL 与 P 侧复用，D 侧不加载；layerwise 口径待补 | #23069（已提交，待合入）；前置 #23112（已合） | 12.07 | X    |
| N2  | Nightly | A3 / GLM-5.3-Flash 双节点 128k PD  | mooncake / layerwise；叠加 SSD；双节点 PD、TP8/TP2 mismatch、128K、性能      | 已随 #24873 合入首版（`glm53-flash-pd-mooncake-128k`：双节点 PD，P DP2×CP8 / D DP8×TP2；PD MooncakeConnectorV2 layerwise + AscendStore mooncake 非 layerwise；128K/90% prefix；两腿关本地缓存），待首次 nightly 验证；真实权重 H3 不可由 P11 dummy 替代；SSD 与 TP8/TP2 mismatch 目标口径待补 | #24873（已合，12.09）；原计划 #23069 | 12.09（首版） | √    |
| N3  | Nightly | A3 / DSV4.1-Flash 单机 DP4×TP4    | memcache / layerwise；叠加 SSD；block-key、多前缀                        | 已随 #22099 合入单机首版（`dsv41-memcache-colocation-64k`：DP4×TP4、memcache 非 layerwise、64K），待首次 nightly 验证；layerwise/SSD/多前缀目标口径待补 | #22099（已合，12.03） | 12.03（首版） | √ |
| N7  | Nightly | A3 / Qwen3.8-27B                | memcache / layerwise；叠加 SSD；hybrid、MTP、align、性能                  | 已随 #22099 合入单机首版（`qwen38-27b-w8a8-memcache-align`：TP2、memcache layerwise、align、无 MTP、64K），待首次 nightly 验证；MTP/SSD 目标口径待补 | #22099（已合，12.03） | 12.03（首版） | √ |
| N12 | Nightly | A3 / DSV4-Flash 单机 DP4×TP4      | mooncake / layerwise；叠加 SSD；DP4×TP4、32K 多前缀、offload              | 已随 #22099 合入单机首版（`dsv4-0731-dp4-mooncake-64k`：DP4×TP4、mooncake 非 layerwise、64K/131K），待首次 nightly 验证；layerwise/offload/多前缀目标口径待补 | #22099（已合，12.03） | 12.03（首版） | √ |
| N13 | Nightly | A3 / DSV4.1-Flash 双节点 PD        | mooncake / layerwise；叠加 SSD；双节点 PD、PCP4/TP2、HIXL                 | 已随 #23069 提交（`dsv41-pd-mooncake-128k`：双节点 PD、mooncake、128K），待 CI/合入；HIXL 跨节点传输、P 侧复用、D 侧不加载、lcm 精确命中与 H3/R4 均按目标口径验证 | #23069（已提交，待合入） | 12.07 | X    |

**PR / Issue**：#22849 已合入（P1/P5/P6）；#23589 已合入（11.30，P3/P10/P11）；#24503 已合入（12.09，P16）；#22099 已合入（12.03，N3/N7/N12 单机 nightly 首版）；#24873 已合入（12.09，N2 首版）；#23069 已提交（N1/N13 双节点 PD 128K nightly），待合入；#23112 仍为 N1 前置（已合入）。

**未合入原因**：A3 PR 7 条已全部合入；P10/P11 尾块为已知正常现象。N1/N13 随 #23069 待合入；N2/N3/N7/N12 已合入首版，layerwise/SSD/MTP/offload（含 N2 的 SSD、TP8/TP2 mismatch）目标口径待补。

**合入计划**：A3 共 13 条（PR 7 + Nightly 6）。截至 2026-12-10 已合入 11/13（PR 7 + #22099 单机 3 + #24873 的 N2）；N1/N13 随 #23069 待合入，达成 13/13 即可闭环，不降低判据。

### A3 Nightly 用例落地记录

- #22099（已合，12.03）：`dsv41-memcache-colocation-64k`（N3）、`dsv4-0731-dp4-mooncake-64k`（N12）、`qwen38-27b-w8a8-memcache-align`（N7）；均待首次 nightly 验证。
- #23069（已提交，11.24；待合入）：`dsv41-pd-memcache-128k`（N1）、`dsv41-pd-mooncake-128k`（N13）。
- #24873（已合，12.09）：`glm53-flash-pd-mooncake-128k`（N2 首版：双节点 PD + mooncake 池 + 128K/90% prefix），待首次 nightly 验证。

说明：合入/提交版本以当前可跑口径为准（单机 DSV4/DSV4.1 非 layerwise、Qwen 无 MTP、DSV4.1 双节点 mooncake store 非 layerwise、GLM-5.3 双节点 PD layerwise + store 非 layerwise）；layerwise/SSD/MTP/offload 目标口径按上表另行补齐。

### A5 用例

共 11 条（PR 5 + Nightly 6）：

| 编号  | 层级      | 用例 / 条目                      | 具体事项                                                                                                              | 验证 / 最新进展                                                                                                              | 承载 PR / Issue  | 计划闭环  | 是否合入 |
| --- | ------- | ---------------------------- | ----------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- | -------------- | ----- | ---- |
| P2  | PR      | DSV4.1 DSpark mooncake       | DSV4.1-Flash-1017 FP8 / DP8×TP1 / DSpark5 / mooncake 非 layerwise / a5-8                                           | 默认配置写池失败（`TRANSFER_FAIL -800`、`HixlCSClientConnect` 超时）；TP8 表述待复核：950DT 官方只支持 DP8×TP1/EP8，2026-12-08 在 r190/r234 上 TP8 均在权重加载失败（`wo_a` scale reshape）；TP2/TP4 受 HCCL 阻塞 | #22953 | 12.11-15（绕过参数跑通，待合入） | X    |
| P4  | PR      | DSV4.1 DP4×PP2×TP1 mooncake  | DSV4.1-Flash-1017 FP8 / DP4×PP2×TP1（不启用 DSpark）/ mooncake 非 layerwise / a5-8；新文件 `test_deepseek_v4_1_pool_mooncake.py` | ENV\_BLOCKED：HCCL 4-rank DP 组列表版 `all_gather` 的 Concur 双链路建链失败（`link_ready 3/6`），worker 卡在 `profile_run` 的同步点；与池化无关；无规避，需改 DP8×TP1/DP 拓扑或等 HCCL 修复 | #22953 | HCCL 修复后 | X    |
| P7  | PR      | DSV4.1 DP8×TP1 memcache SSD    | DSV4.1-Flash-1017 / DP8×TP1 / memcache GVA / SSD tier（`KV_POOL_SSD_ENABLE` 默认关）/ a5-8                             | 默认配置下 `register_buffer` 挂起（>9 min），数据面不通；`TEST_MF_TRANSPORT_FULL_MESH=1` 下 P7/P8 642.48 s PASS；control 腿通过（本地命中 131,072 tokens、吞吐 \~1.0M tok/s） | #22953 | 12.11-15（绕过参数跑通，待合入） | X    |
| P8  | PR      | DSV4.1 DP8×TP1 memcache 性能   | DSV4.1-Flash-1017 / DP8×TP1 / memcache GVA / a5-8                                                                 | 同 P7：默认配置下 `register_buffer` 挂起，`TEST_MF_TRANSPORT_FULL_MESH=1` 下 642.48 s PASS；另有 ModelScope `chat_template.jinja` 缓存竞态（runner 侧） | #22953 | 12.11-15（绕过参数跑通，待合入） | X    |
| P9  | PR      | Qwen3.8-27B TP2 hybrid       | Qwen3.8-27B / TP2 hybrid Mamba / memcache 非 layerwise / a5-2                                                      | ENV\_BLOCKED：28 上权重加载成功、mfcli 2-rank 门禁 19.9 s 通过，随后卡在 TP2 的 `HcclAllGather`（EI0006，2-rank Concur 缺陷）；不在 `curated_tests.a5`（该 job 强制覆盖 runner label） | #22953 | HCCL 修复后 | X    |
| N4  | Nightly | DSV4-Flash 4 卡 GVA layerwise | memcache GVA layerwise + SSD tier；A5 4 卡                                                                          | A5-129（11.08）预验证 H1/H2/R4/H3 12/12，SSD tier 有 evict/rewarm/UBSIO 证据；尚未接入 nightly harness                               | —              | 待接入   | X    |
| N5  | Nightly | DSV4.1-Flash 双机 1P1D 池命中 | DSV4.1-Flash-1017 / 双机 1P1D（P/D 各 DP8×TP1）/ mooncake 池（MooncakeHybrid + AscendStore）/ 关闭本地 prefix cache | R1 冷写通过（secret=7391）；R2/R3 hits=16384/16384、load_keys=128、首轮命中；R4 不相交 prompt hits=0；CI（26/27）验证通过（12-06，关闭本地 prefix cache） | #24804 | 12.06 验证通过，预计 12.11-15 合入 | X |
| N10 | Nightly | DSV4.1 mooncake 性能           | DSV4.1-Flash-1017 / 8 rank 组 / mooncake；性能 | CI（26/27）验证通过 | #24804 | 12.06 验证通过，预计 12.11-15 合入 | X |
| N11 | Nightly | DSV4.1 mooncake offload      | DSV4.1-Flash-1017 / 8 rank 组 / mooncake offload | CI（26/27）验证通过 | #24804 | 12.06 验证通过，预计 12.11-15 合入 | X |
| N14 | Nightly | GLM-5.3-Flash 单机 TP8         | memcache layerwise + SSD；130K prefix100                                                                         | 已复测：纯推理 TP8 通过；池化 memcache layerwise 0/1 通过（full-mesh），mooncake 默认失败、配置 HIXL `PEER2PEER` 后 layerwise 0/1 通过；CI 验证通过 | #24804 | 12.06 验证通过，预计 12.11-15 合入 | X |
| N15 | Nightly | Qwen3.8-27B TP2 + MTP        | memcache + SSD；32K prefix90；a5-2                                                                                  | 未开始；依赖 #22953 的 Qwen 模型登记                                                                                              | —              | 待排期   | X    |

**PR / Issue**：#22953 承载 P2/P4/P7/P8/P9；#24804 承载 N5/N10/N11/N14，Nightly-A5 已接入 nightly harness；N4/N15 另排期。

**未合入原因**：P4/P9 仍受 HCCL 4/2 rank 建链缺陷阻塞；P2/P7/P8 受 die0 出框 CLOS（超平面）不通导致的默认传输选路限制，需分别用 mooncake HIXL `PEER2PEER`、memcache full-mesh 绕过；N4/N15 待排期。

**合入计划**：CI 的 nightly 机器于 2026-12-10 接入线上，12.11 起 nightly 用例 PR 逐步合入；A5 预计 2026-12-11~15 合入 7/11（#24804 的 N5/N10/N11/N14 4 条 + #22953 的 P2/P7/P8），2026-12-18 合入 11/11；前提是 HCCL 小组建链修复、默认配置选路与 die0 超平面恢复，环境未就绪则顺延。