# vLLM-Ascend KV Cache 池化看护进展

> 更新时间：2026-11-30 ｜ 范围：A2、A3、A5

## 整体目标

A2/A3/A5 三平台池化看护全量落地：PR 层做合入门禁，Nightly 层做回归；覆盖 memcache/mooncake、bulk/layerwise、DRAM/SSD、单机/PD、多前缀，以及精度/命中/性能三类断言。

## 一句话进展

- **A2**：8 条用例（PR 4 + Nightly 4）已完成代码与本地验证并全部 PASS；#21844 已于 11.28 合入 P12/P13 两条 Qwen mooncake 用例；A2-N2/N3（DSV4）已随 #22205 于 11.30 合入（merge `9cddf63`）；P14/P15（memcache）与 A2-N1/N4（GLM）仍待承载 PR，预计 11.30–12.02 合入。
- **A3**：6 条 PR 用例已全部合入——#22849 承载 P1/P5/P6，P3/P10/P11 随 #23589 于 11.30 合入（merge `f63aed8`）；最新 e2e 全 PASS（P3 A/B +24.4%；P10 纯池 A/B -5.1%~-6.2%、两波 external 均 129,024；P11 dummy A/B +240.9%、两波 external 均 165,888），旧 P10 0.976 / P11 +2.401 为混合口径已作废；P10/P11 各余 1 个 lcm block 的池化尾块缺口（已知正常现象，以 `[kv_pool_gap]` 记录）；Nightly-A3 共 7 条（N1/N2/N3/N7/N8/N12/N13），按 layerwise + SSD 口径，目前 0 条通过：N1 前置 #23112 已合入、待排期，N3/N7 受性能不达标、未开 layerwise 影响，N12 受 H3 断言关闭、未开 layerwise 影响；A3 预计 12.03 合入 9/13 用例，12.06 合入 13/13 用例。
- **A5**：刚启动，#22953 已提交 P2/P4/P7/P8/P9 五条（P2/P7/P8 为 DP8×TP1、P4 为 DP4×TP2、P9 为 Qwen TP2）；P2/P4/P7/P8 在 a5-8 上 ENV\_BLOCKED（CI 机 UB CLOS plane\_0 物理不通，见风险 4），P9 缺 a5-2 权重缓存；#22258 先补 A5 SIT 配置基线，Nightly-A5 池化 6 条尚未接入 harness（N4 已有 11.08 预验证）。A5 预计 12.06 合入 7/11 用例，12.12 合入 11/11 用例（取决于风险 4 的环境恢复）。

## 关键风险

1. A2：大页与 SSD 长期方案未固化，影响 P14/P15、A2-N1/N4 共 4 条用例合入（预计 11.30–12.02）；GLM memcache tier3（A2-N4）的 SSD 仍为 armed-but-idle，淘汰/回读未验证。
2. A3 Nightly 7 条均未形成回归保护（最早 12 月覆盖）：N1 待排期；N3/N7 性能不达标、未开 layerwise；N12 H3 断言暂关、未开 layerwise；N2/N8/N13 未排期。
3. A5 5 条 PR 用例均未跑通（CLOS 阻塞 / P9 缺权重），进度取决于环境恢复。
4. A5 CI 机器 UB CLOS plane\_0 物理不通（`ub_ping` 双向 100% 丢包），池化服务无法拉起；临时方案 `TEST_MF_TRANSPORT_FULL_MESH=1` 因需改 rootinfo.json 不可用；需宿主/IDC 补齐四机 CLOS 物理互联。

## 详细进展

### A2 用例

共 8 条（PR 4 + Nightly 4）：

| 编号    | 层级      | 用例 / 条目                                      | 具体事项                                                                | 验证 / 最新进展                                                                                             | 承载 PR / Issue   | 计划闭环        | 是否合入 |
| ----- | ------- | -------------------------------------------- | ------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- | --------------- | ----------- | ---- |
| P12 | PR | `mooncake_bulk_tier2` | Qwen3.8-27B W8A8 / A2 TP2 / mooncake / bulk / tier2 DRAM | 本地：命中 16128；TTFT 1.16x；吞吐 0.86x；PASS。线上：大页穿刺成功，已验证通过 | #21844（已合） | 11.28 | √ |
| P13 | PR | `mooncake_layerwise_tier3` | Qwen3.8-27B W8A8 / A2 TP2 / mooncake / layerwise / tier3（SSD armed） | 本地：命中 16128；TTFT 1.17x；吞吐 0.86x；PASS。线上：大页穿刺成功，已验证通过 | #21844（已合） | 11.28 | √ |
| P14 | PR | `memcache_bulk_tier2` | Qwen3.8-27B W8A8 / A2 TP2 / memcache / bulk / tier2 DRAM | 本地：命中 16128；TTFT 1.08x；吞吐 0.92x；PASS。线上：SSD 挂载与大页配置已穿刺成功；待基础设施固化长期稳定形式 | —（承载 PR 待定） | 11.30–12.02 | X |
| P15 | PR | `memcache_layerwise_tier3` | Qwen3.8-27B W8A8 / A2 TP2 / memcache / layerwise / tier3（SSD armed） | 本地：命中 16128；TTFT 1.17x；吞吐 0.47x；PASS。线上：SSD loop 挂载穿刺成功；待基础设施固化长期稳定形式 | —（承载 PR 待定） | 11.30–12.02 | X |
| A2-N1 | Nightly | `kv-pool-glm53-flash-w8a8-a2-tp8` | GLM-5.3-Flash W8A8 / A2 TP8 / memcache `device_rdma` / tier2 DRAM | 本地：命中 16000/16000；TTFT 1.08x/1.04x；吞吐 0.97x；PASS。线上：8 主机内存分配失败，待基础设施方案 | —（独立 PR 待建；#22205 明确 GLM memcache 拆分） | 11.30–12.02 | X |
| A2-N2 | Nightly | `kv-pool-deepseek-v41-flash-a2-tp8` | DSV4.1-Flash W4A8 / A2 TP8 / mooncake / tier2 DRAM | 本地：命中 16384/16384；TTFT 1.09x/1.14x；吞吐 0.92x；PASS。线上：已验证通过；已随 #22205 合入（11.30） | #22205（已合） | 11.30（已合） | √ |
| A2-N3 | Nightly | `kv-pool-deepseek-v41-flash-a2-tp8-tier3` | DSV4.1-Flash W4A8 / A2 TP8 / mooncake + SSD offload / tier3 | 本地：命中 16384/16384；TTFT 1.07x/1.10x；吞吐 0.93x；PASS（YAML 端到端已验证）。线上：已验证通过；已随 #22205 合入（11.30） | #22205（已合） | 11.30（已合） | √ |
| A2-N4 | Nightly | `kv-pool-glm53-flash-w8a8-a2-tp8-tier3`（未注册） | GLM-5.3-Flash W8A8 / A2 TP8 / memcache UBS IO / tier3 | 本地：命中 16000/16000；TTFT 1.09x/1.08x；吞吐 0.92x；PASS。线上：SSD 挂载已穿刺成功；需基础设施固化长期方案后注册 | —（独立 PR 待建；#22205 明确 GLM memcache 拆分） | 11.30–12.02 | X |

**合入计划**：P12/P13 已由 #21844 于 11.28 合入；A2-N2/N3 已随 #22205 于 11.30 合入（merge `9cddf63`）；P14/P15、A2-N1/N4 共 4 条承载 PR 待补，预计 2026-11-30–12-02 合入。

> 本地 TTFT/吞吐均为相对本地 prefix-cache 对照腿的倍数；命中数为 R2/R3 每轮池化命中 token 数。

### A3 用例

共 13 条（PR 6 + Nightly 7）：

| 编号  | 层级      | 用例 / 条目                         | 具体事项                                                             | 验证 / 最新进展                                                                                                                                                                          | 承载 PR / Issue       | 计划闭环     | 是否合入 |
| --- | ------- | ------------------------------- | ---------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------- | -------- | ---- |
| P1  | PR      | TP4 mooncake layerwise          | DSV4-Flash TP4+EP / MTP1 / mooncake block-key layerwise          | CI E2E 通过，已合入                                                                                                                                                                      | #22849（已合）          | 11.23    | √    |
| P5  | PR      | PP2×TP2 DSpark mooncake         | DSV4-Flash DSpark / PP2×TP2 / mooncake 非 layerwise               | CI E2E 通过，已合入                                                                                                                                                                      | #22849（已合）          | 11.23    | √    |
| P6  | PR      | TP2×PCP2 memcache               | DSV4-Flash DSA-PCP MTP / TP2×PCP2+EP / memcache 非 layerwise      | CI E2E 通过，已合入                                                                                                                                                                      | #22849（已合）          | 11.23    | √    |
| P3  | PR      | DP2×TP2 memcache                | DSV4-Flash DP2×TP2 + DSpark / memcache 非 layerwise               | CI E2E 通过：A/B 命中 32,768/32,768（2 副本 × 16,384），精度/性能 PASS，A/B +24.42%；已随 #23589 合入（11.30） | #23589（已合） | 11.30（已合） | √ |
| P10 | PR      | Qwen3.8-27B PP2×TP2 hybrid      | Qwen3.8-27B PP2×TP2 + MTP / memcache 非 layerwise / align         | CI E2E 通过：hit 15,232（池 checkpoint），本地 16,128，差 1 个 lcm block（已知正常现象，`[kv_pool_gap]` 记录）；纯池 A/B -5.1%~-6.2%（计时两波 external 均 129,024），旧 0.9763 为混合口径作废 | #23589（已合） | 11.30（已合）；尾块为已知正常现象 | √ |
| P11 | PR      | GLM-5.3-Flash dummy TP4         | GLM-5.3-Flash dummy TP4+EP / memcache 非 layerwise / hybrid       | CI E2E 通过：池命中 14,976/16,388=91.4%，本地 16,128，差 1 个 1152 lcm block（`[kv_pool_gap]` 记录）；dummy A/B +240.9%（计时两波 external 均 165,888，不作门禁），旧 +2.401 为混合口径作废；test_glm5_3_flash 9 passed | #23589（已合） | 11.30（已合） | √ |
| N1  | Nightly | A3 / DSV4.1-Flash 双节点 PD-DSpark | memcache / layerwise；叠加 SSD；双节点 PD、DSpark、PCP4（当前见证为非 layerwise） | 128K prefix90，双节点 P/D 非 layerwise 见证：覆盖 P 侧 CP4 池写读、HIXL 与 P 侧复用，D 侧不加载；按实测 lcm 精确命中、R4=0、逐 token 一致；唯一 DSV4.1 × PD-MRV2 见证；layerwise 口径待排期                                        | #23112（前置，已合入）      | 待排期      | X    |
| N2  | Nightly | A3 / GLM-5.3-Flash 双节点 130k PD  | mooncake / layerwise；叠加 SSD；双节点 PD、TP8/TP2 mismatch、130K、性能      | 真实权重，P 侧复用、D 侧不加载；验证 DSA/SFA 混合 cache 跨节点命中与内容一致，并记录 TTFT/input throughput；SSD 回温后再次验证真实 H3，不可由 P11 dummy 替代                                                                       | —                   | 待排期      | X    |
| N3  | Nightly | A3 / DSV4.1-Flash 单机 DP4×TP4    | memcache / layerwise；叠加 SSD；block-key、多前缀                        | 多前缀长负载 × R1–R4；覆盖 A3 单机 block-key 分层写读、多前缀 key 隔离与重复命中；现状：性能不达标、未开 layerwise                                                                                                | —（待建 PR）              | 待排期 | X    |
| N7  | Nightly | A3 / Qwen3.8-27B                | memcache / layerwise；叠加 SSD；hybrid、MTP、align、性能                  | 真实权重，align + load\_async=false；验证 A3 Mamba/GDN state copy-after-load 与 acceptance 不退，按 lcm 精确命中、H3、R4，并记录 TTFT/input throughput；SSD 回温后重复 state/H3 检查；现状：性能不达标、未开 layerwise | —（待建 PR）              | 待排期 | X    |
| N8  | Nightly | A3 / GLM-5.3 四节点 PP-PD          | memcache / layerwise；叠加 SSD；四节点 PP-PD、32K/128K prefix90          | 32K/128K prefix90 缩短负载；验证 GLM 非 Flash 的 PP 分组、跨节点 P 侧 SSD 复用，D 侧不加载，完成 H2/H3/R4；全量 200K 归展厅                                                                                        | —                   | 待排期      | X    |
| N12 | Nightly | A3 / DSV4-Flash 单机 DP4×TP4      | mooncake / layerwise；叠加 SSD；DP4×TP4、32K 多前缀、offload              | 32K 多前缀，验证非 layerwise 对象存取、DP 副本命中与 key 隔离；offload 另需写入 + SSD-only 回读 + 内容一致，与 N3 的 block-key layerwise 数据面互补，并与 N11 做平台对照；现状：H3 断言暂时关闭、未开 layerwise                        | —（待建 PR）              | 待排期 | X    |
| N13 | Nightly | A3 / DSV4.1-Flash 双节点 PD        | mooncake / layerwise；叠加 SSD；双节点 PD、PCP4/TP2、HIXL                 | ≤1 h 缩短负载；验证 HIXL 跨节点传输与 P 侧复用，D 侧不加载，按实测 lcm 精确命中、H3、R4；全量与长稳归展厅                                                                                                                  | —                   | 待排期      | X    |

**PR / Issue**：#22849 已合入（P1/P5/P6）；#23112 已合入（N1 前置）；#23589 已合入（11.30，P3/P10/P11）；N3/N7 待性能达标并开 layerwise，N12 待开 layerwise（H3 断言暂关）。

**未合入原因**：A3 PR 6 条已全部合入；P10/P11 尾块为已知正常现象。N1 待排期；N3/N7 待性能达标并开 layerwise；N12 待开 layerwise（H3 断言暂关）。

**合入计划**：A3（PR + Nightly）预计 2026-12-03 合入 9/13 用例，2026-12-06 合入 13/13 用例；PR 6 条已全部合入（P1/P5/P6 随 #22849 于 11.23，#23589 于 11.30），Nightly 剩余用例取决于排期进度，不降低判据。

### A5 用例

共 11 条（PR 5 + Nightly 6）：

| 编号  | 层级      | 用例 / 条目                      | 具体事项                                                                                                              | 验证 / 最新进展                                                                                                              | 承载 PR / Issue  | 计划闭环  | 是否合入 |
| --- | ------- | ---------------------------- | ----------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- | -------------- | ----- | ---- |
| P2  | PR      | DSV4.1 DSpark mooncake       | DSV4.1-Flash-1017 FP8 / DP8×TP1 / DSpark5 / mooncake 非 layerwise / a5-8                                           | ENV\_BLOCKED：CI 机 UB CLOS plane\_0 物理不通，HIXL 建链失败（见风险 4）；control 腿可完成精度/命中/性能                                          | #22953         | 环境就绪后 | X    |
| P4  | PR      | DSV4.1 DP4×TP2 mooncake      | DSV4.1-Flash-1017 FP8 / DP4×TP2 / DSpark5 / mooncake 非 layerwise / a5-8；新文件 `test_deepseek_v4_1_pool_mooncake.py` | ENV\_BLOCKED：同 P2（见风险 4）；DP4×TP2 已用满 8 die                                                                             | #22953         | 环境就绪后 | X    |
| P7  | PR      | SSD 命中                       | DSV4.1-Flash-1017 / DP8×TP1 / memcache GVA / SSD tier（`KV_POOL_SSD_ENABLE` 默认关）/ a5-8                             | ENV\_BLOCKED：memcache 建链失败，同风险 4；control 腿通过（本地命中 131,072 tokens、吞吐 \~1.0M tok/s）                                      | #22953         | 环境就绪后 | X    |
| P8  | PR      | 性能                           | DSV4.1-Flash-1017 / DP8×TP1 / memcache GVA / a5-8                                                                 | ENV\_BLOCKED：同 P7（见风险 4）；另有 ModelScope `chat_template.jinja` 缓存竞态（runner 侧）                                            | #22953         | 环境就绪后 | X    |
| P9  | PR      | Qwen hybrid                  | Qwen3.8-27B / TP2 hybrid Mamba / memcache 非 layerwise / a5-2                                                      | 已提交；a5-2 权重缓存缺失（`Cannot find any model weights ... Qwen3___8-27B-w8a8`）；不在 `curated_tests.a5`（该 job 强制覆盖 runner label） | #22953         | 环境就绪后 | X    |
| N4  | Nightly | DSV4-Flash 4 卡 GVA layerwise | memcache GVA layerwise + SSD tier；A5 4 卡                                                                          | A5-129（11.08）预验证 H1/H2/R4/H3 12/12，SSD tier 有 evict/rewarm/UBSIO 证据；尚未接入 nightly harness                               | —              | 待接入   | X    |
| N5  | Nightly | DSV4-Flash 8 卡 evict/rewarm  | memcache + SSD；工作集 > DRAM；co-located + UBSIO                                                                      | 未开始                                                                                                                    | —              | 待排期   | X    |
| N10 | Nightly | DSV4.1 mooncake 性能           | 当前计划为 DP4×TP1 / mooncake；需按 P4 的 8-die 事实复核                                                                       | 未开始；拓扑待确认                                                                                                              | —              | 待排期   | X    |
| N11 | Nightly | DSV4.1 mooncake offload      | 当前计划为 4 卡 / Mooncake offload；需按 A5 8-die 事实复核                                                                     | 未开始；拓扑待确认                                                                                                              | —              | 待排期   | X    |
| N14 | Nightly | GLM-5.3-Flash 单机 TP8         | memcache 非 layerwise + SSD；130K prefix100                                                                         | 未开始；#22258 包含 GLM-5.3-W4A4C8-MTP-A5 配置，但是否同一用例待确认                                                                      | — | 待排期   | X    |
| N15 | Nightly | Qwen3.8-27B TP2 + MTP        | memcache + SSD；32K prefix90；a5-2                                                                                  | 未开始；依赖 #22953 的 Qwen 模型登记                                                                                              | —              | 待排期   | X    |

**PR / Issue**：#22953 承载 P2/P4/P7/P8/P9；Nightly-A5 job 待建，6 条暂无承载 PR。

**未合入原因**：P2/P4/P7/P8 环境阻塞（见风险 4），P9 缺 a5-2 权重；Nightly 6 条未接入 harness（N4 已验证，其余未开始；N10/N11 拓扑待复核）。

**合入计划**：A5 预计 2026-12-06 合入 7/11 用例，2026-12-12 合入 11/11 用例；前提是风险 4 的 CLOS 物理互联恢复，环境未就绪则顺延。