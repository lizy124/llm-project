# 01 需求与方案

## 1. 背景

2026-12-04 已在 **26/27** 上验证通过 DSV4.1-Flash-1017 双机 PD 分离 + mooncake 池化（27=P，26=D），
记录了 16/16 健康、3k prompt 冷 29.60 s → 二次 2.90 s、master key_count 0→23、冷 rank
`external queries 3045 / hits 2944 / load_keys 23` 等结果。

当前 26/28 两台机器空闲、镜像与权重就绪，需要：

1. 用同一套拓扑和配置在 26/28 上重新复验，确认结论不依赖 27 这台机器；
2. 补一组关闭池化的同构基线 A/B，量化池化本身带来的差异；
3. 全过程按任务规范留档，便于后续 CI 用例（PR #24804 N5 等）对照。

## 2. 目标

- 在 26（D）/ 28（P）上跑通 DSV4.1-Flash-1017 双机 1P1D + mooncake 池（AscendStoreConnector + MooncakeHybridConnector）。
- 复现并记录池生效证据：master key_count、P 侧 external prefix cache 查询/命中、AscendStore load_keys。
- 记录冷/热请求、3k prompt 首次与二次时延，以及冷 rank 探针时延。
- 以相同负载补一组关闭 AscendStore 的基线，形成 A/B 对照。
- 形成可追溯的运行记录（身份、命令、raw、判定、复算方法）。

## 3. 非目标

- 不验证 memcache 后端（本轮只做 mooncake；memcache 属另一场景）。
- 不验证 layerwise、SSD tier、MTP/offload 等池化扩展口径。
- 不做 CI harness/nightly 接入；本轮为手工复验，CI 对齐另行处理。
- 不主动复现“直连单 DP rank 导致 hang”的破坏性操作，沿用 12-04 结论作为边界说明。
- 不修改 vLLM / vLLM-Ascend 代码（纯验证任务）。

## 4. 拓扑与方案

```text
                    ┌──────────────────────────┐
                    │  26 (D / decode)          │
   client ────────► │  proxy 8200              │
                    │  8 × vllm serve 7100-7107│
                    │  mooncake master 30050   │
                    └───────────┬──────────────┘
                                │ PD 直传 kv_port 27010 / 26010
                                │ UBoE（ASCEND_GLOBAL_RESOURCE_CONFIG=uboe:device）
                    ┌───────────▼──────────────┐
                    │  28 (P / prefill)         │
                    │  8 × vllm serve 7100-7107│
                    └───────────┬──────────────┘
                                │ AscendStore(mooncake) 池读写
                    ┌───────────▼──────────────┐
                    │  mooncake master 26:30050 │
                    └──────────────────────────┘
```

- 每台机器内部：`launch_online_dp.py` 拉起 8 个 `vllm serve`，DP8 / TP1 / EP8，DP RPC 12321。
- P 侧连接器：`MooncakeHybridConnector(kv_producer, kv_port=26010)` + `AscendStoreConnector(backend=mooncake, use_layerwise=false, kv_producer)`。
- D 侧连接器：同上，角色改为 `kv_consumer`，`kv_port=27010`。
- 容器不映射 rootinfo / hixlep / route.conf；只挂 `/etc/hccn.conf` 与只读 `hccn_tool` shim。
- 池命中判定不能用“第二次变快”，必须同时看 master key_count、P 侧 external queries/hits、AscendStore load_keys（见 05）。

## 5. 验收标准（映射到 05）

| ID | 标准 | 对应测试 |
|---|---|---|
| AC1 | 16/16 端点健康，proxy 返回 8 P + 8 D，首个请求可完成 | S1/S2 就绪检查 |
| AC2 | 冷写后 master key_count 由 0 增长，且 P 侧产生池写入 | S1 W1 |
| AC3 | 冷 rank 探针：P 侧 external queries 与 hits 均 > 0，`ascend_store_load_get_keys_total` > 0 | S1 W2 |
| AC4 | 同 prompt 第二次显著快于首次（记录绝对值与比值，不设硬阈值） | S1 W2 |
| AC5 | 池 key 存活 ≥ 10 min；P 重启后 key_count 归零（实例退出而非 TTL） | S1 W3 |
| AC6 | 相同 probe 文本下，开池相对关池在 P 侧命中指标与冷 rank 时延上有可归因差异 | S1 vs S2 |
| AC7 | 明确记录直连单 rank 禁止、D 侧 load=0 属设计等边界 | 文档 |
| AC8 | 每轮运行具备身份/输入/命令/raw/判定/复算方法 | 05 runs |

## 6. 关键风险与约束

1. **proxy 粘滞**：不做占位时多轮请求都落在同一 rank，看到的是本地缓存而非池。
2. **本地 prefix cache 混淆**：两腿都开 `--enable-prefix-caching`，必须用“filler 占热 rank + probe 打冷 rank”法。
3. **D 侧 `load_get_keys=0`** 是 PD 直传设计使然，不能据此判池坏。
4. **池 key 绑定生产者实例**：P 重启后 key 归零，不能靠“重启后读”验证池读。
5. **UBoE 依赖 shim**：容器内 `hccn_tool` 必须替换为读 `/etc/hccn.conf` 的只读 shim，否则 HIXL 端点生成失败。
6. **管理网 ACL**：26↔28 ping 已通；30050 / 7100–7107 / 27010 等端口可用性在部署时实测并记录。
7. **`ipourma0` NETDEV WATCHDOG** 历史出现但服务不受影响，本轮持续观察，不直接等同故障。
8. **两腿配置差异必须最小化**：A/B 只允许“池开关 + 本地 prefix cache 开关”这一组受控差异（A 关本地、B 开本地）。
9. **64K 单请求（512 block）池化当前不可用**：2026-12-08 实测触发 P 侧 `EE1002` / transfer timeout / Gloo reset，4 个 P rank 崩溃；64K 口径需先解决该崩溃。

## 7. 方案变更记录

| 日期 | 变更 | 原因 |
|---|---|---|
| 2026-12-08 | 由 26/27 改为 26/28 | 27 不参与本轮；28 空闲且与 26 管理网互通 |
| 2026-12-08 | 增加关池基线（S2） | 单独开池数据无法量化池化收益，也难以排除本地缓存干扰 |
