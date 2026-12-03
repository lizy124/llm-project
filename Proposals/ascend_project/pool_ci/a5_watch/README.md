# A5 池化看护资料索引

> 2026-12-02 整理：删除 2026-11-26 各阶段的一次性试验目录，只保留结论报告和两套可复现脚本。

## 结论报告（保留）

| 文档 | 内容 |
|---|---|
| [a5_pool_device_urma_investigation.md](./a5_pool_device_urma_investigation.md) | `device_urma` 池化完整定位：背景、UB 拓扑、CLOS 不可达、FULL_MESH 方案与证据 |
| [a5_pool_full_mesh_8rank_analysis.md](./a5_pool_full_mesh_8rank_analysis.md) | FULL_MESH 卡数边界（2/4/8 rank）、r120 vs r181 镜像差异、CI skip 问题 |
| [a5_pr.md](./a5_pr.md) | PR-A5 池化看护的代码改动与提交说明（P2/P7/P8/P9） |

最新 P4（DP4×PP2）启动卡死定位见
[../diagnostics/20261202_p4_dp4_pp2_hccl_4rank_allgather_hang.md](../diagnostics/20261202_p4_dp4_pp2_hccl_4rank_allgather_hang.md)。

## 可复现脚本（保留）

### a5_02_pool_mesh_20261126/

950DT（lab-worker-a5-02）FULL_MESH 2 卡池化成功基线，Qwen3.8-27B w8a8 / TP2。

- `atlas_850_1.orig.json`：驱动 topo 备份（52 条边）
- `mmc-local.conf` / `mmc-meta.conf`：memcache 本地/元数据配置
- `start_meta.sh` / `serve.sh` / `hit_test.py`：启动 MetaService、vLLM 服务、16K 命中测试
- 关键点：`TEST_MF_TRANSPORT_FULL_MESH=1`；冷 2.07 s / 热 0.16 s，本地前缀命中 16,128

### a5_04_pool_r181_20261126/

r181 镜像下 FULL_MESH 卡数边界与 8 卡池化实验（lab-worker-a5-04，950PR）。

- `gate_loop.sh` / `gate_rank.sh` / `gate_rank2.sh`：
  `mfcli benchmark --protocol device_urma` 的 2/4/8 rank 梯度（ulimit 对照脚本原在已删除的
  `a5_04_pool_ulimit_20261126/`，结论见分析文档）
- `serve.sh` / `serve8.sh`：2 卡 TP2、8 卡 DP8×TP1 池化服务
- `hit.py` / `stop_engine.sh`、`mmc-*.conf`：命中测试与清理
- 结论见 [a5_pool_full_mesh_8rank_analysis.md](./a5_pool_full_mesh_8rank_analysis.md)

## 已删除（仅保留结论，原始脚本不再保留）

| 目录 | 删除原因 |
|---|---|
| `a5_01_pool_validation_20261126/` | 首个容器试验，结论已并入调查报告 §7.1 |
| `a5_02_pool_validation_20261126/` | 与 `a5_02_pool_mesh_20261126` 重复的早期脚本 |
| `a5_03_pool_validation_20261126/` | .7 宿主归档，结论已并入调查报告 |
| `a5_04_pool_validation_20261126/` | 6.3 宿主归档，结论已并入调查报告 |
| `a5_04_pool_ulimit_20261126/` | ulimit 对照实验，结论已并入 FULL_MESH 卡数分析 |
