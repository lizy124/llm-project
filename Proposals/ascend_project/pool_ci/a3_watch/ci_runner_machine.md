# CI / NPU 机器与 FabricMem 验证环境

> 更新时间：2026-11-17
> 用途：FabricMem / KVPool 传输验证的机器能力核对与排障参考。
> 说明：宿主机信息与容器内信息分开记录，避免混淆。

---

## 0. 结论速览

| 结论 | 内容 |
|---|---|
| 软件链路 | 集群容器内已满足 FabricMem：CANN 9.2.1、Mooncake 0.3.14rc3、driver 26.0.rc3、Ascend910（A3/910C） |
| 主要缺口 | 大页 `HugePages_Total=0`，只有 2M、无 1G；需要主机侧内存规整 |
| 待确认 | 灵衢（LingQu）计算网络版本 ≥ 1.5.0；容器内 NPU 设备可见性 |
| CI 失败证据 | 32 TiB 虚拟内存预留失败：`EL0004` / `ret:207001` / `size:35184372088832` |
| 下一步 | 用 `max_capacity=2`（2 TiB）复现对照，再与 32 对比定位 runner 限制 |

---

## 1. 机器清单

| 主机名 | 角色 | 架构 | 是否可做 FabricMem 验证 |
|---|---|---|---|
| `os-node-created-xmsfs` | NPU 实验机 | aarch64 | 软件满足，大页未配置；灵衢待确认 |
| `ecs-865f` | 跳板/构建机 | x86_64 | 否（无 NPU、无 Ascend 软件栈） |

---

## 2. os-node-created-xmsfs（NPU 实验机）

### 2.1 宿主机系统

| 项 | 值 |
|---|---|
| OS | Huawei Cloud EulerOS 2.0 (aarch64) |
| Kernel | `5.10.0-182.0.0.95.r2220_156.hce2.aarch64` |
| PAGE_SIZE | 4096（4K 页） |
| CPU | Kunpeng 920 7285Z，4 sockets，8 NUMA nodes |
| 内存 | 2010 GB total，约 1964 GB available |
| NPU 设备节点 | `/dev/davinci0` ~ `/dev/davinci15` |

### 2.2 宿主机 NPU

| 项 | 值 |
|---|---|
| `npu-smi` 版本 | 26.0.rc3 |
| 设备 | 8 × Ascend910（共 16 chip） |
| HBM | 65536 MB / chip，Health 全部 OK |
| `Hugepages-Usage(page)` | `0 / 0`（所有卡） |
| 运行进程 | 当前无进程占用 |

### 2.3 宿主机驱动与固件

| 项 | 值 |
|---|---|
| HDK / driver | `Version=26.0.rc3`（≥ 25.5，满足 FabricMem 要求） |
| ascendhal | `7.35.23` |
| driver Innerversion | `V100R001C10SPC003B220` |
| firmware | `9.0.0.3.220` |
| firmware 兼容驱动 | `[24.0,24.1]`、`[25.0,25.5]`、`[26.0,26.0]` |

### 2.4 容器内软件版本（实测）

| 组件 | 值 |
|---|---|
| CANN | 9.2.1（`/usr/local/Ascend/cann-9.2.1`，`ASCEND_HOME_PATH` 确认） |
| SOC_VERSION | `ascend910_9391`（A3/910C） |
| Python | 3.12.16（`PATH` / `LD_LIBRARY_PATH` 推断） |
| torch_npu | `2.10.0.post7` |
| vllm | `0.33.0+empty` |
| vllm_ascend | `0.19.1rc2.dev3509+g3f1de8b04` |
| Mooncake | `mooncake-transfer-engine-npu 0.3.14rc3` |

> 说明：`/usr/local/Ascend/ascend-toolkit/latest/version.cfg` 为空是正常的，CANN 实际装在 `cann-9.2.1` 目录。

### 2.5 容器内资源限制与现状

| 项 | 值 | 判定 |
|---|---|---|
| `HugePages_Total` | 0 | ✗ |
| `HugePages_Free` | 0 | ✗ |
| `Hugepagesize` | 2048 kB（2M） | 只有 2M，无 1G |
| `nr_hugepages` | 0 | ✗ |
| `nr_overcommit_hugepages` | 0 | ✗ |
| `vm.overcommit_memory` | 1（always overcommit） | 对 VA 预留有利 |
| `ulimit -v` | unlimited | ✓ |
| cgroup `memory.max` | 空（未读到限制） | — |
| `/proc/cmdline` | 无 `hugepagesz=1G` / `default_hugepagesz=1G` | 只能走 2M 回退 |
| hugetlbfs | `/dev/hugepages`（pagesize=2M） | 已挂载，无预留页 |
| `/dev/shm` | `huge=advise` | — |

容器内环境变量现状：

- 已设置：`ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.1`、`SOC_VERSION=ascend910_9391`、CANN/ATB 相关 `PATH` / `LD_LIBRARY_PATH` / `PYTHONPATH`
- 未设置：`ASCEND_ENABLE_USE_FABRIC_MEM`、`ASCEND_AUTO_CONNECT`、`ASCEND_GLOBAL_RESOURCE_CONFIG`、`HCCL_INTRA_ROCE_ENABLE`、`ASCEND_RT_VISIBLE_DEVICES`
- 结论：基线干净，没有外部 env 覆盖 FabricMem 配置

### 2.6 FabricMem 前提对照

| 依赖 | 要求 | 实测 | 结论 |
|---|---|---|---|
| HDK | ≥ 25.5 | 26.0.rc3 | ✓ |
| 灵衢计算网络 | ≥ 1.5.0 | 容器内无 `hccn_tool` / rpm，未确认 | 待查 |
| CANN | ≥ 9.0 | 9.2.1 | ✓ |
| Mooncake | ≥ 0.3.11，且 ≠ 0.3.13 | 0.3.14rc3 | ✓（rc 版本，可用但留意） |
| 硬件 | Atlas A3 训练/推理 | 8 × Ascend910，SOC `ascend910_9391` | ✓ |
| 大页/内存规整 | 有可用大页，碎片可整理 | 大页 total=0，仅 2M，无 1G | ✗ |

### 2.7 灵衢（LingQu）

- 容器内未找到 `lingqu` / `hccn` / `hccs` 相关 rpm
- 未找到 `hccn_tool`
- 需在宿主机或由集群管理员确认计算网络版本（要求 ≥ 1.5.0）

### 2.8 CI 上已观测到的 FabricMem 失败证据

开启 `ASCEND_ENABLE_USE_FABRIC_MEM=1` 后，环境变量与模式解析正常：

```
[AscendTE] resolved ASCEND_GLOBAL_RESOURCE_CONFIG (protocol_desc): {"fabric_memory.max_capacity": "32"}
init local segment, ... roce_mode=false, use_fabric_mem=true, hccs_device_protocol=false
Set auto_connect from ASCEND_AUTO_CONNECT to: 1
Fabric mem mode is enabled.
```

随后虚拟内存预留失败：

```
Memory_Allocation_Failure(EL0004): Failed to allocate memory requested by APP module.
rtReserveMemAddress execution failed, reason=driver error:out of memory
Call api:aclrtReserveMemAddressNoUCMemory failed, ret:207001, size:35184372088832 bytes
Call ReserveMemAddress(global_virtual_memory_, vm_size_) fail.
Call VirtualMemoryManager::GetInstance().Initialize() fail.
Call InitFabricMem() fail.
Initialize mooncake failed. ret=-1
```

判读：

1. `35184372088832 bytes = 32 TiB`，即 `max_capacity: "32"` 被按 32 TiB 虚拟内存预留
2. 失败发生在虚拟内存管理器初始化阶段，尚未进入物理大页分配
3. 失败后 engine worker 未退出，job 持续重试约 2 小时后被取消，不是初始化阻塞

### 2.9 下一步验证清单

1. 主机侧内存规整（4K 页系统，`6000` 页约 12 GB）：

```bash
echo 3 > /proc/sys/vm/drop_caches
echo 6000 > /proc/sys/vm/nr_hugepages
grep -i huge /proc/meminfo
echo 0 > /proc/sys/vm/nr_hugepages
grep -i huge /proc/meminfo
```

2. 容器内单跑 P1，先用 2 TiB：

```bash
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export ASCEND_AUTO_CONNECT=1
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"fabric_memory.max_capacity": "2"}'
unset HCCL_INTRA_ROCE_ENABLE
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn

python -m pytest -s -vv \
  tests/e2e/pull_request/four_card/test_deepseek_v4.py::test_deepseek_v4_w4a8_tp4_basic_greedy
```

3. 观察点：
   - `aclrtReserveMemAddressNoUCMemory ... size:` 应为 `2199023255552`（2 TiB）
   - `VirtualMemoryManager::Initialize()` 是否仍报 `EL0004`
4. 若 2 TiB 通过，再用 `"32"` 跑一次对照，确认本机与 CI runner 的限制差异
5. 确认容器内 `npu-smi info` 和 `/dev/davinci*` 可见
6. 确认灵衢版本 ≥ 1.5.0

---

## 3. ecs-865f（跳板/构建机，非 NPU）

| 项 | 值 |
|---|---|
| OS | Ubuntu 24.04.4 LTS，x86_64，PAGE_SIZE=4096 |
| 内存 | 7 GB |
| 磁盘 | 单盘 `vda1`，总容量约 37 GB（33.5 GB 可用） |
| Ascend 软件栈 | 无（`npu-smi` 不存在，`/usr/local/Ascend` 不存在） |
| Python / Mooncake | 无（`python` 命令不存在） |
| 大页 | Total=0，2M |
| 结论 | 不能存放模型权重，也不能做 FabricMem 验证 |

---

## 4. 采集命令附录

```bash
# 宿主机 / 容器通用：OS、NPU、驱动、大页、内存
uname -a; head -3 /etc/os-release; getconf PAGE_SIZE
npu-smi info
cat /usr/local/Ascend/driver/version.info
grep -i huge /proc/meminfo
cat /proc/sys/vm/nr_hugepages
cat /proc/sys/vm/overcommit_memory
ulimit -v
cat /sys/fs/cgroup/memory.max 2>/dev/null

# 容器内：软件版本
cat /usr/local/Ascend/cann-9.2.1/version.cfg 2>/dev/null
pip show torch-npu vllm vllm-ascend mooncake-transfer-engine-npu | grep -E "^(Name|Version):"

# 环境变量
env | grep -i -E "ASCEND|HCCL|MOONCAKE|VLLM"
```
