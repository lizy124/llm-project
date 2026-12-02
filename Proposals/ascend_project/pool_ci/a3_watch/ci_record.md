# P1 FabricMem 探测记录（2026-11-17）

> 目的：确认 PR #20757 的 P1（DSV4-Flash TP4 + MTP，mooncake layerwise）能否在 E2E runner 上走 FabricMem。
> 关联文件：`ci_runner_machine.md`（机器与容器版本）、`pr_a3.md`（P1 最终路径要求）、
> `../../../../code/vllm-ascend/tests/e2e/pull_request/four_card/test_deepseek_v4.py`（P1 用例）。

## 1. 结论状态

**已定论：本 runner 不具备 FabricMem 条件，P1 回退 RoCE。**

依据：

- 2 MB 大页 4096/40960 页都试过，`ascend_allocator` 或 `Register mem` 仍失败；
- 1 GB 大页在宿主机全局和每 NUMA 节点都无法分配（写入后仍为 0）；
- `/proc/cmdline` 没有 `default_hugepagesz=1G` / `hugepagesz=1G`；
- Mooncake A3 fabric allocator 依赖 `ACL_MEM_P2P_HUGE1G`，缺少 1 GB 页无法完成 fabric 内存注册；
- 不在 CI runner 上改内核启动参数或重启。

P1 最终路径按 `pr_a3.md` L2153 改回 RoCE。

**最终根因（2026-11-17 16:26，P1 A 腿）**：`aclrtMemExportToShareableHandleV2` 以
`ACL_MEM_SHARE_HANDLE_TYPE_FABRIC` 导出 fabric share handle 时，驱动返回
`0x702001d` / `feature not support`，并明确：

```text
This device does not support cross-server communication
drv devId=9 localServerId=1023 err:0x702001d
```

`localServerId=1023` 表示设备不在跨服务器 fabric 域内。FabricMem 需要设备属于
A3 SuperPoD / 灵衢跨服务器 fabric 域；本 runner 是单机，因此 FabricMem 不可用。
1 GB 大页不足是前置缺口，但不是 vLLM 路径上的最终失败点。

## 2. 环境

### 2.1 宿主机

| 项 | 值 |
|---|---|
| 主机名 | `os-node-created-xmsfs` |
| 架构 / OS | aarch64 / EulerOS 2.0 |
| 内存 | 2 TB |
| NPU | 8 × Ascend910（16 chip），driver 26.0.rc3，firmware 9.0.0.3.220 |
| 大页 | `HugePages_Total=0`，`Hugepagesize=2048 kB`，`AnonHugePages≈35 GB` |
| `overcommit_memory` | 1 |
| `ulimit -v` | unlimited |
| `ulimit -l` | soft 初始 65536 KB（64 MB）；`ulimit -l unlimited` 后显示 unlimited，hard 未复查 |

### 2.2 容器

| 项 | 值 |
|---|---|
| CANN | 9.2.1 |
| torch_npu | 2.10.0.post7 |
| vLLM / vllm-ascend | 0.33.0+empty / 0.19.1rc2.dev3509+g3f1de8b04 |
| Mooncake | `mooncake-transfer-engine-npu 0.3.14rc3` |
| Python | `/usr/local/python3.12.16/bin/python3`（系统 `python3` 是 3.9，无 torch/mooncake） |
| mooncake_master | `/usr/local/python3.12.16/bin/mooncake_master` |
| 可见设备 | `/dev/davinci0-15` |

### 2.3 master 启动方式

```bash
MOONCAKE_PY_DIR=$(python3 -c "import mooncake, os; print(os.path.dirname(mooncake.__file__))")
export LD_LIBRARY_PATH=$MOONCAKE_PY_DIR:$(dirname "$MOONCAKE_PY_DIR"):${LD_LIBRARY_PATH:-}

nohup /usr/local/python3.12.16/bin/mooncake_master \
  --rpc_port 50088 --metrics_port 9008 \
  --eviction_high_watermark_ratio 0.9 --eviction_ratio 0.1 \
  --default_kv_lease_ttl 11000 --logtostderr=true \
  > /home/yf/tmp_workspace/mooncake_master.log 2>&1 &
```

启动后日志：`role=leader, state=serving`；TCP 50088/9008 均可连。
`--help` 确认 0.3.14rc3 中 `--port` 已 deprecated，`--rpc_port` 为首选；`--port` 仍可用。
仓库 E2E 的 `SingleNodeMooncakeManager` 用 `--port`，在本版本不会挂，但不是首选写法。

### 2.4 参考：SIT 的 A3 Mooncake 配置

`tests/SIT/cases/features/kv_pool/DS-V4-Flash-W8A8-A3-Mooncake.yaml`：

```yaml
envs:
  ACL_OP_INIT_MODE: "1"
  ASCEND_ENABLE_USE_FABRIC_MEM: "1"
kv_pool:
  config:
    metadata_server: "P2PHANDSHAKE"
    protocol: "ascend"
    global_segment_size: "1GB"
    local_buffer_size: "1GB"
```

没有 `ASCEND_AUTO_CONNECT`，没有 `ASCEND_GLOBAL_RESOURCE_CONFIG`，也没有显式大页配置。
当前 P1 用例比它多了 `ASCEND_AUTO_CONNECT=1` 和 `ASCEND_GLOBAL_RESOURCE_CONFIG`。

## 3. 实验数据

### 3.1 CI E2E（默认配置）

P1 用例设置（commit `296741b31` 之前的行为）：

```python
os.environ["ASCEND_ENABLE_USE_FABRIC_MEM"] = "1"
os.environ["ASCEND_AUTO_CONNECT"] = "1"
```

失败链：

```text
Call api:aclrtReserveMemAddressNoUCMemory failed, ret:207001, size:35184372088832 bytes
  [virtual_memory_manager.cc:85]
Call ReserveMemAddress(global_virtual_memory_, vm_size_) fail
  [virtual_memory_manager.cc:107]
Call InitProcess() fail
  [virtual_memory_manager.cc:98]
Call VirtualMemoryManager::GetInstance().Initialize() fail
  [fabric_mem_engine.cc:120]
Call InitFabricMem() fail
  [fabric_mem_engine.cc:155]
...
AscendDirectTransport: TransferExecutor init failed, ret: -1
Failed to create client ... retry 20/20
Initialize mooncake failed. ret=-1
```

`35184372088832 bytes = 32 TiB`，`207001 = ACL_ERROR_RT_MEMORY_ALLOCATION`（CANN runtime 的 OOM 码）。

### 3.2 修正为 `max_capacity=2` 后的 P1 E2E

commit `ba483da15` 设置：

```python
os.environ["ASCEND_GLOBAL_RESOURCE_CONFIG"] = '{"fabric_memory.max_capacity": "2"}'
```

对应 E2E run `43999228435` 在 `Run selected tests with device` 阶段被取消，未拿到测试结论，
不能据此判断成功或失败。

### 3.3 最小探针

探针文件：`/home/yf/tmp_workspace/fabric_probe2.py`。核心行为：
`MooncakeDistributedStore().setup(local_hostname=<真实 IP>, metadata_server="P2PHANDSHAKE",
global_segment_size=<N>, local_buffer_size=0, protocol="ascend", rdma_devices="",
master_server_addr="127.0.0.1:50088")`。

| # | 条件 | 结果 |
|---|---|---|
| 1 | 无 master、`local_hostname=127.0.0.1` | `Failed to create client`，`setup ret=-1` |
| 2 | 有 master、未绑定 NPU context | `EE1018 No valid context`；`AscendDirectTransport: cannot allocate local segment, ret: -1`；`setup ret=-1` |
| 3 | `torch.npu.set_device(0)`，`max_capacity=32`，segment 2 GiB | `aclrtReserveMemAddressNoUCMemory ... ret:207001, size:35184372088832`；`setup ret=-1` |
| 4 | `max_capacity=2`，segment 2 GiB | VM 预留通过；`Register mem ret: 207000, addr:0x280000000000, length:2147483648`，`EL0004`；`setup ret=-600` |
| 5 | `max_capacity=1`，segment 2 GiB | 同 #4；`setup ret=-600` |
| 6 | `max_capacity=0.5` | `ParseGlobalResourceConfig` 失败（只接受整数） |
| 7 | `hccs:device` + `max_capacity=2`，segment 2 GiB | 同 #4；`setup ret=-600` |
| 8 | `max_capacity=8`，segment 2 GiB | 同 #4；`setup ret=-600` |
| 9 | `max_capacity=2`，segment 1 GiB | 同 #4（length:1073741824）；`setup ret=-600` |
| 10 | `ulimit -l unlimited` 后，`max_capacity=2`，segment 1 GiB | 同 #4；`setup ret=-600` |

### 3.4 资源状态

| 项 | 观测 |
|---|---|
| HBM | 各 chip 约 2.9–3.2 GB / 65536 MB，空闲 |
| 残留进程 | 无 vLLM；仅 `mooncake_master` |
| `npu-smi` 大页 | `Hugepages-Usage(page) 0 / 0` |
| `/proc/meminfo` 大页 | `HugePages_Total=0`，`HugePages_Free=0` |

## 4. 配置语义（来自官方文档）

### 4.1 `fabric_memory.max_capacity`

HIXL `OPTION_GLOBAL_RESOURCE_CONFIG` 文档：

```json
{
  "fabric_memory.max_capacity": "128",   // 虚拟内存池大小，(0,1024] 整数，默认 64，单位 TB
  "fabric_memory.task_stream_num": "1"   // 默认 4
}
```

这与实测一致：`"32"` → 请求 32 TiB；`"2"` → 绕过 32 TiB 预留失败。
因此该字段是 **TB 级** 的虚拟内存池大小，不是 GB。

### 4.2 HIXL 内存注册约束

`RegisterMem` 文档：

- Host 内存必须用 `aclrtMallocHost` 申请；
- Device 内存用 `aclrtMalloc`，HCCS 传输需 `ACL_MEM_MALLOC_HUGE_ONLY`；
- 最大注册 50 GB Device 内存 / 20 GB Host 内存；
- `RegisterMem` 必须与 `Initialize` 同线程调用。

ADXL `MallocMem` 只支持申请 Host 内存。

### 4.3 FabricMem 前置

Mooncake Ascend Direct Transport 文档：

- FabricMem 需要 **CANN 9.0+** 和 **HDK 26.0+**，仅 A3；
- 需要 `/etc/hccn.conf`；
- HCCS 注册内存需页表对齐（Device 内存 2 MB 对齐）。

### 4.4 错误码

| 码 | 来源 | 含义 |
|---|---|---|
| `207001` | CANN `rt_error_codes.h` | `ACL_ERROR_RT_MEMORY_ALLOCATION`（OOM） |
| `207000` | CANN `rt_error_codes.h` | `ACL_ERROR_RT_FEATURE_NOT_SUPPORT` |
| `EL0004` | driver | Memory Allocation Failure |

注意：`Register mem ret: 207000` 是 HIXL 的返回值，是否原样透传 ACL 码尚未在安装目录中核实，
不能单独据此断定“FabricMem 特性不支持”。

## 5. 分析

### 5.1 已证实

1. `max_capacity` 控制 VM 预留大小：`32` 请求 32 TiB 并失败；`2`/`1` 能通过该阶段。
2. 新失败点是 HIXL `Register mem` 注册 1–2 GiB 本地段，底层返回 `EL0004`。
3. 失败与以下因素无关：
   - master 未启动（master 已 leader/serving，端口可连）
   - 未绑定 NPU context（已 `torch.npu.set_device(0)`）
   - HBM 被占用（HBM 空闲、无残留 vLLM）
   - segment 大小（1 GiB 和 2 GiB 都失败）
   - 配额大小（2、8 都失败）
   - `hccs:device` 协议描述（无变化）
   - 软 memlock 限制（已 `unlimited`）

### 5.2 尚未排除

1. **硬 memlock 仍是 64 MB**：`ulimit -Hl` 初始为 65536，`ulimit -l unlimited` 是否真正抬高了 hard
   尚未复查；需在探针进程内打印 `resource.getrlimit(RLIMIT_MEMLOCK)`。
2. **`ASCEND_AUTO_CONNECT=1`**：SIT 参考配置不设该变量，P1 设了；需做一次不设的对照。
3. **HIXL/HDK/FabricMem 能力或版本不匹配**：CANN 9.2.1、driver 26.0.rc3（RC）、firmware 9.0.0.3.220，
   是否满足 HDK 26.0+ 的正式 FabricMem 能力，尚未确认。
4. **Mooncake wheel 与 HIXL 版本配对**：`mooncake-transfer-engine-npu 0.3.14rc3` 编译时依赖的
   HIXL/ADXL 接口，是否与容器内 CANN 9.2.1 的运行时一致，尚未确认。

### 5.3 与 memcache 的关系

memcache 能启动只说明 MetaService 和基础网络正常；它走 memfabric / `device_sdma` 路径，
不经过 HIXL 的 `adxl MallocMem`/FabricMem，不能作为 FabricMem 可用的证据。
反过来，FabricMem 失败也不能否定 memcache 路径。

## 6. 待执行检查

按顺序执行，结果回填本文件。

### 6.1 确认 207000 的本机定义

```bash
HEADER=$(find /usr/local/Ascend -name rt_error_codes.h 2>/dev/null | head -1)
echo "HEADER=$HEADER"
grep -n "207000\|207001" "$HEADER" | head
```

### 6.2 确认 HIXL/ADXL 与 hccn.conf

```bash
ls -l /usr/local/Ascend/ascend-toolkit/latest/lib64/libhixl* \
      /usr/local/Ascend/ascend-toolkit/latest/lib64/libadxl* 2>/dev/null
ls -l /etc/hccn.conf
```

### 6.3 干净对照：不设 `ASCEND_AUTO_CONNECT`，1 GiB 段

```bash
cd /home/yf/tmp_workspace
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
PY=/usr/local/python3.12.16/bin/python3
export LOCAL_IP=$(hostname -I | awk '{print $1}')
unset HCCL_INTRA_ROCE_ENABLE ASCEND_AUTO_CONNECT
export ACL_OP_INIT_MODE=1
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"fabric_memory.max_capacity":"8"}'

PROBE_SEGMENT_BYTES=1073741824 $PY - <<'PY' 2>&1 | tee probe_sit_1g.log | \
  grep -E "RLIMIT_MEMLOCK|GlobalResourceConfig|Register mem|setup ret|Memory_Allocation_Failure"
import resource
print("RLIMIT_MEMLOCK:", resource.getrlimit(resource.RLIMIT_MEMLOCK))
import runpy
import torch
import torch_npu  # noqa: F401
torch.npu.set_device(0)
runpy.run_path("/home/yf/tmp_workspace/fabric_probe2.py", run_name="__main__")
PY
```

### 6.4 64 MB 段对照

```bash
PROBE_SEGMENT_BYTES=67108864 $PY - <<'PY' 2>&1 | tee probe_sit_64m.log | \
  grep -E "GlobalResourceConfig|Register mem|setup ret|Memory_Allocation_Failure"
import runpy
import torch
import torch_npu  # noqa: F401
torch.npu.set_device(0)
runpy.run_path("/home/yf/tmp_workspace/fabric_probe2.py", run_name="__main__")
PY
```

## 7. 判读与决策树

| 6.x 结果 | 结论 | 动作 |
|---|---|---|
| `RLIMIT_MEMLOCK` 仍是 64 MB，64 MB 段能过 | 容器锁页限制，不是能力问题 | 尝试在 CI 容器提 hard limit；不行则回退 RoCE |
| 不设 `ASCEND_AUTO_CONNECT` 后通过 | P1 多设了该变量 | 去掉 `ASCEND_AUTO_CONNECT`，保留 FabricMem |
| 1 GiB 失败、64 MB 也失败，且 RLIMIT 已 unlimited | HIXL/HDK/FabricMem 能力或版本问题 | 回退 RoCE（`ASCEND_ENABLE_USE_FABRIC_MEM=0` + `HCCL_INTRA_ROCE_ENABLE=1`） |
| 207000 在本机头文件中不是 `FEATURE_NOT_SUPPORT` | 之前的映射不成立 | 按本机头文件重新解释，再决定 |

回退 RoCE 的代码位置与写法见 `pr_a3.md` L2153：

```python
# P1 runner uses the RoCE path; fabric-mem is unavailable.
os.environ["ASCEND_ENABLE_USE_FABRIC_MEM"] = "0"
os.environ["HCCL_INTRA_ROCE_ENABLE"] = "1"
```

## 8. 时间线

| 时间（2026-11-17） | 事件 |
|---|---|
| 11:33 | master 启动，leader/serving，50088/9008 可连 |
| 11:35 | 无 device context 的探针失败（EE1018 / cannot allocate local segment） |
| 12:44 | `max_capacity=32` 探针复现 32 TiB 预留失败（207001） |
| 12:48 | `max_capacity=2/1` 通过 VM 预留，卡在 `Register mem`（207000 / EL0004，ret=-600） |
| 12:48 | `max_capacity=0.5` 解析失败（只接受整数） |
| 12:50 | `hccs:device` + 2 失败；`cap=8` 失败 |
| 12:51 | 1 GiB 段失败；HugePages=0；memlock soft=64 MB |
| 12:52 | `ulimit -l unlimited` 后 1 GiB 段仍失败 |

## 9. 备注

- 本文只记录探测数据与分析，不代表最终结论；在 6.x 检查完成前不修改 P1 代码。
- 机器与容器版本细节见 `ci_runner_machine.md`。
- 探针位于 runner 的 `/home/yf/tmp_workspace/fabric_probe2.py`，不进入仓库。

## 10. 追加记录（14:13）

### 10.1 不设 `ASCEND_AUTO_CONNECT` + 1 GiB 段

条件：`ACL_OP_INIT_MODE=1`、`ASCEND_ENABLE_USE_FABRIC_MEM=1`、
`ASCEND_GLOBAL_RESOURCE_CONFIG='{"fabric_memory.max_capacity":"8"}'`，
`unset ASCEND_AUTO_CONNECT`，`PROBE_SEGMENT_BYTES=1073741824`。

结果：

```text
RLIMIT_MEMLOCK: (67108864, 67108864)          # 64 MiB soft + hard
GlobalResourceConfig: {"fabric_memory.max_capacity":"8"}
Failed to initialize AdxlEngine, status: 503900,
  errmsg: Memory_Allocation_Failure(EL0004)
  ... 约每 1.1 s 重试一次，共 18 次 ...
setup ret=-1
```

与 12:50 的 `cap=8 + ASCEND_AUTO_CONNECT=1` 相比，失败点从 `Register mem` 提前到了
`AdxlEngine` 初始化，但底层错误仍是 `EL0004`。说明关掉 `ASCEND_AUTO_CONNECT` 只是改变了
分配时机，没有绕开内存分配失败。

### 10.2 64 MB 段

条件同上，`PROBE_SEGMENT_BYTES=67108864`。

结果：`GlobalResourceConfig` 打印后，`setup ret=-600`；过滤后的日志里没有
`Register mem` / `Memory_Allocation_Failure` 行。需要看完整 `probe_sit_64m.log`
才能确定它失败在哪一步。

### 10.3 新判断

`RLIMIT_MEMLOCK=(64 MiB, 64 MiB)` 是当前最强的解释：HIXL `MallocMem` 只申请 Host 内存，
`RegisterMem` 要求 Host 内存由 `aclrtMallocHost` 申请；64 MiB 锁页上限不足以支撑
1–2 GiB 的本地段。shell 里的 `ulimit -l unlimited` 没有传递到该探针进程。

下一步必须做进程内 `resource.setrlimit(RLIMIT_MEMLOCK, (RLIM_INFINITY, RLIM_INFINITY))`，
确认容器是否允许抬高 hard limit：

- 允许，且 1 GiB 段通过 → 问题在锁页，P1 需要在测试进程内提 limit 或由容器启动参数放开；
- 不允许（EPERM）→ 容器缺少 `CAP_IPC_LOCK`/`--ulimit memlock=-1`，FabricMem 在本 CI 容器内不可用，
  回退 RoCE。

### 10.4 64 MB 段完整日志（14:14）

```text
install AscendDirectTransport for: 192.168.0.192:15519
[AscendTE] init local segment ... roce_mode=false, use_fabric_mem=true, hccs_device_protocol=false
AutoConnect enabled by capability probe
Fabric mem mode is enabled.
[AscendTE] init adxl, GlobalResourceConfig: {"fabric_memory.max_capacity":"8"}
Success to initialize adxl engine:192.168.0.192:20005, pid:29588
[affinity] DSMI URMA name unavailable for logic device 0, ret=65534
Local buffer size is 0, skip registering local memory
E ascend_allocator.cpp:511] Fabric mem best-effort failed:
  cannot allocate at least 50% of target=67108864
E real_client.cpp:1460] Failed to allocate segment memory，ASCEND_ENABLE_USE_FABRIC_MEM='1'
setup ret=-600
```

关键变化：

1. `AdxlEngine` 初始化成功，不再卡在 `Register mem`；
2. 失败点是 Mooncake `ascend_allocator` 分配 segment，目标 64 MB，连 50%（32 MB）都拿不到；
3. `DSMI URMA name unavailable for logic device 0, ret=65534` 是警告，暂未确认是否相关；
4. 机器 `HugePages_Total=0`，而 Mooncake Ascend allocator 使用 pinned hugepages，
   这是当前最合理的解释。

下一步：分配 2 MB 大页后重跑 64 MB 段；若通过，再逐步放大到 P1 需要的 2 GB。

### 10.5 2 MB 大页 + 进程内提 memlock 后（14:22）

条件：`HugePages_Total=4096`（2 MB × 4096 = 8 GB），进程内
`resource.setrlimit(RLIMIT_MEMLOCK, (RLIM_INFINITY, RLIM_INFINITY))`。

| 段大小 | RLIMIT | 结果 |
|---|---|---|
| 64 MiB | before `(67108864, 67108864)`，after `(-1, -1)` | `AdxlEngine` 初始化成功；`ascend_allocator.cpp:511 Fabric mem best-effort failed: cannot allocate at least 50% of target=67108864`；`setup ret=-600` |
| 1 GiB | 同上 | `AdxlEngine` 反复 `EL0004`；`setup ret=-1` |

结论：

1. 进程内可以抬高 hard limit，`memlock` 不再是阻塞项；
2. 2 MB 大页 + 8 GB 空闲仍不能完成 fabric segment 分配；
3. Mooncake `ascend_allocator` 在 A3 上使用
   `aclrtMallocPhysical` 的 `ACL_MEM_P2P_HUGE1G`，需要的是 **1 GB 大页**，
   不是 2 MB 大页（见 Mooncake Ascend Direct Transport 实现说明）。

下一步：检查并分配 per-NUMA-node 的 `hugepages-1048576kB`，再重跑 64 MiB / 1 GiB 两档。
若 1 GB 大页无法分配，或分配后仍 `EL0004`，则说明该 A3 互联形态不支持 `ACL_MEM_P2P_HUGE1G`，
FabricMem 不可用，P1 回退 RoCE。

### 10.6 80 GB 2 MB 池 + 1 GB 页检查（14:35）

`HugePages_Total=40960`（80 GB，2 MB 页）时：

| 段大小 | 结果 |
|---|---|
| 64 MiB | `AdxlEngine` 初始化成功；`ascend_allocator.cpp:511 Fabric mem best-effort failed: cannot allocate at least 50% of target=67108864`；`setup ret=-600` |
| 1 GiB | `ascend_allocator.cpp:378 Call adxl MallocMem suc, va:0x280000000000, size:1073741824`；随后 `Register mem ret: 207000 ... EL0004`；`setup ret=-600` |

释放 2 MB 池后，在宿主机检查 1 GB 大页：

- 全局 `echo 1 > /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages` 后读回仍为 0；
- 每 NUMA 节点（node0–node7）`echo 1 > .../hugepages-1048576kB/nr_hugepages` 后全部为 0；
- `/proc/cmdline` 无 `default_hugepagesz=1G` / `hugepagesz=1G`；
- dmesg 无 hugetlb 相关输出。

结论：宿主机无法分配 1 GB 大页，Mooncake A3 fabric allocator 的 `ACL_MEM_P2P_HUGE1G`
不可用。FabricMem 在本 runner 上不可行，P1 回退 RoCE。

### 10.7 vLLM A 腿的最终失败链（16:26）

在 `feat/p1-on-3f1de8b04` 的 A-only 分支上，用 W8A8 + TP8 跑到
`register_kv_caches → validate_layerwise_support → ensure_initialized → _setup_store`，
`mooncake_backend.py:464` 打印：

```text
Initialize mooncake failed. ret=-600, metadata_server=P2PHANDSHAKE.
```

同一 worker 的完整底层链路：

```text
Success to initialize adxl engine:192.168.0.192:20944
[affinity] DSMI URMA name unavailable for logic device 9, ret=65534
Call adxl MallocMem suc, va:0x280000000000, size:2147483648
Mounting segment: 2147483648 bytes, 2147483648 of 2147483648
Register mem ret: 207000 ... EL0004
This device does not support cross-server communication
drv devId=9 localServerId=1023 err:0x702001d
rtMemExportToShareableHandleV2 execution failed, reason=driver error:feature not support
Call aclrtMemExportToShareableHandleV2(..., ACL_MEM_SHARE_HANDLE_TYPE_FABRIC, &share_handle) fail.
Export fabric share handle failed.
Call FabricMemAllocator::ExportToShareableHandle(...) fail.
Call ExportSegment(...) fail.
Call local_memory_.RegisterMem(...) fail.
Failed to register mem, type:1, addr:0x280000000000, size:2147483648 B
```

判读：

1. `MallocMem` 已成功，不是容量或大页不足；
2. 失败在 `aclrtMemExportToShareableHandleV2` 的 `FABRIC` handle 导出；
3. 驱动明确报 `This device does not support cross-server communication`，
   `localServerId=1023` 表示设备不在跨服务器 fabric 域；
4. 这是硬件/集群拓扑能力，不是配置项、不是 memlock、不是 `max_capacity`；
5. 只有把 runner 接入 A3 SuperPoD / 灵衢跨服务器 fabric 域才可能支持 FabricMem；
   单机 A3 上应走 RoCE。

## 11. 对比验证手册（在支持 FabricMem 的机器上复跑）

> 用途：把这套流程原样拿到一台“已知能跑 Mooncake + FabricMem”的 A3 机器上复跑，
> 与本记录第 10 节的结果逐项对比，定位差异来自机器能力、大页、锁页还是配置。
> 建议全程保留命令输出和日志文件，最后填第 11.9 节的对比表。

### 11.1 前置条件

| 项 | 要求 |
|---|---|
| 硬件 | Atlas A3（800I/T A3 或 A3 SuperPoD） |
| CANN | >= 9.0（本 runner 9.2.1） |
| HDK / driver | >= 26.0（本 runner 26.0.rc3） |
| Mooncake | `mooncake-transfer-engine-npu`，建议与目标机一致（本 runner 0.3.14rc3） |
| 大页 | 至少能分配 1 GB 大页（`ACL_MEM_P2P_HUGE1G`） |
| 容器 | 能访问 `/dev/davinci*`，能写 `/proc/sys/vm/nr_hugepages` 和 `hugepages-1048576kB` |
| Python | 装有 `torch`、`torch_npu`、`mooncake` 的解释器（本 runner 为 `/usr/local/python3.12.16/bin/python3`） |

### 11.2 机器与容器信息采集

宿主机（OS / 内核 / 大页能力）：

```bash
# OS
cat /etc/os-release
hostnamectl 2>/dev/null | head -8

# 内核
uname -a
uname -r
cat /proc/version
cat /proc/cmdline

# 内核大页编译选项（关键）
grep -E "CONFIG_HUGETLBFS|CONFIG_HUGETLB_PAGE|CONFIG_HUGETLB_PAGE_SIZE_VARIABLE|CONFIG_ARCH_WANT_GENERAL_HUGETLB" /boot/config-$(uname -r) 2>/dev/null

# 页大小与位宽
getconf PAGE_SIZE
getconf LONG_BIT

# 大页池
grep -E "HugePages_Total|HugePages_Free|Hugepagesize" /proc/meminfo
ls /sys/kernel/mm/hugepages/
for n in $(ls /sys/devices/system/node | grep -E '^node[0-9]+$'); do
  echo "node $n: 1G=$(cat /sys/devices/system/node/$n/hugepages/hugepages-1048576kB/nr_hugepages 2>/dev/null)/$(cat /sys/devices/system/node/$n/hugepages/hugepages-1048576kB/free_hugepages 2>/dev/null) 2M=$(cat /sys/devices/system/node/$n/hugepages/hugepages-2048kB/nr_hugepages 2>/dev/null)/$(cat /sys/devices/system/node/$n/hugepages/hugepages-2048kB/free_hugepages 2>/dev/null)"
done

# 设备与驱动
npu-smi info | head -14
cat /usr/local/Ascend/driver/version.info 2>/dev/null || true
```

容器（OS userland / 运行时版本）：

```bash
cat /etc/os-release
uname -a
cat /proc/version
ldd --version | head -1
cat /usr/local/Ascend/version.info 2>/dev/null
cat /usr/local/Ascend/ascend-toolkit/latest/version.cfg 2>/dev/null

ls -l /.dockerenv
which mooncake_master
/usr/local/python3.12.16/bin/python3 -c "import torch, torch_npu, mooncake; print(torch.__version__, torch_npu.__version__, mooncake.__file__)"
ls -l /dev/davinci* | head
ls -l /etc/hccn.conf
/usr/local/python3.12.16/bin/mooncake_master --help 2>&1 | grep -E "rpc_port|metrics_port|eviction|lease"
```

重点记录：

- 内核版本 / 发行版（本 runner：`5.10.0-182.0.0.95.r2220_156.hce2.aarch64`，EulerOS 2.0）
- `CONFIG_HUGETLB_PAGE_SIZE_VARIABLE` 是否存在
- `/proc/cmdline` 是否有 `default_hugepagesz=1G` / `hugepagesz=1G`
- 每节点 1 GB / 2 MB 大页 total/free
- 容器 userland 的 glibc 版本（Mooncake wheel 是 manylinux_2_35）
- `mooncake_master` 的绝对路径、Python 解释器路径、`--rpc_port` 是否可用

### 11.3 大页准备

#### 2 MB 大页

宿主机或容器内（能写即可）：

```bash
echo 4096 > /proc/sys/vm/nr_hugepages
grep -E "HugePages_Total|HugePages_Free" /proc/meminfo
```

#### 1 GB 大页（关键）

```bash
# 全局
cat /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages
echo 8 > /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages
cat /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages

# 每 NUMA 节点
for n in $(ls /sys/devices/system/node | grep -E '^node[0-9]+$'); do
  echo 8 > /sys/devices/system/node/$n/hugepages/hugepages-1048576kB/nr_hugepages
  echo "node $n: total=$(cat /sys/devices/system/node/$n/hugepages/hugepages-1048576kB/nr_hugepages) free=$(cat /sys/devices/system/node/$n/hugepages/hugepages-1048576kB/free_hugepages)"
done
```

判读：

- `free_hugepages > 0` → 1 GB 页可用，继续；
- 写成功但读回 0 → 内核分配不出 1 GB 连续页，FabricMem 大概率不可用；
- 目录不存在 → 内核不支持 1 GB 页。

#### 是否必须 1 GB 页

Mooncake `ascend_allocator` 在 A3 上使用 `aclrtMallocPhysical` 的 `ACL_MEM_P2P_HUGE1G`。
若目标机的 allocator 版本支持 2 MB 回退，2 MB 页也可能通过；以探针结果为准。

### 11.4 锁页（memlock）

容器内检查：

```bash
ulimit -l
ulimit -Hl
```

探针进程内会执行：

```python
import resource
resource.setrlimit(resource.RLIMIT_MEMLOCK,
                   (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
```

如果容器内报 `PermissionError/EPERM`，需要在启动容器时加：

```bash
docker run --ulimit memlock=-1 --cap-add IPC_LOCK ...
```

### 11.5 启动 mooncake_master

在容器内：

```bash
MOONCAKE_PY_DIR=$(/usr/local/python3.12.16/bin/python3 -c "import mooncake, os; print(os.path.dirname(mooncake.__file__))")
export LD_LIBRARY_PATH=$MOONCAKE_PY_DIR:$(dirname "$MOONCAKE_PY_DIR"):${LD_LIBRARY_PATH:-}

nohup /usr/local/python3.12.16/bin/mooncake_master \
  --rpc_port 50088 --metrics_port 9008 \
  --eviction_high_watermark_ratio 0.9 --eviction_ratio 0.1 \
  --default_kv_lease_ttl 11000 --logtostderr=true \
  > /home/yf/tmp_workspace/mooncake_master.log 2>&1 &
echo $! > /home/yf/tmp_workspace/mooncake_master.pid

sleep 5
tail -n 20 /home/yf/tmp_workspace/mooncake_master.log
/usr/local/python3.12.16/bin/python3 - <<'PY'
import socket
for port in (50088, 9008):
    try:
        socket.create_connection(("127.0.0.1", port), timeout=2).close()
        print(f"port {port}: open")
    except OSError as exc:
        print(f"port {port}: {exc}")
PY
```

期望：日志出现 `role=leader, state=serving`，50088/9008 可连。

> 版本差异：0.3.11 的文档使用二进制 `--rpc_port`；仓库 E2E 的 manager 用 `--port`（已 deprecated，但仍可用）。
> 以目标机 `--help` 为准。

### 11.6 探针文件

保存为 `/home/yf/tmp_workspace/fabric_probe2.py`：

```python
#!/usr/bin/env python3
"""Minimal Mooncake FabricMem probe: no vLLM, no model weights."""
import json
import os
import socket
import sys
import tempfile


def local_ip() -> str:
    ip = os.environ.get("LOCAL_IP", "").strip()
    if ip:
        return ip
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def main() -> int:
    master = os.environ.get("MOONCAKE_MASTER", "127.0.0.1:50088")
    host = local_ip()
    segment = int(os.environ.get("PROBE_SEGMENT_BYTES", 2 * 1024**3))
    local_buffer = int(os.environ.get("PROBE_LOCAL_BUFFER_BYTES", 0))

    cfg = {
        "metadata_server": "P2PHANDSHAKE",
        "protocol": "ascend",
        "master_server_address": master,
        "global_segment_size": segment,
        "local_buffer_size": local_buffer,
        "preferred_segment": False,
        "prefer_alloc_in_same_node": True,
    }
    cfg_path = os.path.join(tempfile.gettempdir(), "fabric_probe_mooncake.json")
    with open(cfg_path, "w", encoding="utf-8") as handle:
        json.dump(cfg, handle, indent=2)

    print("env:")
    for key in (
        "ASCEND_ENABLE_USE_FABRIC_MEM",
        "ASCEND_AUTO_CONNECT",
        "ASCEND_GLOBAL_RESOURCE_CONFIG",
        "HCCL_INTRA_ROCE_ENABLE",
    ):
        print(f"  {key}={os.environ.get(key)!r}")
    print(f"local_hostname={host} master={master}")
    print(json.dumps(cfg, indent=2))

    from mooncake.store import MooncakeDistributedStore

    store = MooncakeDistributedStore()
    ret = store.setup(
        local_hostname=host,
        metadata_server=cfg["metadata_server"],
        global_segment_size=segment,
        local_buffer_size=local_buffer,
        protocol=cfg["protocol"],
        rdma_devices="",
        master_server_addr=master,
    )
    print(f"setup ret={ret}")
    if ret != 0:
        return 1

    try:
        store.put("probe:key", b"hello-fabric")
        print(f"put/get ok: {store.get('probe:key')!r}")
    except Exception as exc:
        print(f"put/get failed: {type(exc).__name__}: {exc}")
    finally:
        try:
            store.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

### 11.7 运行矩阵

所有用例都在容器内、master 已就绪后执行。每个用例单独一个进程，避免状态污染。

通用前缀：

```bash
cd /home/yf/tmp_workspace
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
PY=/usr/local/python3.12.16/bin/python3
export LOCAL_IP=$(hostname -I | awk '{print $1}')
unset HCCL_INTRA_ROCE_ENABLE ASCEND_AUTO_CONNECT
unset ASCEND_GLOBAL_RESOURCE_CONFIG
```

每个用例的执行模板（把 `CASE`、`SEG`、`CFG`、`AUTO` 替换掉）：

```bash
CASE=baseline
SEG=67108864
CFG='{"fabric_memory.max_capacity":"8"}'
AUTO=0

echo "===== $CASE ====="
if [ "$AUTO" = "1" ]; then export ASCEND_AUTO_CONNECT=1; else unset ASCEND_AUTO_CONNECT; fi
PROBE_SEGMENT_BYTES=$SEG ASCEND_ENABLE_USE_FABRIC_MEM=1 \
ASCEND_GLOBAL_RESOURCE_CONFIG="$CFG" $PY - <<'PY' 2>&1 | tee "probe_${CASE}.log" | \
  grep -E "RLIMIT|GlobalResourceConfig|Success to initialize adxl|MallocMem suc|Register mem|ascend_allocator|Failed to allocate segment|setup ret|Memory_Allocation_Failure|ParseGlobalResourceConfig"
import resource
print("RLIMIT before:", resource.getrlimit(resource.RLIMIT_MEMLOCK), flush=True)
try:
    resource.setrlimit(resource.RLIMIT_MEMLOCK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
except Exception as exc:
    print("setrlimit failed:", type(exc).__name__, exc, flush=True)
print("RLIMIT after:", resource.getrlimit(resource.RLIMIT_MEMLOCK), flush=True)
import runpy
import torch
import torch_npu  # noqa: F401
torch.npu.set_device(0)
runpy.run_path("/home/yf/tmp_workspace/fabric_probe2.py", run_name="__main__")
PY
```

建议按以下矩阵逐项跑：

| # | CASE | AUTO_CONNECT | GLOBAL_RESOURCE_CONFIG | segment | 目的 |
|---|---|---|---|---|---|
| 1 | `baseline` | 0 | 不设 | 64 MiB | 看默认 64 TB 配额下是否直接 32 TiB 预留失败 |
| 2 | `cap8_64m` | 0 | `{"fabric_memory.max_capacity":"8"}` | 64 MiB | 最小容量，排除配额 |
| 3 | `cap8_1g` | 0 | 同上 | 1 GiB | 对齐 SIT 的 `global_segment_size=1GB` |
| 4 | `cap8_2g` | 0 | 同上 | 2 GiB | 对齐 P1 的 2 GB 段 |
| 5 | `auto_cap8_1g` | 1 | 同上 | 1 GiB | 看 `ASCEND_AUTO_CONNECT=1` 是否改变行为 |
| 6 | `hccs_cap8_1g` | 0 | `{"comm_resource_config.protocol_desc":["hccs:device"],"fabric_memory.max_capacity":"8"}` | 1 GiB | 看协议描述是否是差异 |
| 7 | `localbuf_1g` | 0 | cap8 | 1 GiB，另设 `PROBE_LOCAL_BUFFER_BYTES=1073741824` | 对齐 SIT 的 `local_buffer_size=1GB` |

说明：P1 的 vLLM 路径在 fabric 模式下会把 `local_buffer_size` 强制为 0；
本项只用于和 SIT 配置做对照。

### 11.8 日志关键字与判读

成功链路：

```text
Success to initialize adxl engine
Call adxl MallocMem suc, va:..., size:...
Register mem ... (无错误)
setup ret=0
put/get ok: b'hello-fabric'
```

失败签名：

| 日志 | 含义 |
|---|---|
| `aclrtReserveMemAddressNoUCMemory failed ... size:35184372088832` | 虚拟内存池 32 TB 预留失败（207001，OOM） |
| `ParseGlobalResourceConfig fail` | `max_capacity` 不是整数，或 JSON 非法 |
| `ascend_allocator.cpp:511 Fabric mem best-effort failed: cannot allocate at least 50% of target=...` | fabric 物理内存分配失败 |
| `Failed to allocate segment memory` | segment 分配失败（fabric 模式下不回退普通页） |
| `Register mem ret: 207000 ... EL0004` | HIXL 注册失败；207000 在 ACL 层是 FEATURE_NOT_SUPPORT，但需以本机头文件为准 |
| `Failed to initialize AdxlEngine ... EL0004` | ADXL 引擎初始化阶段分配失败 |
| `DSMI URMA name unavailable ... ret=65534` | URMA 名称不可用；在 A3 上可能是警告，需与成功机对比 |

采集完整日志：

```bash
grep -nE "aclrtReserveMemAddress|InitProcess|VirtualMemoryManager|FabricMemEngine|AdxlEngine|MallocMem|Register mem|ascend_allocator|Failed to allocate segment|setup ret" probe_*.log
```

### 11.9 对比记录表

在目标机跑完后填写，并与本 runner 对照：

| 项 | 本 runner（os-node-created-xmsfs） | 目标机 |
|---|---|---|
| 硬件 / driver / firmware | A3，26.0.rc3 / 9.0.0.3.220 | 待填 |
| CANN | 9.2.1 | 待填 |
| Mooncake | 0.3.14rc3 | 待填 |
| 1 GB 大页 total/free | 0 / 0（全局和各节点均写不进） | 待填 |
| 2 MB 大页 | 4096 或 40960 页均试过 | 待填 |
| memlock（进程内） | 可提到 `(-1, -1)` | 待填 |
| `baseline` 64 MiB | 32 TiB 预留失败（207001） | 待填 |
| `cap8_64m` | `ascend_allocator` 失败，ret=-600 | 待填 |
| `cap8_1g` | 32 TiB 失败（未设 cap）；设 cap 后 `Register mem 207000`，ret=-600 | 待填 |
| `cap8_2g` | `Register mem 207000 / EL0004`，ret=-600 | 待填 |
| `auto_cap8_1g` | 同上 | 待填 |
| `hccs_cap8_1g` | 同上 | 待填 |
| `localbuf_1g` | 未单独跑 | 待填 |

### 11.10 差异判读规则

1. 目标机 1 GB 大页 `free>0` 且 `cap8_1g` `setup ret=0`，本 runner 1 GB 页为 0 → 差异就是 1 GB 大页/`ACL_MEM_P2P_HUGE1G` 能力。
2. 目标机也只能用 2 MB 页但 `setup ret=0` → 说明 allocator 版本支持 2 MB 回退，本 runner 的失败是版本或配置差异。
3. 目标机仅在 `hccs_cap8_1g` 下成功 → 差异是 `comm_resource_config.protocol_desc=["hccs:device"]`。
4. 目标机仅在 `auto_cap8_1g` 下成功 → 差异是 `ASCEND_AUTO_CONNECT=1`。
5. 目标机同样 `Register mem 207000 / EL0004` → 探针或 Mooncake/CANN 版本组合有问题，先对齐版本再比较机器。
6. 目标机 `baseline` 也报 32 TiB 但 `cap8_1g` 成功 → 默认 `max_capacity` 太大，需要在 P1 里显式设置较小值。

### 11.11 收尾

```bash
# 停止 master
kill $(cat /home/yf/tmp_workspace/mooncake_master.pid) 2>/dev/null || true

# 释放大页（确认没有其他任务在用）
echo 0 > /proc/sys/vm/nr_hugepages
for n in $(ls /sys/devices/system/node | grep -E '^node[0-9]+$'); do
  echo 0 > /sys/devices/system/node/$n/hugepages/hugepages-1048576kB/nr_hugepages 2>/dev/null || true
done
```

> memlock 的 `setrlimit` 只影响探针进程，无需恢复。
