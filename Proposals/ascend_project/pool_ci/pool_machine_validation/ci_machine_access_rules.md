# CI 机器操作约束

## 目标机器

| 项 | 值 |
|---|---|
| 地址 | `199.228.1.6` |
| 主机名 | `lab-worker-a5-02` |
| 角色 | vllm-ascend A5 8-die CI runner 宿主机 |
| 登录账号 | `root`（凭据不写入本仓库，不在文档/脚本/日志中保存密码） |
| 远端可写目录 | `/mnt/share/tmp_validation` |
| 本地临时目录 | `d:\vllm_work_space\project\_tmp` |

## 总原则

- 只读优先：能不产生副作用就不产生。
- **除下方"允许"清单外，任何操作都必须先与负责人确认，获得明确同意后才能执行。**
- 不确定某条命令是否只读时，按"需要确认"处理。

## 允许（无需确认）

### 1. 只读查询（不改变任何状态）

- 文件/目录：`ls`、`stat`、`cat`、`head`、`tail`、`grep`、`readlink`、`du`、`df`
- 硬件/驱动：`npu-smi info`、`hccn_tool -g ...`、`urma_admin show`、`urma_admin show topo`
- 系统：`uname`、`id`、`hostname`、`/proc/meminfo`、`lsmod`、`dmesg`（只读，不清空）、`journalctl`（只读，不 vacuum）、`systemctl status`、`systemctl list-units`
- 驱动符号：`nm -D`、`readelf -s`、`ldd`（只读）
- CI 状态：`kubectl get/describe`、`docker ps/inspect`（只读，不 exec 写操作）

### 2. 只写 `/mnt/share/tmp_validation`

- 临时脚本、日志、命令输出只允许写在该目录下。
- 建议使用独立子目录，例如 `/mnt/share/tmp_validation/<任务名>_<日期>/`。
- 只清理自己创建的文件，不删除、不移动他人文件。

## 必须先确认（获得明确同意后才可执行）

- 安装、卸载、升级任何软件包、驱动、CANN、memfabric、mooncake 等
- 在 `/mnt/share/tmp_validation` 之外创建、修改、移动、删除任何文件或目录
- 修改环境变量、shell profile、系统配置
- `mount` / `umount`、修改 `/etc/fstab`
- 启动、停止、重启任何服务或容器；`docker` / `k8s` 的 apply、edit、delete、scale、exec 等写操作
- `chmod` / `chown` 等权限变更
- 运行会写状态或主动发包的命令，例如 `urma_ping`、`hccn_tool -s` 设置类命令、`mfcli benchmark`
- 重启/关机、加载/卸载内核模块
- 任何可能影响 CI 任务、共享目录或其他人的操作

## 操作记录要求

- 每次在回复中说明本次操作属于"只读"还是"写入（仅 `/mnt/share/tmp_validation`）"。
- 远端证据文件统一落在 `/mnt/share/tmp_validation/<子目录>/`，并在回复中给出路径。
- 不把登录凭据写入任何文件。
