# 02 开发与 PR

纯验证任务，无代码改动、无 PR。本章固定被测代码身份与实际使用方式。

## 1. 镜像与代码版本

| 项 | 值 |
|---|---|
| 镜像 | `swr.cn-north-12.myhuaweicloud.com/base_image/ascend-ci/vllm-ascend:nightly-ci-main-a5-cann9.3.0_20261125184600-20261126-r190` |
| vLLM | `0.34.0+empty`，可编辑安装，commit `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` |
| vLLM-Ascend | `0.19.1rc2.dev4034+gca2ba6904`，可编辑安装，commit `ca2ba6904ef57794bf30d0b93d1812ec4b126820` |
| memcache_hybrid | 1.3.0（本轮不启用，仅记录） |
| memfabric_hybrid | 1.3.0（本轮不启用，仅记录） |
| 镜像存在情况 | 26、28 本地均已存在同一 tag（2026-12-08 检查） |

## 2. 被测对象

- 池化连接器：`AscendStoreConnector`（`backend=mooncake`，`use_layerwise=false`）。
- PD 直传连接器：`MooncakeHybridConnector`（P `kv_producer` / D `kv_consumer`）。
- 组合方式：`MultiConnector`，与 12-04 在 26/27 上的配置一致。
- 未对上述代码做任何补丁、替换或重新编译；容器内外均使用镜像自带实现。

## 3. 运行期环境变量（与代码行为相关）

| 变量 | 值 | 作用 |
|---|---|---|
| `ASCEND_GLOBAL_RESOURCE_CONFIG` | `{"comm_resource_config.protocol_desc":["uboe:device"]}` | 声明 UBoE 协议，双机池化必需 |
| `ASCEND_LOCAL_COMM_RES` | `{"version":"1.3"}` | 本地通信资源版本 |
| `MOONCAKE_MASTER` | `195.121.10.26:30050` | 池元数据服务地址 |
| `MOONCAKE_CONFIG_PATH` | `/home/dsv41-pd/pd_26_28/mooncake.json` | mooncake 传输配置 |

## 4. 回退方式

本轮不改变镜像与代码：回退即停止服务（见 04 第 8 节），删除容器 `pd26-norootinfo` / `pd28-norootinfo`，
不涉及源码回滚。宿主 `/home/dsv41-pd/pd_26_28` 为本任务新增目录，删除即可恢复原状。
