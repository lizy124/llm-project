4. 工具二：local_comm_res（LocalCommRes 生成）
4.1 用途
为每个目标 NPU 生成 LocalCommRes（本地通信资源）JSON 文件。生成的产物可直接作为 HIXL API 的 LocalCommRes 选项值，或作为 Mooncake 的通信资源配置，供后续建链与传输使用。

4.2 用法
hixl_tool local_comm_res [options]

参数	说明	默认值
--topo_file_path <path>	硬件拓扑 JSON 文件路径（可选）	缺省走默认 topo
--comm_resource_config <json|path>	comm_resource_config内的字段，JSON对象字符串或JSON文件路径。例如{"nic_topo_path":"/etc/hixl/nic_topo.json"}。后续新增的通信资源字段也写在这个对象里	不配置
--device_id <id1,id2,...>	目标用户设备 ID，逗号分隔	自动识别全部设备
--protocol_desc <desc>	协议描述，ub_ctp或protocol:placement格式，逗号分隔	ScaleOut 按 InterconType 自动选择 + ub_ctp:device。HCCL_INTRA_ROCE_ENABLE=1时只生成Host RoCE
--output <dir>	输出目录	/etc/
--file_name_prefix <prefix>	输出文件名前缀	local_comm_res
4.3 产物格式
每个 device 输出一个文件：{output}/{prefix}_{device_id}_{phy_id}.json

{
  "version": "1.3",
  "net_instance_id": "superpod_1",
  "server_id": "8",
  "endpoint_list": [
    {
      "protocol": "uboe",
      "comm_id": "192.168.100.205",
      "placement": "device",
      "plane": "plane_pg_0",
      "net_instance_id": "superpod_1"
    },
    {
      "protocol": "ub_ctp",
      "comm_id": "00000000000000000000000000mm00e0",
      "placement": "device",
      "plane": "plane_pg_0",
      "net_instance_id": "superpod_1"
    },
    {
      "protocol": "ub_ctp",
      "comm_id": "00000000000000000000000000mm00e1",
      "placement": "host",
      "plane": "plane_pg_0",
      "net_instance_id": "superpod_1"
    }
  ]
}

字段说明：

version：产物格式版本号（1.3）
net_instance_id：网络实例 ID
server_id：本机服务器标识（仅 --protocol_desc 含 ub_ctp:host 时生成；device-only 不输出该字段）
endpoint_list：端点列表
protocol：协议类型（ub_ctp / uboe / ub_rtp）
comm_id：通信标识（EID 或 IP）
placement：位置（device / host）
plane：平面（plane_pg_0 / plane_pg_1）
net_instance_id：所属网络实例
4.4 --protocol_desc 可取值
格式为 ub_ctp 或 protocol:placement，多个用英文逗号 , 分隔：

取值	含义
ub_ctp	生成device和host侧ub_ctp端点，使用纯URMA流程
ub_ctp:device	生成 device 侧 ub_ctp 端点
ub_ctp:host	生成 host 侧 ub_ctp 端点
uboe:device	生成 UBoE ScaleOut 端点
ub_rtp:device	生成 UB_RTP（UBG）ScaleOut 端点
roce:host	生成Host RoCE端点。失败则该设备生成失败
约束：

uboe 与 ub_rtp 互斥，不能同时出现
uboe / ub_rtp 仅支持 device placement
不传 --protocol_desc 且未设置 HCCL_INTRA_ROCE_ENABLE 时：ScaleOut 按 InterconType 自动选择 + 生成 ub_ctp:device
设置 HCCL_INTRA_ROCE_ENABLE=1 时：只生成 Host RoCE（roce:host），--protocol_desc 中的其它协议不生效
ub_ctp:device,ub_ctp:host与ub_ctp等价，均生成Device+Host资源并使用纯URMA流程
单独配置ub_ctp:host时，仅保留Host侧ub_ctp端点
同时配置ub_ctp和其他ub_ctp placement时按集合处理，ub_ctp仍包含Device+Host资源
4.5示例
# 全部设备，auto 模式（ScaleOut 按 InterconType + ub_ctp:device）
./hixl_tool local_comm_res --output /home/hixl

# 指定设备 + 显式协议：ub_rtp ScaleOut + device/host侧ub_ctp纯URMA（也可用ub_ctp简写）
./hixl_tool local_comm_res \
  --output /home/hixl \
  --device_id 0,1 \
  --protocol_desc ub_rtp:device,ub_ctp:device,ub_ctp:host

# 指定拓扑文件
./hixl_tool local_comm_res \
  --topo_file_path /usr/local/Ascend/driver/topo/950/atlas_950_1.json \
  --output /home/hixl \
  --protocol_desc uboe:device,ub_ctp:device

# Host RoCE+网卡拓扑
./hixl_tool local_comm_res \
  --protocol_desc roce:host \
  --comm_resource_config '{"nic_topo_path":"/etc/hixl/nic_topo.json"}' \
  --device_id 0 \
  --output /home/hixl

