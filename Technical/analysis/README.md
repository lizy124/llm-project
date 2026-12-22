# Technical Analysis

本目录存放昇腾 A5 **底层硬件与通信路径**的专题分析，重点澄清 UB 端口、EID、URMA、FullMesh/CLOS 以及池化传输路径之间的关系。与 `base_docs/` 的关系：`base_docs/` 整理官方资料与规格，本目录记录针对具体问题的辨析与结论。

## 文档索引

| 文档 | 内容 |
|---|---|
| [a5_memcache_full_mesh_vs_default_urma.md](a5_memcache_full_mesh_vs_default_urma.md) | 单机 8 卡 Memcache 池化：默认 `device_urma` 的 CLOS 依赖与 FULL_MESH 路径 |
| [a5_ub_18port_spec_clarification.md](a5_ub_18port_spec_clarification.md) | A5 的 18 个 UB Port 是什么 |
| [a5_ub_ports_eid_urma.md](a5_ub_ports_eid_urma.md) | A5 中 UB、18 个 UB Port、EID 与 URMA 的关系 |
| [a5_ub_ports_scale_up_scale_out.md](a5_ub_ports_scale_up_scale_out.md) | A5 UB 端口、FullMesh/CLOS 与 Scale-up/Scale-out 辨析 |
| [a5_ub_urma_eid.md](a5_ub_urma_eid.md) | A5 UB/URMA 中的 EID 是什么 |
