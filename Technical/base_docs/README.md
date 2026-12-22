# Base Docs

本目录整理昇腾 950 / 超节点 / 组网机房 / vLLM 架构方面的**基础资料**，按 `target/` 下的编号目录组织。与 `Technical/analysis/` 的区别：本目录是对官方资料与规格的系统整理，`analysis/` 是针对具体问题的专题辨析。

## 目录

| 目录 | 内容 |
|---|---|
| [01_product/](target/01_product/README.md) | Ascend 950 芯片架构、产品形态与规格 |
| [02_super/](target/02_super/README.md) | 超节点架构、灵衢总线、Atlas 950 / 850E SuperPoD |
| [03_networking_and_datacenter/](target/03_networking_and_datacenter/README.md) | 集群组网方案、机房与交付要求 |
| [04_README.md](target/04_README.md) | 编号 04 占位说明（对应主题资料暂缺） |
| [05_vllm_architecture/](target/05_vllm_architecture/README.md) | vLLM 进程架构、多进程部署与 IPC |

## 约定

- 目录编号沿用原始资料体系；当前 `04` 主题缺失，仅保留占位说明，后续补齐时直接替换占位文件。
- 补充或修订基础资料时优先更新对应编号目录内的文档，并在该目录 `README.md` 维护索引。
