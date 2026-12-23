```mermaid
%%{init: {"flowchart": {"useMaxWidth": true, "nodeSpacing": 30, "rankSpacing": 40}, "themeVariables": {"fontSize": "15px"}}}%%
flowchart TB
    subgraph SCHED["调度进程"]
        direction TB
        Core["Core Scheduler"]
        CS["Connector Scheduler"]
        BES["backend client"]
        LKC["lookup client（仅整块）"]
        Core --> CS
        CS --> BES
        CS --> LKC
    end

    subgraph EXEC["执行进程（每个 TP/PP rank）"]
        direction TB
        CW["Connector Worker"]
        Send["send thread（save）"]
        Recv["recv thread（load）"]
        BEW["backend client"]
        CW --> Send
        CW --> Recv
        CW --> BEW
    end

    Core -->|"metadata"| CW

    Pool[("共享池<br/>DRAM / SSD")]
    LK["rank0 Worker<br/>LookupKeyServer"]

    BES -->|"put / get / session"| Pool
    BEW -->|"put / get / session"| Pool
    LKC -->|"ipc ZMQ lookup（仅整块路径）"| LK
    LK -.->|"应答"| LKC
    LK --> Pool
```

layerwise 路径不经过这条 ZMQ：Scheduler 直接用 backend 的 `batch_is_readable` 探测，因为 layerwise 的键由 backend 协议模块统一生成，调度侧本来就能构造。
