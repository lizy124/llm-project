# 04. Pipeline Parallel 如何切分 layer 和传递中间状态？

源码位置：

- `vllm/distributed/parallel_state.py`
- `vllm/distributed/utils.py`
- `vllm/distributed/pp_transport/`
- `vllm/sequence.py`
- `vllm/model_executor/models/utils.py`
- `vllm/model_executor/models/llama.py`
- `vllm/v1/executor/multiproc_executor.py`
- `vllm/v1/worker/gpu_worker.py`
- `vllm/v1/worker/gpu/pp_utils.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/forward_context.py`

本文关注：Pipeline Parallel 如何把模型 layers 切成多个 stage，每个 PP rank 持有哪些层，stage 之间如何传递 hidden states / residual / intermediate tensors，哪些 rank 负责 logits / sampling，以及 PP 如何和 TP / DP / SP / KV cache 组合。

---

## 1. 一句话回答

Pipeline Parallel 是“按层切分模型”的并行方式：

```text
一个完整模型的 transformer layers 被切成多个 pipeline stage；
每个 PP rank 只加载并执行自己负责的连续 layer 区间；
非首 stage 不直接吃 input_ids，而是接收上一个 stage 的 IntermediateTensors；
非末 stage 不产出 logits，而是把 IntermediateTensors 发送给下一个 stage；
末 stage 才执行 norm / lm_head / logits / sampling 所需的最终输出。
```

最小主链路是：

```text
SchedulerOutput
  → Executor 向所有 worker 广播 execute_model
  → 每个 PP stage 都更新本地 batch / KV cache / attention metadata
  → PP first rank 用 input_ids / inputs_embeds 开始 forward
  → 非 last rank 返回 IntermediateTensors
  → Worker 通过 PPTransport 发给下个 stage
  → 非 first rank 通过 PPTransport 接收 IntermediateTensors
  → PP last rank 得到最终 hidden_states
  → sample_tokens 生成 ModelRunnerOutput
  → 最后 PP stage 的 output rank 返回结果
```

一句话记忆：

```text
TP 是“每层内部横向切张量”，PP 是“把层纵向切成多段串起来跑”。
```

---

## 2. 本文要回答的问题

```text
1. PP group 是如何初始化的？
2. PP rank / TP rank / DP rank 的 rank mesh 如何理解？
3. 模型 layers 如何分配到不同 PP stage？
4. first stage / middle stage / last stage 分别加载什么模块？
5. PPMissingLayer 是什么，为什么权重加载要跳过 missing 参数？
6. forward 时 input_ids、hidden_states、residual 如何在 stage 间传递？
7. IntermediateTensors 是什么？
8. Worker / ModelRunner 分别负责哪部分 PP 通信？
9. logits / sampling / ModelRunnerOutput 在哪个 rank 发生？
10. PP 和 TP / DP / SP / KV cache / multimodal 有什么关系？
```

---

## 3. PP 的整体心智模型

可以先把 PP 理解成三类 stage：

```text
PP first rank：
  - 持有输入 embedding；
  - 接收 input_ids / inputs_embeds；
  - 执行自己负责的前几层；
  - 输出 IntermediateTensors 给下一个 stage。

PP middle rank：
  - 不持有输入 embedding；
  - 接收上一个 stage 的 IntermediateTensors；
  - 执行自己负责的中间层；
  - 输出新的 IntermediateTensors 给下一个 stage。

PP last rank：
  - 接收上一个 stage 的 IntermediateTensors；
  - 执行最后几层；
  - 持有最终 norm / lm_head / logits_processor；
  - 产生最终 hidden_states / logits / sampling 输入。
```

对应到典型 Llama 模型：

```text
rank 0 / first stage:
  embed_tokens + layers[start:end]

rank 1..N-2 / middle stage:
  layers[start:end]

rank N-1 / last stage:
  layers[start:end] + norm + lm_head + logits_processor
```

源码中 `LlamaModel` 和 `LlamaForCausalLM` 就是这个模式：

- `LlamaModel` 在 first rank、tied embedding 的 last rank，或 spec decode 需要 target embedding 时创建 `embed_tokens`，否则用 `PPMissingLayer`
- 每个 rank 用 `make_layers()` 创建自己的 layer 区间
- last rank 创建 `norm`，其他 rank 用 `PPMissingLayer`
- last rank 创建 `lm_head` / `logits_processor`
- `LlamaModel.forward` 根据 `get_pp_group().is_first_rank / is_last_rank` 决定输入和返回值

---

## 4. PP group 是如何初始化的

PP group 在 `initialize_model_parallel()` 中创建。

### 4.1 rank mesh 的维度顺序

`initialize_model_parallel()` 的注释和 `all_ranks` 的 `reshape` 共同定义了全局 rank 布局：

```text
ExternalDP x DP x PP x PCP x TP
```

ExternalDP 不属于模型内部并行；DP 是模型内的 data parallel；同一个 DP group 的 rank 需要一起推进生成，否则会死锁。

对应代码：`vllm/distributed/parallel_state.py` 中的 `initialize_model_parallel()` 与 `all_ranks = torch.arange(world_size).reshape(...)`。

也就是说，world ranks 会先 reshape 成一个多维网格：

```text
[external_dp, dp, pp, pcp, tp]
```

然后不同并行维度通过 transpose / reshape 得到自己的通信组。

### 4.2 PP group 的构造方式

PP group 的构造在 `initialize_model_parallel()` 中：

```text
all_ranks.transpose(2, 4)
  .reshape(-1, pipeline_model_parallel_size)
```

它表达的是：

```text
固定 external_dp / dp / pcp / tp，
沿 PP 维度取出一组 rank，
这些 rank 组成一条 pipeline。
```

elastic EP 场景下会改用 `local_all_ranks.transpose(0, 2)`，只在本地模型并行范围内构造 PP group。

### 4.3 一个简单例子

`initialize_model_parallel()` 的注释给了 TP=2、PP=4、world_size=8 的例子：

```text
TP groups:
  [g0, g1], [g2, g3], [g4, g5], [g6, g7]

PP groups:
  [g0, g2, g4, g6], [g1, g3, g5, g7]
```

含义是：

```text
同一个 PP group 内的 rank 拥有相同 TP rank 位置，
但处在不同 pipeline stage。
```

换句话说：

```text
TP group 横向切同一层；
PP group 纵向串不同层。
```

---

## 5. GroupCoordinator 提供哪些 PP 能力

PP group 本质是一个 `GroupCoordinator`。

### 5.1 first / last / next / prev

`GroupCoordinator` 提供这些属性：

```text
first_rank
last_rank
is_first_rank
is_last_rank
next_rank
prev_rank
```

这些属性是模型和 Worker 判断 PP 角色的基础：

```text
get_pp_group().is_first_rank
get_pp_group().is_last_rank
```

### 5.2 tensor dict 发送和接收

PP stage 之间传递的不是一个裸 tensor，而是 tensor dict。

发送接口：

```text
send_tensor_dict(...)
isend_tensor_dict(...)
```

接收接口：

```text
recv_tensor_dict(...)
irecv_tensor_dict(...)
```

其中 `isend_tensor_dict()` 返回一组 `Handle`，第一个是 metadata handle，其余是 tensor send handle；PP transport 只保留 tensor handles 用于等待。

### 5.3 为什么传 tensor dict

`IntermediateTensors` 可能包含多项张量，例如：

```text
hidden_states
residual
```

有些模型还可能包含更多中间状态，例如 MLA 的 cross-layer top-k buffer、EAGLE 的 aux hidden states。

`_split_tensor_dict()` 会先把 dict 拆成：

```text
metadata_list：key、dtype、shape、device 等元数据
tensor_list：真正要发送的 tensor
```

这样接收端可以先知道每个 tensor 的 shape / dtype，再分配接收 buffer。

### 5.4 PP 通信和 TP all-gather 优化

`isend_tensor_dict()` / `irecv_tensor_dict()` 支持传入：

```text
all_gather_group=get_tp_group()
all_gather_tensors={...}
```

作用是：

```text
对非 sequence-parallel 的 tensor，每个 TP rank 只发送自己那一份 slice，
接收端再通过 TP all_gather 还原；
对 sequence-parallel 的 tensor，各 TP rank 之间整块点对点发送，
不需要再做 all_gather。
```

`NcclTransport` 正是这样设置 `send_all_gather` / `recv_all_gather` 的。

---

## 6. layer 是如何切到 PP stage 的

模型通常通过 `make_layers()` 构建 transformer layers。

### 6.1 get_pp_indices 计算 start/end

`make_layers()` 会调用：

```text
get_pp_indices(num_hidden_layers, pp_rank, pp_size)
```

`get_pp_indices()` 定义在：

```text
vllm/distributed/utils.py
```

它返回：

```text
(start_layer, end_layer)
```

表示当前 PP rank 负责的 layer 区间：

```text
[start_layer, end_layer)
```

### 6.2 默认尽量均匀切分

如果没有手动指定，默认逻辑由 `get_default_pp_partition()` 给出：

```text
partitions = [num_hidden_layers // pp_size] * pp_size
剩余 layer 从倒数第二个 partition 开始往前分配，last partition 不参与
```

如果 `pp_size > 2` 且剩余 layer 数 `0 < x <= pp_size - 2`，剩余层会尽量分给中间 partition，first / last partition 不参与，以平衡 input embedding / output embedding 的额外开销。

对应代码：`vllm/distributed/utils.py` 中的 `get_default_pp_partition()` 和 `get_pp_indices()`。

### 6.3 VLLM_PP_LAYER_PARTITION 手动指定

如果设置环境变量：

```text
VLLM_PP_LAYER_PARTITION=10,12,10
```

则表示 3 个 PP stage 分别持有 10、12、10 层。

源码会校验：

```text
len(partitions) == pp_size
sum(partitions) == num_hidden_layers
每个 partition >= 0
```

### 6.4 PPMissingLayer 占位

`make_layers()` 返回的 `ModuleList` 长度仍然等于 `num_hidden_layers`，但不属于当前 stage 的 layer 会被替换成 `PPMissingLayer`：

```text
[PPMissingLayer() for _ in range(start_layer)]
+ 当前 rank 真实 layers
+ [PPMissingLayer() for _ in range(end_layer, num_hidden_layers)]
```

这样做的好处是：

```text
1. layer index 和原模型保持一致；
2. 参数名仍然能和 checkpoint 对齐；
3. forward 时只遍历当前 stage 的真实 [start_layer, end_layer)；
4. 权重加载时可以跳过 missing layer 参数。
```

---

## 7. PPMissingLayer 和权重加载

`PPMissingLayer` 定义在：

```text
vllm/model_executor/models/utils.py
```

它继承 `torch.nn.Identity`，是一个占位层，forward 时返回第一个非 `None` 的输入。

### 7.1 为什么需要 PPMissingLayer

PP 下每个 rank 只持有部分层，但 checkpoint 里仍然有完整模型的参数。

如果当前 rank 不负责某一层，就不应该为它分配真实权重，也不应该加载对应参数。

因此 vLLM 用 `PPMissingLayer` 表示：

```text
这个模块在模型结构位置上存在，
但当前 PP rank 不实际持有它的参数和计算。
```

### 7.2 权重加载如何跳过 missing layer

工具函数：

```text
get_pp_missing_layer_names(model)
is_pp_missing_parameter(name, model)
```

`get_pp_missing_layer_names()` 会收集 `StageMissingLayer` 和 `PPMissingLayer` 的模块名；`is_pp_missing_parameter()` 判断参数名是否落在这些前缀下。

典型模型加载权重时会检查：

```text
if is_pp_missing_parameter(name, self):
    continue
```

例如 `deepseek_v2.py`、`gpt_oss.py`、`falcon.py` 等逐参数加载路径都使用这个判断。

对于 `AutoWeightsLoader` 路径（如 Llama），`PPMissingLayer` 本身没有参数，按参数名匹配时自然不会加载。

所以 PP 下每个 stage 只加载本 stage 真实存在的层和必要的 embedding / norm / lm_head。

---

## 8. IntermediateTensors 是什么

`IntermediateTensors` 定义在：

```text
vllm/sequence.py
```

它本质上是：

```text
dict[str, torch.Tensor]
```

并提供了 `__getitem__`、slice、`items()` 等访问方式。

典型内容是：

```text
{
  "hidden_states": hidden_states,
  "residual": residual,
}
```

Llama 中对应：

```text
return IntermediateTensors(
  {"hidden_states": hidden_states, "residual": residual}
)
```

模型还可以通过 `pack_local_aux_hidden_states()` 把本 stage 产生的 aux hidden states 一并放进 `IntermediateTensors`。

### 8.1 为什么需要 residual

很多 decoder layer 使用 residual 延迟合并 / fused norm 的结构。

stage 间只传 `hidden_states` 不够，还要把 residual 一起传给下一个 stage，否则下个 stage 无法继续保持和单卡模型一致的计算图。

所以 PP 中间状态通常是：

```text
hidden_states + residual + 模型特定的额外中间张量
```

### 8.2 make_empty_intermediate_tensors_factory

模型会注册一个工厂函数，用于创建空的 intermediate buffer：

```text
make_empty_intermediate_tensors_factory(["hidden_states", "residual"], hidden_size)
```

工厂支持额外的 `buffers`（跨层 token-major 状态）和 `sequence_parallel`；开启 sequence parallel 时，每个 TP rank 只分配 `cdiv(batch_size, tp_size)` 行。

这个工厂在 dummy run / CUDA graph / 非首 PP rank 准备 buffer 时会用到。

---

## 9. 模型 forward 如何区分 PP stage

以 `LlamaModel.forward()` 为例。

### 9.1 first rank：从 input_ids / inputs_embeds 开始

如果是 PP first rank：

```text
if get_pp_group().is_first_rank:
    if inputs_embeds is not None:
        hidden_states = inputs_embeds
    else:
        hidden_states = self.embed_input_ids(input_ids)
    residual = None
```

这说明只有 first stage 真正消费 token ids 或外部 embeddings。

### 9.2 非 first rank：从 intermediate_tensors 恢复状态

如果不是 first rank：

```text
assert intermediate_tensors is not None
hidden_states = intermediate_tensors["hidden_states"]
residual = intermediate_tensors["residual"]
```

所以非首 stage 的 forward 输入不是 token，而是上一个 stage 的中间状态。

### 9.3 每个 rank 只执行自己的 layer 区间

forward 中只遍历：

```text
islice(self.layers, self.start_layer, self.end_layer)
```

这就是 `make_layers()` 返回 `start_layer / end_layer` 的运行时作用。

### 9.4 非 last rank：返回 IntermediateTensors

如果不是 PP last rank：

```text
return IntermediateTensors({
    "hidden_states": hidden_states,
    "residual": residual,
    **self.pack_local_aux_hidden_states(aux_hidden_states),
})
```

### 9.5 last rank：做最终 norm 并返回 hidden_states

如果是 last rank：

```text
hidden_states, _ = self.norm(hidden_states, residual)
```

如果启用了 aux hidden states，则返回 `(hidden_states, aux_hidden_states)`。

这也是为什么 logits / sampling 只能在 last stage 正常发生。

---

## 10. Worker.execute_model() 如何传递 PP 中间状态

PP 的跨 stage 通信主要在 `GPUWorker.execute_model()` 中完成。

Worker 在 `load_model()` 之后创建 PP transport：

```text
self._pp_transport = create_pp_transport(
    self.vllm_config,
    self.model_runner.intermediate_tensors,
    self.model_runner.pp_handler,
)
```

`create_pp_transport()` 位于 `vllm/distributed/pp_transport/__init__.py`，根据 `VLLM_PP_TRANSPORT` 选择：

```text
nccl：NcclTransport，走 PP group 的 isend/irecv_tensor_dict
copy_engine：CopyEngineTransport，用 CUDA / ROCm SDMA copy engine 传中间张量
auto：ROCm 默认 NCCL；其他平台优先 copy engine，不可用时回退 NCCL
```

### 10.1 先等待上一轮发送完成

每轮开始前，Worker 会先等待上一次 PP send 完成：

```text
if self._pp_transport is not None:
    self._pp_transport.wait_sends()
```

这样可以避免上一轮中间状态还没发完，本轮就复用或覆盖 buffer。

### 10.2 非 first rank 先发起 recv

如果本轮有 forward，且当前不是 PP first rank：

```text
intermediate_tensors = self._pp_transport.recv(get_pp_group())
```

`NcclTransport.recv()` 调用 `irecv_tensor_dict()`，并返回：

```text
AsyncIntermediateTensors
```

`AsyncIntermediateTensors` 定义在 `vllm/distributed/pp_transport/__init__.py`，它持有：

```text
comm_handles
comm_postprocess
```

只有当访问 `.tensors` 时，才通过 `wait_for_comm()` 等待通信完成并执行 postprocess。

### 10.3 调用 ModelRunner

Worker 把 `intermediate_tensors` 传给 ModelRunner：

```text
output = self.model_runner.execute_model(
    scheduler_output,
    intermediate_tensors,
)
```

### 10.4 如果返回 IntermediateTensors，就发送给下个 stage

如果 ModelRunner 返回的是 `IntermediateTensors`，说明当前 rank 不是最后一个 PP stage。

Worker 会执行：

```text
self._pp_transport.send(output.tensors, get_pp_group())
```

`NcclTransport.send()` 走 `isend_tensor_dict()`；`CopyEngineTransport` 走自己的 copy engine 发送路径。

所以：

```text
模型层负责返回 IntermediateTensors；
Worker 负责把 IntermediateTensors 发给下一段 pipeline；
PPTransport 决定底层用 NCCL p2p 还是 copy engine。
```

---

## 11. ModelRunner 如何处理 PP 输入

`GPUModelRunner` 初始化时会创建 `PPHandler`：

```text
self.pp_handler = PPHandler(
    max_num_reqs=...,
    num_speculative_steps=...,
    device=...,
)
```

`PPHandler` 定义在：

```text
vllm/v1/worker/gpu/pp_utils.py
```

### 11.1 first rank 准备 token 输入

first rank 会走正常输入路径：

```text
input_ids / inputs_embeds / positions / model_kwargs
```

多模态、prompt embeds、encoder-decoder 等特殊输入也主要在 first rank 或对应 encoder 路径处理。

对应代码：`GPUModelRunner.prepare_inputs()` 与 `model_state.prepare_inputs_embeds()`。

### 11.2 非 first rank 准备持久 buffer

非 first rank 在模型加载后创建持久 intermediate tensors：

```text
self.intermediate_tensors = self.pp_handler.allocate_intermediate_tensors(
    self.model, dtype, max_num_tokens, num_position_dims
)
```

`allocate_intermediate_tensors()` 会：

```text
1. 调用 model.make_empty_intermediate_tensors() 创建模型声明的中间张量；
2. 根据每个 tensor 的行数判断哪些是 sequence-parallel（行数 != max_num_tokens）；
3. sequence-parallel tensor 的行数必须是 cdiv(max_num_tokens, tp_size)；
4. 如果 positions 依赖 encoder 输出，额外分配 pp_positions；
5. 如果前面的 stage 需要 relay aux hidden states，额外分配对应 slot。
```

### 11.3 prepare_intermediate_tensors 做什么

运行时，非 first rank 会把收到的中间张量拷贝到持久 buffer，再切出本轮需要的 view：

```text
model_inputs["intermediate_tensors"] = self.pp_handler.prepare_intermediate_tensors(
    self.intermediate_tensors,
    None if dummy_run else intermediate_tensors,
    model_inputs["positions"],
    input_batch,
)
```

`prepare_intermediate_tensors()` 内部做三件事：

```text
1. copy_received()：把上一 stage 发来的未 padding token 行拷贝进持久 buffer；
2. receive_positions()：如果上一 stage relay 了 positions，用它的值覆盖本地 positions；
3. intermediate_tensor_inputs()：按本轮 padding 后的 token 数切出 view。
```

`copy_received()` 处理 sequence-parallel 张量时，如果上一 stage 的 padding 和本 stage 不同，会先在 TP group 内 all_gather 再按本 stage 的行数重新切分。

---

## 12. ModelRunner.execute_model() 中 PP 如何影响输出

`GPUModelRunner.execute_model()` 负责本 rank 的模型 forward 和后处理。

### 12.1 所有 PP stage 都会准备本地执行状态

即使不是 first / last rank，当前 stage 仍然需要：

```text
update_pp_decode_requests()
finish_requests() / add_requests() / update_requests()
gather_batch_req_state()
dispatch_cg_and_sync_dp()
prepare_inputs()
prepare_attn()
set_forward_context()
model(**model_inputs)
```

原因是每个 stage 都可能包含 attention layers，都需要自己的：

```text
KV cache
slot mapping
attention metadata
positions
forward context
```

这点很重要：

```text
PP 只切模型层，不切请求调度协议。
SchedulerOutput 会广播到所有 PP stage。
```

### 12.2 forward 调用仍统一传 intermediate_tensors

模型输入的构造是：

```text
model_inputs = {
    "input_ids": input_ids,
    "positions": input_batch.positions,
    "inputs_embeds": inputs_embeds,
    "intermediate_tensors": None,
    **self.model_state.prepare_inputs(input_batch, self.req_states),
}
```

非 first rank 会先把 `input_ids` / `inputs_embeds` 置空，再填入 `prepare_intermediate_tensors()` 的结果。

模型内部再根据 `get_pp_group().is_first_rank / is_last_rank` 决定如何使用这些输入。

### 12.3 非 last rank 返回 IntermediateTensors

forward 后，如果不是 last rank：

```text
output_intermediate_tensors = self.pp_handler.relay_aux_hidden_states(
    model_inputs["intermediate_tensors"], output_intermediate_tensors
)
return self.pp_handler.send_positions(
    output_intermediate_tensors, model_inputs["positions"]
)[: input_batch.num_tokens]
```

只返回未 padding 的 `num_tokens` 行，下一 stage 再按自己的 CUDA graph padding 补齐。

这会回到 Worker，由 Worker 发给下一个 PP stage。

### 12.4 last rank 才在 sample_tokens 里采样

last rank 的 `execute_model()` 只把最终 hidden states 存进 `ExecuteModelState`，返回 `None`。

真正的 logits / sampling 在 `sample_tokens()` 中：

```text
sampler_output, num_sampled, num_rejected = self.sample(
    hidden_states, input_batch, grammar_output
)
```

prompt logprobs 也通过 `self.model.compute_logits` 计算。

---

## 13. logits / sampling / ModelRunnerOutput 在哪个 rank

### 13.1 普通 PP 模式

普通 PP 模式下：

```text
非 last rank：
  execute_model() 返回 IntermediateTensors 给 Worker；
  Worker 发送给下个 stage；
  对 Executor 返回 None。

last rank：
  execute_model() 保存 hidden_states，返回 None；
  sample_tokens() 完成 logits / sampling；
  通过 PPHandler 把 sampled tokens / drafts 广播给前面的 stage；
  返回 ModelRunnerOutput。
```

也就是说用户侧最终输出只来自 last PP stage。

### 13.2 非 last rank 的 sample_tokens

非 last rank 没有 hidden states，`sample_tokens()` 会：

```text
1. pp_handler.receive(input_batch, recv_drafts=...)
2. postprocess_num_computed_tokens(input_batch)
3. kv_connector.post_forward(finished_req_ids)
4. 返回带 KV / EC connector 输出的 ModelRunnerOutput
```

`PPHandler.receive()` 把本次采样结果排进 FIFO，等 `pp_size` 步之后由 `get_prev_sampled_outputs()` 消费；这样非 last rank 不会在 last rank 采样完成前被卡住。

### 13.3 PPHandler 的 sampled-token 广播

last rank 在 `sample_tokens()` 中：

```text
self.pp_handler.broadcast(
    sampler_output.sampled_token_ids,
    num_sampled,
    num_rejected,
    input_batch,
)
```

广播使用 `PPHandler.broadcast_specs` 描述的 `PPBroadcast`：

```text
sampled：tokens + counts
drafts：spec decode 的 draft tokens
```

默认是 `NcclBroadcast`，使用 PP group 的 sibling device group；如果 PP transport 支持携带 broadcast，则改用 transport 的实现。

非 last rank 在后续 step 通过 `PPHandler.get_prev_sampled_outputs()` 取回结果，并用 request index generation counter 过滤已经释放的请求。

### 13.4 MultiprocExecutor 只收最后 PP stage 的一个 TP rank

`MultiprocExecutor._get_output_rank()` 明确写了：

```text
Only returns ModelRunnerOutput from TP rank=0 and PP rank=-1
```

计算方式是：

```text
world_size - tensor_parallel_size * prefill_context_parallel_size
```

含义是：

```text
最后一个 PP stage 中的第一个 TP rank 负责向 Executor 返回 ModelRunnerOutput。
```

---

## 14. PP 和 KV cache 的关系

PP 切的是 layer，所以 KV cache 也天然按 layer 切到各 stage。

### 14.1 每个 stage 只需要自己 attention layers 的 KV cache

因为当前 PP rank 只持有自己的真实 layers，所以它只需要这些 layers 对应的 KV cache。

非本 stage 的 layer 是 `PPMissingLayer`，不会有真实 attention 计算，也不需要对应 KV cache。

### 14.2 每个 stage 仍然要消费同一轮 SchedulerOutput

虽然 KV cache 的层不同，但请求维度是一致的。

每个 stage 都要知道：

```text
哪些请求在 batch 中；
每个请求本轮多少 token；
positions 是什么；
slot_mapping 是什么；
block_table 是什么；
哪些请求结束或抢占。
```

所以所有 PP stage 都会执行请求状态更新和 attention metadata 准备。

### 14.3 KV connector 输出需要随 PP 输出路径保留

非 last rank 在 `sample_tokens()` 中会调用：

```text
kv_connector_output = self.kv_connector.post_forward(finished_req_ids)
```

然后返回：

```text
ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)
```

如果启用了 encoder cache，first PP rank 还会把 EC output 合并进这个输出。

---

## 15. PP 和 TP / SP 的关系

### 15.1 PP + TP

PP 和 TP 常组合使用：

```text
PP：把 layers 切到不同 stage。
TP：每个 stage 内部，把单层参数和计算切到多个 TP rank。
```

通信上：

```text
PP stage 间：send/recv IntermediateTensors。
TP rank 间：all_reduce / all_gather / reduce_scatter 等张量并行通信。
```

PP transport 支持 `all_gather_group=get_tp_group()`，就是为了配合 TP 组优化 stage 间发送。

### 15.2 PP + SP

如果开启 sequence parallelism，某些中间状态可能在 TP rank 上按 token 维度分片。

`PPHandler.allocate_intermediate_tensors()` 根据模型分配的 tensor 行数判断哪些 key 属于 `sequence_parallel`：

```text
rows[k] == max_num_tokens  → 每个 TP rank 持有完整张量
rows[k] == cdiv(max_num_tokens, tp_size) → sequence-parallel，每 rank 持有一片
```

`copy_received()` 在上一 stage 的 padding 和本 stage 不同时，会执行：

```text
src = get_tp_group().all_gather(src, dim=0)[:num_tokens]
src = src[tp.rank_in_group * sp_rows:][:sp_rows]
```

所以：

```text
SP 改变 IntermediateTensors 中某些 tensor 的分布方式；
PP 通信需要知道哪些 tensor 能切片发送、哪些必须整块发送。
```

---

## 16. PP 和 DP 的关系

DP 是复制多套模型并行组来处理不同请求；PP 是一套模型内部的 layer 切分。

在 rank mesh 中：

```text
ExternalDP x DP x PP x PCP x TP
```

说明每个 DP replica 内部都可以有自己的 PP pipeline 和 TP groups。

可以理解成：

```text
DP replica 0:
  PP stage 0..N，每个 stage 内有 TP ranks

DP replica 1:
  PP stage 0..N，每个 stage 内有 TP ranks

...
```

对 MoE / EP 场景，DP 维度还会参与 EP group；`DPEngineCoreProc` 用 wave coordination 保证各 DP replica 以一致节奏执行，避免跨 DP collective 失配。

---

## 17. PP 和多模态 / prompt embeds / encoder-decoder 的关系

`GPUModelRunner.prepare_inputs()` 中的多模态和 prompt embeds 处理主要发生在 first PP rank：

```text
if self.uses_inputs_embeds and self.is_first_pp_rank:
  执行 multimodal encoder / prompt embeds 处理，构造 inputs_embeds
else:
  其他 rank 不准备 inputs_embeds
```

原因是：

```text
只有 first PP stage 直接接触 token ids / inputs_embeds；
后续 PP stage 只接收 hidden_states / residual。
```

encoder-decoder 模型在 `execute_model()` 中如果调度了 encoder inputs，会设置：

```text
skip_compiled = True
```

让 encoder-decoder 走 eager 路径，因为这一步会更新 cross-attention cache。

---

## 18. PP 下的一轮执行时序

把前面的源码串起来，一轮 PP forward 可以写成：

```text
Executor.collective_rpc("execute_model", SchedulerOutput)
  → 所有 Worker 同时收到 SchedulerOutput

每个 Worker:
  → _pp_transport.wait_sends()
  → 如果不是 first PP rank，_pp_transport.recv()
  → 调 GPUModelRunner.execute_model(...)

GPUModelRunner:
  → update_pp_decode_requests()
  → finish_requests() / free_states() / add_requests() / update_requests()
  → gather_batch_req_state()
  → dispatch_cg_and_sync_dp()
  → prepare_inputs()
      first rank: input_ids / inputs_embeds
      non-first rank: pp_handler.prepare_intermediate_tensors()
  → prepare_attn()
  → set_forward_context(...)
  → model(**model_inputs)

模型 forward:
  first rank: embed input_ids
  non-first rank: 读取 IntermediateTensors
  all ranks: 执行自己的 [start_layer, end_layer)
  non-last rank: 返回 IntermediateTensors
  last rank: 返回 final hidden_states

Worker / ModelRunner 后处理:
  non-last rank:
    → Worker _pp_transport.send(intermediate_tensors)
    → 返回 None

  last rank:
    → execute_model 返回 None
    → sample_tokens 完成 sampling
    → PPHandler.broadcast 给前面 stage
    → ModelRunnerOutput

  non-last rank 的 sample_tokens:
    → PPHandler.receive()
    → 更新本地 request state
    → 返回只带 KV / EC connector 输出的 ModelRunnerOutput
```

---

## 19. 容易混淆的点

### 19.1 PP 不是 microbatch pipeline 调度

这里的 PP 主要是按 layer 切 stage，并在每一轮 token batch 上串行传递 intermediate tensors。

`VLLM_XPU_PP_MICROBATCH` 只影响 XPU 上 PPHandler 的 ring depth；通用 GPU 路径按 step 顺序传递，不在 stage 间做 micro-batch overlap。

### 19.2 非 first rank 也会准备 input metadata

非 first rank 不使用 input_ids 做 embedding，但仍然需要：

```text
positions
attention metadata
slot mapping
KV cache state
```

因为它自己的 layers 里也可能有 attention。

### 19.3 非 last rank 返回 None 给上层不代表没执行

非 last rank 的 ModelRunner 会返回 `IntermediateTensors` 给 Worker，Worker 发送后对 Executor 返回 `None`。

所以 `None` 只是表示：

```text
当前 rank 不产生最终 ModelRunnerOutput。
```

不是没有 forward。

### 19.4 IntermediateTensors 不是最终 hidden_states

`IntermediateTensors` 是 stage 间协议，通常包含：

```text
hidden_states
residual
```

只有 last rank 执行 final norm 后返回的 hidden_states，才会进入 logits / sampling。

### 19.5 PPMissingLayer 不是跳过执行区间的主要机制

真正执行哪些层由：

```text
islice(self.layers, self.start_layer, self.end_layer)
```

决定。

`PPMissingLayer` 更多是为了保持模块结构和参数名对齐，并让权重加载能识别哪些参数不属于当前 PP rank。

---

## 20. 最终可以记成一张表

| 阶段 | 关键代码 | 核心产物 | 作用 |
|---|---|---|---|
| 初始化并行组 | `initialize_model_parallel()` | TP / DCP / ETP / PCP / PP / DP / EP / EPLB groups | 建立 rank mesh 和 PP 通信组 |
| 计算 layer 区间 | `get_pp_indices()` | `start_layer / end_layer` | 决定当前 PP rank 负责哪些层 |
| 创建模型层 | `make_layers()` | `ModuleList` + `PPMissingLayer` | 只创建本 stage 真实 layers，其他位置占位 |
| 加载权重 | `is_pp_missing_parameter()` | 跳过 missing 参数 | 避免当前 stage 加载不属于自己的权重 |
| stage 间容器 | `IntermediateTensors` | hidden_states / residual / aux states | 表示 PP stage 间传递的中间状态 |
| 创建 transport | `create_pp_transport()` | `NcclTransport` / `CopyEngineTransport` | 决定中间张量用 NCCL 还是 copy engine 发送 |
| 非首 rank 接收 | `PPTransport.recv()` | `AsyncIntermediateTensors` | 异步接收上一 stage 输出 |
| 中间张量准备 | `PPHandler.prepare_intermediate_tensors()` | persistent buffer 的 view | 拷贝、重分片、切出本轮输入 |
| 模型 forward | model `forward()` | hidden_states 或 IntermediateTensors | 执行当前 stage 的 layer 区间 |
| 非末 rank 发送 | `PPTransport.send()` | PP send handles | 把中间状态发给下个 stage |
| 末 rank 采样 | `sample_tokens()` | `ModelRunnerOutput` | 只在 last PP stage 产生采样输出 |
| 采样广播 | `PPHandler.broadcast()` | sampled tokens / drafts | 让非 last rank 同步采样结果 |

---

## 21. 一句话总结

Pipeline Parallel 在 vLLM 中是一套跨模型构造、权重加载、Worker 通信和 ModelRunner 执行的协议：

```text
初始化时：
  rank mesh 生成 PP group；
  make_layers 根据 pp_rank 切出当前 stage 的 layer 区间；
  不属于当前 stage 的层用 PPMissingLayer 占位并跳过权重加载。

执行时：
  first stage 从 input_ids / inputs_embeds 开始；
  中间 stage 接收 IntermediateTensors；
  每个 stage 执行自己的 layers 和 KV cache；
  非 last stage 通过 PPTransport 发送 IntermediateTensors；
  last stage 采样后通过 PPHandler 广播 sampled tokens，并返回 ModelRunnerOutput。
```

如果只记住一句话，就是：

```text
PP 把“一个完整 forward”拆成多段模型层执行，段与段之间用 IntermediateTensors 串起来，最终只有 last PP stage 产出 logits / ModelRunnerOutput。
```
