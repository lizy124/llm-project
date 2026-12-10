# Debug Session: pool-h3-mismatch
- **Status**: [OPEN]
- **progress_status**: analyzed
- **Issue**: DeepSeek-V4.1-Flash DP8xTP1 Memcache non-layerwise P7/P8 在 Pool 命中后可复现 H3 精确 token 不一致；需区分测试断言、EOS/数值路径、通用 Prefix Cache 行为和 Memcache 恢复错误。
- **PROJECT_ROOT**: D:\vllm_work_space\project
- **Remote Code Root**: /vllm-workspace/vllm-ascend (container pr22953-dsv41 on 195.121.12.28)
- **Evidence Source**: 现有 pytest 日志 + Python logging 结构化插桩（HTTP health 成功，但 probe 提交命令失败，按停止规则切到本地日志）
- **Evidence Directory**: /tmp/trae-debug/pool-h3-mismatch (remote, outside project)
- **Debug Server**: stopped after probe failure
- **Log File**: /home/pr22953-dsv41/logs/p8-h3-logprob.log and /home/pr22953-dsv41/logs/p7-chunk16384-no-h3.log

## Reproduction Steps
1. 使用 vLLM 0.34.0、vllm-ascend ca2ba6904 + PR22953 测试补丁，模型 /home/weight/DeepSeek-V4.1-Flash-1017。
2. 在 8xAscend950DT 上分别运行 P7/P8 默认用例，TEST_MF_TRANSPORT_FULL_MESH=1，use_layerwise=false，DP8xTP1。
3. Pool 腿 R1 冷写、R2 首次命中时，H3 比较 prompt+generated token 序列失败。
4. 默认证据：len(cold)=16397，len(hit)=16409，num_diff=13，first_diff=16396；P7/P8 完全相同。
5. P7 诊断轮次仅关闭 H3 精确比较，保留 answer_secret、R3/R4 和 A/B 性能检查。

## Hypotheses & Verification
| ID | Hypothesis | Likelihood | Effort | Evidence |
|----|------------|------------|--------|----------|
| A | H3 失败主要是 EOS/停止位置差异，语义内容仍正确，精确全序列断言对当前模型路径过严 | High | Low | CONFIRMED：cold/hit 均为正确答案但续写/EOS不同；top-k 为小 margin/ties，且 16384 下 Pool/local 逐 token 相同仍不能通过 cold-vs-hit H3 |
| B | Memcache 恢复的 KV 不正确或不完整，导致真实 logits/生成精度错误 | Medium | High | REJECTED（本实验范围）：未见极端 logit 异常；16384 下 A/B 8/8 replica 逐 token 相同，Pool/local 功能一致性成立，失败转为仅性能门禁 |
| C | DSV4.1 FP8/CED/Engram/graph 的冷 prefill 或重复执行本身不稳定，H3 即使无 Pool 也不可靠 | Medium | Medium | REJECTED（固定 chunk 下）：独立 A/B 引擎 cold 的 token 和 top-k logprob 完全一致；差异发生在 cold 与 Prefix-hit 之间 |
| D | 本地 Prefix Cache 命中也存在同类差异，问题属于通用 Prefix/模型数值路径而非 Memcache 特有 | Medium | Medium | CONFIRMED：B cold=[223,26,16,1]，B local-hit=[223,26,603,7805,28,223,26,1]；local-hit 也有小 margin 翻转，非 Memcache 独有 |
| E | DP 多副本结果顺序或 replica 配对错误造成假阳性 | Low | Low | REJECTED：R1/R2/R3 均为 replica_count=8、unique_suffixes=1、unique_texts=1；A/B diff 也在 8/8 replica 完全一致 |
| F | 4096 chunked prefill 的归约顺序/内核路径造成微小 logit 差异并翻转 EOS 近 ties；大 chunk 可消除 | Medium | Medium | REJECTED（大 chunk 可消除）：16384 下 H3 仍失败；chunk 仅改变表现并使 Pool/local token 一致，同时吞吐比降至0.502，不能作为修复 |

## Log Evidence
- P7 默认日志 /home/pr22953-dsv41/logs/p7-default.log：Pool 命中后 H3 失败，400.90s。
- P8 默认日志 /home/pr22953-dsv41/logs/p8-rerun.log：复现完全相同的 H3 差异，369.43s。
- P7 诊断日志 /home/pr22953-dsv41/logs/p7-no-h3.log：R2=0.9995、R3=0.9995，expected_hits_total=131072，load_keys_total=2048；answer_secret 三轮通过，R4 通过；A/B 吞吐 928379.7/1066547.4=0.8704，性能门禁通过，但 A/B token identity 仍失败。
- P7 诊断 A/B diff：8/8 replica 完全相同；A pool-hit len=16409，B local-hit len=16401，first_diff=16395，num_diff=14。结合 A cold len=16397，三种路径生成长度分别为 4/16/8 tokens。
- P7 插桩日志 /home/pr22953-dsv41/logs/p7-h3-evidence.log：R1 generated=[223,26,16,1]、text=` 8.`；R2/R3 generated=[223,26,16,539,7805,28,223,26,271,671,8613,1167,344,223,26,16]、text=` 8. \nAnswer: 8\n\nThe secret number is 8.`。模型配置确认 token 1=EOS。
- Token 解码证据：cold=` 8.`+EOS；local-hit token 序列 [223,26,603,7805,28,223,26,1] 对应 ` 8.\nAnswer: 8`+EOS。语义均正确，差异为续写和停止行为。
- 静态配置证据：pool_scheduler.py 与 pool_worker.py 均以 extra_config.get(`load_async`, False) 读取，P7/P8 未覆盖，因此实际为同步加载；异步未同步假设排除。
- P7 B 腿插桩：B cold 与 A cold 完全相同，均为 [223,26,16,1]、text=` 8.`；B local-hit=[223,26,603,7805,28,223,26,1]、text=` 8.\nAnswer: 8`+EOS，证明本地 Prefix 也改变生成路径。
- P7 插桩轮次最终 A/B 吞吐 904361.2/1041997.0=0.8680，仍通过 0.85 门禁；A/B token identity 失败符合预期。
- P8 logprob 日志 /home/pr22953-dsv41/logs/p8-h3-logprob.log：cold 第4 token EOS 对 `" \n"` 仅领先0.125；Pool-hit 第3 token `"."` 与 `".\n"` logprob 完全相等，第4 token `" \n"` 反超 EOS；local-hit 第3 token `".\n"` 仅领先 `"."` 0.125，cold 则为 `"."` 领先0.375。属于小 margin/ties 翻转，未见极端 logit 异常。
- P8 诊断语义、R2/R3、R4 和性能完成，吞吐 951430.9/1046595.5=0.9091，通过性能门禁；最终仅 A/B token identity 失败，634.04s。
- P7 16384 chunk + 原始 H3 日志 /home/pr22953-dsv41/logs/p7-chunk16384-h3.log：cold 仍 [223,26,16,1]，Pool-hit 变为 [223,26,603,7805,28,223,26,1]，与此前 local-hit 一致；H3 在 generated position 2 失败，num_diff=6，B 腿未执行。
- 16384 logprob：Pool-hit 第3 token `".\n"` 仅领先 `"."` 0.125；末尾 EOS 与换行候选又为完全 ties。大 chunk 未消除 cold/hit 差异，但使 Pool-hit 收敛到 local-hit 行为。
- P7 16384 A/B 日志 /home/pr22953-dsv41/logs/p7-chunk16384-no-h3.log：A Pool-hit 与 B local-hit 8/8 replica 逐 token 相同，无 kv_pool_ab_diff，token_identity 通过；语义、R2/R3、R4 均通过。
- 同一 16384 A/B 运行吞吐 519124.7/1034016.6=0.5020，远低于0.85，最终仅性能门禁失败，证明大 chunk 不是可行修复。
- 实验结束后 P7/P8 已恢复 PR 原始配置 POOL_BATCHED_TOKENS=4096、check_output=True；8 张 NPU 均已释放，未保留诊断配置作为修复。

- 已合入 #22849（merge eede5ad9）对照：共享 harness 的 assert_output_identical/H3 存在且 check_output 默认 True，但三个池化用例全部显式 check_output=False、token_identity=False。four_card/test_deepseek_v4.py 注释明确记录 no-pool control 也有同样的 cold/local 尾部差异、13/16 generated tokens 不同、first_diff=16396，与本实验 P7/P8 默认失败特征一致，说明既有用例已认定该精确比较不是 Pool oracle。

## Verification Conclusion
本轮根因是 DSV4.1 在 cold 与 Prefix-hit 的不同 prefill 数值路径上，top-k 小 margin/ties 被翻转，导致续写和 EOS 行为不同。H3 测量的是逐 token 确定性，不是语义答案正确性；本地 Prefix 同样存在该现象。#22849 的三个已合入用例均关闭 H3 与 A/B token identity，#22953 P7/P8 未沿用该口径。

Memcache 数据损坏不是本轮主因：4096 下语义/命中/性能可通过，16384 下 Pool-hit 与 local-hit 8/8 replica 逐 token 相同。与此同时，16384 的 cold-vs-hit H3 仍失败且性能比仅0.502，因此不能通过调大 chunk 修复。

未实施永久修复。若项目要求 bitwise 确定性，应另立通用 Prefix/模型数值路径问题；若测试目标是 Pool 功能与语义正确性，则 P7/P8 的 cold-vs-hit 和 A/B 精确 token 门禁需要按该模型的数值特性重新设计，并保留语义、命中隔离及性能检查。

## Final Evidence Gate
- **Evidence Sources**: /home/pr22953-dsv41/logs/p7-default.log、p8-rerun.log、p7-no-h3.log、p7-h3-evidence.log、p8-h3-logprob.log、p7-chunk16384-h3.log、p7-chunk16384-no-h3.log。
- **progress_status**: analyzed
- **Hypothesis Conclusions**: A=CONFIRMED；B=REJECTED（本实验范围）；C=REJECTED（固定 chunk）；D=CONFIRMED；E=REJECTED；F=REJECTED（大 chunk 可消除 H3）。
