# FastSD 最终实验

所有阶段由 `scripts/zjh_ab/runall_final_experiments.sh` 生成实验单元并调用 `scripts/zjh_ab/runall_five.sh`。运行环境、SSH 转发、模型启动、功耗采样、退出检查和结果收集沿用该 launcher。`RUNALL_SUITE=final` 启用最终实验路径，旧 suite 可继续用于历史实验。

## 仓库审计

| 项目 | 已有实现 | 最终实验补充 |
| --- | --- | --- |
| 部署与工作负载 | `runall_five`、HumanEval 分片和分布式 jobs 管理 | 多种数据集、按节点分配的单一 Poisson 到达轨迹、跨节点 warm-up 后统一释放 |
| 延迟与吞吐 | Edge 逐请求 JSONL，已有 TTFT、TPOT、E2E 与 token 统计 | 按计划到达计算用户侧延迟，保留服务时间，逐请求 CSV，保存失败和缺失状态 |
| 调度 | FastSD planner、FIFO 选择策略和标准 SD singleton | 按调用保存 planner、lookahead、队列等待、队列长度和 worker 活跃区间 |
| KV | H1、LRU victim policy、按需恢复、纯 GPU residency | H1 和常规 KV 复制共用票据和消费记录，含 GPU 计时、大小、带宽、与 forward 的重叠和暴露等待 |
| 资源与功耗 | Target GPU 采样、能耗服务、运行结束时生成的 JSON 指标 | 逐采样 CPU 利用率和内存、可读时的 RAPL package energy、GPU 利用率和显存，按测量窗口计算可覆盖的能耗 |
| 分析与复现 | `accept.py` 的诊断汇总和历史 gates | FastSD/256 的 P90 阈值锁、四类 goodput、跨重跑标识、从 CSV 重绘图表 |

## 运行入口

`runall_five.sh --help` 列出实验和部署参数。显式 CLI 优先于旧环境变量，再使用默认值。`--plan` 无需主机配置即可查看解析后的设置。实际运行需要提供目标端和 Edge 的主机、目录、Python 路径以及 target 设备。多节点统计使用共同的 wall-clock epoch 以及各节点的 monotonic clock，各机器需通过现有的时钟同步服务保持时间一致。

```bash
bash scripts/zjh_ab/runall_five.sh --suite final --method fastsd --plan \
  --gamma 8 --verify-method rejection --temperature 0.7 \
  --batch-size 32 --kv-cache-budget 4GiB --arrival 1.6
```

`runall_five.sh` 和 `runall_final_experiments.sh` 都支持 `--gamma` 以及独立的 `--n1-gamma` 至 `--n4-gamma`。FastSD、标准 SD 和单链 SpecEdge 均支持 `4、6、8、12、16`。也可设置 `N1_GAMMA` 至 `N4_GAMMA`，或在 campaign JSON 中配置 `"node_gammas": {"node1": 4, "node2": 6, "node3": 12, "node4": 16}`。没有节点覆盖时，默认深度为 8，`main` 阶段沿用 CPU profile 的默认值。Target 使用活跃 worker 的最大深度配置 verifier，按每个请求的实际深度验证。

在 campaign JSON 顶层添加 `gamma_policy` 可分配不同的 worker 深度。两个启动脚本也接受 `--gamma-policy`，其值为下例中 `gamma_policy` 对应的 JSON 对象。

```json
{
  "gamma_policy": {
    "mode": "node_worker",
    "default": 6,
    "nodes": {"node1": 6, "node2": 6, "node3": 8, "node4": 4},
    "workers": {"node3": {"0-35": 8, "36-71": 6}}
  }
}
```

worker ID 从每个节点的 `0` 开始，区间包含两个端点。优先级为 worker、节点、默认值。当前轮未启动的 worker 不计入 target gamma，长度分桶留到第二阶段。显式指定 worker 策略时，token budget 须至少容纳最大活跃 gamma 加一个 bridge token，默认仍为 `4096`。每轮 summary 记录策略、节点和 worker 映射、分桶映射以及活跃 worker 的配置直方图。`csv/worker_gammas.csv` 记录测量开始前各 worker 上报的深度，`requests.csv` 的 `worker_gamma` 记录已上报请求所用的 worker 配置。AR 的实测 draft 深度为空。

实验脚本的 token budget 固定默认 `4096`，可用 `--token-budget` 或 campaign 的 `token_budget` 覆盖。`--batch-size` 独立控制最大批大小。Campaign 将各节点的 gamma、target gamma 和 token budget 写入运行配置。`five`、`fastsd_abba` 和 `standard_sd_only` 默认把 `--arrival` 解释为每节点速率，可通过 `--arrival-scope total` 分摊总速率。最终实验使用单一全局到达序列。

全量模式下，每个 draft 运行一遍完整数据集，每轮请求数为数据集样本数乘以 draft 数。各节点共享本地的完整 JSONL。最终实验为每个 draft 下发独立的到达计划，逐请求 CSV 保留原始样本 ID 和对应的 draft。`smoke` 阶段使用短负载。历史分片负载可用 `runall_five.sh --dataset-assignment shard` 或 campaign 配置的 `"dataset_assignment": "shard"` 运行。`four_methods` 可选择按时截断或跑完全部任务。

从历史分片负载切换到全量负载时，指定新的 `--output` 目录，并在该目录重新执行 `calibrate` 锁定 SLO。正式实验在全局 1.6 req/s 下，ShareGPT 的 256-draft 校准每轮计划 28,160 个请求，到达窗口约 4 小时 53 分钟，另计预热和末尾请求处理时间。


复制 `configs/evaluation/fastsd_final.example.json` 并填入实际模型路径和主机配置。模型可用 `target_path`、`edge_target_path` 和 `node{1,2,3,4}_draft_path` 指定每个位置的实际路径。M2 样例选择同一台昇腾 910B3 上的两张卡。将 `launcher_env.TARGET_TP_GPUS` 中的示例编号 `0,1` 替换为分配的物理卡号。选用 node4 时，Target 沿用 `N4_HOST`、`N4_REPO`、`N4_PY` 和现有 SSH 中转配置，draft 可以全部放在其他节点。独立部署可在 `launcher_env` 指定 `GPU_HOST`、`GPU_REPO`、`GPU_PY` 和 `TARGET_ON_N2`。如 node4 单独挂载模型，可用 `n4_target_path` 或 `--n4-target-model` 覆盖路径。

双卡 Target 复用 SpecEdge 的 Qwen3 投影切分，FastSD 原有 worker 负责执行 varlen attention、调度和 KV 管理。`serve.sh` 将物理编号映射为 `npu:0`、`npu:1`。主卡执行 Embedding 和 LM Head，每层通过设备间拷贝归并注意力和 MLP 分片的输出。KV 预算按两张卡合计，异步预取走 H1。代码会在启动时检查 peer copy 和事件依赖，并在 speculative worker 就绪前逐卡检查 fused attention 和 KV 传输。该路径尚未在 910B3 上实跑。

```bash
bash scripts/zjh_ab/runall_five.sh --plan --suite final --dataset sharegpt \
  --target-backend npu --target-model /models/Qwen3-32B --draft-model /models/Qwen3-1.7B \
  --target-tp-size 2 --target-tp-gpus 0,1
```

### CUDA 双卡 Target

```bash
TARGET_BACKEND=cuda TARGET_TP_SIZE=2 TARGET_TP_GPUS=2,3 \
  bash scripts/zjh_ab/runall_five.sh --plan --suite final --dataset sharegpt \
  --target-model /models/Qwen3-32B --draft-model /models/Qwen3-1.7B
```

`TARGET_TP_GPUS` 在 launcher 中指定同一台主机上的物理卡。`serve.sh` 从目标 Python 的环境调用 `torchrun --nproc_per_node=2`。服务进程收到 `CUDA_VISIBLE_DEVICES=2,3`、`TARGET_TP_GPUS=0,1` 和 `FASTSD_TARGET_DEVICE=cuda:0`。`--tp-master-port` 默认 `0`，由 c10d 自动选择 rendezvous 端口。固定端口需与 HTTP 端口不同。

rank 0 监听 HTTP 并执行原有调度、采样和 verify。两个 rank 都执行每次 varlen forward，启动时检查 NCCL `all_reduce`。KV 预算按两卡合计，rank 0 将 KV 放置决定传给其他 rank。事件级 KV 传输和等待时间来自 rank 0，`target_tp.worker_ranks` 单独记录其他 rank 的 H2D、D2H 总量和显存峰值。

在 CUDA 目标机使用小型 Qwen3 权重验收单卡与双卡 token 和接受数一致性、单 HTTP 监听、NCCL 启动检查和 batch 16/32 吞吐。验收目录包含 `throughput.csv`、原始调度事件和服务日志。

```bash
python scripts/zjh_ab/check_cuda_tp.py --gpus 2,3 --output /tmp/fastsd-cuda-tp-check
```

| 工作负载 | Target | Draft | 数据集 |
| --- | --- | --- | --- |
| M1 | Qwen3-8B | Qwen3-0.6B | GSM8K |
| M2 | Qwen3-32B | Qwen3-1.7B | ShareGPT |
| M3 | Llama-2-7B | TinyLlama-1.1B | LongBench GovReport |
| M4 | DeepSeek-Coder-6.7B | DeepSeek-Coder-1.3B | HumanEval |

主实验直接加载两份固定的 JSONL。它们用于系统性能测量。

- `data/sharegpt.jsonl` 有 110 条首轮用户输入。从 [ShareGPT V3](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/tree/192ab2185289094fc556ec8ce5ce1e8e587154ca) 的 `ShareGPT_V3_unfiltered_cleaned_split.json` 前 1,024 条记录中筛选首轮为 human/gpt 的会话，按 prompt 去重，输入在 Qwen3、Llama-2 和 TinyLlama 上均为 16–1,024 tokens，再用种子 1234 抽样。
- `data/longbench.jsonl` 使用 [LongBench v1 的 GovReport test split](https://huggingface.co/datasets/zai-org/LongBench/tree/5e628be450b7e67fb7ae6e201bd6d8f7056f7672)。按源文件顺序用种子 1234 无放回抽取 80 条，保留原始 ID、参考摘要和源长度。沿用 `longbench` 配置键。输入使用[官方模板](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/config/dataset2prompt.json)，用省略标记连接等长的报告首尾，把 Llama-2、TinyLlama 和 Qwen3 的模板化输入限制在 1,624 tokens 内。80 条均有截断。该上限为默认 2,048 的 SpecEdge context 保留 400 个输出 token 和 gamma 的空间。完整报告的摘要质量评测应使用原始 test split。

主实验采用仓库历史配置中的 CPU 节点映射。node2 是 Gold 6248R，8 instances、gamma 4。node1 是 Gold 5218R，8 instances、gamma 4。node3 是 Platinum 8360H，16 instances、gamma 8。每个单 CPU 条件会在启动前校验型号。主实验遍历数据集，其他正式阶段默认每轮 1,024 个请求，按固定顺序循环数据集并记录唯一到达 ID。默认三次独立重复使用递增种子，各方法的同编号重复共用种子。`--workload` 可重复指定，机制实验默认选 M2、M4。

```bash
runner=scripts/zjh_ab/runall_final_experiments.sh
config=/path/to/fastsd-final.json
output=/path/to/final-results
bash "$runner" all --config "$config" --output "$output" --plan
bash "$runner" smoke --config "$config" --output "$output" --workload M4
bash "$runner" main --config "$config" --output "$output"
bash "$runner" calibrate --config "$config" --output "$output"
for stage in scalability goodput scheduling kv ablation; do
  bash "$runner" "$stage" --config "$config" --output "$output" || break
done
bash "$runner" report --output "$output"
```

`draft_splits` 中的四个位置对应 node1 至 node4。样例将 256 drafts 留为 `null`，因为当前仓库没有经本次验证的 256 部署拓扑。配置有效的 256 split 之后才可执行校准。跳过的实验单元带原因写入 `skipped.csv`。到达率扫描使用 `offered_rates_rps` 指定的序列。用吞吐是否进入平台及排队指标确认是否覆盖饱和区。KV 预算由 `kv_budget_mib` 指定，当前样例的两个档均为 3200 MiB。做压力对照时分别配置两个档的预算。启动日志和 CSV 记录实际策略，使用 `kv_offload_observed`、D2H 字节和显存数据确认压力是否形成。建立可行性后可在 `no_offload` 配置中启用高压力条件。

## FastSD 五种方法

| 方法 | 调度 | KV 恢复 | 淘汰策略 |
| --- | --- | --- | --- |
| `fastsd` | Robin | H1 预取 | MinusIdle |
| `fastsd_noprefetch` | Robin | 按需恢复 | MinusIdle |
| `fastsd_lru` | Robin | H1 预取 | LRU |
| `fastsd_lru_noprefetch` | Robin | 按需恢复 | LRU |
| `fastsd_fifo` | FIFO | H1 预取 | MinusIdle |

五种方法共享融合验证、双代预测池、连续组批和主动草拟。关闭预取只关闭预测性 KV 搬运。FIFO 在各池入池和跨池组批时按服务端入队时间选择合格请求，保留 KV 就绪、代际依赖和预算回填规则。

沿用 `four_methods` 命令和结果目录名。默认每种方法运行一次。指定多个 `--method` 时按参数顺序去重。对照实验使用正 KV 预算。仅测全常驻时可指定 `--method fastsd --kv-budget-mb 0`。

## 五方法全量测量（不截断）

```bash
bash scripts/zjh_ab/runall_final_experiments.sh four_methods \
  --config /path/to/fastsd-final.json --output runtime/m4-full \
  --workload M4 --measurement-mode full \
  --method fastsd \
  --method fastsd_noprefetch
```

去掉两个 `--method` 即跑默认五方法。也可用 JSON 顶层 `"measurement_mode": "full"` 或环境变量 `MEASUREMENT_MODE=full`。不设置时沿用原快照模式。使用新的输出目录；全量模式忽略配置文件中的时间窗设置，不要再显式传入 `--duration-s`、`--snapshot-lookback-s`、`--warmup-s`、`--grace-s`、`--max-round-s`。

- 不改变 worker 数据集分配或 Poisson 到达计划。加载模型和每 worker 的 `warmup_requests` 结束、所有 worker 就绪后统一放行。用共同起点 `measurement-start` 到最后一条请求的 `completion_epoch_s` 作为 `duration_s`，包含发压间隔和尾部排空，不含控制器轮询和收尾。无固定轮次时限；保留就绪、单次 RPC 和收集文件的故障超时。
- 原始请求、token 和资源记录仍增量落盘。所有 worker 完成后统一汇总。成功请求的最终输出 token 总数除以实际时长得到 `throughput_tok_s`、`goodput_tok_s` 和 `goodput_s`，请求吞吐为 `throughput_req_s`。时延取整轮成功请求的逐请求指标，缺失的时延不补零。能耗和 I/O 等待用同一段实际时间。
- 通过验收要求 `n_ok == n_planned > 0`，无缺失、失败、超时、取消或 OOM，且 target 指标和记录校验通过。失败轮保留诊断数据但标为 `partial`，不作为完整结果。用 `python3 scripts/zjh_ab/accept.py ROUND_DIR --full` 复核。
- 为兼容旧工具，仍输出每轮 `window_summary.json`、`window_summary.csv`、`csv/runs.csv` 和跨方法 `four_methods/window_trend.csv`。看 `measurement_mode=full` 的行及无前缀的吞吐和时延列，快照列不参与计算。

## HumanEval 五方法固定时刻采样

`four_methods` 按上表顺序运行，每个方法一次。每个 draft 按原顺序读取完整的 HumanEval JSONL，四轮共用同一份全局到达计划，保存在 `four_methods/workload-replicate/<id>/all/humaneval.jsonl`。请求 ID 由节点、draft 和样本序号组成。每轮的计划请求数为样本数乘以 draft 数，128 个 drafts 和 164 条样本对应 20,992 个请求。

```bash
bash scripts/zjh_ab/runall_final_experiments.sh four_methods \
  --config /path/to/fastsd-final.json --output runtime/humaneval-window \
  --workload M4 --duration-s 2400 --snapshot-lookback-s 600 \
  --warmup-s 60 --max-round-s 3600
```

在 `workloads.M4.launcher_env` 或运行环境中设置实际节点、设备和 910B3 的 `TARGET_BACKEND=npu`。各 worker 就绪后以共同 gate 为 `t0`。每轮记录两套时延和输出吞吐，时延字段包含平均值及 P50/P90/P95/P99。

- `completion_*` 取 `t0+warmup_s` 至记录的测量截止时刻之间完成的成功请求，包含起点。TTFT、TPOT、E2E 从这批请求的逐请求记录计算。吞吐为这些请求的输出 token 总数除以该段测量时长，正常轮默认分母为 2340 秒。
- `snapshot_*` 默认取 `t0` 后 `[1800, 2400)` 秒。吞吐为该段收到或提交的输出 token 数除以 600 秒，包含在途请求的输出。TTFT 按首个输出事件的时间筛选，从 worker 开始处理该请求算起。TPOT 取该段输出批次与上批的时间差除以当前批新增 token 数，并按 token 数加权。E2E 只使用该段内完成的成功请求，从计划到达算到完成。`output_gap_p95_ms` 表示批间等待。

### TTFT 统计口径

| 字段 | 起点与终点 | 统计样本 |
|---|---|---|
| `ttft_ms`、`service_ttft_ms` | worker 取到任务、开始处理，到第一个输出 token 在 edge 可见 | 逐请求，每个请求至多一个样本 |
| `completion_ttft_*` | 同上 | 测量窗口内成功完成且有首 token 的请求 |
| `snapshot_ttft_*` | 同上 | 首 token 落在回看区间的请求，包括截断时还在进行的请求 |
| `arrival_ttft_ms`、旧版 edge 汇总的 `scheduled_ttft_ms` | 计划到达，到 edge 首个输出 | 排队诊断，包含 `arrival_lag_ms` |
| `decode_ttft_ms` | edge 收到 prefill 完成，到首个输出 | 推测解码细分诊断 |

FastSD、标准 SD 和消融轮次在 draft worker 开始初始化会话和准备输入前计时。首个输出以 edge 提交 target 验证结果的时刻为准。SpecEdge 在客户端开始构造本次请求前计时，以第一个经验证并写入输出前缀的 token 为准。自研 AR 在 edge 构造 prompt 前计时，读取 `/generate/stream` 的首个 token 事件。MindIE 的完成请求 TTFT 使用客户端开始处理到首个可见 SSE 输出，vLLM AR 适配器使用 OpenAI 流中携带首个输出 token ID 的事件。worker 起点排除等待到达和等待空闲 worker 的时间，包含处理开始后的网络、target 排队、prefill 和首轮生成。缺少首 token 观测时 TTFT 留空。target 内部的首 token 计时用于服务端诊断。

固定窗口的 E2E 从计划到达计至完成。两套 TTFT 和 E2E 使用各自的样本条件，快照中的两个分位数可能来自不同的请求。新记录通过 `ttft_basis=worker_processing_start` 标记。基于旧 TTFT 的 SLO 锁需在新的报告目录重新校准。

采样点一到即进入收尾，停止 edge 和 target，收集已落盘的数据。五方法的 `grace_s` 固定为 `0`，收尾时仍在途的请求记为 `cancelled`。单轮上限默认 3600 秒，从 launcher 开始计时，预留 60 秒用于停止和收集。提前触及上限时，`snapshot_reached=false`，快照指标留空。到达采样点但没有输出时，吞吐和 goodput 为 `0`，缺少样本的时延留空。`csv/token_events.csv` 的 `snapshot_included` 标记快照 token 样本。`csv/requests.csv` 的 `window_included` 和 `snapshot_e2e_included` 标记两组请求样本。每轮生成 `window_summary.json` 和 `window_summary.csv`，两组趋势写入 `four_methods/window_trend.csv`。快照模式下，无前缀的吞吐及三项时延列对应快照组。

五方法快照的 `throughput_tok_s`、`goodput_s` 和 `goodput_tok_s` 均为 `n_snapshot_tokens / snapshot_lookback_s`，单位是 token/s。AR 在 edge 收到每个输出 token 时记录。推测解码记录验证通过并提交的 draft token，以及 target 采样后提交的 token，输出边界由 EOS 和生成长度决定。请求在快照时仍在途或随后被取消，已提交的输出照常计入。`n_ok` 等请求计数用于 E2E 样本核对。

`io_stall_s`（`forward_blocked_v1`）是从共同 gate 到实际截止时刻，Target 因 KV I/O 无法推进 forward 的墙钟秒数。先合并需求恢复、释放空间时必须等待的传输、计算流等待 KV fence，以及没有可执行任务时等待候选 KV 的区间，再减去与任意 target forward 设备区间的交集。等待候选时只计到首次唤醒或首份 KV 就绪，以较早者为准。不计提交、绑定、普通空队列、主动等组批、后台预取或单纯的传输时长。多个请求同时等待只计一次。原始依赖等待见 `csv/io_stall_events.csv`，去重并扣除计算重叠后的可累加区间见 `csv/io_stall_intervals.csv`。缺少该版本的采集标记、事件缺失或时间轴不完整时汇总留空，不再用 edge 请求耗时之和替代；完整观测且未阻塞才为 0。

`client_delivery_throughput_tok_s` 使用全测量窗内客户端收到的 token 数除以实际测量窗长度，包含截止时未完成请求已收到的 token，排除测量窗之前和收尾阶段的 token。`client_tokens_from_unfinished_requests` 单列这部分输出。`csv/client_nodes.csv` 按执行节点统计窗口内开始数、成功完成数、交付 token 数和长度分布。输入长度取已开始且观察到 token 数的请求。输出长度取窗口内活动请求截止时的累计交付长度。`csv/token_events.csv` 用 `client_delivery_included` 标记参与吞吐计算的 token 块。

`csv/requests.csv` 记录计划到达、边缘开始和首末交付。用 `csv/request_progress.csv` 的 `sample_id` 关联每次 Prefill、Verify 和 AR 返回。自研 target 暴露云端入队时刻、入队到首次调度的等待、首次调度到结果就绪的服务时间以及客户端收到响应的时刻。跨主机的单程时间在有时钟校准时报告上界。第三方后端未返回的阶段保持空值。Verify 记录已观测轮次的 ahead 生成量、复用量、已丢弃量、累计 forward 时间和响应就绪到消费的延迟。在途请求尚待复用的 ahead token 不计作已丢弃。

`gpu_energy_j` 和 `gpu_avg_power_w` 对 token 快照的同一回看区间积分，取 target 参与运行的全部加速卡。在 910B3 上读 `npu-smi` 功耗，原始读数写入 `csv/gpu_samples.csv`。`throughput_tok_per_j` 和 `goodput_tok_per_j` 分别用各自计入的 token 数除以这段能耗。五方法当前用同一批已提交的输出 token，两个值相等。任一参与卡的功耗样本覆盖不足时，功耗汇总与 token/J 留空。两列 token/J、平均功耗、能耗和 I/O 阻塞时间都进入五方法趋势表。

`--arrival` 控制四轮共用的全局到达速率。固定时刻采样结束后，尚未到达或开始的计划请求在报告中记为 `missing`。报告保留 `last_scheduled_arrival_s` 供核对。

### 在同一轮按节点和 worker 混合数据集

`--dataset-placement` 读取 JSON 配置。优先级为 `workers` → `nodes` → `default` → workload 配置的 `dataset`。`workers` 的 ID 在节点内从 0 开始，支持 `"0-3"` 形式的闭区间。配置中的 `sources` 可按数据集覆写 JSONL 路径，相对路径以仓库根目录为基准。每个 worker 按源文件顺序读完自己分到的完整数据集。四个方法共用同一份到达和归属清单。逐请求和 token CSV 均包含 `dataset`，轮次汇总记录实际 worker 分配和源文件哈希。未配置 placement 时沿用原有的单数据集。混合配置使用 final 的静态副本模式，中央队列使用独立的全局任务池。

下面的配置将 LongBench 分配给 `node4` 的 worker 0–3，将 GSM8K 分配给该节点其余 worker。CPU 节点分配到 HumanEval 或 ShareGPT。模型对和生成上限由所选 workload 决定。SpecEdge 的 context 上限需容纳混合输入中最长的 prompt、输出上限和 gamma。

```bash
RUNALL_CONTROLLER=npu bash scripts/zjh_ab/runall_final_experiments.sh four_methods \
  --config configs/evaluation/fastsd_final.example.json \
  --output runtime/mixed-datasets --workload M1 --draft-split 18,18,72,20 \
  --n4-draft-devices 1,2 \
  --dataset-placement configs/evaluation/dataset_placement.example.json --plan
```

执行时移除 `--plan`。直接调用 `runall_five.sh --suite final` 时也可传入 `--dataset-placement`。

FastSD 和标准 SD 可用 `--target-attention-backend npu_fused_paged` 启用共享的分页 KV 执行层，或在模型的 `launcher_env` 设置 `TARGET_ATTENTION_BACKEND=npu_fused_paged`。Ascend 每页 128 token，TP 各 shard 共享逻辑页号，显存预算按分配页数计算，H2D/D2H 只搬运有效前缀。FastSD 的预取使用 H1，标准 SD 继续用自己的批规划和按需 LRU。启动检查覆盖跨页续写和因果掩码。CUDA 单卡可选 `flash_attn_paged`，CUDA 多进程 TP 使用现有 varlen 后端。

`--target-compile torchair` 可在 Ascend 编译 decoder MLP，CUDA 单卡可用 `inductor`。默认 `eager`。编译范围是 MLP，调度、分页 metadata、attention 和 collective 在 eager 路径执行。结果记录实际执行后端、编译配置和页池统计。分页和 TorchAir 仍需 910B3 实机验证。

## FastSD 预测池与连续组批

默认使用 Robin。FIFO 跳过分桶轮转和分数排序，以下分数规则仅适用于 Robin。

- Prefill 和 Verify 各有独立的预测池。每代累计接纳至多 `batch_size` 个 RPC，初始不足时允许后续到达的请求补入。完成或取消不返还名额，同一 RPC 分片执行只计一次。每个类型最多两代：当前代 G 和预取代 G+1。G 满额且有成员实际开始 forward 后才能预测和预取 G+1。未派发的整代全部取消且没有更老的请求时可直接换代。
- 入池时冻结延迟优先级分数。长度仍随原有动态分桶更新，保留短中长 6:3:1 WRR、队列回填和超期 Prefill 规则。每次 forward 开始后，控制线程接收新任务并为池中缺失的 KV 提交独立 H1 预取。已提交的副本按会话、版本和长度校验，预算不足时保留未预取的成员。
- 每次 forward 边界从两池的就绪请求混合组批，共用一个 `batch_size`、token budget 和原有 KV 准入约束。同类型的 G 代最后一个请求的最后一片通过准入后，才可在同一批剩余位置上按 WRR 和冻结分数选择就绪的 G+1 请求。G+1 实际开始 forward 且满额后才可预测 G+2，不等待 G 的结果返回。仅生成计划或预留位置不会触发换代。
- 本代有就绪任务即可执行，不必凑满。若 G 还有未就绪、预算不够或待续的成员，G+1 不能越过它们，另一类型仍可独立填充。两类当前代都无就绪请求时，只等待当前代的 H1；没有可用预取时按需恢复一条。这一约束可能导致跨代边界出现小批。
- 首轮 Validate 计入 Prefill 池，保留原有 Verify 评分、融合输入、超长提示分块和原子回复。新模式关闭 Validate 额外凑批等待。正在执行的 forward 不支持插入新行，同批长 prompt 仍会影响该批完成时间。
- `csv/target_events.csv` 中 `plan_kind=lookahead_pool` 的 `pool_entries` 每行依次记录 work_id、池类型、代号、代内累计序号、入池长度桶和冻结分数。`plan_kind=admission` 记录实际选中请求、池中待执行数、ready 数、延后等待 KV 的请求数与按需恢复标记。`pool_selected_generations` 按准入顺序记录 [work_id, 类型, 代号]；`pool_ready_deferred` 为组批开始时下一代已就绪数，`pool_next_selected` 为本批实际跨代补入数。窗口汇总中的 `window_pool_prefill_admissions`、`window_pool_verify_admissions`、`window_pool_mixed_batches` 和 `window_pool_demand_batches` 按调度事件时间统计。

### 只比较预取开关

```bash
RUNALL_CONTROLLER=npu bash scripts/zjh_ab/runall_final_experiments.sh four_methods \
  --config /path/to/fastsd-final.json --workload M2 --kv-budget-mb 1000 \
  --method fastsd --method fastsd_noprefetch --output runtime/fastsd-prefetch
```

`target_kv_restore_mode`、`target_prefetch_copy_count`、`target_prefetch_bytes`、`target_prefetch_ready_hits` 记录 Target 全轮数据，不是快照差值。关闭预取组允许 demand H2D，不允许预测搬运。若开启组没有发生预取或淘汰，应先核对内存压力，不据此判断搬运重叠的收益。

## 在 910B3 上运行控制器和 Draft

从 `zhangh@219.216.64.157` 的 `/home/zhangh/workspace/code` 启动。脚本发现仓库根目录下可执行的 `run_npu_python.sh` 后自动选用 NPU 控制器。也可显式设 `RUNALL_CONTROLLER=npu`，或给 `runall_five.sh` 传 `--controller-node npu`。本机启动 target 和 node4 worker。控制器向活跃的 CPU 节点发起 SSH，反向转发各节点的 `127.0.0.1:40004` 到本机 target 的 `127.0.0.1:40003`。SSH 配置需要支持免密登录和远程端口转发。各节点原有的 `scripts/zjh_ab/params.env` 在同步时予以保留。

| Edge 节点 | 默认 SSH 地址 | 仓库 | Python |
|---|---|---|---|
| node1 | `zhangh@202.199.13.149` | `/home/zhangh/workspace/new_new_fastsd` | `/home/zhangh/venvs/fastsd_cpu/bin/python` |
| node2 | `zhangh@node2.sanzo.top` | `/home/hdd/zhangh/workspace/new_new_fastsd` | `/home/hdd/zhangh/envs/new_fastsd/bin/python` |
| node3 | `zhangh@10.66.0.2` | `/home/zhangh/workspace/new_new_fastsd` | `/home/zhangh/envs/fastsd_cpu/bin/python` |
| node4 | 本机 | `/home/zhangh/workspace/code` | `/home/zhangh/workspace/code/run_npu_python.sh` |

下例保留 128 个 worker。物理卡 `0` 给 target，卡 `1`–`7` 给 node4 的 70 个 draft 进程，每卡 10 个。`--draft-split 12,12,20,84` 会在这 7 张卡上每卡放 12 个。进程按本地逻辑设备号轮转分配，各自载入一份 draft 模型。每卡可用的实例数取决于模型权重、上下文长度和显存。target 使用多卡时，从 draft 列表移除分给 target 的卡。

```bash
cd /home/zhangh/workspace/code
RUNALL_CONTROLLER=npu TARGET_TP_GPUS=0 TARGET_TP_SIZE=1 \
  bash scripts/zjh_ab/runall_final_experiments.sh four_methods \
  --draft-split 18,18,22,70 --n4-draft-devices 1,2,3,4,5,6,7 \
  --duration-s 1500 --snapshot-lookback-s 300 --plan
```

`--plan` 输出配置，去掉后开始实验。`ar` 在相同分布下运行请求客户端。token/J 使用 target 卡能耗。通过 `N1_HOST`、`N2_HOST`、`N3_HOST` 可覆盖默认 SSH 地址，包括直接使用 `~/.ssh/config` 定义的别名。

同一台 910B3 主机可同时运行 CPU 和 NPU draft。用 `--n4-draft-layout` 指定各设备的 worker 数量，合计等于 `--draft-split` 的第四项。设备按参数顺序分配连续的 node4 worker ID，数据集和 gamma 都可用这些 ID 指定。以下配置一共启动 126 个 worker，node4 的 `0–39` 在 CPU，`40–47` 在物理卡 5，`48–56` 在卡 6，`57–65` 在卡 7。

```bash
RUNALL_CONTROLLER=npu TARGET_TP_GPUS=0,1 TARGET_TP_SIZE=2 \
  bash scripts/zjh_ab/run_four_methods.sh \
  --draft-split 10,10,40,66 --n4-draft-layout cpu=40,5=8,6=9,7=9 --plan
```

M2 的 NPU 配置默认使用物理卡 `0,1` 做 TP2。以下五方法预览把剩余六张卡分给 node4，每张卡 10 个 draft。

```bash
RUNALL_CONTROLLER=npu WORKLOAD=M2 bash scripts/zjh_ab/run_four_methods.sh \
  --draft-split 18,18,32,60 --n4-draft-devices 2,3,4,5,6,7 \
  --n1-gamma 4 --n2-gamma 6 --n3-gamma 12 --n4-gamma 16 \
  --batch-size 32 --token-budget 4096 \
  --duration-s 1500 --snapshot-lookback-s 300 --plan
```

## 统计口径

- 逐请求 TTFT 和 E2E 从计划到达算起，包含 Edge 排队。TPOT 是首 token 到完成的时间除以 `输出 token 数 - 1`。首 token 缺失和输出不足两个 token 时，相应指标为空。Target 排队时间以服务端 RPC 入队至执行开始为口径。
- 总窗口从所有 worker 准备后的统一 gate 到最后一个请求完成，覆盖整条计划到达轨迹。请求吞吐按成功请求数计，token 吞吐按成功请求输出 token 计。`scheduling_total_ms` 是 admission、lookahead 或 singleton 计划调用的 CPU 墙钟时间之和。`worker_busy_s` 使用 Target 批处理壁钟区间的并集。
- SLO 源数据为每个工作负载完整的三次 FastSD/256 校准轮。对每个指标合并成功且有定义的样本取线性 P90，再分别以 10 ms TTFT、1 ms TPOT、100 ms E2E 向上取整。`slo_thresholds.csv` 保存阈值、原始 P90、舍入精度、样本数、校准 run ID 和请求表哈希。已经锁定的工作负载保留原阈值，后续阶段要求对应的锁定值。
- goodput 是达标请求数除以同一窗口秒数，达标率以全部计划请求为分母。失败与缺失均计入分母，有定义且达标的指标才通过。联合 goodput 要求三个指标同时达标。部分采集的轮次保留证据，并从正式汇总图表排除。
- KV 复制 CSV 每行对应一个 GPU event 计时的提交组，保留组内 tensor copy 的大小。逻辑块使用 session、内容版本、有效长度及票据跟踪，H2D 通过实际 cache 消费事件判定有效性。D2H 保留 CPU backing store 标识，可关联后续实际消费的 H2D。重复和未使用是独立属性。GPU forward 区间使用设备计时，与拷贝计时区间求交。暴露的 H2D stall 来自需求恢复路径的等待计时。
- GPU 能耗按测量窗口对有效功耗采样积分，Linux powercap 可读时记录每台机器各 package 的能耗。CPU 利用率与内存采样以主机为口径。采样不足以覆盖端点时能耗为空。资源采样记录为启动或预热、测量和 drain。

## 数据与重跑

运行目录为 `rounds/<tag>/<run_id>`。`csv/runs.csv` 保留运行配置、状态和误差标记。`csv/requests.csv`、`csv/workload.csv`、`csv/kv_transfers.csv`、`csv/kv_state.csv`、`csv/scheduling.csv`、`csv/queue_waits.csv`、`csv/queue_depth.csv`、`csv/edge_workers.csv`、资源和能耗 CSV 以相同的 `run_id`、`config_id` 关联。单轮保留原始日志、现场 CSV 和 runtime 文件哈希。CSV 空字段表示数据不可用。

请求结束时写入各 worker 的现场 CSV，目标事件和硬件采样也会持续刷盘。每轮收集后生成归一化 CSV，正常的中止信号触发清理和尝试收集。进程被强制终止时，已写入的现场 CSV 仍可从各节点工作目录收集。使用相同 campaign 配置再次运行会跳过已完成轮次，失败轮使用新的 attempt ID。`report` 只读已收集 CSV 生成重复实验汇总和独立 SVG 图，绘图环境需要 Matplotlib。
