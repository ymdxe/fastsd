# FastSD 最终实验

所有阶段由 `scripts/zjh_ab/runall_final_experiments.sh` 生成实验单元并调用 `scripts/zjh_ab/runall_five.sh`。运行环境、SSH 转发、模型启动、功耗采样、退出检查和结果收集沿用该 launcher。`RUNALL_SUITE=final` 启用最终实验路径，旧 suite 可继续用于历史实验。

## 仓库审计

| 项目 | 已有实现 | 最终实验补充 |
| --- | --- | --- |
| 部署与工作负载 | `runall_five`、数据集分片和分布式 jobs 管理 | 多种数据集、按节点分配的单一 Poisson 到达轨迹、跨节点 warm-up 后统一释放 |
| 延迟与吞吐 | Edge 逐请求 JSONL，已有 TTFT、TPOT、E2E 与 token 统计 | 按计划到达计算用户侧延迟，保留服务时间，逐请求 CSV，保存失败和缺失状态 |
| 调度 | FastSD planner、FIFO 选择策略和标准 SD 连续组批 | 按调用保存 planner、lookahead、队列等待、队列长度和 worker 活跃区间 |
| KV | H1 预取、LRU 淘汰、按需恢复、全量常驻 | 记录每次复制的大小、耗时、带宽、与前向计算的重叠时间及实际等待时间 |
| 资源与功耗 | 目标端设备采样、能耗服务、运行结束时生成的 JSON 指标 | 记录 CPU 和加速卡的利用率、内存及显存占用，按测量窗口计算能耗 |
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

### 模型与设备配置

在实验配置中填写各节点的模型路径和主机信息。`target_path` 和 `edge_target_path` 分别指定目标端和边缘端使用的 Target 模型路径，`node{1,2,3,4}_draft_path` 指定各节点的 Draft 模型路径。若 node4 单独挂载模型，可用 `n4_target_path` 或 `--n4-target-model` 覆盖路径。

双卡部署时，将 `--target-tp-gpus` 设为同一台主机上的两个物理卡号。`serve.sh` 将它们映射到进程内的逻辑设备。默认双进程路径通过 `torchrun` 启动，每张卡运行一个 rank。若手动指定 `--tp-master-port`，请避开 HTTP 服务端口。

```bash
bash scripts/zjh_ab/runall_five.sh --plan --suite final --dataset sharegpt \
  --target-backend npu --target-model /models/Qwen3-32B --draft-model /models/Qwen3-1.7B \
  --target-tp-size 2 --target-tp-gpus 0,1
```

### 工作负载与数据集

每个工作负载由模型对、数据集和生成参数组成。用 `--workload` 选择配置，在 `workloads.<ID>.dataset` 中指定数据集。下表列出示例模型对。

| 工作负载 | Target | Draft |
| --- | --- | --- |
| M1 | Qwen3-8B | Qwen3-0.6B |
| M2 | Qwen3-32B | Qwen3-1.7B |
| M3 | Llama-2-7B | TinyLlama-1.1B |
| M4 | DeepSeek-Coder-6.7B | DeepSeek-Coder-1.3B |

各数据集的字段与样本数见[数据说明](../data/README.md)。以下两份性能测量数据保留了固定的抽样结果。

- `data/sharegpt.jsonl` 有 110 条首轮用户输入。从 [ShareGPT V3](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/tree/192ab2185289094fc556ec8ce5ce1e8e587154ca) 的 `ShareGPT_V3_unfiltered_cleaned_split.json` 前 1,024 条记录中筛选首轮为 human/gpt 的会话，按 prompt 去重，输入在 Qwen3、Llama-2 和 TinyLlama 上均为 16–1,024 tokens，再用种子 1234 抽样。
- `data/longbench.jsonl` 使用 [LongBench v1 的 GovReport test split](https://huggingface.co/datasets/zai-org/LongBench/tree/5e628be450b7e67fb7ae6e201bd6d8f7056f7672)。按源文件顺序用种子 1234 无放回抽取 80 条，保留原始 ID、参考摘要和源长度。沿用 `longbench` 配置键。输入使用[官方模板](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/config/dataset2prompt.json)，用省略标记连接等长的报告首尾，把 Llama-2、TinyLlama 和 Qwen3 的模板化输入限制在 1,624 tokens 内。80 条均有截断。该上限为默认 2,048 的 SpecEdge context 保留 400 个输出 token 和 gamma 的空间。完整报告的摘要质量评测应使用原始 test split。

主实验采用仓库历史配置中的 CPU 节点映射。node2 是 Gold 6248R，8 instances、gamma 4。node1 是 Gold 5218R，8 instances、gamma 4。node3 是 Platinum 8360H，16 instances、gamma 8。每个单 CPU 条件会在启动前校验型号。主实验遍历数据集，其他正式阶段默认每轮 1,024 个请求，按固定顺序循环数据集并记录唯一到达 ID。默认三次独立重复使用递增种子，各方法的同编号重复共用种子。`--workload` 可重复指定，机制实验默认选 M2、M4。

```bash
runner=scripts/zjh_ab/runall_final_experiments.sh
config=/path/to/fastsd-final.json
output=/path/to/final-results
bash "$runner" all --config "$config" --output "$output" --plan
bash "$runner" smoke --config "$config" --output "$output" --workload M2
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

五种方法共享融合验证、双代预测池、连续组批和主动草拟。启用 H1 的 Robin 变体优先选择 KV 就绪请求。两种 NoPrefetch 变体让冷 KV 直接参与 WRR 和优先级排序，选中后按需恢复，同批可恢复多条。`fastsd_fifo` 按入队顺序选择冷热请求，保留代际依赖，预算不足时结束本批。

首轮 Validate 即使以 Verify 执行，也会累计错过的 WRR 周期。错过两个周期后，在对应长度桶下一次访问时优先选择。剩余 token 或 KV 预算不足时，保留该次访问到下一批。一个 WRR 周期包含 10 个访问位置，和一次 forward 的含义不同。`target_pool_overdue_prefill_selected` 记录全程选中的超期行数。

另外三组基线均关闭预测预取。Standard SD 与 SpecEdge Validate 按 FIFO 组批，按需恢复队首 KV。AR 按请求到达顺序连续组批。分块 Prefill 和 Decode 保留原始队列位置，新请求从队尾加入。剩余预算无法容纳下一条请求时结束本批。

沿用 `four_methods` 命令和结果目录名。默认每种方法运行一次。指定多个 `--method` 时按参数顺序去重。对照实验使用正 KV 预算。仅测全常驻时可指定 `--method fastsd --kv-budget-mb 0`。

## 五方法全量测量（不截断）

```bash
bash scripts/zjh_ab/runall_final_experiments.sh four_methods \
  --config /path/to/fastsd-final.json --output runtime/full \
  --workload M2 --measurement-mode full \
  --method fastsd \
  --method fastsd_noprefetch
```

去掉两个 `--method` 即跑默认五方法。也可用 JSON 顶层 `"measurement_mode": "full"` 或环境变量 `MEASUREMENT_MODE=full`。不设置时沿用原快照模式。使用新的输出目录；全量模式忽略配置文件中的时间窗设置，不要再显式传入 `--duration-s`、`--snapshot-lookback-s`、`--warmup-s`、`--grace-s`、`--max-round-s`。

- 不改变 worker 数据集分配或 Poisson 到达计划。加载模型和每 worker 的 `warmup_requests` 结束、所有 worker 就绪后统一放行。用共同起点 `measurement-start` 到最后一条请求的 `completion_epoch_s` 作为 `duration_s`，包含发压间隔和尾部排空，不含控制器轮询和收尾。无固定轮次时限；保留就绪、单次 RPC 和收集文件的故障超时。
- 原始请求、token 和资源记录仍增量落盘。所有 worker 完成后统一汇总。成功请求的最终输出 token 总数除以实际时长得到 `throughput_tok_s`、`goodput_tok_s` 和 `goodput_s`，请求吞吐为 `throughput_req_s`。时延取整轮成功请求的逐请求指标，缺失的时延不补零。能耗和 I/O 等待用同一段实际时间。
- 通过验收要求 `n_ok == n_planned > 0`，无缺失、失败、超时、取消或 OOM，且 target 指标和记录校验通过。失败轮保留诊断数据但标为 `partial`，不作为完整结果。用 `python3 scripts/zjh_ab/accept.py ROUND_DIR --full` 复核。
- 为兼容旧工具，仍输出每轮 `window_summary.json`、`window_summary.csv`、`csv/runs.csv` 和跨方法 `four_methods/window_trend.csv`。看 `measurement_mode=full` 的行及无前缀的吞吐和时延列，快照列不参与计算。

## 五种方法的固定时间窗口测量

`four_methods` 默认按上表顺序运行五种方法，各执行一次。各方法共用同一份全局到达计划。静态副本模式下，每个 worker 按原始顺序读取分配给它的数据集。请求 ID 由节点、worker 和样本序号组成。

- 使用同一数据集时，每轮计划请求数为数据集样本数乘以 worker 数。
- 混合数据集时，每轮计划请求数为各 worker 所分配的样本数之和。

可在 `four_methods/workload-replicate/<id>/all/<dataset>.jsonl` 核对请求归属和计划到达时间。

```bash
bash scripts/zjh_ab/runall_final_experiments.sh four_methods \
  --config /path/to/fastsd-final.json --output runtime/window \
  --workload M2 --duration-s 2400 --snapshot-lookback-s 600 \
  --warmup-s 60 --max-round-s 3600
```

在所选工作负载的 `launcher_env` 或运行环境中设置节点和设备。所有 worker 就绪后，以统一放行时刻为 `t0`。每轮分别统计完成请求和窗口内输出的吞吐及时延，时延字段包含平均值及 P50/P90/P95/P99。

- `completion_*` 取 `t0+warmup_s` 至记录的测量截止时刻之间完成的成功请求，包含起点。TTFT、TPOT、E2E 从这批请求的逐请求记录计算。吞吐为这些请求的输出 token 总数除以该段测量时长，正常轮默认分母为 2340 秒。
- `snapshot_*` 默认取 `t0` 后 `[1800, 2400)` 秒。吞吐为该段收到或提交的输出 token 数除以 600 秒，包含在途请求的输出。TTFT 与 E2E 都按成功完成的时间筛选，另保留首 token 事件口径。TPOT 取该段输出批次与上批的时间差除以当前批新增 token 数，并按 token 数加权。E2E 只使用该段内完成的成功请求，从计划到达算到完成。`output_gap_p95_ms` 表示批间等待。

### TTFT 统计口径

| 字段 | 起点与终点 | 统计样本 |
|---|---|---|
| `ttft_ms`、`service_ttft_ms` | worker 取到任务、开始处理，到第一个输出 token 在 edge 可见 | 逐请求，每个请求至多一个样本 |
| `completion_ttft_*` | 同上 | 测量窗口内成功完成且有首 token 的请求 |
| `snapshot_ttft_*` | 同上 | 回看区间内成功完成且有首 token 的请求 |
| `snapshot_first_event_ttft_avg_ms` | 同上 | 首 token 落在回看区间的请求，包括截断时还在进行的请求 |
| `arrival_ttft_ms`、旧版 edge 汇总的 `scheduled_ttft_ms` | 计划到达，到 edge 首个输出 | 排队诊断，包含 `arrival_lag_ms` |
| `decode_ttft_ms` | edge 收到 prefill 完成，到首个输出 | 推测解码细分诊断 |

FastSD、标准 SD 和消融轮次从 worker 开始初始化会话和准备输入时计时，首个输出以边缘端提交验证结果的时刻为准。[自研 AR 基线](../baselines/README.md) 从边缘端构造 prompt 前开始计时，以 `/generate/stream` 的首个输出 token 事件为准。两者都排除等待到达和等待空闲 worker 的时间，包含处理开始后的网络传输、目标端排队、预填充和首轮生成。缺少首 token 观测时 TTFT 留空。目标端内部计时仅用于服务端诊断。

固定窗口的 E2E 从计划到达计至完成。快照用 `n_ttft_samples` 和 `n_first_event_ttft_samples` 分别报告两种 TTFT 样本数。新记录通过 `ttft_basis=worker_processing_start` 标记。基于旧 TTFT 的 SLO 锁需在新的报告目录重新校准。

采样点一到即进入收尾，停止 edge 和 target，收集已落盘的数据。五方法的 `grace_s` 固定为 `0`，收尾时仍在途的请求记为 `cancelled`。单轮上限默认 3600 秒，从 launcher 开始计时，预留 60 秒用于停止和收集。提前触及上限时，`snapshot_reached=false`，快照指标留空。到达采样点但没有输出时，吞吐和 goodput 为 `0`，缺少样本的时延留空。`csv/token_events.csv` 的 `snapshot_included` 标记快照 token 样本。`csv/requests.csv` 的 `window_included` 和 `snapshot_e2e_included` 标记两组请求样本。每轮生成 `window_summary.json` 和 `window_summary.csv`，两组趋势写入 `four_methods/window_trend.csv`。快照模式下，无前缀的吞吐及三项时延列对应快照组。

五方法快照的 `throughput_tok_s`、`goodput_s` 和 `goodput_tok_s` 均为 `n_snapshot_tokens / snapshot_lookback_s`，单位是 token/s。AR 在 edge 收到每个输出 token 时记录。推测解码记录验证通过并提交的 draft token，以及 target 采样后提交的 token，输出边界由 EOS 和生成长度决定。请求在快照时仍在途或随后被取消，已提交的输出照常计入。`n_ok` 等请求计数用于 E2E 样本核对。

`io_stall_s`（`forward_blocked_v1`）是从共同 gate 到实际截止时刻，Target 因 KV I/O 无法推进 forward 的墙钟秒数。先合并需求恢复、释放空间时必须等待的传输、计算流等待 KV fence，以及没有可执行任务时等待候选 KV 的区间，再减去与任意 target forward 设备区间的交集。等待候选时只计到首次唤醒或首份 KV 就绪，以较早者为准。不计提交、绑定、普通空队列、主动等组批、后台预取或单纯的传输时长。多个请求同时等待只计一次。原始依赖等待见 `csv/io_stall_events.csv`，去重并扣除计算重叠后的可累加区间见 `csv/io_stall_intervals.csv`。缺少该版本的采集标记、事件缺失或时间轴不完整时汇总留空，不再用 edge 请求耗时之和替代；完整观测且未阻塞才为 0。

`client_delivery_throughput_tok_s` 使用全测量窗内客户端收到的 token 数除以实际测量窗长度，包含截止时未完成请求已收到的 token，排除测量窗之前和收尾阶段的 token。`client_tokens_from_unfinished_requests` 单列这部分输出。`csv/client_nodes.csv` 按执行节点统计窗口内开始数、成功完成数、交付 token 数和长度分布。输入长度取已开始且观察到 token 数的请求。输出长度取窗口内活动请求截止时的累计交付长度。`csv/token_events.csv` 用 `client_delivery_included` 标记参与吞吐计算的 token 块。

`csv/requests.csv` 记录计划到达、边缘开始和首末交付。用 `csv/request_progress.csv` 的 `sample_id` 关联每次 Prefill、Verify 和 AR 返回。自研 target 暴露云端入队时刻、入队到首次调度的等待、首次调度到结果就绪的服务时间以及客户端收到响应的时刻。跨主机的单程时间在有时钟校准时报告上界。第三方后端未返回的阶段保持空值。Verify 记录已观测轮次的 ahead 生成量、复用量、已丢弃量、累计 forward 时间和响应就绪到消费的延迟。在途请求尚待复用的 ahead token 不计作已丢弃。

`gpu_energy_j` 和 `gpu_avg_power_w` 对 token 快照的同一回看区间积分，取 target 参与运行的全部加速卡。通过 `npu-smi` 读取功耗，原始读数写入 `csv/gpu_samples.csv`。`throughput_tok_per_j` 和 `goodput_tok_per_j` 分别用各自计入的 token 数除以这段能耗。五方法当前用同一批已提交的输出 token，两个值相等。任一参与卡的功耗样本覆盖不足时，功耗汇总与 token/J 留空。两列 token/J、平均功耗、能耗和 I/O 阻塞时间都进入五方法趋势表。

`--arrival` 控制各轮共用的全局到达速率。固定时刻采样结束后，尚未到达或开始的计划请求在报告中记为 `missing`。报告保留 `last_scheduled_arrival_s` 供核对。

### 在同一轮按节点和 worker 混合数据集

`--dataset-placement` 读取 JSON 配置。优先级为 `workers` → `nodes` → `default` → workload 配置的 `dataset`。`workers` 的 ID 在节点内从 0 开始，支持 `"0-3"` 形式的闭区间。配置中的 `sources` 可按数据集覆写 JSONL 路径，相对路径以仓库根目录为基准。每个 worker 按源文件顺序读完自己分到的完整数据集。各方法共用同一份到达和归属清单。逐请求和 token CSV 均包含 `dataset`，轮次汇总记录实际 worker 分配和源文件哈希。未配置 placement 时沿用原有的单数据集。混合配置使用 final 的静态副本模式，中央队列使用独立的全局任务池。

例如，可用以下配置把 node4 的 worker 0–3 分配给一个数据集，其余 worker 使用节点默认值。将配置保存为 `/path/to/placement.json`。模型对和生成上限由所选工作负载决定，设置上下文长度时需考虑最长输入和输出上限。

```json
{
  "default": "sharegpt",
  "nodes": {"node4": "gsm8k"},
  "workers": {"node4": {"0-3": "longbench"}}
}
```

```bash
RUNALL_CONTROLLER=npu bash scripts/zjh_ab/runall_final_experiments.sh four_methods \
  --config /path/to/fastsd-final.json \
  --output runtime/mixed-datasets --workload M1 --draft-split 18,18,72,20 \
  --n4-draft-devices 1,2 \
  --dataset-placement /path/to/placement.json --plan
```

执行时移除 `--plan`。直接调用 `runall_five.sh --suite final` 时也可传入 `--dataset-placement`。

### 可选的执行配置

FastSD 和标准 SD 可通过 `--target-attention-backend npu_fused_paged` 启用分页 KV。每页容纳 128 个 token，各分片共享逻辑页号，显存预算按分配页数计算。设备与主机之间只搬运有效前缀。FastSD 使用 H1 预取，标准 SD 按需恢复 KV。

默认使用 `eager`。选择 `--target-compile torchair` 时，仅编译解码器的 MLP。调度、分页元数据、注意力和集合通信仍按原路径执行。对比结果时记录实际使用的后端、编译配置和页池统计。分页和编译选项需在目标机器上单独验证。

## FastSD 预测池与连续组批

默认使用 Robin。FIFO 跳过分桶轮转和分数排序，以下分数规则仅适用于 Robin。

- Prefill 和 Verify 各有独立的预测池。每代累计接纳至多 `batch_size` 个 RPC，初始不足时允许后续到达的请求补入。完成或取消不返还名额，同一 RPC 分片执行只计一次。每个类型最多两代：当前代 G 和预取代 G+1。G 满额且有成员实际开始 forward 后才能预测和预取 G+1。未派发的整代全部取消且没有更老的请求时可直接换代。
- 入池时冻结延迟优先级分数。长度仍随原有动态分桶更新，保留短中长 6:3:1 WRR、队列回填和超期 Prefill 规则。每次 forward 开始后，控制线程接收新任务。开启预取时为池中缺失的 KV 提交独立 H1 预取。已提交的副本按会话、版本和长度校验，预算不足时保留未预取的成员。
- 每次 forward 边界从两池的候选请求混合组批，共用一个 `batch_size`、token budget 和原有 KV 准入约束。同类型的 G 代最后一个请求的最后一片通过准入后，才可在同一批剩余位置上按 WRR 和冻结分数选择符合条件的 G+1 请求。G+1 实际开始 forward 且满额后才可预测 G+2，不等待 G 的结果返回。仅生成计划或预留位置不会触发换代。
- 启用 H1 的 Robin 变体中，本代有就绪任务即可执行，不必凑满。若 G 还有未就绪、预算不够或待续的成员，G+1 不能越过它们，另一类型仍可独立填充。两类当前代都无就绪请求时，只等待当前代的 H1；没有可用预取时按需恢复一条。这一约束可能导致跨代边界出现小批。
- 首轮 Validate 计入 Prefill 池，按 Prefill 评分，保留 Verify 融合输入、超长提示分块和原子回复。新模式关闭 Validate 额外凑批等待。正在执行的 forward 不支持插入新行，同批长 prompt 仍会影响该批完成时间。
- `csv/target_events.csv` 中 `plan_kind=lookahead_pool` 的 `pool_entries` 每行依次记录 work_id、池类型、代号、代内累计序号、入池长度桶和冻结分数。`plan_kind=admission` 记录实际选中请求、池中待执行数、ready 数、延后等待 KV 的请求数与按需恢复标记。`pool_selected_generations` 按准入顺序记录 [work_id, 类型, 代号]；`pool_ready_deferred` 为组批开始时下一代已就绪数，`pool_next_selected` 为本批实际跨代补入数。窗口汇总中的 `window_pool_prefill_admissions`、`window_pool_verify_admissions`、`window_pool_mixed_batches` 和 `window_pool_demand_batches` 按调度事件时间统计。

### 只比较预取开关

```bash
RUNALL_CONTROLLER=npu bash scripts/zjh_ab/runall_final_experiments.sh four_methods \
  --config /path/to/fastsd-final.json --workload M2 --kv-budget-mb 1000 \
  --method fastsd --method fastsd_noprefetch --output runtime/fastsd-prefetch
```

`target_kv_restore_mode`、`target_prefetch_copy_count`、`target_prefetch_bytes`、`target_prefetch_ready_hits` 记录 Target 全轮数据，不是快照差值。关闭预取组允许 demand H2D，不允许预测搬运。若开启组没有发生预取或淘汰，应先核对内存压力，不据此判断搬运重叠的收益。

## 在目标主机上运行控制器和 Draft

在仓库根目录设置 `RUNALL_CONTROLLER=npu`，或给 `runall_five.sh` 传入 `--controller-node npu`。控制器在本机启动 Target 和 node4 的 worker，通过 SSH 反向转发让其他节点访问本机服务。运行前检查各节点的 SSH 地址、仓库路径和 Python 环境。同步会保留已有的 `scripts/zjh_ab/params.env`。

用 `N1_HOST` 至 `N3_HOST` 指定远端 SSH 别名，`N1_REPO` 至 `N3_REPO` 指定仓库路径，`N1_PY` 至 `N4_PY` 指定各节点的解释器或启动脚本。

下例保留 128 个 worker。物理卡 `0` 给 target，卡 `1`–`7` 给 node4 的 70 个 draft 进程，每卡 10 个。`--draft-split 12,12,20,84` 会在这 7 张卡上每卡放 12 个。进程按本地逻辑设备号轮转分配，各自载入一份 draft 模型。每卡可用的实例数取决于模型权重、上下文长度和显存。target 使用多卡时，从 draft 列表移除分给 target 的卡。

```bash
RUNALL_CONTROLLER=npu TARGET_TP_GPUS=0 TARGET_TP_SIZE=1 \
  bash scripts/zjh_ab/runall_final_experiments.sh four_methods \
  --config /path/to/fastsd-final.json --output runtime/single \
  --draft-split 18,18,22,70 --n4-draft-devices 1,2,3,4,5,6,7 \
  --duration-s 1500 --snapshot-lookback-s 300 --plan
```

先用 `--plan` 核对配置，去掉后开始实验。AR 在相同节点分布下运行请求客户端。每焦耳输出的 token 数按目标端参与计算的设备能耗计算。

同一台主机可同时运行 CPU 和 NPU draft。用 `--n4-draft-layout` 指定各设备的 worker 数量，合计等于 `--draft-split` 的第四项。设备按参数顺序分配连续的 node4 worker ID，数据集和 gamma 都可用这些 ID 指定。以下配置一共启动 126 个 worker，node4 的 `0–39` 在 CPU，`40–47` 在物理卡 5，`48–56` 在卡 6，`57–65` 在卡 7。

```bash
RUNALL_CONTROLLER=npu TARGET_TP_GPUS=0,1 TARGET_TP_SIZE=2 \
  bash scripts/zjh_ab/runall_final_experiments.sh four_methods \
  --config /path/to/fastsd-final.json --output runtime/mixed \
  --draft-split 10,10,40,66 --n4-draft-layout cpu=40,5=8,6=9,7=9 --plan
```

下例用物理卡 `0,1` 运行双卡 Target，其余六张卡各运行 10 个 Draft 实例。

```bash
RUNALL_CONTROLLER=npu TARGET_TP_GPUS=0,1 TARGET_TP_SIZE=2 \
  bash scripts/zjh_ab/runall_final_experiments.sh four_methods --workload M2 \
  --config /path/to/fastsd-final.json --output runtime/dual \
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
- KV 复制 CSV 每行对应一个按设备事件计时的提交组，保留组内 tensor copy 的大小。逻辑块使用 session、内容版本、有效长度及票据跟踪，H2D 通过实际 cache 消费事件判定有效性。D2H 保留 CPU backing store 标识，可关联后续实际消费的 H2D。重复和未使用是独立属性。前向计算区间使用设备计时，与拷贝计时区间求交。暴露的 H2D stall 来自需求恢复路径的等待计时。
- 加速卡能耗按测量窗口对有效功耗采样积分，Linux powercap 可读时记录每台机器各 package 的能耗。CPU 利用率与内存采样以主机为口径。采样不足以覆盖端点时能耗为空。资源采样记录为启动或预热、测量和 drain。

## 数据与重跑

运行目录为 `rounds/<tag>/<run_id>`。`csv/runs.csv` 保留运行配置、状态和误差标记。`csv/requests.csv`、`csv/workload.csv`、`csv/kv_transfers.csv`、`csv/kv_state.csv`、`csv/scheduling.csv`、`csv/queue_waits.csv`、`csv/queue_depth.csv`、`csv/edge_workers.csv`、资源和能耗 CSV 以相同的 `run_id`、`config_id` 关联。单轮保留原始日志、现场 CSV 和 runtime 文件哈希。CSV 空字段表示数据不可用。

请求结束时写入各 worker 的现场 CSV，目标事件和硬件采样也会持续刷盘。每轮收集后生成归一化 CSV，正常的中止信号触发清理和尝试收集。进程被强制终止时，已写入的现场 CSV 仍可从各节点工作目录收集。使用相同 campaign 配置再次运行会跳过已完成轮次，失败轮使用新的 attempt ID。`report` 只读已收集 CSV 生成重复实验汇总和独立 SVG 图，绘图环境需要 Matplotlib。
