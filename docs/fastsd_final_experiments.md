# FastSD 最终实验

所有阶段由 `scripts/zjh_ab/runall_final_experiments.sh` 生成实验单元并调用 `scripts/zjh_ab/runall_five.sh`。运行环境、SSH 转发、模型启动、功耗采样、退出检查和结果收集沿用该 launcher。`RUNALL_SUITE=final` 启用最终实验路径，旧 suite 可继续用于历史实验。

## 仓库审计

| 项目 | 已有实现 | 最终实验补充 |
| --- | --- | --- |
| 部署与工作负载 | `runall_five`、HumanEval 分片和分布式 jobs 管理 | 四种数据集、按节点分配的单一 Poisson 到达轨迹、跨节点 warm-up 后统一释放 |
| 延迟与吞吐 | Edge 逐请求 JSONL，已有 TTFT、TPOT、E2E 与 token 统计 | 按计划到达计算用户侧延迟，保留服务时间，逐请求 CSV，保存失败和缺失状态 |
| 调度 | FastSD planner、FIFO 选择策略和标准 SD singleton | 按调用保存 planner、lookahead、队列等待、队列长度和 worker 活跃区间 |
| KV | H1、LRU victim policy、按需恢复、纯 GPU residency | H1 和常规 KV 复制共用票据和消费记录，含 GPU 计时、大小、带宽、与 forward 的重叠和暴露等待 |
| 资源与功耗 | Target GPU 采样、能耗服务、运行结束时生成的 JSON 指标 | 逐采样 CPU 利用率和内存、可读时的 RAPL package energy、GPU 利用率和显存，按测量窗口计算可覆盖的能耗 |
| 分析与复现 | `accept.py` 的诊断汇总和历史 gates | FastSD/256 的 P90 阈值锁、四类 goodput、跨重跑标识、从 CSV 重绘图表 |

## 运行入口

`runall_five.sh --help` 列出实验和部署参数。显式 CLI 优先于旧环境变量，再使用默认值。`--plan` 无需主机配置即可查看解析后的设置。实际运行需要提供目标端和 Edge 的主机、目录、Python 路径以及 target 设备。多节点统计使用共同的 wall-clock epoch 以及各节点的 monotonic clock，各机器需通过现有的时钟同步服务保持时间一致。

```bash
bash scripts/zjh_ab/runall_five.sh --plan \
  --gamma 8 --verify-method rejection --temperature 0.7 \
  --batch-size 32 --kv-cache-budget 4GiB --arrival 1.6
```

`runall_five.sh` 和 `runall_final_experiments.sh` 都支持 `--n1-gamma` 至 `--n4-gamma`。也可设置 `N1_GAMMA` 至 `N4_GAMMA`，或在 campaign JSON 中配置 `"node_gammas": {"node1": 4, "node2": 8, "node3": 16}`。未覆盖的节点使用该轮的默认 gamma。SpecEdge 支持 gamma 16，target 按每个请求携带的深度验证，可在同一批处理不同深度。

自动 token budget 为 `max(16, batch_size × (最大启用节点 gamma + 1))`，加一为每个验证窗口预留一个 bridge token。用 `--token-budget` 或 campaign 的 `token_budget` 可覆写。Campaign 将节点深度写入运行配置和 CSV。`five`、`fastsd_abba` 和 `standard_sd_only` 默认把 `--arrival` 解释为每节点速率，可通过 `--arrival-scope total` 分摊总速率。最终实验使用单一全局到达序列。

全量模式下，每个 draft 运行一遍完整数据集，每轮请求数为数据集样本数乘以 draft 数。各节点共享本地的完整 JSONL。最终实验为每个 draft 下发独立的到达计划，逐请求 CSV 保留原始样本 ID 和对应的 draft。`smoke` 阶段使用短负载。历史分片负载可用 `runall_five.sh --dataset-assignment shard` 或 campaign 配置的 `"dataset_assignment": "shard"` 运行。`four_methods` 使用下文的固定窗口负载。

从历史分片负载切换到全量负载时，指定新的 `--output` 目录，并在该目录重新执行 `calibrate` 锁定 SLO。正式实验在全局 1.6 req/s 下，MGSM 的 256-draft 校准每轮计划 28,160 个请求，到达窗口约 4 小时 53 分钟，另计预热和末尾请求处理时间。

AR 轮次默认使用同一个 `--arrival` 和 `--arrival-scope`，可用 `--ar-arrival` 显式覆盖每节点速率。Target-only AR 连续批处理受 `--batch-size` 和 `--token-budget` 限制，长 prompt 分块 prefill。`scheduler_metrics.json` 记录实际批次峰值和多请求批次数。

复制 `configs/evaluation/fastsd_final.example.json` 并填入实际模型路径和主机配置。模型可用 `target_path`、`edge_target_path` 和 `node{1,2,3,4}_draft_path` 指定每个位置的实际路径。M2 样例选择同一台昇腾 910B3 上的两张卡。将 `launcher_env.TARGET_TP_GPUS` 中的示例编号 `0,1` 替换为分配的物理卡号。选用 node4 时，Target 沿用 `N4_HOST`、`N4_REPO`、`N4_PY` 和现有 SSH 中转配置，draft 可以全部放在其他节点。独立部署可在 `launcher_env` 指定 `GPU_HOST`、`GPU_REPO`、`GPU_PY` 和 `TARGET_ON_N2`。如 node4 单独挂载模型，可用 `n4_target_path` 或 `--n4-target-model` 覆盖路径。

双卡 Target 复用 SpecEdge 的 Qwen3 投影切分，FastSD 原有 worker 负责执行 varlen attention、调度和 KV 管理。`serve.sh` 将物理编号映射为 `npu:0`、`npu:1`。主卡执行 Embedding 和 LM Head，每层通过设备间拷贝归并注意力和 MLP 分片的输出。KV 预算按两张卡合计，异步预取走 H1。代码会在启动时检查 peer copy 和事件依赖，并在 speculative worker 就绪前逐卡检查 fused attention 和 KV 传输。该路径尚未在 910B3 上实跑。

```bash
bash scripts/zjh_ab/runall_five.sh --plan --suite final --dataset mgsm \
  --target-backend npu --target-model /models/Qwen3-32B --draft-model /models/Qwen3-1.7B \
  --target-tp-size 2 --target-tp-gpus 0,1
```

### CUDA 双卡 Target

```bash
TARGET_BACKEND=cuda TARGET_TP_SIZE=2 TARGET_TP_GPUS=2,3 \
  bash scripts/zjh_ab/runall_five.sh --plan --suite final --dataset mgsm \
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
| M2 | Qwen3-32B | Qwen3-1.7B | MGSM |
| M3 | Llama-2-7B | TinyLlama-1.1B | MT-Bench 第一轮 |
| M4 | DeepSeek-Coder-6.7B | DeepSeek-Coder-1.3B | HumanEval |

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

`no_robin` 使用 FastSD planner 的 FIFO 选择，保留 pipeline、proactive drafting、KV 策略和批处理。`lru` 使用 LRU eviction 和按需恢复。`lru_prefetch` 保留 H1 预取，与 Full FastSD 的对比可以观察 victim policy 的差异。`no_offload` 将 KV residency budget 设为 0。标准 SD 使用 `sd-cpu`。每轮独立启动和预热，工作负载、请求预算和测量边界由同一配置产生。

## HumanEval 四方法固定时刻采样

`four_methods` 按顺序运行 `ar`、`standard_sd`、`specedge`、`fastsd`，每个方法一次。每个 draft 按原顺序读取完整的 HumanEval JSONL，四轮共用同一份全局到达计划，保存在 `four_methods/workload-replicate/<id>/all/humaneval.jsonl`。请求 ID 由节点、draft 和样本序号组成。每轮的计划请求数为样本数乘以 draft 数，128 个 drafts 和 164 条样本对应 20,992 个请求。

```bash
bash scripts/zjh_ab/runall_final_experiments.sh four_methods \
  --config /path/to/fastsd-final.json --output runtime/humaneval-window \
  --workload M4 --duration-s 1500 --snapshot-lookback-s 30 \
  --warmup-s 60 --max-round-s 1800
```

在 `workloads.M4.launcher_env` 或运行环境中设置实际节点、设备和 910B3 的 `TARGET_BACKEND=npu`。各 worker 就绪后以共同 gate 为 `t0`。每轮在 `t0+duration_s` 采样一次，取该时刻之前 `snapshot_lookback_s` 秒内边缘收到或提交的输出 token。吞吐以该区间内的 token 数除以区间秒数，包含尚未结束的请求。TTFT 在每个请求首次产生输出时观测，从计划到达时刻起算。TPOT 以相邻两次输出的时间差除以当前批新增 token 数，并按 token 数加权统计。首批输出进入吞吐和 TTFT 统计，后续每批输出还提供 TPOT 样本。`output_gap_p95_ms` 表示未除以 token 数的批间等待。E2E 使用 `t0+warmup_s <= completion < t0+duration_s` 内的成功请求。

采样点一到即进入收尾，停止 edge 和 target，收集已落盘的数据。四方法的 `grace_s` 固定为 `0`，收尾时仍未完成的在途请求记为 `cancelled`。单轮上限从 launcher 开始计时，预留 60 秒给停止和收集。如果提前触及上限，`snapshot_reached=false`，快照吞吐、goodput 和 token 时延留空。到达采样点但没有输出时，吞吐和 goodput 为 `0`，缺少样本的时延留空。每个 worker 增量保存 `tokens-*.csv`，收集时合并为 `csv/token_events.csv`。逐请求状态保存在 `csv/requests.csv`。每轮生成 `window_summary.json` 和 `window_summary.csv`，四行趋势写入 `four_methods/window_trend.csv`。

四方法快照的 `throughput_tok_s`、`goodput_s` 和 `goodput_tok_s` 均为 `n_snapshot_tokens / snapshot_lookback_s`，单位是 token/s。AR 在 edge 收到每个输出 token 时记录。推测解码记录验证通过并提交的 draft token，以及 target 采样后提交的 token，输出边界由 EOS 和生成长度决定。请求在快照时仍在途或随后被取消，已提交的输出照常计入。`n_ok` 等请求计数用于 E2E 样本核对。

`io_stall_s` 从发压 gate `t0` 累计到实际截断时刻，含发压预热。它取 target 侧 KV 搬运的同步提交、等待，以及主计算流受 KV 依赖阻塞的时间区间并集。同一时段只算一次，在途请求产生的等待也计入。`csv/io_stall_events.csv` 保留每段等待的起止时间和与测量区间的交集。trace 缺失或不完整时，`io_stall_s` 留空。

`gpu_energy_j` 和 `gpu_avg_power_w` 对 token 快照的同一回看区间积分，取 target 参与运行的全部加速卡。在 910B3 上读 `npu-smi` 功耗，原始读数写入 `csv/gpu_samples.csv`。`throughput_tok_per_j` 和 `goodput_tok_per_j` 分别用各自计入的 token 数除以这段能耗。四方法当前用同一批已提交的输出 token，两个值相等。任一参与卡的功耗样本覆盖不足时，功耗汇总与 token/J 留空。两列 token/J、平均功耗、能耗和 I/O 阻塞时间都进入四方法趋势表。

`--arrival` 控制四轮共用的全局到达速率。固定时刻采样结束后，尚未到达或开始的计划请求在报告中记为 `missing`。报告保留 `last_scheduled_arrival_s` 供核对。

## MindIE 对照组（910B / 910B3）

在 910B3 上部署对应 checkpoint 的 MindIE Service，使用支持 TGI `/generate_stream` 和最终 `details.generated_tokens` 的版本。服务端的卡号、并行方式、最大批量、KV 配置以及 `maxIterTimes` 由 MindIE 配置控制。`maxIterTimes` 至少设为本轮的 `max_tokens`，上下文上限需覆盖最长 prompt 加生成预算。对比时使用同一型号与数量的 NPU、checkpoint、精度、样本、到达率和输出预算。示例配置中的 CUDA M2 轮次应与 910B3 上的同硬件轮次分别解读。[昇腾 MindIE TGI 流式接口文档](https://www.hiascend.com/doc_center/source/en/mindie/300/LLMframe/llmdev/mindie_service0069.html)

在 campaign 配置的 `workloads.M2` 下添加 `mindie` 配置。以下使用 node4 的 SSH 转发和 `40003` 服务端口，卡号与 `deployment` 里的版本、批量、模型路径应填写实际部署值。服务在所有活跃 Edge 节点都有可达地址时，可以设 `mindie.url` 直连。

```json
"mindie": {
  "port": 40003,
  "launcher_env": {
    "TARGET_TP_SIZE": 2,
    "TARGET_TP_GPUS": "0,1"
  },
  "deployment": {
    "version": "<installed MindIE version>",
    "modelWeightPath": "/home/zhangh/models/Qwen3-32B",
    "worldSize": 2,
    "maxBatchSize": 32
  }
}
```

```bash
bash scripts/zjh_ab/runall_final_experiments.sh mindie \
  --config "$config" --output "$output" --workload M2 --plan
bash scripts/zjh_ab/runall_final_experiments.sh mindie \
  --config "$config" --output "$output" --workload M2
```

`mindie` 阶段使用 `base_rate_rps`。配置了 MindIE 的工作负载在 `goodput` 阶段也会加入该对照组，统一使用已锁定的 FastSD 256-draft SLO 阈值。底层入口为 `runall_five.sh --suite final --method mindie`，支持 `--mindie-url`、`--port-base` 和共享的负载、采样参数。`draft_split` 对应各 Edge 节点的并发 HTTP 客户端数。MindIE worker 使用同一批样本与 Poisson 到达时间，经同一个预热门后开始写逐请求 CSV。TTFT 取客户端收到的首个输出事件，TPOT 用服务端返回的生成 token 数计算。NPU 功耗、利用率与内存由现有采样器采集，服务内部 H2D/D2H、KV 和调度指标留空。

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
