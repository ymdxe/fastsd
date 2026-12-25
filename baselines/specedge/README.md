# SpecEdge 实验路径

FastSD 在昇腾 910B 上使用自行复现的 [SpecEdge-Sched](../../src/specedge_scheduler.py)。
它在 FastSD 的执行后端实现动态 FIFO 组批，调用入口是
[engine.py](../../src/engine.py#L4837) 中的 `run_dynamic_fifo`。
这组实验比较服务端调度策略，结果应标为 `specedge_sched`。
详见[调度基线说明](../../docs/SPECEDGE_SCHEDULER_BASELINE.md)。

| 路径 | 是否需要官方源码 | 适用范围 |
| --- | --- | --- |
| SpecEdge-Sched | 否 | 910B 上的自研调度基线 |
| 官方原版 | 是 | 固定版本只支持 CUDA，缺少张量并行（TP）和 KV offload，无法直接用于本项目的 910B 实验 |
| adapted | 是 | 复用上游组件的独立适配实验，详见[适配说明](integration/README.md) |

运行 adapted 路径时，多个客户端进程可能使 grpcio 线程总数过高。
遇到线程创建失败时，检查各进程的线程数、系统任务数限制和客户端并发数。
这是适配路径的运行资源问题。判断原版是否适合 910B 时，应看设备和内存管理能力。

## 可选的上游对照

日常运行和 CI 无需下载上游源码。`integration/` 还包含 FastSD 使用的数据集、
采样和模型配置工具。仅在单独运行上游对照或 adapted 实验时，才需要在
`baselines/specedge/official/` 准备以下版本。该目录由 Git 忽略。

```bash
git clone https://github.com/kaist-ina/specedge.git baselines/specedge/official
git -C baselines/specedge/official checkout --detach 1edcaf02ffc41a7b57726450c5357ed216a3b9bc
python baselines/specedge/repro.py doctor
```

以下配置仅用于独立对照。使用上游源码前请查阅对应版本的 LICENSE。

## 论文对齐配置

`configs/` 包含三组主实验模型对，每组同时提供 SpecEdge 和 server-only tree speculative
decoding 配置：

| Target / Draft | SpecEdge | Server-only |
|---|---|---|
| Qwen3-14B / Qwen3-1.7B | `specedge_qwen3_14b_1.7b.yaml` | `server_only_qwen3_14b_1.7b.yaml` |
| Qwen3-14B / Qwen3-0.6B | `specedge_qwen3_14b_0.6b.yaml` | `server_only_qwen3_14b_0.6b.yaml` |
| Qwen3-32B / Qwen3-1.7B | `specedge_qwen3_32b_1.7b.yaml` | `server_only_qwen3_32b_1.7b.yaml` |

配置固定了论文明确给出的主实验条件：SpecBench、temperature 0.7、batch size 1、
tree budget 32、每个请求最多生成 256 个 token。`max_beam_len` 的默认值沿用官方示例为 4；
论文要求 server-only 通过穷举选择最优深度，而 SpecEdge 根据下式按实测延迟校准：

```text
server verification time ≈ edge drafting time + network RTT
```

可用 `recommend-depth` 计算初始候选值，然后在真实硬件上做邻近值 sweep。论文给出的
32B/1.7B 示例中，verification=94.2 ms、draft forward=11 ms 时，RTT 为 15/40/50 ms
对应深度约为 7/5/4。

配置中的 `server-node`、`edge-node` 和 SSH key 是占位值，部署前必须替换；官方
`client_host.sh` 还要求所有边缘节点上的仓库绝对路径完全相同。

## Linux GPU 正式运行

以下命令应在各 Linux 节点的同一绝对路径执行。官方项目声明 Python 3.14，并使用
`uv.lock` 固定依赖：

```bash
cd baselines/specedge/official
uv sync
```

按实际主机名、SSH key、GPU 编号修改 `official/` 之外的 YAML，并把
`server.cache_prefill` 设为 `false`；不要修改官方目录。

服务端：

```bash
python ../integration/server.py --config ../configs/specedge_qwen3_14b_1.7b.yaml --port 8000
```

边缘控制节点：

```bash
python ../integration/client_host.py --config ../configs/specedge_qwen3_14b_1.7b.yaml
```

server-only 对照：

```bash
cp ../configs/server_only_qwen3_14b_1.7b.yaml config/fastsd_server_only.yaml
./script/server_only.sh -f config/fastsd_server_only.yaml
```

收集服务端和边缘端 JSONL 到同一个实验目录后：

```bash
. .venv/bin/activate
python src/metric/specedge.py -d result/paper/specedge_qwen3_14b_1.7b --gpu A100-40
python src/metric/server_only.py -d result/paper/server_only_qwen3_14b_1.7b --gpu A100-40
```

32B target 对应 A100 80GB，指标命令的 GPU 参数改为 `A100-80`。
