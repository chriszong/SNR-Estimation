# SNR Estimation

面向语音数据清洗场景的无参考 SNR 估计基线工程。目标不是追求绝对物理精度，而是在离线大规模处理里做到：

- 快速：毫秒级单条推理，适合全量初筛
- 稳定：同类音频排序尽量一致，重复估计波动小
- 可路由：直接输出 `reject / review / needs_enhancement / clean`
- 可评估：内置 Spearman、分档准确率、阈值 F1 等指标

当前默认算法是一个轻量 `HybridSNREstimator`：

- `WADA-SNR`：无训练、速度快，对无静音片段也能工作
- `Frame Energy Floor`：基于分帧能量和谱平坦度估计噪声底，适合清洗路由
- `Hybrid Fusion`：按置信度融合两者，降低单一方法失效时的波动

同时工程现在支持“多算法独立 benchmark”模式：同一个数据集 manifest 上，逐个执行候选算法，并输出每个算法自己的预测明细和汇总指标。

## 当前已实现功能

- Python 工程骨架已搭建完成，支持安装、命令行执行和测试。
- 已实现基础音频处理能力：
  - 音频读取
  - 单声道转换
  - 线性重采样
  - 分帧
  - 能量与谱平坦度特征提取
- 已实现单条音频 SNR 估计能力：
  - `HybridSNREstimator`
  - `WADA-SNR`
  - 基于分帧能量和噪声底估计的轻量 no-reference SNR
- 已实现 SNR 分档与路由：
  - `reject`
  - `review`
  - `needs_enhancement`
  - `clean`
- 已实现评估指标：
  - `spearman_rho`
  - `bin_accuracy`
  - `threshold_f1`
  - `clean_recall`
  - `noise_far`
  - `snr_distribution`
- 已实现多算法 benchmark 框架：
  - 读取数据集 manifest
  - 按算法独立执行
  - 输出每个算法单独的预测文件
  - 输出汇总评估报表
- 已完成 12 个候选算法的统一注册和接入定义：
  - 已可直接运行：`wada_snr`、`energy_based_snr`、`noisex92_snr`、`py_noise_level`、`adaptive_snr_estimator`
  - proxy 实现：`nist_stnr`、`itu_p501`
  - 参考型接口：`sdr_isr_sar`
  - 外部 runner 接口：`dnsmos_bak`、`deep_snr`、`wav2vec_snr`、`dnsmos_p835`
- 已补充单元测试和集成测试，当前测试通过。

## 后续计划

- 接入真实目标数据集 manifest，跑首轮 12 算法对比实验。
- 补齐 `DNSMOS`、`DeepSNR`、`Wav2Vec-SNR` 的真实模型 runner。
- 对 benchmark 结果做横向分析，筛选主算法和备选算法。
- 根据真实数据结果校准分档阈值和路由策略。
- 增加重复样本稳定性分析、异常样本定位和边界样本复核能力。
- 视实验结果决定是否引入两级方案：
  - 一级轻量算法做全量初筛
  - 二级深度模型做边界样本精筛

## 安装

```bash
python3 -m pip install -e .
```

## 单条估计

```bash
snr-estimate estimate /path/to/audio.wav --json
```

输出示例：

```json
{
  "path": "/path/to/audio.wav",
  "sample_rate": 16000,
  "duration_sec": 3.21,
  "snr_db": 11.84,
  "route": "needs_enhancement",
  "confidence": 0.78,
  "debug": {
    "wada_snr_db": 8.46,
    "energy_snr_db": 14.27,
    "energy_dynamic_range_db": 17.89,
    "noise_floor_db": -36.52,
    "speech_level_db": -22.25
  }
}
```

## 批处理

目录批处理：

```bash
snr-estimate batch ./data --recursive --output ./snr_results.csv --workers 4
```

也支持 manifest：

- `.txt` / `.lst`：每行一个音频路径
- `.csv`：默认读取 `path` 列，可通过 `--path-column` 指定

## 评估

标签文件需要至少包含真实 SNR 和预测 SNR 两列：

```bash
snr-estimate evaluate ./labels.csv --true-column true_snr --pred-column pred_snr
```

输出指标包括：

- `spearman_rho`
- `bin_accuracy`
- `threshold_f1`
- `clean_recall`
- `noise_far`
- `snr_distribution`

## 多算法 Benchmark

先看当前 12 个候选算法的实现状态：

```bash
snr-estimate list-algorithms
```

然后准备一个 manifest CSV，最少包含：

```csv
path,true_snr,clean_reference_path
/abs/path/a.wav,3.2,
/abs/path/b.wav,12.4,
/abs/path/c.wav,18.0,/abs/path/c_clean.wav
```

- `path`：待评估音频
- `true_snr`：可选。提供后会计算 Spearman、Bin Accuracy 等效果指标
- `clean_reference_path`：可选。仅 `sdr_isr_sar` 这类参考型算法需要

运行全部候选算法：

```bash
snr-estimate benchmark ./manifest.csv --output-dir ./benchmark_out
```

只跑部分算法：

```bash
snr-estimate benchmark ./manifest.csv \
  --output-dir ./benchmark_out \
  --algorithms wada_snr,energy_based_snr,nist_stnr,itu_p501
```

如果你已经有外部模型 runner，可以通过 JSON 配置接入：

```json
{
  "dnsmos_bak": "python runners/dnsmos_bak.py --input \"{path}\"",
  "deep_snr": "python runners/deep_snr.py --input \"{path}\"",
  "wav2vec_snr": "python runners/wav2vec_snr.py --input \"{path}\"",
  "dnsmos_p835": "python runners/dnsmos_p835.py --input \"{path}\""
}
```

然后执行：

```bash
snr-estimate benchmark ./manifest.csv \
  --output-dir ./benchmark_out \
  --external-config ./external_commands.json
```

输出目录结构：

```text
benchmark_out/
  summary.csv
  summary.json
  all_predictions.csv
  predictions/
    wada_snr.csv
    energy_based_snr.csv
    ...
```

其中：

- `predictions/<algorithm>.csv`：该算法逐条样本的 `snr_db / route / confidence / rtf / debug_*`
- `summary.csv`：每个算法一行，包含效果指标和工程指标
- 外部依赖未配置的算法不会伪装为成功，而是会在 summary 中标成 `available=false`

## 默认路由规则

```text
SNR < 0 dB     -> reject
0-5 dB         -> review
5-20 dB        -> needs_enhancement
>= 20 dB       -> clean
```

可在代码中通过 `RoutingConfig` 覆盖。

## 工程结构

```text
src/snr_estimation/
  audio.py        音频读取与重采样
  features.py     分帧、能量、谱平坦度
  estimators.py   WADA + Energy + Hybrid 估计器
  routing.py      分档与路由
  metrics.py      评估指标
  cli.py          命令行入口
tests/
  test_estimator.py
  test_metrics.py
```

## 设计取舍

- 默认不引入重模型，保证 CPU 上可批处理。
- 默认目标采样率 16kHz，内部线性重采样，不依赖 `scipy`。
- 输出的 `snr_db` 用于排序和分档，不应当视为严格实验室物理真值。
- 当前 12 个候选算法里，经典 DSP 类算法已可直接运行；DNSMOS / DeepSNR / Wav2Vec-SNR 通过外部 runner 接入；`NIST STNR` 和 `ITU-T P.501` 目前是 proxy 实现，并不是官方标准库复现。

## 文档

- 工作总结见 [docs/work-summary.md](/Users/chriszone/workspacez/sourcecode/huasheng/SNR-Estimation/docs/work-summary.md)
