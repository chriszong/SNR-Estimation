# SNR Estimation 工作总结

## 本次完成内容

本次完成了音频 SNR 估计工程的第一版可运行框架，重点从“单算法原型”扩展为“多候选算法统一 benchmark 平台”，用于后续在目标音频数据集上逐个算法独立评测。

已完成的核心工作如下：

- 搭建 Python 工程骨架，补齐包结构、CLI 入口、README 和测试目录。
- 实现基础音频处理能力，包括音频加载、单声道归一、线性重采样、分帧、能量计算、谱平坦度等通用特征提取。
- 实现单算法 SNR 基线能力：
  - `HybridSNREstimator`
  - `WADA-SNR`
  - 基于分帧能量和噪声底估计的轻量 no-reference SNR 估计
  - SNR 到 `reject / review / needs_enhancement / clean` 的分档路由
- 实现统一评估指标：
  - `Spearman ρ`
  - `Bin Accuracy`
  - `Threshold F1`
  - `Clean Recall`
  - `Noise FAR`
  - `SNR Distribution`
- 实现多算法注册与统一调度框架，支持候选算法逐个作用于同一数据集，并分别输出预测和评估结果。
- 实现 benchmark 执行链路：
  - 读取 manifest 数据集
  - 按算法独立执行
  - 输出逐算法预测文件
  - 输出汇总 `summary.csv` / `summary.json`
  - 输出全量合并预测结果
- 完成 12 个候选算法的统一接入定义，并区分当前实现状态：
  - 已可直接运行的经典算法：`wada_snr`、`energy_based_snr`、`noisex92_snr`、`py_noise_level`、`adaptive_snr_estimator`
  - 已接入 proxy 版本：`nist_stnr`、`itu_p501`
  - 已支持参考型接口：`sdr_isr_sar`
  - 已预留外部 runner 接口：`dnsmos_bak`、`deep_snr`、`wav2vec_snr`、`dnsmos_p835`
- 完成单元测试和集成测试，当前测试链路已通过，可验证单算法估计、指标统计和多算法 benchmark 输出正确性。

## 当前产出

当前工程已经具备以下可直接使用的能力：

- 对单条音频执行 SNR 估计并输出路由结果
- 对目录或 manifest 执行批量 SNR 估计
- 对带标签数据执行评估
- 对同一数据集执行多算法独立 benchmark
- 输出每个算法单独的预测明细和评估指标
- 为后续接入深度模型算法预留统一外部接口

## 当前限制

- `NIST STNR` 和 `ITU-T P.501` 目前不是官方实现，而是用于框架对比的 proxy 版本。
- `DNSMOS (BAK)`、`DeepSNR / DNN-SNR`、`Wav2Vec-SNR`、`DNSMOS P.835` 目前只完成了外部 runner 接口，尚未接入真实模型推理脚本。
- `SDR / ISR / SAR` 属于参考型算法，需要 `clean_reference_path` 才能参与评测。
- 当前自测主要基于合成语音和小规模样本，尚未对真实目标数据集完成首轮全量 benchmark。

## 下一步计划

- 对接真实目标数据集 manifest，开始跑第一轮多算法 benchmark。
- 补充 DNSMOS / DeepSNR / Wav2Vec-SNR 的实际 runner 或模型推理脚本。
- 对 benchmark 输出结果进行横向对比，筛选适合业务场景的主算法和备选算法。
- 基于真实数据结果调整分档阈值与路由策略。
- 增加更细粒度的稳定性评估、重复样本分析和异常样本排查能力。
- 视实验结果决定是否引入两级策略：
  - 一级轻量算法做全量初筛
  - 二级深度模型做边界样本精筛
