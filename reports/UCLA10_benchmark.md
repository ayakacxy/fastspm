# UCLA 10 人静息态 fMRI 预处理基准报告

本报告与 [docs/benchmarks.zh-CN.md](../docs/benchmarks.zh-CN.md) 保持同步，逐人指标见 [UCLA10_benchmark.csv](UCLA10_benchmark.csv)，可视化叠加见 [UCLA10_registration.png](UCLA10_registration.png)。

- **队列**：OpenNeuro `ds000030`（`S01` 至 `S10`，10 名静息态被试，152 帧 `64 × 64 × 34`，`TR = 2 s`）。
- **端到端耗时**：SPM 26.10.01 总计 **1,785.08 s**（均值 **178.51 s**），FastSPM 总计 **98.84 s**（均值 **9.88 s**），加速 **18.1×**，峰值 RSS **1,841.9 MiB**。
- **队列一致性（中位数）**：灰质/白质/脑脊液 Dice **0.9993 / 0.9994 / 0.9986**，正向形变场 P95 **0.166 mm**（非正 Jacobian 体素数均为 **0**），平滑后 BOLD 相对 RMSE **0.269%**，时间序列中位相关系数 **`r = 0.99734`**，160 份对应输出 NIfTI 元数据零差异。

![UCLA 10 人配准叠加与形变差图](UCLA10_registration.png)
