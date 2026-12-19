# 功能路线图

本文概述 **FastSPM**（`fast-spm-fmri`）已交付的核心能力与后续扩展方向。

## 已完成能力

| 模块 | 主要功能 | 验证摘要 |
| --- | --- | --- |
| **六步空间预处理** | 切片时序校正、可选 `--drop-first` / `--drop-last` 首尾帧裁剪、两轮刚体头动估计与四阶重采样、NMI T1-EPI 配准、六组织统一分割（FMG/CG 与四面体形变场求逆）、MNI 标准化、高斯平滑 | UCLA `ds000030`（n = 10）对照 SPM 26.10.01：均值 9.88 s（**18.1×**），GM/WM Dice 0.9993 / 0.9994，BOLD 中位 `r = 0.9973` |
| **内置模板与 BIDS 批处理** | 内置无损 `TPM.nii.gz`、多 Run 共享 T1 配准与分割、BIDS 自动扫描（`sub-*/[ses-*/]`）、JSON 元数据继承、多进程并发、断点续跑、`--dry-run` 与中间文件清理 | 已通过 `ds000030` 目录及单元测试验证 |
| **自动化离线质控** | 六参数头动曲线、Power FD、Friston-24、DVARS、体素级 tSNR、EPI-T1 与 BOLD-MNI 轮廓叠加三视图、群体 `bids_qc_summary.tsv` | 已在单例静息态数据验证（单 Run `0.69 s`） |
| **磁敏感畸变校正** | 双回波 `phasediff`/`magnitude` 三维边可靠性相位解缠、自动脑掩码、加权平滑、VDM 转换、四阶 B 样条校正与 Jacobian 调制 | OpenNeuro `ds000117` 对照 SPM 26.10.01：**92.7×** 加速，校正后 EPI `r = 0.9941` |
| **去噪与时域滤波** | Friston-24 / 6P 头动回归、WM/CSF aCompCor、可选全局信号与 FD 异常帧剔除、SPM DCT 高通、并行 FFT 带通 | 通过正交信号恢复与基函数数值精度测试 |
| **功能连接与静息态指标** | ROI-to-ROI 连接矩阵与离线热图、Seed-to-Voxel、`iy_t1.nii` 原生空间图谱配准、ALFF/fALFF、可分离并行 27 邻域 ReHo、分块 BLAS 度中心性 | Pearson `r` 误差 `3.47e-16`；Kendall's W 误差 `1.03e-10`；254k 体素 ReHo `0.86 s` |
| **任务态一级 GLM** | 经典双伽马 HRF（含时间/色散导数）、BIDS `events.tsv`、单/多 Run 块对角设计矩阵、AR(1) ReML 预白化、T/F 对比 | OpenNeuro `ds000102` Flanker 对照 SPM 26.10.01：0.80 s（**22.8×**），`spmT r = 0.9997`，中位 `\|ΔT\| = 0.016` |
| **群体二级统计** | 单样本 / 双样本 / 配对 t 检验、`participants.tsv` 协变量、BH-FDR、Bonferroni FWE、符号翻转置换 FWE、带图谱标注的 3D 团块峰值表 | Student-t SF 精度 `1.90e-13`；10 人 DMN + 500 次置换 `1.22 s` |

## 后续扩展方向

- [ ] **原生桌面图形界面（Native GUI）**：提供轻量、开箱即用的原生桌面客户端（例如以 PySide6 / Qt 作为可选扩展，不引入臃肿的 Web/Electron 前端技术栈），支持 BIDS/NIfTI 拖拽导入、可视化流程配置、实时进度与日志、交互式三视图切片/质控/统计浏览，以及一键导出等价 CLI 命令与 JSON 配置。
- [ ] **头动-畸变联合估计（Realign & Unwarp）**：联合估计头动引起的静态场导数并执行统一重采样。
- [ ] **多通道分割与多回波 BOLD**：支持 `T1w + T2w / FLAIR` 多通道统一分割与多回波 EPI 最优加权合并。
- [ ] **任务态 GLM 扩展**：参数调制（Parametric Modulation）与心理生理交互分析（PPI / gPPI）。
- [ ] **群体模板与纵向配准**：DARTEL、Geodesic Shooting 与纵向配准流程。
- [ ] **Linux x86_64 原生加速**：在跨平台 NumPy/Numba 后端之外，补充面向 HPC 集群的 AVX2 / OpenMP 可选内核。
- [ ] **跨平台性能基线**：补充 Linux x86_64 与 Windows 上纯 NumPy/Numba 后端的实测耗时，与 Apple Silicon 原生加速结果并列发布。
- [ ] **静息态模块交叉验证**：在公开数据集上，将去噪、ALFF/fALFF、ReHo、度中心性与功能连接结果和 DPABI、CONN、nilearn 对照。
- [ ] **可公开复现的基准**：提供自动下载 OpenNeuro 原始数据并重新生成对照表的脚本，附带精简版 SPM 参考输出。
- [ ] **配准稳健性**：为 NMI 配准增加可选的多起点初始化，提升目标函数平坦时的收敛稳定性。
- [ ] **稳定的内核接口**：为 `fast_spm_fmri.kernels` 定义精简的公开 API，业务模块不再依赖内核私有符号。
- [ ] **可配置的线程后端**：将 Numba 线程层的选择改为显式可配置，不再在导入时设置。
