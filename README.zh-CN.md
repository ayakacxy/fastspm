<div align="center">

# FastSPM

SPM 26.10.01 体积 fMRI 分析流程的高性能独立 Python 实现。

[![License: GPL-3.0-or-later](https://img.shields.io/badge/License-GPL--3.0--or--later-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![加速比: 18x–93x vs. SPM](https://img.shields.io/badge/%E5%8A%A0%E9%80%9F%E6%AF%94-18%C3%97%E2%80%9393%C3%97%20vs.%20SPM-dc6236.svg)](docs/benchmarks.zh-CN.md)
[![数值精度: IEEE-754 FP64](https://img.shields.io/badge/%E6%95%B0%E5%80%BC%E7%B2%BE%E5%BA%A6-IEEE--754%20FP64-0099ad.svg)](docs/benchmarks.zh-CN.md)

[English](README.md) · [简体中文](README.zh-CN.md) · [基准报告](docs/benchmarks.zh-CN.md) · [功能路线图](docs/roadmap.zh-CN.md) · [归属声明](NOTICE.md)

</div>

**FastSPM**（`fast-spm-fmri`）在 Python 中完整实现 [SPM 26.10.01](https://github.com/spm/spm/releases/tag/26.10.01) 的体积 fMRI 分析流程，**无需安装 MATLAB、Octave 或 SciPy**。运行时仅依赖 `numpy`、`numba` 和 `nibabel`，并已内置无损压缩的 SPM 六组织概率模板 `TPM.nii.gz`，安装后即可直接运行。

无论是单被试快速验证，还是多 Run 的 BIDS 队列批处理，FastSPM 均可在与 SPM 高度一致的数值精度下获得 **18× 至 93×** 的端到端加速。

```mermaid
flowchart LR
    Raw["原始 BIDS / NIfTI"] --> SDC["FieldMap 畸变校正"]
    Raw --> Pre["六步空间预处理\n切片校正 · 头动对齐 · 配准\n统一分割 · 标准化 · 平滑"]
    SDC --> Pre
    Pre --> QC["离线质控报告\n头动 · FD · DVARS · tSNR\n配准叠加视图"]
    Pre --> Den["去噪与滤波\nFriston-24 · aCompCor\nDCT · 带通"]
    Pre --> GLM["一级任务 GLM\nHRF · AR(1) ReML"]
    Den --> Rest["静息态指标与连接\n连接矩阵 · 种子点连接\nALFF · fALFF · ReHo · DC"]
    GLM --> Stats["群体二级统计\nt 检验 · FDR · 置换 FWE\n团块峰值表"]
    Rest --> Stats
```

## 性能与数值一致性

以下结果在 Apple Silicon（10 线程、预热 JIT、严格 IEEE-754 双精度）上直接对照官方 **SPM 26.10.01**（`MATLAB Runtime R2026a`）测得，端到端流程计时包含完整 NIfTI 读写。六步空间预处理峰值内存（RSS）为 **1.84 GiB**。

![FastSPM 相对 SPM 26.10.01 的性能与数值一致性](docs/assets/benchmark_overview.png)

| 流程 / 模块 | 数据与范围 | SPM 26.10.01 | FastSPM | 加速比 | 数值一致性 |
| --- | --- | ---: | ---: | ---: | --- |
| **六步空间预处理** | UCLA `ds000030`（10 人均值，152 帧 + 1 mm T1） | 178.51 s | **9.88 s** | **18.1×** | GM/WM Dice `0.9993 / 0.9994`，BOLD 中位 `r = 0.9973`，相对 RMSE `0.27%` |
| **一级 GLM（AR(1) ReML）** | OpenNeuro `ds000102` Flanker（146 帧，225k 体素） | 18.18 s | **0.80 s** | **22.8×** | `spmT_0001 r = 0.9997`，中位 `\|ΔT\| = 0.016`，`ResMS r = 0.9994` |
| **FieldMap 畸变校正** | OpenNeuro `ds000117`（5 帧全流程 / 208 帧重采样） | 21.87 s | **0.24 s** / **0.27 s** | **92.7×** | 校正后 EPI `r = 0.9941`（SPM 掩码）/ `0.9906`（自动）；B0 中位差 `0.25 Hz` |
| **自动化离线 QC** | UCLA `ds000030` 单被试（152 帧 + EPI-T1 / MNI 叠加图） | — | **0.69 s** | — | 对齐 Power FD 与 SPM `rp_*.txt` 规范 |
| **去噪与带通滤波** | 原生 `rbold` / MNI `swrbold`（Friston-24 + aCompCor + DCT + FFT） | — | **0.53 s** / **2.71 s** | — | 正交 QR 投影与 `spm_dctmtx` |
| **功能连接（FC）** | AAL3 166×166 + PCC 种子 / `iy_t1.nii` 原生图谱配准 | — | **1.06 s** / **0.09 s** | — | Pearson `r` 最大误差 `3.47e-16`（对比 `np.corrcoef`） |
| **静息态局部指标** | MNI `swrbold`（254k 体素，27 邻域 ReHo） | — | **0.86 s** | — | Kendall's W 误差 `1.03e-10`（对比精确秩和公式） |
| **群体二级统计** | UCLA 10 人 DMN（255k 体素，FDR + 500 次置换 FWE） | — | **1.22 s** | — | Student-t SF `1.90e-13`，`t→Z` `7.36e-09` |

逐被试完整指标与测试口径见[基准报告](docs/benchmarks.zh-CN.md)。

## 核心功能一览

### 1. 六步空间预处理与统一分割

完整涵盖切片时序校正（`rfft`/`irfft`）、两轮刚体头动估计与四阶 B 样条重采样、NMI T1-EPI 跨模态配准、六组织统一分割（FMG/CG 求解与四面体形变场求逆）、MNI 标准化及高斯平滑。同一被试的多个 BOLD Run 可共享一次 T1 配准与分割。

![六步空间预处理与统一分割效果](docs/assets/preprocessing_pipeline.png)

```bash
fastspm preprocess T1w.nii.gz bold.nii.gz out_sub01 --metadata bold.json --drop-first 5
```

### 2. FieldMap 磁敏感畸变校正

支持西门子双回波 `phasediff` + `magnitude` 或预计算 VDM，内置三维边可靠性相位解缠、自动脑掩码提取、幅度加权平滑、VDM 转换，以及带 Jacobian 强度调制的四阶 B 样条畸变校正。

![FieldMap 磁敏感畸变校正效果](docs/assets/fieldmap_sdc.png)

```bash
fastspm fieldmap bold.nii.gz sdc_out \
  --phasediff phasediff.nii.gz --magnitude magnitude1.nii.gz \
  --delta-te 0.00246 --total-readout-time 0.03213 --pe-dir j-
```

### 3. 自动化离线质控报告

无需额外绘图库即可生成单页离线 HTML/SVG 报告，包含 SPM 风格平动/转动曲线、Power FD、DVARS、体素级 tSNR，以及 **EPI-to-T1** 与 **BOLD-to-MNI** 配准轮廓叠加视图。

![自动化离线 QC 报告预览](docs/assets/qc_report_preview.png)

```bash
fastspm qc out_sub01
```

### 4. 任务态一级 GLM（AR(1) ReML）

根据 BIDS `events.tsv` 构建 SPM 经典双伽马 HRF 设计矩阵（支持时间与色散导数），按严格 `K * W * Y` 顺序执行 DCT 高通与分 Run AR(1) ReML 预白化，输出单/多 Run 的 `beta`、`ResMS`、`con` 与 `spmT/spmF` 统计图。

![OpenNeuro ds000102 Flanker 任务一级 GLM](docs/assets/first_level_glm.png)

```bash
fastspm glm out_sub01/swrbold.nii events.tsv glm_out --motion out_sub01/rp_bold.txt
```

### 5. 静息态连接、局部指标与群体二级统计

支持 Friston-24 / aCompCor 协变量去噪与带通滤波、ROI-to-ROI 连接矩阵及离线热图、Seed-to-Voxel 全脑图、基于 `iy_t1.nii` 的个体原生空间图谱非线性配准、ALFF/fALFF、可分离并行 27 邻域 ReHo 与分块 BLAS 度中心性（DC）。群体统计覆盖单样本 / 双样本 / 配对 t 检验、协变量回归、BH-FDR、Bonferroni FWE、符号翻转置换 FWE，以及带 MNI 图谱自动脑区标注的 3D 团块峰值表。

![静息态功能连接、局部指标与群体 DMN 统计](docs/assets/resting_connectivity_group.png)

```bash
fastspm fc out_sub01/dswrbold.nii fc_out --atlas AAL3v1.nii --seed 0 -52 26 --radius 6
fastspm resting out_sub01/dswrbold.nii resting_out --tr 2.0 --dc
fastspm stats group_dmn --design one-sample --maps sub*/fc/seed_fc_z.nii \
  --atlas AAL3v1.nii --permutations 500
```

## 安装与本地测试

要求 Python 3.11 或以上版本：

```bash
git clone https://github.com/ayakacxy/fastspm.git
cd fastspm
python -m pip install -e '.[test]'
python -m pytest -q
```

- **内置模板**：安装包已内含无损压缩的 SPM 26.10.01 六组织模板 `TPM.nii.gz`（29 MB），省略 `--tpm` 时自动加载；也可通过 `--tpm` 参数或 `FAST_SPM_TPM` 环境变量替换为自定义模板。
- **轻量依赖**：运行时仅需 `numpy`、`numba`、`nibabel`。使用功能连接或团块自动注释时，可通过 `--atlas` 指定任意 MNI 整数标签图谱（如 AAL3 或 Neuromorphometrics）。
- **本地验证**：全部单元与回归测试基于合成数据，可在本地直接通过 `python -m pytest -q` 完成验证，无需外部数据集或云端构建。

## 命令行参考

安装后提供主命令 `fastspm`（并保留兼容别名 `fast-spm-fmri`），共包含 **12 个子命令**：

| 子命令 | 功能说明 | 示例 |
| --- | --- | --- |
| `preprocess` | 单 Run 六步空间预处理（支持 `--drop-first` / `--drop-last`） | `fastspm preprocess T1w.nii.gz bold.nii.gz out_sub01 --metadata bold.json --drop-first 5` |
| `preprocess-runs` | 多 Run 联合预处理（共享 T1 分割，支持 `--drop-first` / `--drop-last`） | `fastspm preprocess-runs T1w.nii.gz out_sub01 --bold r1.nii.gz r2.nii.gz` |
| `bids` | BIDS 批量并发、断点续跑、`--dry-run`、清理与首尾帧裁剪 | `fastspm bids bids_root derivatives/fastspm --workers 2 --tasks rest --drop-first 5` |
| `segment` | 独立六组织统一分割 | `fastspm segment T1w.nii.gz seg_out` |
| `normalise` | 应用 `y_*.nii` 形变场并可选高斯平滑 | `fastspm normalise rbold.nii seg_out/y_t1.nii swrbold.nii --fwhm 8 8 8` |
| `fieldmap` | 双回波场图或预计算 VDM 畸变校正（支持 `--drop-first` / `--drop-last`） | `fastspm fieldmap bold.nii.gz sdc_out --vdm vdm.nii` |
| `qc` | 头动、DVARS、tSNR 与离线 HTML/SVG 报告 | `fastspm qc out_sub01` |
| `denoise` | 头动/aCompCor 回归、DCT 高通与 FFT 带通 | `fastspm denoise out_sub01 --bandpass 0.01 0.08 --acompcor 5` |
| `glm` | 单/多 Run AR(1) ReML 一级 GLM（支持 `--dropped-first` / `--onset-shift`） | `fastspm glm out_sub01/swrbold.nii events.tsv glm_out --motion out_sub01/rp_bold.txt` |
| `fc` | ROI-to-ROI 连接、Seed-to-Voxel 与 `iy_t1.nii` 配准 | `fastspm fc dbold.nii fc_out --atlas AAL3.nii --seed 0 -52 26` |
| `resting` | ALFF、fALFF、7/19/27 邻域 ReHo 与可选 DC | `fastspm resting unbp.nii resting_out --tr 2.0 --dc` |
| `stats` | 群体 t 检验、FDR/FWE、置换校正与峰值表 | `fastspm stats group_out --design one-sample --maps sub*/z.nii --permutations 500` |

使用 `fastspm <子命令> --help` 查看完整选项，或使用 `fastspm --version` 查看当前版本。

## Python 接口

```python
from fast_spm_fmri.bids import run_bids
from fast_spm_fmri.connectivity import run_fc
from fast_spm_fmri.denoise import denoise_run
from fast_spm_fmri.fieldmap import run_fieldmap
from fast_spm_fmri.glm import run_glm, run_glm_multisession
from fast_spm_fmri.pipeline import preprocess, preprocess_runs
from fast_spm_fmri.qc import run_qc
from fast_spm_fmri.resting import run_resting
from fast_spm_fmri.stats import run_group_stats
from fast_spm_fmri.templates import default_tpm_path
```

## 可选原生加速（Apple Silicon）

FastSPM 在 Linux、Windows 与 macOS 上均可直接使用跨平台 NumPy/Numba 内核运行。在安装了 Clang 与 OpenMP（`brew install libomp` 或 `conda install llvm-openmp`）的 Apple Silicon（`arm64`）设备上，可一键编译可选的 C/NEON/Accelerate 加速库：

```bash
python tools/build_native.py
```

脚本会自动探测 `libomp`，将 `_realign_fit.dylib`、`_segment.dylib`、`_spatial.dylib` 编译安装至 `src/fast_spm_fmri/kernels/`（若 `./spm` 下存在 SPM 26.10.01 源码，同时编译 `_segment_fmg.dylib`）。可用 `--dry-run` 预览编译命令；运行期可通过 `FAST_SPM_REALIGN_LIB=""`、`FAST_SPM_SEGMENT=off` 或 `FAST_SPM_SPATIAL=0` 切换回纯 Numba 路径。

## 代码架构

项目采用计算内核与业务逻辑分离的高内聚低耦合设计：全部 Numba `@njit` 内核与可选 C 原生接口集中存放于 `src/fast_spm_fmri/kernels/`，各功能模块仅保留清晰的业务编排、I/O 与统计逻辑。

| 目录 / 文件 | 职责 |
| --- | --- |
| `src/fast_spm_fmri/kernels/` | 全部 Numba `@njit` 计算内核（`realign`、`coregister`、`spatial`、`resting`、`bspline`、`histogram`、`array_ops`、`segmentation/`）及可选原生 C 源码 |
| `src/fast_spm_fmri/templates/` | 内置 SPM 26.10.01 `TPM.nii.gz` 与默认模板解析 |
| `src/fast_spm_fmri/io/` | NIfTI 读写、数据类型/缩放保持与仿射几何 |
| `src/fast_spm_fmri/preprocessing/` | 切片时序、头动对齐、配准、统一分割、标准化与平滑 |
| `src/fast_spm_fmri/pipeline.py` / `bids.py` | 单 Run、多 Run 共享 T1 及 BIDS 批量编排 |
| `src/fast_spm_fmri/fieldmap/` | 双回波场图解缠、VDM 转换与 B 样条畸变校正 |
| `src/fast_spm_fmri/qc/` | 头动指标、Power FD、DVARS、tSNR 与离线 HTML/SVG 报告 |
| `src/fast_spm_fmri/denoise/` | 协变量提取、SPM DCT 高通、回归与 FFT 带通滤波 |
| `src/fast_spm_fmri/glm/` | HRF 基函数、BIDS `events.tsv`、单/多 Run AR(1) ReML 一级 GLM |
| `src/fast_spm_fmri/connectivity/` | ROI-to-ROI 连接矩阵、Seed-to-Voxel 与 `iy_t1.nii` 图谱配准 |
| `src/fast_spm_fmri/resting/` | ALFF、fALFF、ReHo 与分块 BLAS 度中心性 |
| `src/fast_spm_fmri/stats/` | 群体 t 检验、FDR/FWE、置换校正与团块峰值表 |
| `tools/` | `build_native.py` 与文档可视化生成脚本（`tools/visualization/generate_docs_figures.py`） |
| `docs/` | 中英文基准报告、路线图及文档可视化图谱 |

## 引用与许可

如在研究中使用 FastSPM，请引用本项目（[CITATION.cff](CITATION.cff)）及上游 [SPM 26.10.01](https://github.com/spm/spm/tree/26.10.01)：

```bibtex
@software{fastspm_2026,
  title   = {FastSPM: Fast Standalone Python Implementation of SPM 26.10.01 Volumetric fMRI Analysis},
  author  = {ayakacxy},
  version = {0.1.0},
  year    = {2026},
  url     = {https://github.com/ayakacxy/fastspm},
  license = {GPL-3.0-or-later}
}
```

本项目采用 [GPL-3.0-or-later](LICENSE) 许可证；上游算法、内置模板及公开验证数据的归属声明见 [NOTICE.md](NOTICE.md)。
