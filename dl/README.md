# LR-TBSN：低秩引导的自监督心超去噪网络

## 文件
- `data.py`：留一法低秩先验 `loo_prior`、邻帧窗口 `build_samples`、CAMUS/DICOM 读取、散斑帧间相关检查
- `model.py`：残差 U-Net（约 1.9M 参数），输出 = 低秩先验 L_t + 网络修正量，初始化时完全等于低秩结果
- `train.py`：训练（自监督：目标是带噪的第 t 帧；`--supervised`：仿真上用无散斑参考图作上界）
- `infer.py`：整段 cine 去噪
- `evaluate.py`：和低秩基线对比，指标全部复用 `lowrank.py` / `run_camus.py` / `run_dicom.py`，输出 `metrics.csv`、`summary.csv`、示例图、trade-off 图
- `check_speckle_corr.py`：散斑细尺度分量的帧间相关，用来选 `--offsets`

依赖：在原 requirements 之外加 `torch`（GPU 版按 https://pytorch.org 选择对应 CUDA 的安装命令）。所有命令在 仓库根目录 下运行，需要同目录下有 `speckle_sim.py`。下面的数据路径请换成你自己的位置。

## 主方案：仿真训练、真实数据测试（一条命令）
```bash
python dl/run_sim2real.py --camus <CAMUS>/database_nifti --dicom "<recording>.dcm" --selfsup
```
在校准仿真（speckle_sim.py，0.3 mm 像素）上有监督训练（含扇区掩膜、gamma、增益、轻微模糊增强），
然后在仿真测试视频、CAMUS fold 0 测试病人（原分辨率）和 DICOM 上评估。真实数据推理前重采样到 0.3 mm，
去噪后再采样回原网格，扇区外保持原样。`--dicom` 可以给多个文件。结果在 `results/sim2real/`。

## 分步运行
```bash
# 0. 散斑帧间相关 -> 选邻帧间隔（相关 < 0.2 的最小间隔）
python dl/check_speckle_corr.py --camus <CAMUS>/database_nifti --dicom "<recording>.dcm"

# 1. 新仿真（speckle_sim.py）：自监督 + 有监督上界，然后评估
python dl/train.py --data synthetic --sim speckle_sim:simulate --phantom speckle_sim:phantom --out runs/syn_ss
python dl/train.py --data synthetic --sim speckle_sim:simulate --phantom speckle_sim:phantom --supervised --out runs/syn_sup
python dl/evaluate.py --data synthetic --sim speckle_sim:simulate --models runs/syn_ss/model.pt runs/syn_sup/model.pt --names self-sup supervised --out results/dl_synthetic

# 2. CAMUS：按病人 5 折（fold 0 = 第 0,5,10,... 个病人做测试）
python dl/train.py --data camus --root <CAMUS>/database_nifti --fold 0 --out runs/camus_f0
python dl/evaluate.py --data camus --root <CAMUS>/database_nifti --fold 0 --models runs/camus_f0/model.pt --names LR-TBSN --out results/dl_camus_f0

# 3. DICOM：CAMUS 模型直接测 + 在同一体数据的其他长轴切面上微调（中间切面不参与训练）
python dl/train.py --data dicom --root "<recording>.dcm" --init runs/camus_f0/model.pt --steps 2000 --out runs/dicom_ft
python dl/evaluate.py --data dicom --root "<recording>.dcm" --models runs/camus_f0/model.pt runs/dicom_ft/model.pt --names CAMUS-model fine-tuned --out results/dl_dicom
```

## 常用参数
- `--k 5`：低秩先验的秩
- `--offsets -3,-2,2,3`：输入的邻帧（不含 t；散斑帧间相关低时可用 `-2,-1,1,2`）
- `--domain linear`（默认）：直接在显示图像上处理。CAMUS/DICOM 和新仿真的输出都已经是对数压缩后的灰度，散斑在这里近似加性
- `--loss l2`（默认）：Noise2Noise 在 E[noisy] = clean 时估计的是均值，新仿真满足这一点
- 消融：`--no_prior`（去掉低秩通道）、`--direct`（去掉残差连接）、改 `--offsets`、`--domain log`
- 仿真参数：`--sim_kw '{"temporal_rho": 0.5}'`、`--phantom_kw '{"H": 128, "W": 128}'`
- 默认 6000 步、batch 16、128×128 块。GPU 上预计几十分钟（未实测，CPU 上 1500 步 batch 8 约 9 分钟）
