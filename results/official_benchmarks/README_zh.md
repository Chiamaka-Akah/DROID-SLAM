# DROID-SLAM 官方评测复现（2026-12-10）

用 DROID-SLAM 官方代码、官方权重和官方评测脚本，在 4 个数据集上共跑了 113 条序列。包里有：和论文的逐序列对照表、对比图、每条序列的误差随时间曲线和误差尖峰帧，以及全部原始输出。

## 1. 目录

```
README.md                  本说明
tables/
  comparison.md            与论文对照的总表（先看这个）
  comparison_tum.csv       TUM fr1 单目，逐序列 本次/论文
  comparison_euroc_stereo.csv  EuRoC 双目（官方评测的时间戳 bug 已修复，见第 6 节）
  euroc_stamp_fix.csv      EuRoC 11 条：修复前官方脚本输出 / 修复后（正式报告值）/ 论文
  comparison_tartan_mono.csv   TartanAir 单目 Hard（MH000-MH007），论文 Table 1
  tartan_score_tartan_{mono,stereo}.csv   TartanAir 16 条：ATE、段误差、竞赛分数
  per_sequence_all.csv     全部 113 条：ATE、GT 路径长度、ATE/路径长度、是否跟踪失败、耗时、峰值显存、尝试次数
  compare_tum.png, compare_euroc_stereo.png, compare_tartan_mono_hard.png   图：每个数据集一张，本次（实心点）vs 论文（空心圈）
  failures.png             图：113 条的 ATE/路径长度；正常的按数据集合成一行，超过 2 % 的每条单独一行
spikes/
  figures/<数据集>/<序列>.png   上：误差随时间（APE、局部漂移，灰色 = 无真值）；下：3 个尖峰帧 + 1 个参考帧
  errors/<数据集>/<序列>.csv    逐帧误差（traj_row, image, t, ape_m, drift_1s_m 或 drift_10rows_m, GT 速度, GT 角速度）
  spikes.csv               所有尖峰帧和参考帧的误差、图像特征、运动特征及其序列内百分位
  spike_hints.md           按数据集统计尖峰处的伴随特征（暗、模糊、少纹理、快平移、快旋转）
  recompute_check.csv      逐条核对：复算 ATE 是否等于报告值（EuRoC 另核对修复前官方脚本的输出也能复现）
runs/<数据集>/<序列>.*      每次运行的原始输出（见第 4 节）
runs/summary.csv, fail_table.csv, failures.md, runs.txt   运行汇总和失败统计
recon_einstein_1/          ETH3D einstein_1 的稠密 3D 重建（点云 ply、渲染图、轨迹图）
config/                    代码版本、环境、权重哈希、官方脚本参数
patches/                   对官方代码的唯一修改：test_euroc.py 时间戳修复（第 6 节）
scripts/                   下载、运行、汇总、出图用到的全部脚本
export_*.log               本次出表、出图的日志
```

## 2. 输入

| 数据集 | 模态 | 序列 | 来源 | GT |
|---|---|---|---|---|
| TUM-RGBD fr1 | 单目 RGB | 9 条：360, desk, desk2, floor, plant, room, rpy, teddy, xyz | TUM 官网 | 序列自带 groundtruth.txt |
| EuRoC | 双目 | 11 条：MH_01–MH_05, V1_01–V1_03, V2_01–V2_03 | ETH Research Collection（官方 ASL 数据） | DROID-SLAM 仓库 data/euroc_groundtruth/ |
| ETH3D-SLAM 训练集 | RGB-D | 55 条官方列表（tools/evaluate_eth3d.sh）+ 6 条暗光序列（脚本里注释掉的） | eth3d.net | 序列自带 groundtruth.txt |
| TartanAir 测试集 | 单目、双目 | 单目 ME000–ME007, MH000–MH007；双目 SE000–SE007, SH000–SH007 | DROID-SLAM README 给的测试集链接 + CMU 发布的 GT | mono_gt/, stereo_gt/ |

下载脚本：scripts/dl_main.sh（TUM、EuRoC、ETH3D）和 scripts/dl_tartan.sh（TartanAir）。图像缩放、去畸变、双目校正、抽帧全部由官方脚本完成，没有改动：

- TUM：取 rgb 的每隔一帧（rgb[::2]），轨迹每行对应其中一帧。
- EuRoC 双目：跟踪时隔帧，结束时官方 terminate() 补全所有帧的位姿；轨迹每行对应一帧有 cam1 配对的 cam0 图像（没有 cam1 的 cam0 帧被官方读图代码跳过，MH_04 和 V2_03 各有 1 帧）。
- ETH3D：每帧 RGB + 深度；轨迹每行对应 rgb/ 的一帧。
- TartanAir：单目每行对应 `<场景>/*.png`，双目每行对应 `image_left/*.png`。

## 3. 配置

- 代码：princeton-vl/DROID-SLAM，commit 见 config/droid_slam_commit.txt（2dfd39f）。SLAM 部分没有改；评测部分只修了 evaluation_scripts/test_euroc.py 的一个时间戳 bug（第 6 节，补丁 patches/test_euroc_stereo_stamp_fix.patch，git 状态见 config/droid_slam_git_status.txt）。
- 权重：官方 droid.pth（sha256 见 config/weights_sha256.txt）。
- 环境：conda 环境 droidslam，torch 2.7.0+cu126，CUDA 12.4，扩展只编译了 sm_86；完整版本见 config/environment.txt 和 config/pip_freeze_droidslam_env.txt。
- 硬件：一张 RTX 3090（24 GB），顺序运行，一次一条。
- 参数：官方脚本默认参数加 `--disable_vis`，不加 `--upsample`；各脚本的参数定义见 config/official_script_args.txt。
- 种子：DROID_SEED=0（Python、NumPy、PyTorch）。CUDA 核仍有不确定性：同一序列两次运行结果不同（einstein_1：ATE 4.854 / 4.912 mm，位置最大差 0.92 mm），所以单次结果和论文差约 1% 以内不说明问题。
- 运行规则：每条序列只跑 1 次；只有崩溃（报错退出、被杀、超时）的运行才重跑，正常结束的不重跑，跟踪失败也不重跑。本次只有 EuRoC MH_01 第一次因主机内存不足被杀（官方脚本会把全部帧预读进内存），重跑一次成功；第一次的文件保留为 `*.attempt1.*`。
- 超时：TUM 30 分钟，EuRoC 45 分钟，ETH3D 30 分钟，TartanAir 每个场景 40 分钟。

官方命令（在 DROID-SLAM 仓库根目录，经 scripts/run_official.py 包装运行，包装只负责设种子并把 terminate() 返回的轨迹另存，不改评测逻辑）：

```
python evaluation_scripts/test_tum.py --datapath=datasets/TUM-RGBD/<seq> --weights=droid.pth --disable_vis
python evaluation_scripts/test_euroc.py --datapath=datasets/EuRoC/<seq> --gt=data/euroc_groundtruth/<seq>.txt --weights=droid.pth --disable_vis --stereo
python evaluation_scripts/test_eth3d.py --datapath=datasets/ETH3D-SLAM/<seq> --weights=droid.pth --disable_vis
python evaluation_scripts/test_tartanair.py --datapath datasets/tartanair_test/mono --gt_path datasets/tartanair_test/mono_gt --disable_vis --scene <scene>
python evaluation_scripts/test_tartanair.py --datapath datasets/tartanair_test/stereo --gt_path datasets/tartanair_test/stereo_gt --stereo --disable_vis --scene <scene>
```

3D 重建（只对 ETH3D einstein_1 单独跑一次，加 `--upsample`，评测结果不用这次）：scripts/vis_job.sh、scripts/vis_recon.py。

## 4. 输出（runs/<数据集>/<序列>.*）

| 文件 | 内容 |
|---|---|
| `.log` | 官方脚本的完整输出，含 evo 统计（rmse 即 ATE）或 TartanAir 的 ate_score / rpe_score / kitti_score |
| `.fixed_eval.log` | 仅 EuRoC：同一条轨迹用修复后的评测重算的 evo 统计，是正式报告值（第 6 节） |
| `.rc` | 退出码（0 = 正常结束） |
| `.mem` | nvidia-smi 每秒采样的显存占用（MB） |
| `.traj.npy` | 轨迹，N×7，每行 `tx ty tz qx qy qz qw`，相机到世界，DROID 自身坐标系和尺度（未对齐）。行与图像的对应见第 2 节。TartanAir 双目存的是乘 2.5 之前的值，官方评测会先乘 STEREO_SCALE_FACTOR = 2.5 |

数据集名：`tum`、`euroc_stereo`、`eth3d`（55 条官方列表）、`eth3d_dark`（6 条暗光）、`tartan_mono`、`tartan_stereo`。

## 5. 指标

和论文用同一种指标、同一种对齐。除 EuRoC 外都直接取官方脚本的输出；EuRoC 取修复时间戳 bug 后的评测（第 6 节）：

| 数据集 | 指标 | 对齐 |
|---|---|---|
| TUM、EuRoC | ATE RMSE [m]：evo，只比位置，按时间戳关联（容差 0.01） | Sim(3)，含尺度（correct_scale=True） |
| ETH3D | ATE RMSE [m]；汇总用 ETH3D 的 AUC = Σ_序列 max(0, 阈值 − ATE[cm])，阈值 8 cm（另给 2 cm），失败序列记 0 | SE(3)，不估尺度（RGB-D） |
| TartanAir | ATE [m]：tartanair_tools 的 ATEEvaluator | 单目 Sim(3)；双目先乘 2.5，不估尺度 |
| TartanAir 竞赛分数（论文 Table 2） | E = E_rot + 7·E_trans，段长 5, 10, …, 40 m 的归一化相对位姿误差（AIcrowd 页面的定义）；这里用官方工具的 kitti_score（rot 单位 deg/m，trans 单位 m/m）合成，16 条取平均 | 同上 |

论文之外加的两项：

- 跟踪失败（建议值，待确认）：ATE / GT 轨迹长度 > 2 %。阈值取 0.93 %–2.8 % 之间任何值，判出的失败序列都一样；在 ETH3D 上和 ATE > 8 cm（AUC 截断点）判出同一批。共 10 条：ETH3D 4 条（kidnap_1、einstein_global_light_changes_1、einstein_flashlight、einstein_global_light_changes_3）和 6 条暗光序列。
- 误差尖峰（spikes/）：
  - APE：每帧位置误差，对齐方式和官方完全相同。recompute_check.csv 核对每条序列复算的 ATE 等于报告值。
  - 局部漂移：以每一帧为中心取 1 秒时间窗，算窗内估计位移与 GT 位移之差 `|(e[j]−e[i]) − (g[j]−g[i])|`（TartanAir 没有时间戳，用 10 帧）。窗口按时间而不是按行数取，所以抽帧或掉帧不会把窗口拉长。轨迹行只包含有真值的帧；相邻两行间隔超过 3 倍中位帧间隔视为真值缺失，跨过缺失段的窗口不计算，图上曲线在缺失段断开并用灰色标出。APE 显示误差累积到哪里，局部漂移显示误差在哪一段产生，所以尖峰取在局部漂移上：局部极大值、两侧相邻点都有值（不取缺失段边缘），相邻尖峰至少隔 3 个窗口，取最高的 3 个。参考帧取局部漂移最接近中位数的帧（去掉首尾 5 %）。
  - 每个尖峰帧都标了图像特征和 GT 运动，括号里是它在本序列内的百分位：亮度（灰度均值 0–255）、清晰度（缩到宽 640 后 Laplacian 方差）、FAST 角点数（宽 640，阈值 20）、GT 平移速度、GT 角速度（中心差分，不跨真值缺失段；TartanAir 没有时间戳，按每帧计）。
  - spike_hints.md 统计尖峰处出现这些特征的比例。这只是伴随关系，不是因果。

## 6. 与论文对照（详细见 tables/comparison.md）

| 项目 | 本次 | 论文 | 备注 |
|---|---|---|---|
| TUM fr1 单目，9 条平均 ATE | 0.029 m | 0.038 m（Table 4） | 7 条低于论文；floor、room 与论文持平（差 < 0.001 m） |
| EuRoC 双目，11 条平均 ATE | 0.022 m | 0.024 m（补充材料 Table 1） | 修复官方评测的时间戳 bug 后的数值；修复前官方脚本输出 0.030 m（MH_04 0.093、V2_03 0.055），见下 |
| TartanAir 单目 Hard，8 条平均 ATE | 0.134 m | 0.24 m（Table 1） | 论文平均值主要来自 MH005（1.31），本次 MH005 为 0.58 |
| TartanAir 竞赛分数 单目 / 双目 | 0.078 / 0.038 | 0.129 / 0.047（Table 2） | 论文是排行榜服务器算的，单位和平均方式没有公开，只能粗略比较 |
| ETH3D 训练集 AUC@8cm | 356.14（55 条） | 340.42（排行榜，训练集） | 同一公式本地复算；加上 6 条暗光序列（全部失败，各记 0）总分不变 |
| ETH3D 暗光 6 条 | ATE 0.88–1.56 m，全部失败 | 论文没有评测 | |

TartanAir 单目 Easy（ME000–ME007）和双目没有论文逐序列数值，表里只列本次结果。

### 对官方代码的修改：EuRoC 双目评测的时间戳 bug

- 现象：官方 test_euroc.py 的双目模式读图时会跳过没有 cam1 配对的 cam0 帧（`if stereo and not os.path.isfile(imgR): continue`），所以轨迹只包含有配对的帧；但评测时它重新列出全部 cam0 帧取时间戳，按顺序配给位姿。只要序列里有一帧 cam0 没有 cam1，这一帧之后的每个位姿都会被标成前一帧的时间。
- 本次触发的序列：我们下载的 MH_04_difficult（cam0 2033 张、cam1 2032 张）和 V2_03_difficult，第一帧 cam0 都没有 cam1，于是所有位姿的时间戳早了 1 帧（50 ms），和真值比对时错开 50 ms 的运动，ATE 被放大。其余 9 条每帧都有配对，修复前后数值完全相同。
- 修复：评测时只用有 cam1 配对的 cam0 帧的时间戳，和读图时的规则一致。补丁是 patches/test_euroc_stereo_stamp_fix.patch，已打到 liyun 上的仓库里，以后直接运行就是修复后的版本。
- 本次的数值：SLAM 没有重跑（运行间有不确定性，重跑反而会引入新的差异）。用 scripts/eval_euroc_fixed.py 对同一条轨迹（`.traj.npy`，就是官方脚本评测的那一条）按修复后的评测代码重算，结果在 runs/euroc_stereo/<序列>.fixed_eval.log。
- 结果：MH_04 0.093 → 0.043 m（论文 0.048），V2_03 0.055 → 0.015 m（论文 0.017），11 条平均 0.030 → 0.022 m（论文 0.024）。修复后和论文基本一致。修复前的官方脚本输出保留在 runs/ 下的原始日志和 tables/euroc_stamp_fix.csv 里，recompute_check.csv 证明修复前后两个数都能逐位复现。

## 7. 注意事项

- 每条序列只跑了 1 次，且运行间有不确定性（第 3 节）；要比较小于约 1 % 的差异，需要多次运行。
- 峰值显存最高 14.8 GB（ETH3D reflective_1），有 5 条超过 12 GB，12 GB 显卡直接跑这几条会显存不足。论文说明 ETH3D 长序列需要 24 GB。
- EuRoC 官方脚本会把整条序列预读进内存；MH_01（3682 帧）在 31 GB 内存、与他人共用的主机上被内存不足杀掉过一次。
- 尖峰处的特征统计只是相关性，要确认误差来源需要单独做控制实验。
- einstein_1 的完整重建数据（`up.recon.pt`，含全分辨率图像和深度）太大，没有打包，在服务器 `~/droidslam_demos/results/vis/einstein_1/`。
