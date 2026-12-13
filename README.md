# YOLOv5 实时视觉跟随（课程设计）

![CI](https://github.com/lujiang56/yolo-visual-follow/actions/workflows/ci.yml/badge.svg)

> 机器学习课程设计 —— 实时屏幕目标检测 + 视觉跟随控制。
> 学号 3123004615 ｜ 李远博 ｜ 30 号
>
> 本项目由一份可直接运行但存在若干工程缺陷的 YOLOv5 单文件脚本
> (`test1.py`, 136 行) 重构而来：拆分为可测试的模块化包，修掉与现代
> PyTorch / NumPy 的不兼容问题，移除 ultralytics / pandas / matplotlib 的
> 强制依赖，并补上退出机制、空闲零开销、画面预览、录制、基准测试与单元测试。
> 逐条对照分析见 [ANALYSIS.md](ANALYSIS.md)。

## ⚠️ 免责声明

本项目仅用于**机器学习课程设计与目标检测算法学习**，演示
"屏幕截取 → 深度学习检测 → 坐标映射 → 相对位移控制"的完整数据链路。
作者**不鼓励、不支持、不对**将其用于任何网络游戏、竞技游戏或违反游戏
用户协议（EULA）、破坏公平性的行为负责。请在**单机、离线、自建测试环境**
中使用；运行前请确认你的使用场景合法合规。仓库中不包含任何游戏截图或
第三方受版权保护的素材。

## 特性

| 类别 | 说明 |
| --- | --- |
| 模块化 | 单文件 136 行脚本 → `app/` 包（config / capture / detector / controller / hotkeys / overlay / runner），每层可单独测试 |
| 推理加速 | 预处理路径合成为"翻转一次通道 + 拷贝一次"，实测预处理 **1.7×**、NMS 后处理 **3.0×**；CUDA 下自动 FP16 + `cudnn.benchmark` |
| 空闲零开销 | 未按住热键时**不截屏、不推理**，进程 CPU 占用从 ~800%（8 线程跑满）降到 **~2.4%** |
| 控制精度 | 亚像素余量累积（不再 `int()` 截断）、逐帧位移上限、近目标阻尼、死区、可配置增益与抖动 |
| 目标稳定 | 以 IoU 维持上一帧目标（防两个相似框之间来回抖动），丢失后才重新按距离选择 |
| 工程化 | 完整 CLI（分组帮助 + 参数校验）、`Q` 退出、异常清理、可选预览窗口与 MP4 录制、FPS/延迟 HUD、基准脚本、pytest 测试 |
| 可复现 | `tools/benchmark.py` 一键对比原始实现与新实现的逐阶段耗时与检测一致性 |

## 实测数据

测试环境：Windows 11 + Python 3.13.6 + torch 2.8.0+cpu（**CPU 推理**），
输入 640×640，`conf=0.40 / iou=0.50`，20 帧真实屏幕截图，原始数据见
[docs/benchmark.json](docs/benchmark.json)。

| 阶段 | 原始实现 | 重构后 | 加速比 |
| --- | --- | --- | --- |
| 预处理 (pre) | 2.41 ms | 1.42 ms | **1.69×** |
| 前向 (forward) | 51.99 ms | 52.96 ms | 1.00×（受限于 CPU 算力） |
| NMS (post) | 0.44 ms | 0.15 ms | **3.02×** |
| 单帧总计 | 54.83 ms | 54.52 ms | 1.01× |

- 检测结果一致性：两版各 32 个框，逐帧最近匹配 **平均 IoU = 1.0000**（优化未损失精度）。
- 端到端循环（含截屏与绘制）：CPU 上约 **14–15 FPS**；空闲态进程 CPU 占用 **2.4%**（原实现同样空转，但仍在全速推理，约 800%）。
- 模型：`weights/best.pt`，YOLOv5s 结构，157 层 / 7,012,822 参数，单类别 `head`，CPU 加载约 5.4 s。

> 说明：CPU 上前向占据 95% 的时间，因此"端到端"提速有限；本项目的收益主要在
> **预处理/后处理、空闲功耗、稳定性与可维护性**，以及 CUDA 上的 FP16 /
> `cudnn.benchmark` 开关。

## 目录结构

```
yolo-visual-follow/
├── app/                    # 新增的应用层（本项目的主要工作）
│   ├── config.py           #   配置 dataclass + 完整 CLI（分组帮助、参数校验）
│   ├── capture.py          #   DPI 感知 + mss 居中方形截屏（零拷贝）
│   ├── detector.py         #   YOLOv5 封装：预处理 / 推理 / NMS / 坐标还原 / 分段计时
│   ├── controller.py       #   亚像素累积、死区、阻尼、抖动、位移钳制、目标锁定
│   ├── hotkeys.py          #   pynput 全局"按住生效"状态机（鼠标侧键或键盘键）
│   ├── overlay.py          #   框 / 标签 / 准星 / HUD 绘制
│   └── runner.py           #   主循环：截屏→检测→选择→移动→绘制，统一资源释放
├── models/                 # 精简后的 YOLOv5 模型定义（已去掉 ultralytics 强依赖）
├── utils/                  # 精简后的 YOLOv5 工具（去留说明见 ANALYSIS.md）
├── tools/benchmark.py      # 原始实现 vs 重构实现的逐阶段基准
├── tests/                  # pytest 单元/集成测试（无权重时自动跳过）
├── weights/best.pt         # 训练好的权重（单类 head，14.3 MB）
├── docs/benchmark.json     # 基准结果（可复现）
├── main.py                 # 新入口
└── test1.py                # 兼容入口（等价于 python main.py）
```

## 环境要求

- Windows 10/11（鼠标控制使用 `user32.mouse_event`，为 Windows 专用；其他平台的
  检测/截图部分可运行，但不会真正移动鼠标）
- Python ≥ 3.9（开发与测试使用 3.13）
- GPU 可选：有 CUDA 时自动使用 `cuda:0` 并启用 FP16

## 安装

```powershell
# 1) 建虚拟环境（推荐）
python -m venv .venv
.\.venv\Scripts\activate

# 2) 安装依赖（国内镜像；HTTPS 受限时可用 http 源）
pip install -r requirements.txt -i http://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com

# CUDA 版 torch（按驱动选择 cu121 / cu124 ...）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

## 使用

```powershell
# 只看检测效果、不移动鼠标（建议先这样验证环境）
python main.py --dry-run

# 正式运行：按住鼠标侧键 X1 或左 Alt 才生效，按 Q 退出
python main.py

# 无预览窗口 + 录制标注视频 + 限制 30 FPS
python main.py --no-show --record runs/demo.mp4 --max-fps 30

# 兼容原入口
python test1.py --dry-run
```

预览窗口内按 `q`，或在任意位置按 `q` 也会退出（全局热键）。程序退出时会
释放录制的视频、关闭窗口与截屏句柄，并打印控制统计。

### 常用参数

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--model` | `weights/best.pt` | 权重路径 |
| `--imgsz` | 640 | 网络输入尺寸，必须是 32 的倍数 |
| `--conf` / `--iou` | 0.40 / 0.50 | 置信度阈值 / NMS IoU 阈值 |
| `--fov` | 640 | 屏幕中心方形截取区域边长 |
| `--monitor` | 1 | mss 显示器序号 |
| `--aim-bias` | 0.2 | 瞄准点在框内的纵向比例（0=上沿，0.5=中心，1=下沿） |
| `--gain` | 1.0 | 每像素偏移对应的鼠标位移（灵敏度） |
| `--deadzone` | 1.5 | 偏移小于该值（像素）时不移动 |
| `--near-dist` / `--near-damping` | 20 / 0.8 | 近目标减速区半径与减速系数 |
| `--jitter` | 2.0 | 每轴叠加的均匀随机扰动（像素） |
| `--max-step` | 160 | 单帧位移上限，防止误检导致的大跳 |
| `--lock` / `--lock-iou` | 开 / 0.30 | 目标锁定及其 IoU 阈值 |
| `--dry-run` | 关 | 只检测、不动鼠标 |
| `--no-show` / `--record` | 开 / 空 | 预览窗口 / 录制到 MP4 |
| `--max-fps` | 0 | 帧率上限（0 = 不限） |
| `--idle-detect` | 关 | 松开热键后仍持续推理（仅调试，恢复高占用） |
| `--hotkey-mouse` / `--hotkey-key` | `x1` / `alt_l` | 激活热键，任意一个按住即生效 |
| `-v` / `--verbose` | 关 | 打印每次检测的细节 |

完整列表：`python main.py --help`。

## 工作原理

```
┌────────────┐   BGRA 640×640   ┌──────────────┐   float32 1×3×640×640
│ mss 截屏   │ ───────────────► │ 预处理        │ ──────────────────┐
│ (居中方形) │                  │ BGR→RGB/归一化│                   │
└────────────┘                  └──────────────┘                   ▼
                                                        ┌───────────────────┐
                                                        │ YOLOv5 (best.pt)  │
                                                        └───────────────────┘
                                                                   │ 1×25200×6
                                                                   ▼
┌────────────┐   offset(px)    ┌──────────────┐   xyxy(px)  ┌───────────────────┐
│ mouse_event│ ◄────────────── │ 控制律        │ ◄────────── │ NMS + scale_boxes │
│ (相对位移)  │                 │ 选择/阻尼/钳制│             │ (坐标映射回屏幕)   │
└────────────┘                 └──────────────┘             └───────────────────┘
```

关键设计：

1. **懒加载**：`utils/plots.py`、`pandas`、`matplotlib`、`export` 等只在真正
   用到的分支里导入，推理路径不再拉起绘图/训练依赖。
2. **单次拷贝的预处理**：原始实现是 `np.array(...)` → `transpose` → `[::-1]`
   → `copy()`，共两次整帧拷贝；重构后先翻转通道视图再一次性
   `ascontiguousarray`，数值完全等价（`test_preprocess_matches_original_math`
   逐像素校验）。
3. **只在需要时工作**：热键未按下时主循环只 `sleep`，不截屏不推理。
4. **亚像素累积**：`_res_x / _res_y` 保存无法用整数事件表达的小数部分，
   避免 0.4 px 的偏移被 `int()` 永远舍去、准星"卡住"。
5. **目标锁定**：相邻帧用 IoU ≥ 0.30 认定同一目标，避免在头/肩两个框之间抖动。
6. **DPI 感知**：启动时 `SetProcessDpiAwareness(2)`，截屏区域与鼠标位移都和
   物理像素对齐（高分屏缩放下不再偏移）。

## 测试

```powershell
pip install -r requirements-dev.txt     # pytest
python -m pytest tests -q               # 20 个用例（17 个单元 + 3 个需权重）
# 或者不装 pytest：
python tests/test_core.py
python tests/test_pipeline.py           # 需要 weights/best.pt
```

覆盖内容：配置校验、检测框几何与 IoU、亚像素累积、位移钳制、近目标阻尼、
统计计数、目标选择与锁定切换、只读帧上的绘制、预处理与原始实现逐像素等价、
真实权重的前向 / 空帧 / 非方形输入。

## 复现基准

```powershell
python tools/benchmark.py --source <图片文件夹> --iters 20 --json docs/benchmark.json
```

基准脚本在同一进程内分别运行"原始 `test1.py` 的预处理 + 前向 + NMS"与
"重构后的实现"，报告逐阶段耗时、加速比、检测框一致性（IoU）以及空闲/工作
状态下的 CPU 占用。

## 许可

本仓库中 `models/`、`utils/` 派生自 Ultralytics YOLOv5（AGPL-3.0），
整体以 **AGPL-3.0** 发布，见 [LICENSE](LICENSE)。
如需商用，请自行向 Ultralytics 取得商业授权（Enterprise License）。

## 致谢

- [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5)：模型结构与训练框架
- [mss](https://github.com/BoboTiG/python-mss)：高性能屏幕截取
- [pynput](https://github.com/moses-palmer/pynput)：全局键鼠监听
