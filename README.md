# Ariadne Pro

[![Compute and runtime](https://github.com/owenxyzhang-seseTJ/Ariadne-pro-macOS-Windows/actions/workflows/compute-runtime.yml/badge.svg?branch=main)](https://github.com/owenxyzhang-seseTJ/Ariadne-pro-macOS-Windows/actions/workflows/compute-runtime.yml)
[研究方法与数据格式](RESEARCH.zh-CN.md) · [Agent 安装包](agents/README.md) · [孪晶与空间群](RESOLUTION.zh-CN.md) · [计算与调度](UPGRADE.zh-CN.md) · [工作台](workbench/README.zh-CN.md) · [技术报告](reports/compute-runtime/Ariadne-Pro-Technical-Report.tex)

Ariadne Pro 用于单晶衍射的结构求解与精修。AriadneXL 计算结构因子、搜索候选并精修。模型可一次提出化学指认，也可通过 Kimi Code 多轮调用本地工具，依据每轮的拟合结果调整搜索策略。程序在提交候选后用独立留出反射检验结构。

## 选择工作流

| 任务 | 入口 | 主要结果 |
| --- | --- | --- |
| 复核已有结构的元素指认 | [单次复核](agents/review/README.md) | 成分守恒的交换提案、重新精修结果和留出误差 |
| 从强度自主求解孪晶 | [Twins 2.3.1](agents/twins/README.md) | HKLF 4 与 HKLF 5 候选、畴比例、分步决策、CIF |
| 比较弱反射的作用 | [weak](RESEARCH.zh-CN.md#弱反射的配对比较) | 同一留出集上的 ΔR₁、分辨率覆盖率和配对区间 |
| 按局部化学环境指认元素 | [Ariadne k-NN](RESEARCH.zh-CN.md#ariadne-k-nn) | 排除同系列训练样本后的五近邻排名与投票 |
| 从空骨架定位原位 N₂O | [prepare-guest、guest、quantum](RESEARCH.zh-CN.md#原位客体与电子结构) | 双取向占位、骨架无序、分子散射、静电势和周期能差 |

Twins 2.3.1 支持标准、扩展、互补和赝对称四种 HKLF 5 搜索方案。已知 P1 两畴孪晶律时也可用 `python -m ariadne_xtal twin-search --help` 查看 Patterson 组装与联合精修参数。

## 快速开始

在 [GitHub Actions](https://github.com/owenxyzhang-seseTJ/Ariadne-pro-macOS-Windows/actions/workflows/compute-runtime.yml) 的成功运行中下载对应平台的工具包，或在仓库根目录用 CPython 3.12 构建。解压后按[安装说明](agents/twins/README.md)准备环境。

```sh
python3.12 tools/build_agent_kits.py
```

下面的命令在已安装的 Twins 目录中生成合成数据并离线求解。Windows 将 `./ariadne-twin` 换为 `.\ariadne-twin.cmd`。

```sh
./ariadne-twin demo --out demo
./ariadne-twin guest demo/host.json demo/observations.json demo/fixed_pose.json --out fitted
./ariadne-twin neighbours demo/cards.json demo/candidates.csv --out votes.json
```

在 `fitted/profile.json` 中核对客体占位 0.57、骨架构象 A 比例 0.42 和第二畴比例 0.31。`fitted/model.cif` 给出双取向结构，`votes.json` 保存独立的元素指认示例。若要连接模型，参阅[配置与多轮求解](agents/twins/README.md#连接-kimi-code)。

## 完整计算环境

macOS 和 Windows 共享 Ariadne Pro 0.8.0 数值核心的源码与 Python 接口。两套构建分别提供 CPython 3.12 原生 C++ 扩展、启动器和依赖清单。完整环境还支持解析导数、约束精修、像素似然、图形处理和离线导出。

| 平台 | 构建标识 | 原生扩展 |
| --- | --- | --- |
| macOS arm64 | `macos-arm64-localopt1` | `_intensity_cpp.cpython-312-darwin.so` |
| Windows x64 | `win-x86_64-localopt1` | `_intensity_cpp.cp312-win_amd64.pyd` |

### 安装

macOS（Apple Silicon，CPython 3.12，已有 DIALS/cctbx 环境）：

```sh
cd macos
chmod +x install_macos.sh ariadne-pro-env
ARIADNE_PRO_PYTHON=/path/to/cctbx/bin/python3.12 ./install_macos.sh
```

Windows（10/11 x64，无需管理员权限）：

```powershell
cd windows
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\install_windows.ps1
```

Windows 可选 DIALS 运行时：

```powershell
cd windows
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\install_dials_windows.ps1
```

### 使用

macOS：

```sh
./ariadne-pro-env -m ariadne_xtal capabilities
./ariadne-pro-env -m ariadne_xtal refine --help
./ariadne-pro-env my_calculation.py
```

Windows：

```powershell
.\ariadne-pro-win.cmd capabilities
.\ariadne-pro-win.cmd refine "model.cif" --hkl "reflections.hkl" --output "result-new"
.\ariadne-pro-win.cmd python "my_calculation.py"
.\ariadne-pro-dials.cmd find_spots --help
```

## 回归验证

每次推送到 `main` 后，两个平台分别从源码编译原生扩展，检查数值核心、后台任务、安装包及合成结构的恢复结果。以下命令在仓库根目录和已安装科学依赖的环境中运行。最后一条使用上面已构建的工具包。

```sh
python3.12 tools/sync_platform_sources.py --check
python3.12 tools/validate_upgrade.py
python3.12 tools/validate_agent_kits.py dist/agents --integration
```

### 0.8.0 的历史验证记录

| 项目 | 结果 |
|---|---|
| macOS 数值回归 | 49 passed |
| macOS 联合像素目标 | 14 passed |
| macOS Python 参考后端 | 13 passed |
| Windows 核心回归 | 114 passed |
| Windows Python 参考后端 | 13 passed |
| FeN4 重精修 | R1(gt)=0.040316，wR2=0.081480，GoF=1.183 |
| P1 合成解相位 | 4/4 候选收敛 |
| DIALS 3.30.1 | 入口注册与 `flex` 阈值调用通过（Windows） |

同机对照中，macOS 优化后 C++ 结构因子计算用时下降 12.6%～18.6%，完整精修加速 1.20 倍。Windows C++ 后端比 Python 快 5.5～6.4 倍，完整精修加速 1.96 倍。

## 目录

| 路径 | 内容 |
|---|---|
| `macos/` | 源码、arm64 扩展、入口脚本、依赖清单、优化与验证记录 |
| `windows/` | 源码、x64 扩展、启动器、安装脚本、DIALS 插件层与验证记录 |
| `agents/` | 化学复核、Kimi Code、MCP 服务、公开数据和合成样例 |
| `tools/` | 平台同步、安装包构建和回归验证 |
| `workbench/` | 本机工作台、持久工作流适配层和回归测试 |
| `LICENSE`、`LICENSING.md`、`NOTICE.md` | 商业许可与第三方声明 |

## 授权

- 专有软件，商业许可，非开源。
- 许可全文 [LICENSE](LICENSE)；条款 [LICENSING.md](LICENSING.md)；第三方声明 [NOTICE.md](NOTICE.md)。
- 商业使用需书面许可；潜在被许可方可 30 天非生产评估，不得再分发或商用。
- 2026-10-29（commit 407d193）及更早版本为 MIT 许可，不可撤销，见 [LICENSE-MIT](LICENSE-MIT)。
- DIALS 派生文件为 BSD-3-Clause，见 `macos/source/patches/DIALS-LICENSE`、`windows/source/patches/DIALS-LICENSE`，分发须保留声明。
- 不授予商标或品牌使用权。
- 商业许可联系：[@owenxyzhang-seseTJ](https://github.com/owenxyzhang-seseTJ)。
