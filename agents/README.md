# Ariadne Pro 的两种模型调用方式

| 工作方式 | 起点 | 模型负责 | 本地程序负责 |
| --- | --- | --- | --- |
| [单次化学复核](review/README.md) | 已有候选结构和反射 | 根据局部几何提出元素交换 | 拟合并判定提案，再评估留出反射 |
| [Kimi Code 自主解析](twins/README.md) | 实测强度和晶体学参数 | 多轮选择搜索策略，分析竞争解，提交候选或保留未解 | 执行搜索和精修，记录调用，锁定结果后开放审计 |

## 构建

仓库中的 `agents/review` 和 `agents/twins` 是两个工具包各自的源文件。构建脚本从 `macos/source` 复制共用的 AriadneXL 引擎和原生扩展。请在仓库根目录执行以下命令。

```sh
python3 tools/build_agent_kits.py
```

默认输出到 `dist/agents/`。再次构建可用 `--out` 指定新目录，保留已有结果。运行环境为 Apple Silicon macOS 和 arm64 CPython 3.12。可设置 `ARIADNE_PRO_PYTHON` 指向已有科学环境的 Python 解释器。

- `AriadnePro_Agent_macOS_arm64.zip` 包含单次复核工具、MCP 服务和公开样例。
- `Ariadne_Pro_Twins_2.2_macOS_arm64.zip` 包含多轮求解器、安装器和 [HKLF 4 与 HKLF 5 示例](twins/example/SOURCE.md)。
- `Ariadne_Kimi_Unattended_macOS_arm64.zip` 另含一键启动器和三份示例提示词。实际作业可用 `ariadne-twin prompt 作业目录` 生成带案号的提示词。

## 离线复算

安装好对应依赖后，以下命令可在本机运行。复核用到两组存档提案，孪晶检查只执行数据准备和本地 MCP 调用。两者均无需模型请求。

```sh
python3 tools/validate_agent_kits.py dist/agents
```

钴配合物和锌孪晶的留出 R₁ 预期分别由 0.05149 降至 0.05093、由 0.07747 降至 0.07189。两套孪晶作业应报告零跨组反射簇，提交前调用 `audit` 应被拒绝。

## 启动 Kimi Code

双击构建目录中的 `Ariadne_Kimi_2.2.command` 会在首次使用时安装工具包，默认以公开 HKLF 5 样例启动模型任务。启动器优先使用 `~/CrystallographyPrograms/ariadne-pro-twins-2.2` 中已有的安装。要只安装和检查环境，请在孪晶包目录运行 `./install.command` 和 `./ariadne-twin doctor`。

安装器优先复用本机 Kimi Code，也可用 npm 安装 2.11.0。启动器默认使用 Kimi K3.1 Pro 在 Magpie 中的路由 `magpie/kimi/kimi-k3.1-pro`。请先在本地配置模型服务，或用 `KIMI_ROUTE` 选择已配置的受支持路由。模型接收匿名案号、实验参数、候选几何和工具反馈，调用计入所选服务的配额。

每次启动在 `~/Documents/Ariadne-runs` 下创建独立目录。HKLF 5 作业提交候选后，启动器会新建独立复核会话，再对已锁定的提交进行留出评估。可在 `selected.txt` 中查看选用的会话，在相应目录查看 `status.json` 与审计结果。

## P1 两畴搜索

在已安装的 Ariadne Pro 环境中运行 `python -m ariadne_xtal.twin_search --help`。该入口接收 HKLF 4 或原生 JSON，需提供晶胞、全胞非氢元素列表、波长和按行展开的二阶倒易孪晶矩阵。输出包括 `model.cif`、`fit.json` 和 `split.npz`。核心代码与测试同步到 macOS 和 Windows 两套源码树。

在安装了测试依赖的 macOS 环境中，可从仓库根目录复现合成数据的 37% 次畴比例测试。

```sh
PYTHONPATH=macos/source/native/src python3.12 -m pytest -q macos/source/native/tests/test_twin_search.py
```
