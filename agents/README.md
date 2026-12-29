# Ariadne Pro 的模型接口

| 入口 | 起点 | 模型决策 | AriadneXL 的计算 |
| --- | --- | --- | --- |
| [单次化学复核](review/README.md) | 候选结构与实测反射 | 一次提出元素调换 | 核对元素数目，精修并检验提案 |
| [孪晶自主求解](twins/README.md) | 强度、晶胞和组成 | 多轮选择起相、重建、指认和复核 | 生成候选并在原始混合观测上联合精修 |
| [原位客体定位](twins/README.md) | 空骨架与强度 | 选择权重、位点和取向对照 | 重建残差图，拟合客体占位、构象与晶畴比例 |

## 构建与离线复核

在仓库根目录使用 CPython 3.12。构建只依赖标准库，运行数值检查需要 NumPy、SciPy、Gemmi、NetworkX、threadpoolctl 和 pytest。macOS 单次复核还使用已安装的 Ariadne Pro 科学环境。

```sh
python3.12 tools/sync_platform_sources.py --check
python3.12 tools/build_agent_kits.py
python3.12 tools/validate_agent_kits.py dist/agents --integration
```

输出目录已存在时用 `--out` 指定新目录。Windows 上用 `py -3.12` 替换 `python3.12`。归档按文件清单构建。Git 工作区中的未跟踪构建输入会使打包停止，避免把临时实验文件带入安装包。

| `dist/agents/` 中的文件 | 作用 |
| --- | --- |
| `Ariadne_Pro_Twins_2.3.1_macOS_arm64.zip` | Apple Silicon 自主解析工具包 |
| `Ariadne_Pro_Twins_2.3.1_Windows_x64.zip` | Windows x64 自主解析工具包 |
| `AriadnePro_Agent_macOS_arm64.zip` | 单次化学复核、MCP 服务与两个公开样例 |
| `Ariadne_Kimi_Unattended_macOS_arm64.zip` | 包含 macOS 孪晶包、分任务提示词和自动启动器 |

安装器和 `doctor` 用于准备环境。双击 `Ariadne_Kimi_2.3.1.command` 会直接启动模型作业，使用默认镍配合物数据或传入的衍射文件。默认模型为经本机 Magpie 调用的 Kimi K3.1 Pro。设置 `KIMI_ROUTE` 和 `KIMI_EFFORT` 可选择其他已配置的路由与推理档。每次启动在 `~/Documents/Ariadne-runs` 下新建作业，HKLF 5 提交候选后再进行一次独立复核。工作目录中的 `selected.txt` 在留出审计前记录最终采用的会话。

## 验证记录的含义

- 两个公开复核例按记录的提案离线重放。钴配合物和锌孪晶的留出 R₁ 应分别从 0.05149 降至 0.05093、从 0.07747 降至 0.07189。
- 实测反射样例验证分组、工具发现和提交前的访问控制。合成样例检验已知畴比例、无客体坐标的定位、双取向占位与独立审计。
- 设置 `ARIADNE_TEST_KIMI` 指向本机 Kimi Code 2.11.0 后，`--integration` 额外运行两个真实客户端测试。脚本化的回环服务返回预设动作，检查模型配置、工具调用与提交记录。模型性能需依据独立的推理实验评估。

更多示例见[研究流程](../RESEARCH.zh-CN.md)和[协议与命令](twins/README.md)。
