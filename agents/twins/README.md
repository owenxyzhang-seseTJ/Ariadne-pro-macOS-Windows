# Ariadne Pro · Kimi Code 单晶孪晶解析

Mac 版 2.2，适用于 Apple Silicon、macOS 与 CPython 3.12。数值核心为 AriadneXL。Kimi Code 在同一会话里选择搜索策略、检查晶体化学、提出改动、检验竞争解、决定提交或保留未解。每次搜索由本地程序计算，工具通过 stdio MCP 返回实际结果。

## 在本机运行

解压后双击 `install.command`。已有安装可直接执行下列命令。安装器优先使用已有 Ariadne Pro 的 Python 环境，也可通过 `ARIADNE_PRO_PYTHON` 指定 Python 3.12。使用已有 Kimi Code 或通过 npm 安装 2.11.0。默认模型读取本机 Kimi Code 配置中的 Magpie 别名。可用 `--route` 选择 doctor 列出的接口。

```sh
A="$HOME/CrystallographyPrograms/ariadne-pro-twins-2.2"
J="$HOME/Documents/Ariadne-runs/measurement-01"
"$A/ariadne-twin" doctor
"$A/ariadne-twin" prepare --hkl "$A/example/sample.hkl" --meta "$A/example/sample.json" --out "$J"
"$A/ariadne-twin" run "$J"
"$A/ariadne-twin" audit "$J"
```

运行中可在另一个终端执行 `"$A/ariadne-twin" status "$J"`。示例来自公开实测数据，见 [来源](example/SOURCE.md)。每个新实验使用一个新目录。可以在 `prepare` 中指定 `--case B17`，默认 B01。

## 显式重叠数据与 HKLF 5

```sh
A="$HOME/CrystallographyPrograms/ariadne-pro-twins-2.2"
J="$HOME/Documents/Ariadne-runs/indexed-01"
"$A/ariadne-twin" prepare --hklf 5 --case B03 --hkl "$A/example/overlap.hkl" --meta "$A/example/overlap.json" --out "$J"
"$A/ariadne-twin" run "$J"
"$A/ariadne-twin" audit "$J"
```

`overlap.hkl` 为公开镍配合物实验强度。独立测量文件采用 HKLF 5 的六列定宽记录，宽度分别为 4、4、4、8、8、4。最后一列为带符号的晶畴编号。负号表示同一个测量还有后续贡献，正号结束该组，从该行读取一次强度与不确定度。最后的零索引行可选。保留原始行序和重复贡献。JSON 给出晶胞、空间群、化学式、Z、波长、整数基变换和 `"hklf":5`。已嵌入 HKLF 5 的 CIF 可直接用 `prepare --cif FILE --block ID --out JOB`。

程序根据对称等价和同组测量建立连通分量，整体分到工作、选择、留出集。输入支持 2–6 个晶畴，至少 100 个连通分量，每一份至少十个测量。重叠矩阵及分量的可辨性由索引决定。查看 `audit.json` 的 `work_incidence_rank`、`identical_domain_columns`，相同列对应的分数应合并解释。结果表 `audit_contributions.csv` 用 observation 连接 `audit_reflections.csv`。每组的 Fcalc 是各畴强度按分数相加再开方后的工作集尺度预测。

每次 `solve` 仅在本地运行所选的一个数值分支，分支记录在 `products` 下。可在原目录恢复未提交的会话。默认提供三次搜索、两次删点重建、四次元素提案、两次成对精修、一次数值竞争解。独立评测为同时比较六种策略而缓存数值分支，安装包按需计算。模型的 `candidate` 仍需独立审阅。样品输入及计算结果保存在本机，Kimi 会看到匿名实验参数、候选结构的几何摘要和残差。使用已授权的数据和本地 Magpie 路由。

## 两畴数据与 HKLF 4

输入为非反心孪晶操作下的两畴重叠强度。以五列 HKLF 4 为例，前三列是 h、k、l，随后是强度和标准不确定度。请保留负强度。元数据为 [示例 JSON](example/sample.json) 中的晶胞六参数、空间群、平铺总式、每胞化学式数和波长。长度以 Å 计，角度以度计。可附加 `basis` 指定 hkl 变换矩阵，`counts` 指定整胞整数非氢原子数。对包含嵌入式 HKLF 4 的 CIF，也可将上面的 prepare 行换为

```sh
"$A/ariadne-twin" prepare --cif "/path/measurement.cif" --block "1" --out "$J"
```

单数据块可省略 `--block`。准备阶段只提取实验信息、强度和索引变换。求解器按晶胞度量和空间群生成候选操作。Friedel 与 Laue 等价反射合并后，所有候选操作连通的反射一起划分。对于改变 Laue 等价关系的操作，保留原始测量，使用研究档案中的子群分析方案。

## 结果与复查

- `manifest.json` 记录原始、独立和各分组反射数。
- `run/B01/calls.jsonl` 保存每一步工具参数、观测结果与错误。`state.json` 保存数值分支。`lock.json` 保存首次提交及简短依据。
- `candidate` 表示模型提交完整候选，`unresolved` 表示保留未解。两者都可能有最佳模型 `final.cif` 和 `final.json`。孪晶变换、分数和强度模型见 `lock.json` 与 `audit.json`。解读时请一起使用。
- `audit` 在提交后核对模型和计数，按工作集尺度报告留出 R₁ 与 L₂，写出 `audit.json`、`actions.csv`、`audit_reflections.csv`。结构正确率由研究档案另行与参考坐标进行元素盲匹配。
- 中途接口中断时，用原作业目录重新运行 `run`。接续保留现有搜索和配额，日志独立记录新会话。已提交的结果保持锁定。
- 运行 `config "$J"` 输出本次作业的 MCP 配置片段，`prompt "$J"` 输出带编号的提示词。使用独立客户端时，按 [提示词与工具](docs/agent.md) 绑定一个作业。

本地执行需要能够连接选定模型。发送给模型的是匿名案号、晶体学观测摘要、候选的局部化学信息和动作返回值。账户密钥取自本机配置或环境变量。软件许可和第三方声明见 LICENSE、LICENSING.md、NOTICE.md 与 licenses。

## 独立化学复核

对已提交候选的 HKLF 5 作业，另建一次独立会话。复核仅继承实验输入、最终候选和晶畴分数，模型可读取周期展开的配体、环和对应位点。原始提交保留。保存两次结果并独立评估。留出数据由 audit 在提交后读取。

```sh
A="$HOME/CrystallographyPrograms/ariadne-pro-twins-2.2"
J="$HOME/Documents/Ariadne-runs/indexed-01"
R="$HOME/Documents/Ariadne-runs/indexed-review-01"
"$A/ariadne-twin" review "$J" --out "$R"
"$A/ariadne-twin" run "$R"
"$A/ariadne-twin" audit "$R"
```

## 重复片段的一致性检查

2.2 在 connectivity 返回中加入 compatible_exchanges。对周期展开后具有相同连接拓扑、对应键长均方根差不超过 0.08 Å 的独立片段，以 C、N、O、F 掩码比较对应位置。枚举保持晶胞元素数目的双位点互换，返回能减少对应元素冲突的候选。拓扑相同的片段也可能是不同配体。Kimi 结合局部化学、完整化学式和实测数据选择要检验的候选，AriadneXL 保留原有的衍射验收判据。
