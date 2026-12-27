# Ariadne Pro · Agent 安装包

本包对应 Codex 实际调用的 **0.8.0-resolution** 构建，适用于 Apple Silicon Mac 和 CPython 3.12。数值引擎为 AriadneXL。宿主 Agent 负责化学判断，数值计算在本机运行。

本包保留服务端与数值引擎的 Python 源文件。原生扩展由同一份 intensity_kernel.cpp 使用 Apple Clang 21.0.0、C++17、-O3、-fno-fast-math 和 -ffp-contract=off 构建，链接 macOS 系统 libc++。

## 本机直接用

把 [PROMPT.txt](PROMPT.txt) 发给可以调用本机工具的 Agent，附数据或给出样品目录。没有样品时会用包内的钴配合物。运行 `./ariadne-pro config` 可获取本机的 MCP 配置。路径含空格时请保留双引号。

在本目录运行以下命令可以查看实际加载的模块、版本与依赖。

~~~sh
./ariadne-pro doctor
./ariadne-pro agent capabilities
~~~

## 在另一目录或另一台 Apple Silicon Mac 安装

双击 `install.command` 或在解压目录运行 `/bin/sh install.command`。默认安装在 `~/CrystallographyPrograms/AriadnePro-Agent-0.8.0-resolution`，优先复用 `~/CrystallographyPrograms/ariadne-pro/venv/bin/python`。安装器保留已有同名目录。命令末尾可追加一个新目录。

已有科学环境时可以指定 `ARIADNE_PRO_PYTHON` 指向 arm64 CPython 3.12 的绝对路径。仅装有 CPython 3.12 时，在联网环境执行 `/bin/sh install.command --bootstrap`，由安装器创建隔离环境并从 Python 包索引取得反射级计算依赖。原始帧还原另用兼容的 DIALS、dxtbx 和 cctbx 环境。本机科学环境由 `doctor` 检出，包内提供 Ariadne Pro、AriadneXL、原生扩展和配套技能。Python 解释器和第三方运行时由本机提供。

完成后，把安装目录里的 `PROMPT.txt` 直接发给 Agent。`mcp.json` 适用于读取 mcpServers 的客户端，`codex-mcp.toml` 是 Codex 可用的服务器配置片段。已有同名连接时先看 `agent_capabilities`。安装器单独生成片段，保留已有客户端配置。只有终端权限的 Agent 可直接调用 CLI。运行 `./ariadne-pro config` 可按当前解压位置生成 JSON 配置。

## 两种演示

**让当前 Agent 自己判断。** 将 [PROMPT.txt](PROMPT.txt) 发给 Agent。它可以通过 MCP 启动 `resolve`，再通过同包的 `route`、`review` 和 `apply` 获取匿名诊断与化学环境、提交判断和验证提案。`route` 输出判断任务，下一次搜索由宿主 Agent 根据新假设提交。`review` 与 `apply` 是本包新增的命令行辅助程序，调用本地 AriadneXL 读写、对称和散射接口。

**按论文记录复算。** 在解压目录中运行以下命令，选择一个尚未使用的输出目录。

~~~sh
./ariadne-pro demo "$PWD/Example-run"
~~~

程序从 `examples/cobalt/request.json` 创建持久化原生会话，执行 10 个节点并写入 `native_candidate.cif`。随后对两个独立案例分别载入之前记录的模型建议，用同一初模与原有工作反射重新拟合尺度和 Uiso，写入 `decision.json`、`proposal.json`、`proposal.cif` 和 `model.cif`。程序在保存决策后才读取单独留出的反射，结果见 `reserved_result.json`。根目录有 `results.json`。复算过程离线进行，存档回复来自 Pi / Magpie 的服务标识 `openai/gpt-6.3-astra`。两例都从试解模型开始。

| 公开实测样品 | 独立非氢位点 | 工作 / 留出反射 | 存档提案改标数 | 复算留出 R₁ |
|---|---:|---:|---:|---:|
| [钴配合物 PMC3201518](https://doi.org/10.1107/S1600536811039390) | 23 | 1484 / 372 | 2 | 0.05149 → 0.05093 |
| [锌配合物孪晶 PMC11451501](https://doi.org/10.1107/S2056989024008806) | 24 | 2435 / 326 | 11 | 0.07747 → 0.07189 |

钴例的原生会话以 1,484 条工作反射演示接口，内部再分为 1,113 条工作、223 条选择和 148 条审计反射。其初模来自先前拟合，该内部审计用于演示流程。表中化学复算采用原实验预留的另一组 372 条反射。锌例的 489 条组装选择反射在确定初始坐标时已用过，固定坐标复算沿用原孪晶律和畴分数。两例重放均使用存档试解结构及经处理的实测强度。示例中的 `recorded.json` 是模型提案。

## 对自己的样品运行

常规操作从 `examples/cobalt/request.json` 复制模板，把 `inputs` 改成样品的绝对路径，并按真实晶胞与空间群调整 `settings`。删除示例专属的 `spacegroup_candidates` 即可恢复默认候选机制。结构与衍射须在同一基底。HKLF 4 用 `hklf4`，含带符号实测强度与不确定度的结构因子 CIF 用 `cif-f2`。原生从头求解时去掉 `inputs.structure`，传入 `settings.cell` 六参数对象、`settings.spacegroup` 和 `settings.elements` 整晶胞原子列表。详细字段见 [孪晶与空间群解析](docs/RESOLUTION.zh-CN.md) 和 配套的 solve-single-crystal 技能。

~~~sh
AP="$PWD/ariadne-pro"
OUT="$PWD/Sample-result"
mkdir "$OUT"
"$AP" agent init "$PWD/request.json" "$OUT/session"
"$AP" agent run "$OUT/session"
"$AP" agent result "$OUT/session" select
"$AP" agent result "$OUT/session" final-audit
"$AP" agent export "$OUT/session" "$OUT/agent.zip"
~~~

有明确的原生候选时可使用以下命令。Agent 根据第二条返回的匿名记录，先将自己的判断写入 `proposal.json`，再执行第三条。每个输出目录只创建一次。

~~~sh
"$AP" route "$OUT/session"
"$AP" review "$OUT/session"
"$AP" apply "$OUT/session" "$OUT/proposal.json" "$OUT/chemistry"
~~~

`apply` 在原生会话之外独立保存化学修改。工作集检验按元素计数、重数、位点合法性、ΔL₂ 和 Uiso 触界数执行。它按研究设定使用全占位非氢模型、各向同性 U、固定坐标、中性散射因子与单畴或整数完全重合双畴模型。其他结构的数值精修仍由原生求解器完成。会话中的 `final-audit` 对应原生候选，新模型的独立验证另需预留数据。`agent.zip` 与 `chemistry` 应一起保留。

## 单次决策提示词

`prompts` 目录提供四类英文提示词模板。

| 文件 | 用途 | 来源 |
|---|---|---|
| `01_retry.txt` | 坐标重搜或保留 | `route.py` 的 `guide` |
| `02_swap.txt` | 单畴等重数 C/N/O/F 交换 | `edits.py` 的 `prompt` |
| `03_twin.txt` | 孪晶联合指认和多位点循环置换 | `permutations.py` 的 `instruction` |
| `04_rank.txt` | 遮蔽元素的候选排序对照 | `ranking.py` 的 `guide` |

`PROMPT.txt` 是为本次使用编写的总指令。示例 `recorded.json` 只保留本案例的模型判断，钴例将原批次内的 id 归一为 1。所有原始科学模块位于 `macos/source`。授权和第三方声明见 `LICENSE`、`LICENSING.md`、`NOTICE.md`、`licenses` 及 `macos/source/patches/DIALS-LICENSE`。
