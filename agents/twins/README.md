# Ariadne Pro · Twins 2.3.1

AriadneXL 计算结构因子、复原相位并精修候选。Kimi Code 通过 MCP 查看工作集和选择集的反馈，逐步决定下一次计算。工作集用于拟合，选择集用于比较，独立留出集在提交后由本地 `audit` 评估。

## 从安装到第一个结果

**Apple Silicon macOS** 使用 arm64 CPython 3.12。在解压目录运行 `./install.command`，安装至 `~/CrystallographyPrograms/ariadne-pro-twins-2.3.1`。可通过 `ARIADNE_PRO_PYTHON` 选择已有解释器。安装脚本优先复用已有 Kimi Code，也可以通过 npm 安装 2.11.0。

**Windows x64** 使用 64 位 CPython 3.12。在解压目录打开 PowerShell，执行以下命令。安装脚本在当前包内建立独立的 `.venv`。已有科学计算环境时也可设置 `ARIADNE_PRO_PYTHON` 指向其 python.exe。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\install_windows.ps1
.\ariadne-twin.cmd doctor
.\ariadne-twin.cmd demo --out demo
.\ariadne-twin.cmd guest demo/host.json demo/observations.json demo/fixed_pose.json --out fitted
```

下面从安装目录运行 macOS 命令。Windows 中将 `./ariadne-twin` 换成 `.\ariadne-twin.cmd`。所有示例用新目录保存输出。

```sh
cd "$HOME/CrystallographyPrograms/ariadne-pro-twins-2.3.1"
./ariadne-twin doctor
./ariadne-twin demo --out demo
./ariadne-twin guest demo/host.json demo/observations.json demo/fixed_pose.json --out fitted
./ariadne-twin neighbours demo/cards.json demo/candidates.csv --out votes.json
```

这些步骤可离线执行。合成例中的 N₂O 占位为 0.57，骨架构象 A 的比例为 0.42，第二晶畴比例为 0.31。检查 `fitted/profile.json` 的 `models.dual.parameters` 和 `fitted/model.cif`。另一个合成例 `demo/twin.hkl` 的两畴比例为 0.55 与 0.45。

## 连接 Kimi Code

`doctor` 显示可用路由、推理档和本机版本。选择已在 `~/.kimi-code/config.toml` 定义的模型，凭据保存在本机配置或对应环境变量。设置 `KIMI_BINARY` 可指定 CLI 可执行文件，Windows 可使用已安装的 `kimi.cmd`。下列 `run` 命令会向所选模型发送匿名案号、实验参数、候选几何与数值反馈，并使用该服务的配额。

| 模型 | `--route` |
| --- | --- |
| Kimi K3.1 Pro，经 Magpie | `magpie/kimi/kimi-k3.1-pro` |
| GPT-6.3 Astra，经 Magpie | `magpie/codex/gpt-6.3-astra` |
| Kimi K3.1 Pro，官方 | `Kimi For Coding/kimi-k3.1-pro` |

支持 `--effort max`、`high`、`low`，默认 `max`，以 `doctor` 返回的可用档为准。Magpie 使用本机 127.0.0.1 端口，官方提供方使用 `https://api.moonshot.cn/v1`。兼容路由见 [routes.py](shared/routes.py)。`run` 创建临时 Kimi 配置，启用当前作业的晶体学工具。中断后按相同路由和推理档继续，`--timeout` 接收秒数。切换模型请新建一次实验。

### 实测孪晶

```sh
./ariadne-twin prepare --case B03 --hkl example/overlap.hkl --meta example/overlap.json --protocol expanded --out nickel
./ariadne-twin prompt nickel
./ariadne-twin run nickel --route magpie/kimi/kimi-k3.1-pro --effort max
./ariadne-twin status nickel
./ariadne-twin audit nickel
```

[公开样例来源](example/SOURCE.md)中镍配合物的 11,492 次测量含 3,082 次重叠测量。按连通分量划分后，工作、选择和留出集分别含 8,619、1,724 和 1,149 次测量。独立客户端可执行 `config nickel` 获取 stdio 配置，用 `prompt nickel` 获取提示词。每个作业只允许一个活跃的 MCP 会话。

| HKLF 5 协议 | 首次搜索 | 数值路径 |
| --- | --- | --- |
| `standard` | 自选 | A、I、D、P、J、F 中最多选择 3 个不同分支 |
| `expanded` | F | 可遍历全部 6 个分支 |
| `complementary` | R | 正则化非负反卷积与原生实空间起相。加 `--external` 开启 S、H、U、T 四个本机 SHELXT 起点 |
| `contrast` | D | 从工作强度寻找倒易赝对称，在双畴混合振幅约束下逐步放松关系。E、G 使用独立的随机起点区间 |

A 取末行指标，I 使用孤立反射，常规 D 使用反卷积直接法，P 重建重原子子结构，J 投影到混合强度和，F 采用浮动原点或电荷翻转。补充方案的外部程序从 `ARIADNE_SHELXT` 或 PATH 读取，须已在本机安装。候选回到原始混合测量上进行联合精修。

`contrast` 适用于双畴、P −1、各元素整胞计数为偶数的输入。默认每个分支 864 个起点，4 个进程，D、E、G 分别迭代 288、420、196 轮。分别用 `--starts`、`--workers`、`--iterations` 指定。以下合成例使用缩小的搜索预算。

```sh
./ariadne-twin prepare --hkl demo/twin.hkl --meta demo/twin.json --protocol contrast --starts 48 --workers 2 --out centrosymmetric
./ariadne-twin replan nickel --protocol complementary --out nickel-r
./ariadne-twin run nickel-r --route magpie/codex/gpt-6.3-astra --effort max
```

`replan` 原样复制 HKLF 5 输入及分组，候选池、模型会话和决策记录从空白开始。`review` 用于独立化学复核，起点为已锁定候选及其晶畴比例。复核的 `connectivity` 展开周期片段、比较环与拓扑并返回能够缓解对应元素冲突的等计数交换。对同构片段的对应键长使用 0.08 Å 均方根差阈值。

```sh
./ariadne-twin review nickel --out nickel-review
./ariadne-twin run nickel-review --route "Kimi For Coding/kimi-k3.1-pro" --effort max
./ariadne-twin audit nickel-review
```

### 测量格式

- HKLF 4 的五列为 h、k、l、I、σ。保留负强度。按 [sample.json](example/sample.json) 给出晶胞、空间群、平铺化学式、Z 和波长。程序按晶胞度量枚举二阶孪晶操作，合并 Friedel 与 Laue 等价反射，并把各候选操作连接的反射分到同一组。
- HKLF 5 使用 4、4、4、8、8、4 定宽记录，或等价的六列空白分隔格式。负晶畴号表示下一行继续贡献，正号结束本次测量并提供 I 和 σ。保留重复贡献和原始行序。给出 [overlap.json](example/overlap.json) 格式的元数据。支持 2–6 个晶畴，至少 100 个连通分量，每个分组至少 10 次测量。
- `prepare --cif measurement.cif --block 1 --out job` 读取嵌入强度和索引设置。单数据块可省略 `--block`。输入中的坐标和 BASF 不参与初始搜索。

## 原位 N₂O

```sh
./ariadne-twin prepare-guest --host demo/host.json --observations demo/observations.json --config demo/host_settings.json --out in-situ
./ariadne-twin run in-situ --effort max
./ariadne-twin audit in-situ
```

`prepare-guest` 接收空骨架和独立强度。可选配置包括整型孪晶律 `law`、按原子标签指定构象的 `disorder` 和按元素给出的 `dispersion`。程序先拟合空骨架，再从工作集的残差图搜索线性客体，比较四种权重、近邻净距、不同 U 值与两端取向。正方向指向氧端。结论 `axis_only` 用等权双向模型报告分子轴。取向证据见成组重采样的成对 ΔR₁。可重复提供 `--grid file.npz` 加入分子散射表，按命令行顺序命名为 grid1、grid2 等。

已知客体位置可用 `guest` 做条件比较，输入另含 `pose`，定义见 `demo/fixed_pose.json`。量子模块的 `grid` 和 `esp` 需要 PySCF，等势面还需 scikit-image。已有分子散射表和 CP2K 输出可直接使用。

## 输出与复查

- `manifest.json` 记录协议、分组、搜索预算与计算设置。`run/B01/state.json` 保存科学状态，`calls.jsonl` 记录结构化实验动作，`requests.jsonl` 只记录请求状态与路由元数据。
- `finish` 锁定结果。孪晶的 `candidate` 表示已提交候选，`unresolved` 表示未解。数值中断保留 `open`，可在原作业重试同一分支。客体位置收敛后方可提交取向。客体任务另支持 `no_guest`。
- `audit` 核对冻结结果和分组，在工作集尺度上计算留出 R₁ 和 L₂。结合 `audit.json`、`audit_reflections.csv`、`actions.csv` 与 `run/B01/final.cif` 解读。HKLF 5 的 `audit_contributions.csv` 按 observation 关联各畴贡献。相同的晶畴列可从 `identical_domain_columns` 识别，需合并解释其比例。
- [工具接口和额度](docs/agent.md)。安装包中的 LICENSE 和 NOTICE.md 分别列出许可与第三方声明。
