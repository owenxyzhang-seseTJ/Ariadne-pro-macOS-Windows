# 从实测强度到可审计的结构假设

Ariadne Pro 将数值计算和模型决策分开。单次复核从已有结构提出一次元素修正。自主解析从空候选池或空骨架出发，模型能根据每轮观测重新选择计算。两条路径都保留拟合参数和独立留出证据。

```mermaid
flowchart LR
  I[衍射强度与晶胞] --> S[按等价反射和重叠组划分]
  S --> W[工作集]
  S --> V[选择集]
  S --> H[留出集]
  W --> X[AriadneXL 起相与联合精修]
  X --> C[候选结构与局部几何]
  C --> A[Kimi Code 通过 MCP 计划下一步]
  V --> A
  A -->|改变起点、重建或改判元素| X
  A --> L[锁定候选与尺度]
  H --> T[独立审计]
  L --> T
  classDef computation fill:#e2ecfa,stroke:#335f99,color:#192a48
  classDef decision fill:#fae5e1,stroke:#a44942,color:#551e1c
  class W,X,C,V computation
  class A,L,T decision
```

## 运行方式

在 Ariadne Pro 环境中用 `python -m ariadne_xtal` 调用研究命令。Windows 也可用 `.\ariadne-pro-win.cmd`，安装包内可用 `./ariadne-twin`。新建目录的命令会保留已有结果。参阅[安装和示例](agents/twins/README.md)。

| 问题 | 入口 | 主要输出 |
| --- | --- | --- |
| 从重叠测量恢复候选结构 | `ariadne-twin prepare`、`run`、`audit` | CIF、晶畴比例、独立留出 R₁ 与逐反射预测 |
| 检查周期片段与轻元素指认 | `ariadne-twin review` | 独立化学复核与配对精修 |
| 比较有无弱反射时的结果 | `weak` | 分辨率分区的覆盖率、ΔR₁ 及区间 |
| 对遮蔽的轻原子位点排序 | `neighbours` | 排名、特征、邻居身份、距离与票数 |
| 从空骨架定位 N₂O | `ariadne-twin prepare-guest` | 残差图搜索、占位与方向的候选 |
| 对固定轴向进行条件比较 | `guest` | 双取向 CIF、工作及选择结果、已选模型的留出误差 |
| 使用电子密度或周期能量 | `quantum grid`、`esp`、`energy` | 分子散射表、等势面母线和每个翻转分子的电子能差 |

## 孪晶的搜索和决策

HKLF 5 的每次测量拟合各晶畴贡献的强度和。共用反射的测量连成同一组，整组进入工作、选择或审计集。程序直接拟合原始的混合测量。结构因子由 AriadneXL 计算，域比例保持非负且总和为一。检查重叠矩阵的秩和相同列有助于判断哪些晶畴比例可以单独求出。

- [四种计划](agents/twins/shared/protocols.py)统一定义分支和计算预算。[控制器](agents/twins/indexed/branches.py)核对每个候选的组成、工作与选择指标。对元素提案的验收条件为工作集 ΔL₂ ≤ 0.003 且触界位点数不增加。
- [补充起相](agents/twins/indexed/new_phases.py)在工作集上计算带分辨率壳层先验的非负强度估计。原生实空间迭代生成坐标，选择集用于比较候选。
- [赝对称搜索](agents/twins/indexed/contrast.py)寻找近似保持分辨率的二阶操作，使用混合强度投影和稀疏密度约束，再逐步降低对称约束。缓存按实验、网格和晶畴比例复用，候选回到原始测量上做稳健精修。
- `prepare` 选择新协议，`replan` 在相同测量分组上新建空候选池，`review` 从已提交的候选开始独立复核。模型工具只接收当前作业的参数和观测结果。
- 已知 P1 两畴孪晶律时可执行 `python -m ariadne_xtal twin-search --help`，利用 Patterson 初始组装和联合精修。

## 弱反射的配对比较

```sh
python -m ariadne_xtal weak start.cif --work work.hkl --audit held.hkl
python -m ariadne_xtal weak uncut.cif --cut-model cut.cif --work work.hkl --audit held.hkl --threshold 2
```

第一条命令对同一起始结构做两次工作集精修。第二条命令读取分别在完整工作集和截断工作集上得到的结构。两个模型各自在对应工作数据上确定幅度尺度，再在同一留出集上比较。Friedel 对或对称等价反射跨组时程序会报错。

`coverage` 按倒易分辨率排序，统计各四分位内非正强度、低于阈值的正强度和保留反射。`uncut_minus_cut` 给出完整数据相对截断数据的 ΔR₁，负值表示完整数据的留出残差更低。两强度区间共用全部留出振幅之和作为分母，因而贡献相加等于总变化。默认按独立反射轨道进行 10,000 次配对重采样。

## Ariadne k-NN

五近邻是经典机器学习算法。[Ariadne k-NN](macos/source/native/src/ariadne_xtal/neighbours.py) 实现了晶体局部环境的特征编码和跨系列验证。每个遮蔽位点按输入次序保留前五个接触，每个接触以距离和金属指示量表示。金属对应 0.4，缺失接触用 (3.1 Å, 0) 补齐。

```sh
python -m ariadne_xtal neighbours cards.json candidates.csv --out ranking.json
```

输入卡片以 `case` 关联晶体，`contacts` 是形如 `X1 Fe3@2.100 X2@1.410` 的字符串列表。候选 CSV 需要 `id,series,site,one,other,label`，其中 `one` 为要定位的少数元素，`site` 从 1 编号。训练标签只取查询元素对中的元素，排除整个查询系列。按欧氏距离稳定排序，最近五个邻居为 `one` 投票，同票时保持候选原顺序。查询系列可将 `label` 留空，填写全部标签时逐系列交叉验证。

## 原位客体与电子结构

### 空骨架搜索与固定取向

空骨架路径使用 `prepare-guest`。可选的 `disorder` 把构象代码 `1` 和 `2` 作为互补占位，共用位点保留原有占位。程序将两种骨架构象和两种客体取向的复结构因子分别按比例平均，再按晶畴分数叠加强度。工作集残差图用于选择分子中心和刚性轴向，选择集比较不同权重和位移参数。

已知轴向时，下面的 JSON 描述中央氮的分数坐标、指向氧端的笛卡尔向量和各向同性位移参数。长度单位为 Å，位移单位为 Å²。

```json
{
  "pose": {"centre": [0.53, 0.49, 0.505], "axis": [0.36, 0.48, 0.80], "u_iso": 0.13},
  "law": [[-1, 0, 0], [0, 1, 0], [0, 0, -1]],
  "disorder": {"C1": "1", "C2": "2"}
}
```

`plus` 和 `minus` 固定双取向工作模型的尺度、客体占位、骨架构象与晶畴比例。`separate_plus` 和 `separate_minus` 分别重新拟合上述参数。`free` 还优化正向分数。默认选择 `dual`，将共享的中央氮保留一次，两个方向的末端分别写入 CIF。按实验波长提供反常散射修正时，在 `dispersion` 中为 N 和 O 分别指定两个数值 f′ 和 f″。

### 分子散射和等势面

```sh
python -m ariadne_xtal quantum grid --basis def2-tzvp --xc pbe0 --out molecular.npz
python -m ariadne_xtal guest host.cif observations.hkl pose.json --grid molecular.npz --out molecular-fit
python -m ariadne_xtal quantum esp molecular.npz --out equipotentials.json
```

在支持 PySCF 的环境中安装 `python -m pip install './macos/source/native[quantum]'`。电子密度沿 N–N–O 轴取样，N–N 与 N–O 的键长分别为 1.128 与 1.184 Å。计算检查零角散射为 22 个电子，并记录独立频率点的插值误差。等势面输出为 ±0.01 原子单位的径向母线，绕 z 轴旋转即可重建三维曲面。逐点核对电势的默认容差为 10⁻⁵ 原子单位。

### 周期单点能差

```sh
python -m ariadne_xtal quantum energy plus.out minus.out --flipped 2 --temperature 170
```

输入为晶胞、组成、电子结构设置和骨架构象一致的两个 CP2K 单点输出。每个输出应含一次收敛的总能量和正常结束标记。按实际反转的客体数归一化，输出 (E₊ − E₋) 每摩尔客体的 kJ 数和 |ΔE|/RT。取向占位的衍射证据来自独立的精修与留出比较。

## 验证与复现

见[工具包验证命令](agents/README.md)。[原生测试](macos/source/native/tests/test_research.py)覆盖留出隔离、配对比较和分子散射。[端到端测试](agents/tests/test_protocols.py)使用公开测量及合成数据。运行安装包中的 `demo --out demo` 可在本地生成合成输入。
