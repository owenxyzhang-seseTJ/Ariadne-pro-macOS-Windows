# 自主实验工具

## HKLF 5 的晶畴贡献

HKLF 5 时以 `ariadne-twin prompt JOB` 得到实际会话提示。用 `config JOB` 将 MCP 入口交给其他客户端，每个案例仅允许一个活跃连接。选用 survey、solve、inspect、repair、relabel、reassess、challenge 和 finish。先读取测量与已提交操作，按证据选择分支。A 以每组末行索引起步，I 使用孤立反射，D 做非负反卷积，P 由重原子子结构生长，J 投影到混合强度，F 允许浮动相位原点或电荷翻转。所有候选回到原始重叠组精修。最终提交冻结后再使用 audit。常规模式最多尝试 3 个不同分支，expanded 从 F 开始可尝试 6 个。complementary 从 R 开始，contrast 从 D 开始。各作业实际分支见 tools/list。修复、元素提案、成对复核和竞争解的额度分别为 2、4、2、1。

## HKLF 4 的两畴接口

首选 `ariadne-twin run`。它为本次作业创建空白会话和只允许 Ariadne 工具的临时客户端，读取本机 Kimi Code 模型配置。若由单独的 Kimi Code 客户端接入，执行 `ariadne-twin config 作业目录` 输出本次作业的 stdio MCP 配置。只启用 `mcp__ariadne__*`，将 `ariadne-twin prompt 作业目录` 输出的全文作为起始请求。每个作业只能连接一个活动客户端。

|动作|用途|额度|
|---|---|---|
|survey|查看候选孪晶律、成分、观测摘要、既有分支与余额|随时|
|solve|选择孪晶律、初始分数、投影、相位或重建策略|6|
|inspect|读取指定模型的周期邻接、几何、对称倍数与位移参数|随时|
|coordinate|指定中心和配位数、距离、形状并重建|3|
|reconstruct|从混合强度差值图移除冲突位点并补峰|2|
|relabel|按相同倍数守恒重排一个或多个元素|5|
|reassess|原模型与修改模型同步释放坐标、位移参数和畴分数|2|
|challenge|用数值交换和组内枚举构造竞争解|1|
|finish|提交已经检查过的候选或标记未解|1|

工具的 `evidence` 记录输入、输出和支持该动作的可观察事实。固定坐标与对称释放后的元素交换均以工作集检验，要求 ΔL₂ ≤ 0.003，触界位点数不增加。在相同多重度内核对计数。选择集用于比较分支，独立留出集在提交后由外部审计程序读取。

## 原位客体接口

通过 survey 检查空骨架和晶畴模型。locate 允许 robust、amplitude、floor 和 intensity 四种权重，每种最多返回四个候选。orientation 比较选定位点在 0.08、0.13 或 0.20 Å² 下的固定取向与独立精修，返回可用于 finish 的试验编号。finish 记录 axis_only、O_plus、O_minus 或 no_guest。后续本地 audit 使用冻结的工作集尺度。

## 决策记录

每次运行先调用 survey 恢复作业状态。程序只接受当前作业提供的分支、候选和字段。外部客户端只需读取 config 和 prompt 命令生成的内容。独立复核使用新的作业目录和连接。对原始或复核结果执行 audit 时，程序会复查冻结坐标和拟合指标。
