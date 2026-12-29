# Atmospheric neutrino tomography of mantle provinces and plumes

本目录是论文的独立计算程序。解压后在本目录运行 `run.py`，无需 Git 或其他工程的源代码。默认模式从随附的派生数据复算。物理输入、完整事例率批次和绘图另有独立检验入口。所有生成模式都在临时目录或新目录工作。

## 冻结数据的复算

使用 Python 3.11 以上、NumPy 和 SciPy。验证使用 Python 3.12.13、NumPy 2.4.6、SciPy 1.18.0。请保持 Python 断言开启。

```sh
python3 -B run.py
python3 -B run.py --batches /data/nominal
python3 -B run.py --batches /data/nominal --centered-batches /data/centered
```

第一条命令先按独立清单 `BASELINE.sha256` 校验固定输入和基准数值，再校验全包 SHA-256 清单，重建基准站网与约束检验，另算次优双站、三站联合过线功效、扣除逐深度均值后的站网，复核非线性拟合轨迹、截面和振荡对照、低阈值积分及收敛表。比较浮点结果时一般用相对容差 1e-7、绝对容差 1e-8，排除更优双站的质量分辨率为 1e-6 Gt。完整论文目录会检查两种语言的源文件，若具备 PDF 与 Poppler，还会检查成品。程序单独发布时明确跳过论文检查。PASS 只适用于本次实际执行的项目，不代表重新传播了所有射线。

后两条命令需要另外提供归档的原始速率。每个目录含 239 个批次，文件名从 `batch_00000.npz` 到 `batch_19040.npz`，编号每次增加 80。

| 参数 | 归档目录须提供的文件 | 入口检查 |
|---|---|---|
| `--batches` | 基准批次。可另附 `config.json` | 若附配置，核对其 SHA-256。未提供时仅跳过基准配置检查，仍逐批核对摘要、内嵌标识、坐标和速率。基准控制数据随程序提供。 |
| `--centered-batches` | 扣均值批次、`config.json` 和 `control.npz`。须同时指定 `--batches` | 缺少配套文件时在拟合前列出缺失项并停止。配置摘要、控制文件标识、逐深度均值和控制站坐标必须与冻结数据相符。 |

基准检查核对站点、七个模板的速率和 Fisher 矩阵。增加扣均值批次后，用两列扣均值速率和同站三列地幔柱速率在全部 19,105 条记录重新求和。以摘要和坐标确认跨文件对应关系。扁平化的逐射线 12 扇区速率按天顶、方位、能量、末态类别排列，最后一轴变化最快。

## 原始资料与独立传播

`/data/inputs` 表示外部输入目录。其相对路径和摘要由 `GPU_INPUTS.sha256` 指定，水深格网随包提供。另查原始数据时需要 `SOURCES.sha256` 中的文件。程序只从该目录读取数据。GPU 模式需要 NVIDIA CUDA 和 CuPy，验证环境使用 CuPy 14.1.1。绘图还需 Matplotlib、地震输入和 Natural Earth 海岸线。

```sh
python3 -B run.py --inputs /data/inputs --sources
python3 -B run.py --inputs /data/inputs --gpu-check
python3 -B run.py --inputs /data/inputs --profiles /data/new_profiles
python3 -B run.py --inputs /data/inputs --scan /data/new_scan
python3 -B run.py --inputs /data/inputs --lateral /data/new_centered --batches /data/nominal
python3 -B run.py --inputs /data/inputs --figures /data/new_figures
```

- `--sources` 从 NetCDF 格网重建 SEMUCB-WM1 和 S40RTS 模板，核对 65,160 个 ETOPO1 节点、八套设施通量、480 条 PREM 弦的交点、密度及电子丰度。独立计算质量和转动惯量。地形可追溯到一度 CSV 节点表，通量可追溯到通用通量表和 HKKM 文件。程序不反推更早的降采样过程，也不重新训练通量模型。
- `--gpu-check` 对八个控制站直接演化，并和逐段插值法及随附速率比较。另用 CPU 对角化核对球对称基准。包含通量与七设施截面对照。
- `--profiles` 从线性泊松拟合端点出发，重新传播组合密度场。固定站址与份额，对两省分别设零，其余四个振幅局部拟合。另重算三个低阈值样例的 6 点和 24 点积分，以及固定布局下截面、混合参数和排序的四种变化。
- `--scan` 从输入重新传播 20 km 步长上限的基准和逐深度扣均值两套全球格网。前者输出到 scan，后者输出到 lateral 及同级的 lateral.npz、lateral.json。包括直接传播控制与站网证书。需预留数十 GB 空间和足够的 GPU 时间。新运行有独立的配置记录和批次摘要。两套格网均核对单站坐标、最优双站与站网的坐标及对应份额、逐省质量、对偶权重、可达值与下界、双站相对差。站点顺序可置换。若出现支持点不同的等价候选解，停止并保留原结果，另查等价性。
- `--lateral` 使用另行提供的基准速率批次，重算扣均值扫描。每个深度分别减去两省模板的球面平均，保持三个干扰列原值。控制站还在格点上先扣均值，再作独立逐射线直接传播。
- `--figures` 在新目录内重绘并检查八份 PDF。若上级目录含论文的 `figs/` 且可用 Poppler，再比较文件名、提取的文本、渲染尺寸和 168 dpi 下逐像素差异。差异超过总像素的万分之一会报错。单独分发或缺少依赖时明确报告跳过对照。此检验不能代替图中物理量的核算。

## 解的等价性与复核范围

归档重放和新扫描都按坐标核对求解器返回的站点。约束拟合、逐箱速率读取、模拟和诊断以参考方案的坐标顺序为准，使用本次求解的数值。交换双站顺序时，名义份额和 50%、90% 功效对应的首站份额都取补数。站网各站的权重、水深和对偶评分随坐标一起移动。拟合端点的 `sites` 与 `w` 也按站点配对。重复站点、站点集合改变或只交换权重都会导致验收失败。

这种换序只适用于方案记录。速率数组的坐标轴、模拟抽样顺序、目标省次序、全局候选排名、模板列和末态分箱均保持固定。原始数组和控制站的坐标仍须逐行一致。

`--batches` 和 `--centered-batches` 专用于已归档的速率。它们同时验证内容摘要和生成标识。新执行 `--scan` 会保存本次程序、库版本和输入所确定的新标识，在生成流程内直接验证站点、分配与上下界。即便物理结果相同，新标识也可能不同。请保留各自配置和摘要，不能混用新旧批次。水深检验从一度节点表开始，通量检验从通用谱表和指定的 Honda 表开始。

`--profiles` 核对六个零假设在初始端点与重新拟合后的全部五项振幅、站点、步长、轴序、PREM 基准率与逐箱偏移。相对与绝对容差依次为振幅 (2e-5, 2e-6)、基准率 (1e-9, 2e-11)、偏移 (2e-5, 2e-10)。被检振幅必须严格为零。程序另查每次更新、局部收敛与最终质量，允许不同数值库有不同迭代次数。

在本目录运行 `python3 -B -m unittest discover -s validation -p 'test_*.py'` 可检查两套布局的全部等价排列、故意错配、非线性端点变动及配套文件缺失。测试还会将换序后的解送入实际拟合、模拟、诊断和功效计算并与归档结果比较。测试在内存或临时目录中运行，无需 GPU 和外部批次。要核验两套实际批次，请运行上面的第三条命令。完整论文目录的检查另外逐格比较中英文 11 张表的数值，包括首列、整数、正负号和指数，并对关键文字限定进行专检。文字检查只覆盖指定表述。

## 数值来源与复现范围

- `network/frozen/sem.json` 和 `network/lateral.json` 给出五振幅基准和扣均值的单站、双站、任意站数最优解。质量单位为 Gt，时间为 30 年。`network/design.py` 求解，`network/verify.py` 对全格网核对双站排除与任意站数下界。`network/runner_up.py` 单独放宽筛选阈值以验证第二名。
- `network/power_layout.py` 用两种正态积分和泊松抽样校验固定布局的同时检出功效。`power/` 对照真值、拟合形状和符号限制。`validation/rates.py` 将夏威夷投影损失与固定、撤站对照分开。`network/refit.py` 和 `network/variants.py` 各自提供重新传播和从已保存速率复核的入口。
- `outputs/semucb_global_grids.npz` 是 U 响应全地球比较的外部冻结派生输入。`network/comparison/sectors.npz` 和 `network/comparison/grid.npz` 是表 S7 在 PREM 原分层、各段不细分时的全网 U、扇区平均和逐射线对照输入。随包提供这些矩阵以复算排名和证书。主扫描不从头生成这三份输入。其余设施、结构和响应对照的派生量保存在 `outputs/` 与 `network/comparison/`。绘图使用相应的冻结数据。
- `GPU_INPUTS.sha256`、`SOURCES.sha256`、`program.sha256` 和 `SHA256SUMS` 分别记录预处理输入、额外来源、程序和交付目录。作者的派生数据和程序可按合理请求提供，第三方数据遵循原许可。

### 输入与冻结表的读法

归档的 `config.json` 用 SHA-256 关联到每批的 token。基准和扣均值归档分别使用 `network/frozen/batches.sha256` 和 `network/lateral.sha256` 核对批次内容。只有基准归档允许省略配置文件。新生成的扫描有自己的记录。

- 地震模板沿原始深度轴计算。S40RTS 含 287 个从 25 到 2885 km 的等间距点、24.4 与 2891 km 端点及 7 对额外点。每对为 z 和 z + 0.01 km，z 取 80、220、400、600、670、771、2741 km。`--sources` 同时核对完整的 303 项深度轴与输入文件。
- `mixing.E_AN` 和 `detector.E_AN` 是传播和通量采样点。30 个能量箱的边界取 `facilities.E_EDGE`，在 0.3 到 100 GeV 间按几何级数分隔。12 扇区速率按天顶、方位、能量、末态类别展开，适用于 `control.npz` 和 `support.npz`。
- `scripts/physics/observable_names.py` 解释两份只读表的字段。`semucb_roadmap_results.json` 的 `core_crossing` 指重建箱 $\cos\theta_z<-0.8$，其中包括只穿地幔的轨迹。新输出以余弦阈值命名。`referee_checks.json` 内 PDG2016 与 PDG2024 键分别对应正文的示例基准和混合参数组，具体数值见附录。绘图、验收与新计算使用 reference 和 hybrid 名称。
- 表 S4 取 `outputs/profile_endpoints.json` 的直接传播值。`referee_checks.json` 中相应近似值只作诊断。表 S7 用全格网重选站址，`network/comparison/controls.json` 仅作控制站检验。表 S8 各行独立重选站址和份额。

## 物理量与统计口径

- `validation/rates.py` 用 13 个站的直接法矩阵重建五项 U 统计量，再与未细分弦段格网比较。65 个相对差均以各自直接法积分值的绝对值为分母。逐射线控制站另以 Fisher 对角元的几何平均归一化矩阵元差。
- 地点谱对照在每个能量用一个共同因子重标定通用上行谱，保留味、正反中微子比例和天顶形状。它只检验谱权重。密集冰阵列在同一末态内相加正反中微子的事例数，电子与缪子末态分别分箱。单设施的单项检验只注入该项，分组和七设施合并的五模板检验注入全部五项。南极在合计中只保留 Upgrade。
- 站网目标为使两省各自的名义门槛都达到要求的最小总靶质量。双站超额以同一情景不限站数的最小值为分母。三站是无界基准下的一个达到解。
- `power/paired.py` 保留冻结字段 `power`，它表示两项带符号统计量在同一次实验中都超过 +3 的概率。形状失配时使用相同阈值，未按相同实际误报率重新校准。`local_null_tails` 对应各自缺一省、其他真值为一的边际尾概率。程序另从逐箱投影核对这两个零假设。匹配模型的同时误报率上界只在模板匹配时检验。
