# 2026 APMCM A 题论文评审（独立终审）

**评审对象**：`paper.pdf`（108 页；正文 25 页 + 附录 81 页）、`problem.txt`、`spec.txt`、`figs/`。  
**页码约定**：下文 PDF 页码按 `paper.pdf` 实际页序；p1 为摘要页，p2 为目录，p3 为正文第 1 页（正文第 b 页 = PDF p(b+2)）。  
**核实边界**：只依据本文件夹可见内容；原始数据、代码运行、外部网页、提交系统状态未核实，相关处标注“无法从稿件核实”。

## 一、综合分与奖项

**综合分：87/100。最可能奖项：一等奖（First Prize）。**

**一句话**：最强点是把“地图—面积区间—等级概率—排名区间—随机优化”串成一条可检验的不确定性链，并用 20 个 hold-out 场景和事后新闻做了诚实的反向检验；最大扣分点是主 U-Net 在跨区并不占优（scene-normalized threshold 在 Dongting→Poyang 为 0.85，高于 7-channel 的 0.740），而 P3 的 135 km² 是 130.0×1.04 的外推值，不是 50.7 [38.7, 62.6] 的样本估计。

**评分拆分**（供对账）：

| 维度 | 分数 | 理由 |
|---|---:|---|
| 题面覆盖与完整性 | 19/20 | 五问与信件均有交付；Q4 的综合指数未显式含 A/grade |
| 模型与算法 | 25/30 | U-Net、PPI、Olofsson、Jenks、两阶段 MILP 都到位；主模型跨区不占优 |
| 验证与不确定性 | 17/20 | P1/P2 验证扎实；P3 净增加无区间、labeller 敏感性未进 CI |
| 写作与图表 | 17/20 | 结构清楚、图表专业；Fig 13/15 偏小、目录/页眉有小问题 |
| 创新与实用性 | 9/10 | 不确定性传播链与“事后打脸”段落很有价值 |
| **合计** | **87/100** | |

## 二、逐问核对（Q1–Q5）

| 题号 | 题目点名要求 | 论文实际交付 | 判定 / 缺口 |
|---|---|---|---|
| Q1 | 预处理；独立样本评估；新增面积误差、相对面积误差、空间重叠；不同地表 FP/FN 对面积的影响；关键因素 | 7 通道 U-Net（B,G,R,NIR,SAR,NDWI,NDVI）；spatial block CV + cross-region；F1 0.887、IoU 0.797、δ=-7.6%、boundary F1 0.654；K-means 五类分解 FP 65.8/FN 137.1；四因素 | 量齐备；但“fusion is essential”与 Table 4 自相矛盾，CV 无 buffer，摘要用 seed 0 |
| Q2 | 多源融合；提高新淹没面积精度、降低面积误差；四级强度；面积/比例阈值；误差对分级影响 | C45 多事件模型；PPI/Olofsson 面积修正；Jenks 1.19/5.66/29.4%；logit 残差 Monte Carlo，ECE 0.068 | 量齐备；但 0.755→0.804 口径不一致，area 仅作 cap，PPI“halves”过度 |
| Q3 | 应用 P2；独立研究区；前后影像；原有水体/新增淹没；新增面积、净增加、占比、空间分布 | 2264 km²；B=374.0、T=421.8、G=91.7、L=43.9、net=47.7；4.0%/2.1%；Fig 10；样本 50.7 [38.7,62.6]；合计 130/135 | 量齐备；但 91.7/50.7/135 口径未对齐，net 无区间，labeller 124.0 未进 CI |
| Q4 | 基于 P3；人口/建筑/道路/医院/避难所/地形；独立单元；A、r、强度为核心 + 人口/设施暴露 | 16 镇；WorldPop/OSM/医院/POI；H/E/V、R、6000 MC；Table 8、Fig 13 | 基本齐备；R 未显式含 A/grade，只列 7/16 镇，验证弱，12 vs 6 |
| Q5 | 选一个任务；决策时点/目标/需求/资源/约束；模型；识别与评估结果直接进入；致主管部门信 | 避难所选址+疏散；两阶段随机 MILP；9 场景+20 hold-out；A/B/C；K=20/30；信件 | 量齐备；W_U/W_B 未论证，25 vs 15、171 vs 333 未解释；信件强 |

### Q1：识别模型与误差分解

题目要求交付：预处理、识别模型、独立样本评估，重点是新淹没面积的估计误差、相对面积误差、空间重叠，并分析不同地表下 FP/FN 对面积估计的影响和关键因素。

论文交付：7 通道 U-Net（随机初始化，只用附件 1），spatial block 5-fold CV 与 Poyang↔Dongting 跨区迁移；OA 0.957、precision 0.924、recall 0.853、F1 0.887、IoU 0.797、Kappa 0.861、boundary F1 0.654；聚合面积误差 δ=-7.6%（三 seed -8.8±1.3%）；K-means 五类分解（FP 65.8 km²、FN 137.1 km²、净 -71.3 km²）；四因素（SAR 辐射差异、边界/小斑块、灾前地表、标签噪声）。这些点名量都在，且分解是精确的（ΔA=Σa(FP_k−FN_k)），这是加分项。

主要问题：
- **“fusion is essential”不成立**。Table 4（PDF p7）显示 optical-only 在 Poyang→Dongting 为 0.83/+4%，高于 7 通道的 0.755/-25%；scene-normalized threshold 在 Dongting→Poyang 为 0.85/+19%，高于 7 通道的 0.740/+56%。主模型只在 CV 和“两向平均”上占优。详见 A1。
- **CV 没有 buffer**。0.25° block 的相邻 fold 只隔一条边，洪水连续，空间自相关会高估 CV；没有 1-tile buffer 的说明（PDF p8）。详见 B13。
- **摘要用 seed 0 的 0.887**，正文三 seed 均值是 0.875±0.010（PDF p1 vs p8）；差 1.2 SD，摘要未注明。详见 A6。
- **K-means 类不是外部土地覆盖产品**。作者诚实说明“named interpretively from their spectra”（PDF p9），但题目要求“different land-cover conditions”；用外部土地覆盖产品复核会更稳。
- **“over all test tiles”口径不清**。A=933.3 km² 若是 200 个 test tile（约 984 km²），就是 95% 的 test 面积，与 Fig 3 的 1.1–54% 淹没比例不符；更合理的解释是 1000 个 tile 的 out-of-fold 预测（933.3/4920=19%）。应写明。详见 B9。

### Q2：融合、面积修正与分级

题目要求交付：针对 P1 表现差/不确定性高的情形做多源融合与模型改进；提高新淹没面积精度、降低面积误差；用新增面积及其占比建立四级强度划分并给出阈值；分析面积误差及不确定性对分级的影响。

论文交付：三类改进（地形、SAR 纹理、多事件数据）的消融；C45（外部事件+源湖，Hefei 验证）；PPI/分层 PPI/Olofsson 面积修正；Jenks 断点 1.19%/5.66%/29.4%；logit 残差 Monte Carlo 给出等级概率与误分类概率（ECE 0.068）。结构完整，方法选择（PPI、Olofsson、Jenks、logit 残差）都合理。

主要问题：
- **0.755→0.804 是单向基线 vs 两湖平均**。baseline 的两湖平均是 (0.755+0.740)/2=0.7475；C45 是 (0.765+0.844)/2=0.8045。分方向看，Dongting 只从 0.755 升到 0.765（+0.010，小于 0.016 SD），Poyang 从 0.740 升到 0.844（+0.104）；C45 的 Dongting 面积误差 -29.8% 还比 baseline 的 -25% 更差。所谓“cross-region gain”主要是 Poyang 的 gain。详见 A6。
- **area 只作 cap**。四级划分的阈值全部由 r 定义，A 只通过“A_c<1 km² 压到 II 级”进入；题目说“area or proportion thresholds”，比例阈值本身合规，但 1 km² 是新的假定参数，未列入 Table 1、未做敏感性（PDF p13）。详见 B5。
- **tile 尺度的断点直接用于镇尺度**。4.92 km² 的 tile 上 A 与 r 共线，但 80–350 km² 的镇不共线；作者承认并改用 r 为主，但四级阈值没有在镇尺度重新校准（16 个镇也不够），grade IV 在 Hengzhou 实际没有出现。这是概念上的尺度错配，至少要在文中明确“thresholds are tile-calibrated, town application is indicative”。
- **PPI“halves”过度**。PDF p12 写“PPI halves the error of sample-only estimation”；在 n=30 时，Fig 7 的 sample-only 约 30.5%、PPI 约 18.5%（1.65×），只有 n=100 才接近 2×。主实验用的是 30 tiles，所以这句话应改为“at n=100 it roughly halves; at n=30 it reduces RMSE from about 30% to 18% in Dongting”。
- **1000 pixels vs 30 full tiles 不是同一工作量**。30 个 tile 是 1.97M 像素；1000 个点与 30 个 tile 的“beat”是必然的，不能说明 Olofsson 更高效。公平比较应是 1000 点 vs 30×1000 点，或 30 tiles vs 30 tiles 的 PPI。详见 C8。
- **C45 的 Dongting 面积误差变差**。P2 的目标是“reducing area estimation errors”，但在 Dongting 方向 C45 从 -25% 变成 -29.8%，靠 PPI 事后修正；模型本身没有达到目标。这一点应在 P2 的结论里明说，而不是只用 F1 平均掩盖。

### Q3：Hengzhou 新增淹没

题目要求交付：把 P2 模型应用到 2026 年 7 月 6 日前后 Hengzhou 洪水；独立确定研究区；选代表性前后影像；识别原有水体与新增淹没；定量计算新增面积、净增加、占比；给出空间分布。

论文交付：108.95–109.55°E、22.55–23.10°N，约 3840 km²；LT-1B（6 Jul 18:41、11 May 同轨道）、Jilin-1（6 Jul ≈19:45）、GF-3B/C、Sentinel-2、BC5/HTSC；水体收支 B=374.0、T=421.8、G=91.7、L=43.9、net=47.7、G/2264=4.0%、net/2264=2.1%；Fig 10 空间分布；928 km² 框内样本估计 50.7 [38.7,62.6]；合并 Jilin-1 后 130.0 km²、修正后约 135 km²。点名的量都在，空间分布图质量高，时间序列（Fig 11）也支持“短历时洪水”的判断。

主要问题：
- **四个面积口径没有对齐**。91.7（LT-1B 图）、50.7（928 km² 框内设计估计）、95（91.7×UA/PA，指示性）、130（合并图）、135（130×f）。91.7+40.5+9.3=141.5，不是 130.0；重叠量 11.5 km² 没有给出。50.7/928=5.46% 与 91.7/2264=4.05% 不同，说明框不是全区的随机子集；把框内率外推会得到约 124 km²，而不是 95/135。详见 A2。
- **净增加 47.7 没有不确定性**。Table 6 的 118.5 km² uncertain wet→dry 和 74.2 km² uncertain dry→wet 是未定类；“exactly balanced”只是记账恒等式。若 118.5 实际是退水，net=-70.8；若 74.2 实际是新增，net=+121.9。Q3 点名的“净增加”只有点估计，没有区间，这是最实质的缺口。详见 A3。
- **labeller 敏感性 124.0 未进 CI**。两个标注者单独给 52.4 或 124.0 km²，而摘要的 CI 上限是 62.6；124.0 在 CI 外。这不是说 124.0 是点估计，而是说 CI 只条件于裁决标签，低估了总不确定性。详见 A4。
- **UA/PA 是否按层加权未说明**。S1–S3 的抽样率 1.5–1.8 点/km²，S4a/S4b 只有 0.20–0.26，相差 6–9 倍；若 81/78 是 310 点的简单比例，会被过采样拉高。这个 81/78 又是 f=1.04、P4 面积修正、P5 demand 的起点。详见 A5。
- **“pre-existing water” 374.0 与 persistent 211.6 的关系要讲清**。374.0 包含 118.5 未定 wet→dry 和 43.9 已退水；真正两期都是水的只有 211.6。题目要求“identify pre-existing water bodies”，读者会把 374.0 当成原有水体；应明确“B is the pre-flood water class including uncertain and receded pixels; persistent water is 211.6”。

### Q4：区域评估

题目要求交付：基于 P3 的新增淹没；获取人口、建筑、道路、医院、避难所、地形等公开数据；独立确定评估单元；建立以新增面积、淹没比例、淹没强度为核心，并考虑人口与关键设施暴露的综合评估模型。

论文交付：16 个镇为单元；WorldPop 2025、OSM 道路、45 家医院/卫生中心、POI（学校/医院/诊所/村委会）、333 个村多边形合成的镇界；H（r）、E（P_flood+50×facilities）、V（lost hospital access），R=H^a E^b V^c；6000 次 Monte Carlo 给等级概率和排名区间；Table 8、Fig 13。评估框架完整，不确定性传播到排名区间，这是加分项。

主要问题：
- **R 没有显式含 A 和 grade**。题目说“takes newly inundated area, inundation proportion, and flood inundation intensity as the core indicators”；论文的 R=H^a E^b V^c，H=r，grade 只在 Table 8 单独报告。作者论证“H=r 避免重复计算 area，area 已驱动 E”；但 E 也随淹没面积增加，重复计算没有消除。按题面字面，综合模型应至少把 grade 作为一个因子，或明确说明 A/grade 通过 H 和 E 进入。详见 B3。
- **1 km² cap 是未列出的假定参数**。PDF p13：“units with corrected area below 1 km² are capped at grade II”。这个阈值不在 Table 1，也没有敏感性；它会把小面积高占比的镇压到 II 级，可能改变 Table 8 的 grade。详见 B5。
- **验证弱**。PDF p19–20：“the top five capture four (Xiaoyi is sixth) and the top six all five. Exposed population alone also hits four of five but misses Maling”。5 个官方镇、16 个候选，top-6 全中不是强验证；baseline 也中 4/5，复合指数的增量价值主要是把 Maling 从第 6 提到第 5、Taoxu 从第 5 提到第 3。没有 formal metric（precision@k、AUC、rank correlation），无法判断改进是否显著。详见 B4。
- **只列了 7/16 个镇**。Table 8 是“first seven of 16 towns”，其余 9 个镇的 A_c、r、grade、P、rank interval、R 都没有；Fig 13a 只有 rank，没有数值。作为“regional assessment”，应给全表或至少附录全表。详见 C10。
- **“12 combinations”与 3×2=6 不符**。PDF p18：“Setting this weight to 0, 25 or 100 and the coefficient 0.5 in Eq. (7) to 0 or 1 leaves the top six towns unchanged across all 12 combinations”。3 个权重 × 2 个系数 = 6；除非还有第三个因素（例如 50/100/200 m 路阈值，3×2×2=12）未写出。详见 B1。
- **建筑与地形没有进入 P4**。题目列了 buildings、terrain“as needed”；论文用人口和设施代替建筑暴露，用道路通行时间代替地形，均未说明为什么不需要。这不是硬性缺项，但“comprehensive”会被打折。

### Q5：救援优化与信件

题目要求交付：从避难所选址、物资分配、路径规划、居民疏散中选一个任务；明确决策时点、优化目标、需求估计、可用资源、约束；建立模型；确保影像识别与灾害评估结果直接进入救援决策；给当地应急管理部门写信，提出遥感监测、灾情更新、资源科学配置的可操作措施，并说明实施条件与适用范围。

论文交付：避难所选址+疏散分配；决策时点 2026-07-06 傍晚；两阶段随机 MILP（第一阶段开避难所，第二阶段分场景分配）；9 个优化场景（3 图 × 3 路阈值）+ 20 个 hold-out 场景；A（无遥感）、B（单图）、C（含不确定性）三种策略；K=20/30；容量/船只敏感性；Table 9/10、Fig 15；一封 1.5 页的信，含 5 条建议、触发条件、职责/时限、现场清单、数据更新、适用条件。Q5 的点名项都在，信件是全篇最好的部分之一。

主要问题：
- **hold-out 不是独立事件**。20 个场景是对同一决策图的随机扰动（base patch 0.85、edge patch 0.5、road threshold U(30,250)），不是新的洪水事件；C<B<A 的排序可能部分来自场景生成器与决策图的同源性。作者用 8 月 14 日新闻（Yunbiao No.2 Middle School 被淹）做了一次真正的 out-of-sample check，这是很好的补充；但 hold-out 本身不能替代独立事件验证。详见 B11。
- **W_U/W_B 没有论证**。PDF p22：W_U=10^4 person-minutes、W_B=240（4 小时）。1 个未安置者 = 10,000 人·分钟 ≈ 111 人各走 90 分钟；这个权重完全决定 unsheltered 与 travel time 的权衡，但不在 Table 1，也没有敏感性。详见 B7。
- **25 vs 15 个避难所**。PDF p21：“restricting each village to its 25 nearest shelters reachable within 90 min”；PDF p22：“B_i holds the 15 nearest candidate shelters within 15 km of village i”。两个集合的关系（road vs boat）没有解释。详见 B6。
- **171 vs 333 个村**。P4 用 333 个村多边形合成 17 镇（PDF p18）；P5 用 171 个村/社区作为需求单元（PDF p21）。是否只保留有人口/被淹的村？没有说明。详见 B6。
- **无遥感先验 0.3/500 m 未测试**。PDF p20：A 策略“demand from a prior of population within 500 m of rivers ×0.3, rescaled to the same total, intact roads”。0.3 和 500 m 是假定参数，不在 Table 1，也没有敏感性；A 是“value of remote sensing”的基线，基线设得强弱会直接影响 3,140/1,879 的结论。
- **信件的 200 mm/24 h 触发值没有来源**。PDF p24：“we propose 200 mm in 24 hours”。这是建议值，可以提，但应说明依据（例如本次 413–565 mm/24 h 的量级、当地预警标准），否则显得随意。

## 三、技术硬伤与数值对账

### A. 重大（影响结论可信度）

**A1（重大）主 U-Net 不是跨区最优，“fusion is essential”与 Table 4 自相矛盾。**  
位置：PDF p7 Table 4、PDF p8 §4.4、PDF p10 §5.2。Table 4 原文：`Threshold, scene-normalized ... Dongting→Poyang 0.85 / +19%`；`U-Net, 7 channels (main) ... 0.740 / +56%`；`U-Net, optical only ... Poyang→Dongting 0.83 / +4%`；`U-Net, 7 channels (main) ... 0.755 / -25%`。也就是说：在 Dongting→Poyang 方向，一个无训练的 scene-normalized threshold 比主模型高 0.11 F1、面积误差好 37 个百分点；在 Poyang→Dongting 方向，只用预灾光学的 U-Net 比 7 通道主模型高 0.075 F1、面积误差好 29 个百分点。主模型只在 CV（0.887）和“两向平均”上占优。正文却写 `Fusion is essential: SAR alone over-estimates by 26% ... while optical alone already reaches F1 0.78`（PDF p8）。这句话用 SAR-only 的坏结果证明融合必要，但 Table 4 同时给出 optical-only 在 Poyang→Dongting 0.83/+4%，比 7 通道更好；逻辑不成立。后果：P2 的“更准确、更可靠”以及 P3 的模型部署理由都被削弱；P3 自己也承认 `same-orbit change detection outperforms the transferred model in hilly terrain`（PDF p14）。建议：要么在正文加一段“为什么仍然保留 U-Net”（地图细节、多事件稳健、P3 融合），要么把 threshold/optical-only 作为 P2 的正式 baseline 并报告每方向最优模型；不能只用 CV 平均掩盖跨区劣势。

**A2（重大）P3 的 91.7 / 50.7 / 130.0 / 135 km² 是四个不同口径，稿件没有对齐。**  
位置：PDF p15 Table 6、PDF p16 §6.5、PDF p14 §6.4、PDF p1 摘要。数字：LT-1B 变化检测 G=91.7 km²（2264 km² 内，4.0%）；928 km² 抽样框内样本估计 50.7 [38.7,62.6]；合并 LT-1B 与 Jilin-1 的制图 130.0 km²；`about 135 km² after Section 7 correction` = 130.0×1.04。问题有三：

1. 91.7+40.5+9.3=141.5，不是 130.0；稿件没有给出 Yunbiao/Maling 与 LT-1B swath 的重叠量（按差额应为 11.5 km²），读者无法复算。
2. 抽样框的淹没率是 50.7/928=5.46%，而 LT-1B 全区是 91.7/2264=4.05%；若把框内率外推到全区，得到约 124 km²，而不是 95 或 135。这说明 928 km² 框不是全区的随机子集（它是高分参考影像覆盖的洪水核心），A4 的“accuracy holds elsewhere”不能直接支持面积外推。
3. 95 km² 是 91.7×0.81/0.78；135 是 130.0×1.04；两者都不是 50.7 的样本估计。摘要把 135 写成 `corrected new inundation across the study area`，但没有区间，也没有说明它是 map×factor 的外推；读者会把 135 与 50.7 当成同一口径。

建议：加一张“scope—estimator—interval”对账表，明确 91.7（图）、50.7（框内设计估计）、95（图×UA/PA，指示性）、130（合并图）、135（合并图×f，指示性）；把 135 改成 `about 135 km² (indicative extrapolation; the design-based estimate in the 928 km² frame is 50.7 km² [38.7, 62.6])`。

**A3（重大）净增加 47.7 km² 没有不确定性，且对 118.5 km² 的 uncertain 类高度敏感。**  
位置：PDF p15 Table 6。原文：`Uncertain wet→dry (kept as water) 118.5`、`Uncertain dry→wet (kept as dry) 74.2`、`Net increase T−B=G−L 47.7`。所谓 `exactly balanced water budget` 只是把未定类按灾前状态记账的恒等式 T=B−L+G，不是验证。若 118.5 km² 的 wet→dry 实际是退水，则 L 增加 118.5，净增加变为 47.7−118.5=−70.8；若 74.2 km² 的 dry→wet 实际是新增，则净增加变为 47.7+74.2=+121.9。也就是说，Q3 点名的“净增加”在 −70.8 到 +121.9 之间，稿件只给 47.7 一个点，且没有 CI。50.7 [38.7,62.6] 是框内 G 的抽样误差，不是 net 的区间；net 的分母还是 2264 km²，与 928 km² 框不同。建议：在 Table 6 下加一行“net under alternative treatment of the uncertain class: −70.8 to +121.9 km²”，并在正文明确 `the reported 47.7 km² is conditional on keeping both uncertain classes at their pre-flood state`。这是 Q3 最实质的缺口。

**A4（重大）标注者敏感性 124.0 km² 远大于报告的 95% CI 上限 62.6 km²。**  
位置：PDF p14 §6.4、PDF p1 摘要。原文：`Results depend on the labeller: either labeller alone gives 52.4 or 124.0 km², driven mainly by 16 edge-band points...`；摘要只给 `50.7 km² [38.7, 62.6]`。如果两个标注者都是按同一份 written rules 独立标注、κ=0.65，那么“用哪个标注者”就是与抽样误差同级的随机来源；124.0 落在 CI 外，说明 95% CI 只条件于“裁决后的标签”，不是“含标注者不确定性的区间”。这不是要求把 124.0 当成点估计，而是要求报告“labeller-inclusive”的区间或至少把 52.4–124.0 作为敏感性范围写进摘要/结论。否则 P4 的 f=1.04、P5 的 demand 都被一个过窄的区间支撑。建议：在摘要加一句 `the 95% interval reflects sampling error only; using either labeller alone gives 52.4 or 124.0 km²`；在 §6.4 加一个 `labeller × stratum` 的小表，说明 16 个 edge-band 点的裁决规则。

**A5（重大，无法核实）UA/PA 81%/78% 未说明是否按层面积加权，而抽样率相差 6–9 倍。**  
位置：PDF p14 §6.4、PDF p16 Table 7。Table 7 的抽样率：S1 37/24.1=1.54、S2 37/24.6=1.50、S3 36/20.4=1.76、S4a 130/510.5=0.26、S4b 70/348.6=0.20 点/km²。地图正类层被抽得比背景密 6–9 倍；若 81%/78%、56%/49%、89%/42% 是 310 点的简单比例，而不是按 N_h 加权，UA 会被 S1–S3 的过采样拉高，PA 也会偏。这个 81/78 又是 f=1.04、P4 面积修正和 P5 demand 的起点，杠杆很大。稿件没有写 `design-weighted` 或 `unweighted`，无法从稿件核实。建议：明确写 `UA/PA are design-weighted by stratum area`；若未加权，重算并同时报告 naive 与 weighted 两套数。

**A6（重大，报告口径）摘要的 0.887、0.804、135 分别是最佳种子、单向基线对比和外推值。**  
位置：PDF p1 摘要、PDF p8 §4.4、PDF p11 §5.2、PDF p14/p16。逐个对账：

- `A 7-channel U-Net achieves F1 0.887`（p1）vs `Over three random seeds the CV F1 is 0.875 ± 0.010 ... the table ... use seed 0`（p8）。0.887 是 seed 0，比三 seed 均值高 1.2 SD；摘要没有注明。
- `raises cross-region F1 from 0.755 to 0.804`（p1）vs Table 4 的 0.755（Poyang→Dongting）与 0.740（Dongting→Poyang），以及 C45 的 `Dongting 0.765 ± 0.016 ... Poyang 0.844 ± 0.006`（p11）。0.804 是两湖平均，0.755 是单向；baseline 两湖平均是 0.7475。分方向看：Dongting +0.010（小于 0.016 SD，不显著），Poyang +0.104；C45 的 Dongting 面积误差 −29.8% 还比 baseline 的 −25% 更差。`from 0.755 to 0.804` 把“Poyang 大幅改善、Dongting 基本没动”包装成“整体提升”。
- `about 135 km²`（p1）vs `50.7 km² [38.7, 62.6] within the 928 km² sampling frame`（p1/p16）。135 是 130.0×1.04，不是 50.7 的样本估计；见 A2。

后果：评委会认为“结论强于证据”。建议：摘要改成 `F1 0.875 ± 0.010 (0.887 for seed 0)`、`mean cross-region F1 0.748→0.804, with the gain concentrated in Poyang (0.740→0.844) while Dongting improves only 0.755→0.765`、`about 135 km² (indicative extrapolation; frame estimate 50.7 [38.7, 62.6])`。

### B. 中等（可修正，但影响可信度）

**B1 “12 combinations”与 3×2=6 不符。** PDF p18 §7.2：`Setting this weight to 0, 25 or 100 and the coefficient 0.5 in Eq. (7) to 0 or 1 leaves the top six towns unchanged across all 12 combinations`。3 个权重 × 2 个系数 = 6；除非还有第三个因素（例如 50/100/200 m 路阈值，3×2×2=12）未写出。若实际是 6，请改为 `all six combinations`；若实际是 12，请补出第三个因素。

**B2 f 的记号与 Table 2 冲突。** PDF p19 §7.2：`f = Â/48.7, the ratio of estimated to mapped change-detection area in the frame`；Table 2（PDF p5）定义 `Â` 是 mapped new area，且 §7.2 又写 `A_c = f Â`。若 Â 是 mapped，f=48.7/48.7=1，不是 1.04；正确的写法是 `f = 50.7/48.7 ≈ 1.04`，或定义 `Â_c` 为样本修正后的估计，写 `f = Â_c/48.7`。这是一个小记号错误，但会被细心的评委会抓到。

**B3 P4 的综合指数没有显式含 A 和 grade。** PDF p18–19 §7.2：`H = r`，`R = H̃^a Ẽ^b Ṽ^c`；grade 只在 Table 8 单独报告。题目说“takes newly inundated area, inundation proportion, and flood inundation intensity as the core indicators”。作者论证 `H = r to avoid double-counting area, which already drives exposed population in E`；但 E 也随淹没面积增加，重复计算没有消除。按题面字面，R 应至少把 grade 作为一个因子，或明确说明 A/grade 通过 H 和 E 进入。建议：加一段 `A enters through E (population in flooded cells) and through the grade cap; grade is reported alongside R because it is a constraint, not a compensable factor`，否则“comprehensive”会被质疑。

**B4 P4 的验证弱，baseline 几乎一样好。** PDF p19–20 §7.3：`the top five capture four (Xiaoyi is sixth) and the top six all five. Exposed population alone also hits four of five but misses Maling`。5 个官方镇、16 个候选，top-6 全中不是强验证；baseline 也中 4/5，复合指数的增量价值主要是把 Maling 从第 6 提到第 5、Taoxu 从第 5 提到第 3。没有 formal metric（precision@k、AUC、rank correlation），无法判断改进是否显著。建议：补一个 `precision@5`, `Spearman rank correlation` 或 `AUC` 与 baseline 对比；如果只有 5 个正例，至少做 leave-one-out 或 bootstrap。

**B5 1 km² 的分级 cap 是未列出的假定参数。** PDF p13 §5.4：`units with corrected area below 1 km² are capped at grade II so small units are not promoted by proportion alone`。1 km² 不在 Table 1，也没有敏感性；它会把小面积高占比的镇压到 II 级，可能改变 Table 8 的 grade。建议：把 1 km² 加入 Table 1（Type=Parameter），并给 0.5/1/2 km² 的敏感性；或者用 `A_c < 1 km²` 作为一个明确的政策阈值并引用来源。

**B6 171 vs 333、25 vs 15 未解释。** PDF p18 §7.1：`we dissolve 333 village (community) polygons ... into the 17 towns`；PDF p21 §8.1：`Across scenarios, 171 village (community) committees generate demand`；PDF p21：`restricting each village to its 25 nearest shelters reachable within 90 min`；PDF p22：`B_i holds the 15 nearest candidate shelters within 15 km of village i`。两个集合的关系（是否只保留有人口/被淹的村、road vs boat 的候选集）没有说明。建议：一句话说明 `171 of the 333 villages contain demand cells; 25 is the road-reachable set, 15 is the boat-feasible set`。

**B7 W_U/W_B 没有论证，也没有敏感性。** PDF p22 §8.3：`W_U = 10^4 person-minutes prioritizes minimizing unsheltered residents, W_B = 240 (counting a boat transfer as four hours)`。1 个未安置者 = 10,000 人·分钟 ≈ 111 人各走 90 分钟；这个权重完全决定 unsheltered 与 travel time 的权衡。它不在 Table 1，也没有敏感性。建议：给 W_U=10^3/10^4/10^5 的三组结果，至少报告 unsheltered 与 mean travel time 的 trade-off；如果结果对 W_U 不敏感，也值得写一句。

**B8 0.90/0.878/0.858 不在任何表中。** PDF p10 §4.6：`LightGBM and U-Net tie in flat Poyang (0.90), and U-Net wins only in hilly Dongting (0.878 versus 0.858)`。这三个数不在 Table 4 或 Fig 5 中；如果来自按湖分层的 CV，应补一张小表；否则读者无法对账。建议：在 Table 4 加两列 `Poyang CV F1`/`Dongting CV F1`，或删掉这三个数。

**B9 “over all test tiles”口径不清。** PDF p8 §4.4：`Over all test tiles the true new area is A = 933.3 km² and the mapped Â = 862.0 km²`。5-fold CV 的 test 是 200 个 tile（约 984 km²），但 A=933.3 km² 会是 95% 的 test 面积，与 Fig 3 的 1.1–54% 淹没比例不符；更合理的解释是“1000 个 tile 的 out-of-fold 预测”（933.3/4920=19%）。建议：写成 `over the 1000 out-of-fold tile predictions`，并说明每个 tile 由未见过它的 fold 预测；否则数字看起来不可能。

**B10 Fig 11b 的 x 轴不是真实时间轴。** PDF p18 Fig 11b：x 轴把 05-11、06-03、07-06、07-07、07-08、07-12/13 等距排列，实际间隔是 23、33、1、1、4 天；折线的斜率会误导读者对消退速率的判断。建议：用真实日期轴，或在图注注明 `categorical axis; intervals not to scale`。

**B11 P5 的 hold-out 不是独立事件。** PDF p21–22 §8.2：`Twenty hold-out scenarios unseen in optimization keep each base patch with probability 0.85, add each edge patch with probability 0.5, and draw the road threshold from U(30, 250) m`。它们是对同一决策图的随机扰动，不是新的洪水事件；C<B<A 的排序可能部分来自场景生成器与决策图的同源性。作者用 8 月 14 日新闻（[20]，Yunbiao No.2 Middle School 被淹）做了一次真正的 out-of-sample check，这是很好的补充；但 hold-out 本身不能替代独立事件验证。建议：在 §8.4 明确 `hold-out scenarios test robustness to map uncertainty, not transfer to a new event`，并把新闻 check 提前。

**B12 假设表不完整。** Table 1（PDF p4）只列 A1–A10；以下假定参数未列入：1 km² 分级 cap（p13）、0.3/500 m 无遥感先验（p20）、W_U/W_B（p22）、50 m 设施缓冲（p18）、60 min/15 min 可达阈值（p18）、lognormal 0.3 与 Dirichlet(4,4,4)（p17）。其中 W_U、0.3/500 m、1 km² cap 没有敏感性。题面明确要求“assumed parameters must be distinguished from actual observational data, and their impacts on the model results should be analyzed”；这张表是论文的强项，但不完整会削弱这个强项。

**B13 验证独立性有三处需要说明。**  
(i) P1 的 scene-level q75 用 `all tiles of the same region`（PDF p6）计算，CV 的 test fold 也参与 q75；这是无监督的 transductive 归一化，不是标签泄漏，但严格 CV 应在 fold 内重算 q75，或至少说明影响可忽略。  
(ii) spatial block 5-fold CV 的 block 是 0.25°（PDF p8），没有 buffer；相邻 fold 的 tile 只隔一条边，洪水连续，空间自相关会高估 CV；建议 1-tile buffer 重跑。  
(iii) P2 的五个 external events 与 Attachment 1 同属 Sen2GF3Floods，标签由同一 Otsu 差分流程生成（PDF p5 自己承认 `threshold methods share the label-generating process`）；所以 `external` 不是完全独立的事件，真正的独立验证是 Hengzhou 的 310 点样本，而那里 transferred model 的 UA/PA 只有 56%/49%，低于 change detection 的 81%/78%。这不是说 P2 无效，而是说 `cross-region F1 0.804` 的说服力要打折；稿件应把 Hengzhou 的独立验证放在更中心的位置。  
补充：没有发现明显的事后用信息校准；P3 的 Sentinel-2 只用于确认 tier 排序，P5 的 later news 只用于 post-hoc check（PDF p21），这一点是加分项。

### C. 轻微（文字/呈现）

- **C1 目录与正文编号体系不一致**。PDF p2 目录用 `1. Introduction`、`5. Problem 2`，PDF p3 正文用 `I. Introduction`、`V. Problem 2`；同一篇论文两套编号，观感不专业。建议统一（改 TOC 或改 `\thesection`）。
- **C2 页眉 `Page X of 106`**。PDF p3 起：正文 25 页、附录 81 页，页眉把附录算进总页数；规范示例是 `Page 10 of 25`。这不构成违规（附录不限页），但容易被误读为 106 页正文。建议改为 `Page X of 25` 或 `Page X`。
- **C3 `Team # apmcm26301936` 的字面 `#`**。PDF p1 起：模板占位符没有删；规范示例是 `Team Aapmcm26300001`。建议删 `#`。
- **C4 `varied by ±50% below` 自相矛盾**。PDF p21 §8.1：`and are varied by ±50% below`。应改为 `varied by ±50%`，或 `reduced by up to 50%`。
- **C5 `official lists named towns` 语法**。PDF p20 §7.3：`official lists named towns with "villages trapped by water"`。应改为 `official lists name towns` 或 `official reports list towns`。
- **C6 `its town totals` 指代不明**。PDF p16 §6.5：`its town totals agree well with LT-1B`；`its` 指 Jilin-1 SAR，但前一句的主语是 Yunbiao/Maling。应改为 `Jilin-1's town totals`。
- **C7 `PPI halves` 过度**。PDF p12 §5.3；见 Q2。应改为 `PPI roughly halves the error at n=100; at n=30 it reduces RMSE from about 30% to 18% in Dongting`。
- **C8 `1000 pixels beat 30 full tiles` 不是同一工作量**。PDF p12 §5.3；30 tiles 是 1.97M 像素。应改为 `1000 interpreted points achieve 3.9–4.0% RMSE, comparable to 30 labelled tiles at much lower labelling effort`，或直接删掉这个比较。
- **C9 Fig 13/15 的文字偏小**。PDF p20 Fig 13 的镇名/图例、PDF p23 Fig 15a 的 shelter 标记约 6–7 pt；A4 打印时难读。建议放大到 `\textwidth`、把图例移到图外、减少标注。
- **C10 Table 8 只列 7/16 个镇**。PDF p20：`first seven of 16 towns`；其余 9 个镇没有 A_c、r、grade、P、rank interval、R。建议附录补全表。
- **C11 摘要页没有论文标题**。PDF p1 只有 `2026 APMCM summary sheet`；建议加一行标题，便于评委识别（不影响合规）。
- **C12 `making identification heterogeneous` 不地道**。PDF p3 §3.1：`making identification heterogeneous (optical-before, SAR-after) change detection`。应改为 `making identification a heterogeneous (optical-before, SAR-after) change-detection task`。
- **C13 `Flips without the 3 dB drop...` 句子不清**。PDF p14 §6.3：`Flips without the 3 dB drop or below the size limit form an uncertain class retaining its pre-flood state`。应改为 `Flips that fail the 3 dB test or the minimum-patch test are kept in an uncertain class that retains the pre-flood state`。

## 四、写作与呈现

**摘要**：一页内讲清五问的方法与关键数字，`Problem 1`–`Problem 5` 的结构清楚，这是加分项；没有把方法堆成流水账，而是每问给 2–4 个关键数。缺点是 A6 的三处选择性报告：0.887（seed 0）、0.755→0.804（单向 vs 两湖平均）、135（外推）。另外，摘要把 `about 135 km²` 放在 P3 的末尾，读者会把它当成 50.7 的同一口径；建议加 `(indicative extrapolation; frame estimate 50.7 [38.7, 62.6])`。

**图表**：15 幅图、11 张表全部被正文引用，没有孤儿图；示意图（Fig 1/2/6/9/12/14）风格统一、专业，地图（Fig 10/13a/15a）信息量大，Fig 3 的四组 tile 例子很有说服力，Fig 4 的误差分解直观。可读性问题：Fig 13 的镇名/图例、Fig 15a 的 shelter 标记偏小；Fig 5 的条形偏细；Fig 8 的直方图偏小；Fig 11b 的 x 轴不是真实时间轴；Fig 3 的行标签旋转 90°，需要歪头看。整体视觉质量在参赛论文中属于上游。

**结构与篇幅**：正文 25 页（PDF p3–p27），摘要 1 页、目录 1 页，符合 `≤25 页`；附录 81 页，规范允许。目录用阿拉伯数字、正文用罗马数字，是明显的观感问题；页眉 `Page X of 106` 把附录算进总页数，容易被误读；建议改 `Page X of 25`。章节顺序合理（数据→P1→P2→P3→P4→P5→敏感性→信件→参考文献→附录），信件放在正文末尾而不是附录，符合题面“finally, write a letter”的要求。

**英文**：总体高于多数参赛论文，长句多但语法基本正确，术语使用准确（PPI、Olofsson、Jenks、two-stage stochastic、MILP、UA/PA）。明显的错误不多，主要是 C4–C8、C12–C13 这几处；没有大面积的中式英语或冠词错误。建议在截止前做一遍 `varied by ±50% below`、`official lists named`、`its town totals`、`PPI halves` 的替换。

## 五、资格与格式风险（与学术评分分开）

| 风险 | 证据 | 严重度 | 建议 |
|---|---|---|---|
| 正文页数 | 正文 25 页（PDF p3–p27），符合 ≤25；附录 81 页，规范允许 | 低 | 无需改；若要更稳，可把参考文献算入正文后仍有 25 页，已是最紧 |
| 页眉总页数 | `Page 1 of 106`（PDF p3 起）；规范示例 `Page 10 of 25` | 低 | 改 `Page X of 25` 或 `Page X`，避免误读 |
| 页眉队号 | `Team # apmcm26301936`（PDF p1 起）；`#` 是模板占位符 | 低 | 删 `#`，改为 `Team apmcm26301936` |
| 目录编号 | 目录阿拉伯数字（PDF p2）vs 正文罗马数字（PDF p3） | 低 | 统一编号体系；一行 `\renewcommand` 即可 |
| 首页/目录页码 | 摘要页、目录页页眉没有页码 | 低 | 规范说页眉含队号和页码；若严格，加页码；一般摘要页可豁免 |
| 文件名 | 文件夹内是 `paper.pdf`；规范要求 `Aapmcm26301936.pdf` | 中 | 提交前改名；无法从稿件核实提交系统里的文件名 |
| 控制表 | 文件夹内没有 `Aapmcm26301936cns.pdf/jpg` | 中 | 确认已打印、签字、扫描；无法从稿件核实 |
| 支撑材料 | 文件夹内没有 `Aapmcm26301936fj.rar/zip` | 中 | 确认代码/数据/结果打包；无法从稿件核实 |
| 中文/身份 | 全文 108 页未检出 CJK 字符；只有队号，无学校/姓名 | 合规 | 无需改 |
| 参考文献 | 方括号编号、期刊/在线格式基本符合；[4] 缺卷/页，[8] 用 et al. | 低 | 可选：补 [4] 的卷/页；不影响 |
| 附录 | 有软件名（Python/PyTorch/LightGBM 等）和完整源码 | 合规 | 无需改 |
| 摘要标题 | 摘要页只有 `2026 APMCM summary sheet`，没有论文标题 | 低 | 建议加一行标题；不影响合规 |

**结论**：未发现会导致取消资格的硬性违规；风险主要在观感（页眉/目录）和提交文件命名。正文 25 页是“压线”合规，若排版再动一行就可能超页，修改时要盯住页数。

## 六、按收益排序的提分修改清单

### 6.1 一小时内可改（文字/图表，不需重跑）

| 优先级 | 问题 | 具体改法 | 预计影响 |
|---|---|---|---|
| 1 | A1 主模型跨区不占优 | 在 §4.4 或 §5.2 加一段：`A scene-normalized threshold reaches 0.85 on Dongting→Poyang, higher than the 7-channel U-Net (0.740); optical-only reaches 0.83 on Poyang→Dongting, higher than 0.755. The U-Net is retained for map detail, multi-event robustness and the P3 fusion, not because it dominates every transfer direction.` | +2 |
| 2 | A6 0.755→0.804 口径 | 摘要改为：`Mean cross-region F1 rises from 0.748 (0.755 Dongting / 0.740 Poyang) to 0.804 (0.765 / 0.844); the gain is concentrated in Poyang (+0.104), while Dongting gains only +0.010.` | +2 |
| 3 | A3 净增加无区间 | 在 Table 6 下加：`If all 118.5 km² of uncertain wet→dry were treated as receded, the net change would be −70.8 km²; if all 74.2 km² of uncertain dry→wet were treated as new, it would be +121.9 km². The reported 47.7 km² is the midpoint of a wide unresolved range.` | +2 |
| 4 | A2 130 vs 141.5 | 加一句：`The Yunbiao and Maling town totals overlap the LT-1B swath by 11.5 km², so the union is 130.0 km².`（若实际重叠不是 11.5，按镇×swath 交集重算后填） | +1.5 |
| 5 | A2 50.7 vs 135 | 摘要 P3 末尾改为：`about 135 km² (indicative extrapolation; the design-based estimate in the 928 km² frame is 50.7 km² [38.7, 62.6])`；§6.5 加一张 scope 表 | +1.5 |
| 6 | A4 labeller 124.0 | 摘要加：`The 95% interval reflects sampling error only; using either labeller alone gives 52.4 or 124.0 km².`；§6.4 说明 16 个 edge-band 点的裁决规则 | +1.5 |
| 7 | A6 摘要 0.887 | 摘要改为：`F1 0.875 ± 0.010 over three seeds (0.887 for seed 0, used in Table 4).` | +1 |
| 8 | B1 12 vs 6 | 改为 `across all six combinations (three facility weights × two access weights)`；若确有第三个因素，补写 | +1 |
| 9 | B2 f 记号 | 改为 `f = 50.7/48.7 ≈ 1.04` 或 `f = Â_c/48.7`；与 Table 2 一致 | +0.5 |
| 10 | C4–C8 英文硬伤 | `varied by ±50%`；`official lists name towns`；`Jilin-1's town totals`；`a heterogeneous change-detection task`；`PPI roughly halves the error at n=100; at n=30 it reduces RMSE from about 30% to 18% in Dongting` | +0.5 |
| 11 | B10 Fig 11b | 改成真实日期轴，或图注加 `categorical axis; intervals not to scale` | +0.5 |
| 12 | C9 Fig 13/15 | 放大到 `\textwidth`，图例移到图外，减少标注；Fig 15a 可单独占半页 | +0.5 |
| 13 | C1–C3 目录/页眉/队号 | 统一编号；`Page X of 25`；删 `#`；加论文标题 | +0.5 |

### 6.2 需要重做实验/重算（中等工作量）

| 优先级 | 问题 | 具体改法 | 预计影响 |
|---|---|---|---|
| 1 | A5 UA/PA 加权 | 用 N_h 重算 design-weighted UA/PA；同时报告 naive 与 weighted；若加权后仍是 81/78，加一句 `design-weighted` | +1.5 |
| 2 | C10 只有 7/16 镇 | 补全 16 镇的 A_c、r、grade、P、rank 5–95%、R；可放附录，正文保留前 7 | +1.5 |
| 3 | A4 labeller-inclusive 区间 | 用 labeller B 或两 labeller 的混合重估 50.7，给一个含标注者不确定性的区间；至少给 52.4–124.0 的敏感性范围 | +1.5 |
| 4 | A2 P3 对账表 | 做一张 scope×estimator×interval 表：91.7（图）、50.7（框内）、95（图×UA/PA）、130（合并图）、135（合并图×f）；每行写清分母/是否外推 | +1.5 |
| 5 | B3 P4 综合指数 | 把 A 和 grade 显式加入 R（例如 `R = H^a E^b V^c G^d`），或加一段说明 A/grade 通过 H/E 进入；若重跑，报告新旧排名 | +1 |
| 6 | B7 W_U 敏感性 | 用 W_U=10^3/10^4/10^5 重解；报告 unsheltered 与 mean travel time 的 trade-off；若排序不变，写一句 | +1 |
| 7 | B13 CV buffer | 用 1-tile buffer 重跑 spatial block CV；报告 F1 下降幅度；若下降 <0.01，写一句“buffer 不影响结论” | +1 |
| 8 | B4 P4 验证 | 补 precision@k、Spearman/AUC、leave-one-out 或 bootstrap，与 exposed-population baseline 对比 | +1 |

**建议顺序**：先做 6.1 的 1–7（半天内可完成，直接修掉摘要/正文最容易被抓的三个口径问题），再做 6.2 的 1–4（1–2 天，补强 P3/P4 的统计基础）。6.2 的 5–8 是“如果还有时间”的加分项；不做也不会伤及格线，但会限制冲特等。

## 七、如果从 20 篇入围中淘汰一半，这篇最可能被淘汰的理由

最可能不是因为缺项，而是因为“数字对不上、结论强于证据”。具体触发点：评委按 Table 4 对账，发现主 U-Net 在 Dongting→Poyang 输给一个无训练的 threshold（0.740 vs 0.85），在 Poyang→Dongting 输给 optical-only（0.755 vs 0.83），而摘要仍说 `fusion is essential`；再按 Table 6/7 对账，发现 135 km² 是 130.0×1.04 的外推，净增加 47.7 在 118.5 km² 的未定类面前没有区间，labeller 单独可到 124.0 而 CI 上限只有 62.6。技术评委一旦抓住这三点，会认为“主模型的优越性”和“面积结论”都被高估；在 10/20 的淘汰线上，它会被数字更干净、结论更保守的论文挤掉。相反，如果初筛只看摘要、图和信，这篇会轻松进前 10——它的风险在技术复核，不在完整性。

## 八、无法从稿件核实的事项

- 原始数据、代码运行、数值复现：附录有 81 页源码，但未运行；0.887/0.875、0.804、50.7、47.7 等是否可复现，无法从稿件核实。
- 官方报告/新闻：84,700  affected people、54,468 需转移、五个镇、1.8 m 超警、413–565 mm/24 h、637.5 mm 累计，均来自 [14]–[17]；未访问外部网页，无法从稿件核实。
- Liulan 溃坝时间 09:20–10:20：来自 [15]/[17] 的叙述，无法从稿件核实。
- 高分参考影像 BC5/HTSC 的覆盖、几何精度与判读质量：无法从稿件核实。
- OSM/POI/WorldPop/避难所容量/45 家医院：公开数据，未核对；无法从稿件核实。
- 提交文件名、控制表、支撑材料：文件夹内没有，无法从稿件核实。
- 附录代码与正文结果的一一对应：未逐行核对；无法从稿件核实。

---

**总评**：这是一篇明显高于平均水平的论文，完整、专业、诚实，五个问题都有可核查的交付，信件尤其扎实；但它不是“无懈可击”的。主模型跨区不占优、P3 面积口径未对齐、净增加无区间、labeller 敏感性未进 CI，这四点决定了它更可能稳定在一等奖，而不是稳拿特等。若能在截止前完成 6.1 的 1–7 和 6.2 的 1–4，分数还有 3–5 分的上行空间。
