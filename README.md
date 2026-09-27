# Lending Club 信贷风控项目 —— 信用风险建模

第7个候选简历项目,偏金融科技/信用风控方向,跟已有的推荐系统、欺诈检测、RAG项目形成不同的技能角度。

**状态:阶段 5(LightGBM 与 LC 评级对照实验)已完成。**

## 数据获取(data/ 不入库,按下面步骤重新下载)

| 文件 | 来源 | 大小 |
|---|---|---|
| `accepted_2007_to_2018Q4.csv.gz` | Kaggle [wordsforthewise/lending-club](https://www.kaggle.com/datasets/wordsforthewise/lending-club) | 392,582,231 字节(解压后 1.68 GB),2,260,701 行 × 151 列 |
| `LCDataDictionary.xlsx`(Lending Club 官方字段字典) | Kaggle [adarshsng/lending-club-loan-data-csv](https://www.kaggle.com/datasets/adarshsng/lending-club-loan-data-csv) | 23,582 字节 |

```bash
cd data
curl -L -o accepted_2007_to_2018Q4.csv.gz "https://www.kaggle.com/api/v1/datasets/download/wordsforthewise/lending-club/accepted_2007_to_2018Q4.csv.gz"
curl -L -o LCDataDictionary.xlsx "https://www.kaggle.com/api/v1/datasets/download/adarshsng/lending-club-loan-data-csv/LCDataDictionary.xlsx"
```

pandas 可以直接读 `.csv.gz`,不需要先解压。但读这个文件请用 `pyarrow.csv.read_csv`(约 5 秒),pandas 默认引擎 10 分钟以上都读不完。

运行 `notebooks/01_data_understanding.ipynb` 会生成 `data/loans_matured.parquet`,后续阶段都从它读。

## 环境

```bash
py -3.13 -m venv venv
venv/Scripts/python -m pip install -r requirements.txt
```

## 阶段计划

目标岗位是银行 / 证券 / 金融科技的风控岗,所以阶段 3 起加入了银行风控的标准方法(WOE/IV、评分卡、KS、OOT、PSI、cutoff 策略)。

0. 环境搭建
1. `01_data_understanding`:数据理解,确定 loan_status 的违约定义
2. `02_eda`:探索性分析
3. `03_feature_engineering`:逐字段判断"申请时能否拿到"(防数据泄漏)+ 特征处理 + 按时间切分(train / valid / OOT test)
   `03b_woe_iv`:WOE 分箱 + IV 表 + 基于 IV 的特征筛选
4. `04_scorecard`:傻瓜基线 → WOE 逻辑回归 → 评分卡(基准分 600,PDO=20)→ KS/AUC,含"故意泄漏"的对照实验
5. `05_lightgbm`:LightGBM vs 评分卡;包含/剔除 grade、sub_grade、int_rate 的对照实验
6. `06_evaluation_strategy`:train vs OOT、PSI、通过率 vs 坏账率、按收益假设选 cutoff 及敏感性分析、评分卡 vs LightGBM

## 任务定义

P2P借贷平台的信用风险预测:给定一笔贷款申请的信息,预测这笔贷款最终会不会"charge off"(违约/核销)——一个二分类问题。

## 参考特征清单

来源课程材料里提到的核心特征方向(建模时需要结合实际拿到的数据集字段核实,不要假设字段名完全一致):

- 借款人信息:职业、是否有房产(homeownership)、收入、地址
- 信用状况:DTI(债务收入比,Debt-to-Income Ratio)、近6个月的征信查询次数(credit inquiries)
- 贷款本身的信息:贷款金额、利率、期限、贷款等级(grade)、月供(installment)

## 数据集

课程材料本身没有直接打包数据集(不像欺诈检测项目那样给了现成链接),需要自己去源头获取。最匹配这个任务的公开数据集是 Kaggle 上的 **"Lending Club Loan Data"**(或类似的 Lending Club 历史贷款数据集)。新对话开始时,第一步应该是搜索确认当前可用的具体数据集版本和下载方式,不要假设某个固定链接一定还有效。

## 建议的复现思路(供新对话参考,不是强制流程)

1. 数据获取与理解:确认字段含义,尤其是目标变量(loan_status 里哪些取值算"charge off"/违约,哪些算正常)
2. EDA:类别是否不平衡(信贷违约通常是少数类,可能需要跟欺诈检测项目类似的不平衡处理经验做对比)
3. 特征工程:处理类别变量(职业、贷款等级等)、数值特征的异常值/缺失值
4. 建模:二分类模型(逻辑回归作为可解释性强的baseline,再尝试树模型如随机森林/XGBoost)
5. 评估:不能只看准确率(Accuracy)——违约通常是少数类,要用Precision/Recall/AUC等指标,这一点可以和欺诈检测项目的评估经验直接呼应

## 协作约定

新对话建议加载 `repro-ds-resume-project` skill(已保存在 `~/.claude/skills/`),里面有这几个项目共同踩过的坑和约定的工作方式(文件夹规范、git分stage提交、Windows/Jupyter踩坑记录、诚实报告复现结果等),不用重新摸索一遍。

## 结果

### 阶段 1:违约定义

- **标签**:Charged Off / Default → 1;Fully Paid → 0;Current、宽限期、Late 等结局未知的排除;2007–2010 年按旧授信政策放出的贷款("Does not meet the credit policy")排除。
- **只用已到期批次**:放款月份 + 期限 ≤ 2019-03(数据快照)。原因是违约比结清来得早(36 期贷款核销中位数约 14 个月、结清约 22 个月),如果把没到期批次里"已有结局"的贷款也拿来用,坏样本会被系统性地多选进来,例如 2016–2017 年 36 期贷款的表观核销率约 20%,已到期批次只有 12%–16%。
- **最终样本**:776,277 笔,违约 117,611 笔,违约率 **15.15%**。
- 即使在已到期批次里,36 期贷款的违约率也逐年上升(2013 年 12.3% → 2015 年 14.9%),所以后续会按时间切分训练集和测试集。

### 阶段 2:EDA

- **不平衡**:违约 15.15%,永远猜"不违约"的准确率就有 84.85%,所以不用准确率评估。欺诈检测项目的正类占比是 9.36%,两者都属于中等不平衡。
- **最强信号**:sub_grade / int_rate(A1 约 3% → G 级约 40%)、FICO(最低十分位 20% → 最高十分位 6%)、DTI、年收入、期限(60 期 25.3% vs 36 期 14.2%)。贷款金额单独看几乎没有区分力。
- **缺失值有结构**:很多征信字段在 2012 年或 2015 年底才开始采集;`mths_since_*` 缺失的意思是"从没发生过";没填工作年限/职位的人违约率约 21%(填了的约 15%)。
- **混杂**:收入核实过的人违约率更高(18.2% vs 11.7%),部分原因是平台优先核实高风险等级的人(A 级 20% 被核实,G 级 67%)。同等级内差距缩小到 +0.9~+7.8 个百分点,但没有消失。
- **泄漏预警**:`debt_settlement_flag=Y` 的违约率 99.98%,这个标记只有核销后才会产生,阶段 3 剔除。

### 阶段 3:防泄漏特征工程 + 时间切分

- **151 个原始字段逐个审查**,见 `reports/field_audit.csv`(含字典原文、单变量 AUC、覆盖率、判断理由)。结论:72 个保留;38 个是贷后泄漏字段(贷后还款记录、困难还款计划、债务和解),剔除;41 个因为其他原因剔除(冗余、自由文本、zip_code 合规风险、2015 年底才开始采集、联名申请字段几乎全空、标识/元数据)。
- **两条判断依据**:(1)字段语义:决策那一刻这个值是否已经确定;(2)单变量 AUC 体检。贷后字段最高 0.918(`last_fico_range_*`),申请时字段最高 0.666(`int_rate`)。体检会漏报:`debt_settlement_flag` 只有 0.557(只影响 1.7% 的样本),`total_rec_int` 只有 0.513(和违约是非单调关系)。
- **时间切分**:train 2013–2014(310,313 笔)/ valid 2015H1(120,790)/ OOT test 2015H2–2016Q1(252,021)。valid/test 全部是 36 期贷款;只看 36 期,违约率 13.19% → 15.12% → 15.21%。
- **最终特征**:数值 69 个 + 类别 8 个(`reports/feature_lists.json`),单变量 AUC 最高 0.668。截尾分位数、高频类别、填充值都只用训练集计算。

### 阶段 3b:WOE 分箱 + IV

- 手写分箱(`src/woe.py`):20 个等频细箱 → 每箱至少 5% → 强制单调 → ChiMerge 合并到 ≤6 箱(缺失值另成一箱),只在训练集上学习。
- IV:sub_grade 0.367 / int_rate 0.355 / grade 0.351(强),FICO 0.104(中等),27 个弱,46 个 < 0.02。没有 IV > 0.5 的特征;把贷后字段拿回来测,IV 在 1.7–11.6 之间(`recoveries` 11.6),但非单调的 `total_rec_int` 只有 0.017,IV 同样会漏报。
- `loan_to_income` 的训练集 IV 0.085,只看 36 期降到 0.042,验证集 0.029:它有一半的区分力是从期限"借"来的。
- 筛选:77 → IV ≥ 0.02 剩 31 个 → 去掉 WOE 相关 > 0.7 的 10 个 → **21 个入选**(sub_grade 保留,grade/int_rate 去掉)。见 `reports/iv_table.csv`、`reports/woe_bins.csv`。

### 阶段 4:评分卡(以下指标均为验证集 2015H1;OOT 测试集留到阶段 6 只用一次)

| 模型 | AUC | KS |
|---|---|---|
| A 全猜不违约(准确率 84.9%) | 0.500 | 0.000 |
| B 只用 sub_grade | 0.675 | 0.255 |
| C 评分卡(19 个 WOE 特征的逻辑回归) | 0.690 | 0.277 |
| D 评分卡(取整后的整数分) | 0.690 | 0.274 |
| E 泄漏模型(+4 个贷后字段) | 0.994 | 0.925 |

- 21 个入选特征里有 2 个系数为负(`mo_sin_rcnt_rev_tl_op`、`revol_util`,多重共线性导致),去掉后剩 19 个,系数全部为正。
- 评分卡刻度:600 分 = 好坏比 50:1,PDO = 20。训练集每 20 分一档的实际好坏比依次为 2.4 → 4.4 → 8.6 → 16.3 → 39.1,基本每档翻一倍。见 `reports/scorecard.csv`、`reports/score_bands_*.csv`。
- **评分卡相对"只用 sub_grade"的增量很小**(AUC +0.015,KS +0.02),大部分区分力来自 LC 自己的评级。训练集和验证集的指标几乎一样,没有过拟合。
- 校准漂移:验证集的排序依然有效,但同一分数段的实际好坏比都低于训练集;平均预测违约率 13.6%,实际 15.1%。
- 泄漏模型"上线"(4 个贷后字段换成申请那一刻的真实值:已还 0、最新 FICO = 申请时 FICO)后,AUC 从 0.994 掉到 0.517,平均预测违约率 47.6%(实际 15.1%)。

### 阶段 5:LightGBM vs 评分卡,以及是否借用 LC 评级(验证集)

| 模型 | AUC | KS | 训练集 − 验证集 AUC |
|---|---|---|---|
| 只用 sub_grade | 0.675 | 0.255 | −0.007 |
| 评分卡,含 sub_grade | 0.690 | 0.277 | 0.003 |
| 评分卡,剔除 LC 评级 | 0.669 | 0.246 | 0.011 |
| LightGBM,含 LC 评级 | 0.704 | 0.299 | 0.044 |
| LightGBM,剔除 LC 评级 | 0.696 | 0.285 | 0.062 |
| LightGBM,只删 3 列(月供后门没堵) | 0.698 | 0.289 | 0.067 |

- **月供后门**:用 `installment` + `loan_amnt` + `term_m` 可以按等额本息公式反推 `int_rate`(相关系数 0.9998),所以"剔除 LC 评级" = 剔除 grade、sub_grade、int_rate、installment、installment_to_income 这 5 列。
- LightGBM 剔除 LC 评级后仍优于"只用 sub_grade";评分卡剔除后反而略低于 sub_grade 基线。
- 在 LC 同一个 grade 内部算 AUC(按人数加权):sub_grade 0.557,评分卡(剔除 LC)0.601,LightGBM(剔除 LC)0.630。我们自己的特征在 LC 评级之外有增量信息。
- LightGBM 用到了几个 IV < 0.02 的特征(职位、用途、州):它们单独看很弱,但在组合里有用。
- 注意:LightGBM 用验证集做早停和选参数,验证集上的分数会略偏乐观;公平的比较在阶段 6 的 OOT 测试集上做。
