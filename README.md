# Lending Club 信贷风控项目 —— 信用风险建模

第7个候选简历项目,偏金融科技/信用风控方向,跟已有的推荐系统、欺诈检测、RAG项目形成不同的技能角度。

**状态:阶段 2(EDA)已完成。**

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

0. 环境搭建
1. `01_data_understanding` — 数据理解,确定 loan_status 的违约定义
2. `02_eda` — 探索性分析
3. `03_feature_engineering` — 逐字段判断"申请时能否拿到"(防数据泄漏)+ 特征处理 + 按时间切分
4. `04_logistic_regression` — 逻辑回归 baseline(含"故意泄漏"对照实验)
5. `05_tree_models` — 树模型
6. `06_evaluation` — 评估与解释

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
