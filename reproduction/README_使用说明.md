# 275探索版：原始CSV与冻结模型一键重建

这套程序严格重建最终选定的275探索版输入链。原线上AUC为0.910101268。
输入是平台四个原始CSV和包内原版冻结模型、预处理、配置；不需要历史特征缓存或旧预测文件，不重新训练分类器或编码器。

## 在当前电脑使用

用Spyder打开同目录的`Spyder入口.py`，核对顶部四个路径，然后按F5。
当前`work`目录已有本次从原始CSV生成的数据，运行时会核对并复用这些新产物。
想在新目录重新构建时，只需修改`OUTPUT_DIRECTORY`。

原始CSV放置结构：

```text
原始目录/
  train/client_train.csv
  train/invoice_train.csv
  test/client_test.csv
  test/invoice_test.csv
```

`SampleSubmission.csv`可选；缺少时按测试客户原顺序生成模板，不生成测试标签。
本包核对原始文件内容哈希，只接受这份比赛的原始数据。

命令行也可以启动：

```powershell
& 'C:/Users/86158/anaconda3/python.exe' -X utf8 'C:/spyder/zind/outputs/v275_from_raw_frozen/rebuild275.py' --raw 'C:/spyder/zind' --work 'C:/spyder/zind/outputs/v275_from_raw_frozen/work' --neural-python 'C:/Users/86158/anaconda3/envs/calculate/python.exe'
```

## 结果位置

所有路径均在选择的输出目录内：

| 文件或目录 | 内容 |
| --- | --- |
| `complete275_inputs/input_catalog.json` | 全部57个阶段／分支输入合同和来源索引，包含中间阶段，不是57个独立最终分类器 |
| `complete275_inputs/branch_columns.csv` | 每个分支实际的输入列名及顺序 |
| `complete275_inputs/y_train.csv` | 135493位训练客户及原始真实标签 |
| `complete275_inputs/test_client_ids.csv` | 58069位测试客户ID，不含标签 |
| `outputs/` | 本次原始CSV生成的客户统计特征块 |
| `rebuilt_bill_inputs/` | 4组账单矩阵、客户和账单行的对应关系 |
| `rebuilt_representations/` | 原冻结编码器生成的全部表示和旧／修复测试视图 |
| `assembled_base356/` | 原神经输入的356列基础矩阵 |
| `rebuilt_submission/submission_v275_exploratory.csv` | 完整冻结275链重新推理的结果 |

为了节省磁盘，不把相同特征重复导出几十份巨大表格。全部原子输入块保留在上述目录，可按任意原分支读取：

```python
import sys
sys.path.insert(0, r'C:\spyder\zind\outputs\v275_from_raw_frozen')
from load_v275_inputs import load_branch

X, y = load_branch(
    r'C:\spyder\zind\outputs\v275_from_raw_frozen\work',
    'v275_leaf_head_tree_input', 'train')
print(X.shape, y.shape)  # (135493, 1636), (135493,)
```

该例只读取最终新增分支；其他分支名称及列数见索引。275整套模型包含不同客户输入和账单输入，不存在一张能替代所有分支的单一X。账单分支返回账单特征及客户映射字典，其标签仍在客户级。
原类别值到模型类别词表的转换由`predict_frozen.py`和包内冻结词表执行。

## 环境和资源

已经在本机验证的特征环境：Python3.13.9、NumPy2.3.5、Pandas2.3.3、scikit-learn1.7.2。
神经推理环境：Python3.11.17、NumPy1.25.2、PyTorch2.14.1+cpu。具体依赖见两个requirements文件；环境版本应保持一致。
两个环境均使用CPU即可。程序按块构建，并实时显示阶段；中断后使用相同输出目录可续跑。
完整新构建建议预留至少15GiB磁盘空间。压缩包不包含原始数据或生成缓存；可解压到其他空间充足的盘。

## 复现边界与论文实验

这份结果用于严格复现275。NN159和TabM是利用原训练标签训练的表示，其训练集坐标不能直接当作与标签无关的清洗数据，再随机切分报告新分类器的独立验证成绩。
做四个分类器的公平比较时，应使用不依赖标签的统计特征，或在各训练划分内单独拟合编码器；这里保留完整275输入，方便另行设计实验。

构建阶段禁用存在不稳定行为的NumExpr后端，并通过显式、固定的预处理规则保留旧版常量列和运算精度。这些规则不含任何逐客户历史值或测试标签。日期交换规则是本实验采用的日期解释，不代表数据方对原记录的认证纠错。

包内`bundle/sources`保留历史依赖源码用于追溯；请通过本包新入口执行重建。构建入口只调用特征计算和冻结推理，不启动历史训练入口。
构建与独立验收分离：`verify_*.py`才会读取本机历史产物作比较，它们不属于外部一键构建的依赖。

## 本次核验结果

客户级18个核对项、训练和测试共8组账单输入、21项神经表示／基础矩阵核对均逐值一致。
63组原始／修复分支预测逐值一致；重新融合后全部58069位测试客户的排序与原275一致。
融合的最大浮点差约3.33×10^-16，因此重建CSV字节哈希与原文件不同，客户排序及对应AUC不变。程序未重新上传到比赛平台。
独立新目录额外冷启动核对了原始日期下训练／测试各513列，以及日期解释下193562位客户的748列；全部逐值一致。各项证据和实际检查范围见包内验收报告。
入口还会用包内的124项预期哈希检查账单、神经表示、基础矩阵和分支预测；预期文件只有哈希，不携带历史特征值或预测值。
