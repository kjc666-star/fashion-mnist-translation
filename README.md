# 服装图像平移对分类准确率的影响

深度学习课程设计。以 Fashion-MNIST 为数据集，比较 MLP 和 CNN 在有、无随机平移增强时的表现。每组使用种子 17、29、43 重复训练，以官方测试集评估原图和 32 种固定平移。

## 运行实验

实测环境为 Windows 11、CPU、Python 3.13.5、PyTorch 2.8.0+cpu。下列命令在 PowerShell 中执行。

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe experiment.py --threads 4 --output-dir results-reproduced
& .\.venv\Scripts\python.exe analyze.py --results-dir results-reproduced --figure-dir results-reproduced/figures
```

首次运行会下载约 30 MB 数据并按发布方的 MD5 校验。`--data-dir` 可指定已有的原始 IDX 压缩文件目录。`--threads` 用于指定 CPU 计算线程数。图表默认使用 Windows 的黑体，其他系统可用 `--font` 提供中文字体文件。省略 `--figure-dir` 可只计算统计指标，直接使用压缩包中的原始预测，无须下载图像。

## 查看原始记录

| 文件 | 内容 |
| --- | --- |
| `experiment.py` | 数据校验与划分、模型、增强、训练和评估 |
| `analyze.py` | 从逐图预测汇总准确率、类别召回率、混淆关系和案例 |
| `make_report.py` | 从实验汇总与图表生成六页 PDF |
| `results/training.json` | 12 次训练的环境、超参数、每轮损失、验证准确率和入选轮次 |
| `results/predictions.npz` | 逐图预测、真值标签、偏移坐标和像素值总和保留比例 |
| `results/accuracy.csv` | 每组、每个平移幅度的均值、样本标准差和各训练种子结果 |
| `results/directions.csv` | 每个位移方向对应的三次平均准确率 |
| `results/summary.json` | 生成报告的精确数值与案例索引 |
| `results/figures/` | 报告使用的两幅统计图与四张测试样本图 |

`predictions.npz` 的 `predictions` 维度是 `(4, 3, 33, 10000)`，依次为实验组、训练种子、偏移和原始测试集索引。组别顺序为 MLP、MLP + 平移增强、CNN、CNN + 平移增强。`offsets` 坐标为 `(dy, dx)`，正值分别代表向下、向右。幅度按两坐标绝对值的最大值计算，0 像素为原图，1、2、4、6 像素各评估 8 个方向。`energy_kept` 为偏移后像素值总和除以原图像素值总和。

如使用已经随附原始记录和图表的源码压缩包，可直接生成报告。

```powershell
& .\.venv\Scripts\python.exe make_report.py --student-id 学号 --name 姓名
```

如按上面的命令重新训练，生成报告时指定新产出的目录。

```powershell
& .\.venv\Scripts\python.exe make_report.py --student-id 学号 --name 姓名 --results-dir results-reproduced --figure-dir results-reproduced/figures
```

`--github` 可将代码仓库链接写在报告首页。`--body-font`、`--heading-font` 可替换 PDF 中文字体。

## 来源

- [Fashion-MNIST 官方数据与 MD5](https://github.com/zalandoresearch/fashion-mnist)
- [Fashion-MNIST 论文](https://arxiv.org/abs/1708.07747)
- [Making Convolutional Networks Shift-Invariant Again](https://proceedings.mlr.press/v97/zhang19a.html)
- [Adam](https://arxiv.org/abs/1412.6980)
- [PyTorch 2.8 文档](https://docs.pytorch.org/docs/2.8/)

本项目使用 OpenAI Codex 辅助编写和执行代码、整理报告。表图来自该实验的运行记录。
