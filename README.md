# Muon 优化器的有限步正交化与收敛性分析

《优化与博弈》课程论文第 5、6 节的仿真代码和实验记录。

五步 Newton–Schulz 迭代能保留多少线性下降量？在条件数为 100 的矩阵上，近似极因子的谱范数误差为 0.883，但仍保留了 95.7% 的线性下降量。下面的矩阵实验和字符预测实验分别考察这一差异及其对训练的影响。

[核心更新规则](language.py) · [统计结果](results/summary.txt) · [训练曲线](figures/language.pdf) · [单步对照](figures/frozen.pdf)

## 论文图表与代码

| 论文位置 | 实验 | 程序 | 原始记录 | 图 |
| --- | --- | --- | --- | --- |
| §5.1，表 2 | 给定奇异值谱的矩阵 | [diagnostics.py](diagnostics.py) | [spectra.csv](results/spectra.csv) | [图 1](figures/spectra.pdf) |
| §5.2，表 3 | 矩阵最小二乘 | [diagnostics.py](diagnostics.py) | [quadratic.csv](results/quadratic.csv) | [图 2](figures/quadratic.pdf) |
| §5.3，表 4 | 随机二次问题，每个预算重复 64 次 | [diagnostics.py](diagnostics.py) | [stochastic.csv](results/stochastic.csv) | [图 3](figures/stochastic.pdf) |
| §6.1–6.3，表 5–7 | 字符级 Transformer 的四组训练 | [language.py](language.py) | [训练曲线与测试结果](results/language/) | [图 4](figures/language.pdf)、[图 5](figures/steps.pdf) |
| §6.4，表 8 | 在相同权重处比较三个更新方向 | [frozen.py](frozen.py) | [种子 11](results/language/branch_11.csv)、[23](results/language/branch_23.csv)、[37](results/language/branch_37.csv) | [图 6](figures/frozen.pdf) |
| §6.5，表 9 | CPU 时间和末段训练损失 | [language.py](language.py) | [训练记录](results/language/) | — |
| §6.5，预实验 | 四层模型，300 步 | [muon_lab.py](pilot/muon_lab.py) | [预实验记录](pilot/results/) | — |

## 字符预测结果

三层模型有 164,864 个参数。每组用随机种子 11、23、37 各训练 2,000 步。下表对应论文表 7，交叉熵以 nat/字符为单位，标准差为样本标准差。

| 方法 | 记录前缀 | 平均测试交叉熵 ± 标准差 | 字符困惑度 |
| --- | --- | ---: | ---: |
| AdamW | `adamw` | 2.1417 ± 0.0112 | 8.514 |
| Muon，五步近似 | `ns` | 1.9865 ± 0.0119 | 7.290 |
| Muon，五步近似且逐矩阵等长 | `scaled` | 1.9809 ± 0.0020 | 7.249 |
| Muon，数值 SVD | `svd` | 1.9331 ± 0.0071 | 6.911 |

[language.py](language.py) 中的 `polar` 计算更新方向，`Step.step` 实现动量递推和参数更新。主实验用普通指数滑动平均，按 Frobenius 范数归一化，五次 Taylor 多项式的系数为 (15/8, −5/4, 3/8)。[Muon 原作者实现](https://github.com/KellerJordan/Muon) 中的另一组系数用于固定奇异值谱的对照。

训练中的 `scaled` 按满秩极因子的长度缩放。单步实验中的 `matched` 按同一检查点处数值 SVD 方向的实际长度缩放。三个种子各取 20 个检查点，重放误差见 [replay](results/replay/)。

## 核对已有数据

以下命令均在仓库根目录运行。只核对统计量需要 Python 3.12 和 NumPy，无需下载语料或重新训练。

```bash
python -m pip install numpy==2.3.5
python summarize.py
```

[summarize.py](summarize.py) 检查同种子下的初始权重、训练窗口顺序、训练步数和初始验证损失，再计算配对差值。每次训练的测试交叉熵在 JSON 的 `test_ce` 字段中，CSV 每 50 步记录一次验证交叉熵。困惑度取三次平均测试交叉熵的指数。

仅重绘六张图时，安装 Matplotlib 和中文字体（如 Noto Sans CJK SC 或微软雅黑）后运行 [figures.py](figures.py)。

```bash
python -m pip install matplotlib==3.10.8
python figures.py --out checkfigures
```

## 从头复现实验

论文采用 Linux、Python 3.12.16、PyTorch 2.7.1 CPU 版和单计算线程。建议使用独立的 Python 3.12 环境。矩阵实验使用双精度，字符模型使用单精度。

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python diagnostics.py --out new
python language.py --out new/language
python frozen.py --out new/language
python summarize.py --data new
python figures.py --data new --out newfigures
```

- 脚本首次训练时下载 [Tiny Shakespeare 原始文本](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)，按字符顺序划分训练、验证和测试集，比例为 8∶1∶1。也可把论文附件中的 `input.txt` 放到仓库根目录。保留原始换行符，脚本会核对 SHA-256。
- 重放前先在同一环境下运行训练脚本。`frozen.py` 每 100 步核对一次 NS-5 的验证损失。平台和运算库差异可能影响重放，训练计时也随机器而变。
- 新数据和图片分别保存在 `new/` 和 `newfigures/`，原始记录保留在 `results/` 和 `figures/`。若只想测试环境，可先运行 `python language.py --methods ns --seeds 11 --steps 50 --out smoke`。
- 另行复现 300 步预实验可执行 `python pilot/muon_lab.py --cpu --train --threads 1`。程序会在 `pilot/` 中单独读取或下载语料，结果写入 `pilot/outputs/`。预实验和主实验的模型规模、数据划分不同，分别汇报。
