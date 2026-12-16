# 第二阶段 · 复用频率和参考构型统计量

与 [CellConstructor 9f41d0f](https://github.com/wftao1995/CellConstructor/commit/9f41d0fbe724e85b55487ddb73b6227df93f36f1) 配套使用。第一阶段对照版本为 python-sscha be7dcd0f 和 CellConstructor 63b80f0。安装命令见下文，两个仓库均使用 perf/large-supercells 分支。

- 保留极化向量的 Fortran 排列，取消虚频检查和谐波自由能计算中的稠密副本。平移判据的累加项非负，达到原阈值即可结束该模式的检查。出现虚频时仍按原顺序匹配模式。
- 打印频率前核对晶胞、坐标、质量、q 网格、动力学矩阵和频率的指纹。数据不匹配时重新对角化。力计算将质量因子乘到位移和输出力上，省去质量加权的稠密矩阵。
- 每个 ensemble 仅保留一组参考二次型，每个构型一个标量。每次检查参考温度、单位比例、质量、q 空间频率、极化和位移的 SHA-256 指纹，以识别原地修改。检查本身要扫描这些输入。Julia 在一次调用内计算傅里叶力和能量。
- 仍需存储原始和当前的完整极化矩阵。初始配对和大超胞密集矩阵仍可能限制规模。

## 本机单线程对照

| 1024 原子合成数据，耗时中位数 | 第一阶段 | 第二阶段 |
|---|---:|---:|
| 无虚频时的检查 | 132.564 ms | 0.155 ms |
| 谐波自由能 | 86.655 ms | 3.323 ms |
| 实空间能量与力，8 个位移 | 27.021 ms | 14.419 ms |
| 打印信息，输出重定向 | 159.201 ms | 1.967 ms |
| 固定矩阵更新权重，64 个构型 | 89.665 ms | 8.601 ms |
| 进程峰值 RSS | 1105 MiB | 1012 MiB |

phase2.py 使用固定种子的正定合成矩阵和随机位移，仅用于测量各段代码。检查、自由能、实空间力各测 5 次，打印测 2 次，更新权重预热一次后测 10 次。输出列依次为操作名、中位数毫秒、截至该步骤的进程峰值 MiB。快照各字段最大绝对差低于 3e-16。单进程峰值受 GC 和分配器影响。

使用 bench.py 的 432 原子 AuAg 算例交替改变矩阵，权重更新中位数从 31.01 降至 27.07 ms，梯度从 2.67 降至 2.13 ms，峰值从 948 降至 892 MiB。首组末快照各字段最大绝对差低于 1e-16。128 原子固定矩阵连续运行 2500 步，预热回收后 RSS 为 741 MiB，第 500 步到最后一步约 957 MiB，结束回收后 742 MiB。没有测试完整生产弛豫、MPI 或 Hessian。

2000 原子合成算例另测了第二阶段，64 个构型固定矩阵更新权重为 16.77 ms，进程峰值 1460 MiB。未计入外部求力和完整优化流程。

从 benchmarks/sscha_memory 目录分别在两个环境中运行同一脚本，将输出分目录保存。以下以第二阶段为例。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=1
mkdir -p raw/stage2
cd raw/stage2
python ../../phase2.py synthetic
SIDE=10 python ../../phase2.py atoms2000
CHANGE=1 SIDE=6 BLOCKS=3 BLOCK=4 python ../../bench.py large
LONG=1 BLOCK=250 python ../../bench.py sustained
```

## 第一阶段 · 大超胞优化与复测

本分支减少 Fourier 权重更新中的数组复制，并用 Julia 按行计算二次型。配套的 [CellConstructor 提交](https://github.com/wftao1995/CellConstructor/commit/63b80f0f8f3db3c43b7d53166a43331aebeacce6) 复用原子映射，缓存最多四套有序 q 网格的配对标记，按 q 点生成相位并原地重排极化向量。晶胞或 q 网格变化时重新匹配。稠密极化矩阵仍需 O(N²) 空间，首次配对仍需 O(nq²) 时间。

在已具备编译依赖、NumPy、Meson、juliacall 和 six 的环境中，从此 SSCHA 分支的仓库根目录执行。两个包沿用上游版本号，同版本切换时需要重新安装。

```bash
git clone -b perf/large-supercells https://github.com/wftao1995/CellConstructor.git ../CellConstructor
python -m pip install --no-build-isolation --no-deps --force-reinstall ../CellConstructor .
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=1
root="$PWD"
mkdir -p benchmarks/sscha_memory/raw/after
cd benchmarks/sscha_memory/raw/after
python "$root/../CellConstructor/tests/TestDiagonalizeSupercell/benchmark_dense.py" dense
CHANGE=1 SIDE=6 BLOCKS=3 BLOCK=4 python "$root/benchmarks/sscha_memory/bench.py" large
```

用未修改的 SSCHA 97b7be62 和 CellConstructor v1.6.2 在另一个环境运行相同脚本，将输出放在 raw/before。可从 raw/after 核对两个版本的首组末快照与最后一次对角化结果。

```python
import numpy as np
for name in ("dense.npz", "large.npz"):
    with np.load("../before/" + name) as ref, np.load(name) as actual:
        for key in ref:
            np.testing.assert_allclose(actual[key], ref[key], atol=1e-8, rtol=0)
```

| 单进程、单线程测试 | 原版 | 两个优化分支 |
|---|---:|---:|
| 432 原子、50 构型，权重更新 | 194.36 ms | 31.01 ms |
| 同一算例，梯度 | 2.08 ms | 2.67 ms |
| 同一进程峰值 RSS | 1034 MiB | 948 MiB |
| 1024 原子合成矩阵，首次对角化 | 889 ms | 805 ms |
| 同一网格，后续三次对角化中位数 | 906 ms | 78 ms |
| 对角化进程峰值 RSS | 423 MiB | 292 MiB |

432 原子算例在 5 次预热后取三组、每组四步的中位数，再取组间中位数。快照中梯度与权重的最大绝对差分别为 6.35e-13 和 2.69e-12。梯度单项没有提速。1024 原子算例使用斜晶胞、合成动力学矩阵，频率一致，极化向量最大绝对差 5.14e-16。峰值取 Linux 进程高水位，受分配器和 GC 时机影响。结果不含完整生产任务的加速承诺。

下列历史数据采自源码优化前。CACHE 仅用于复现早期实验，本分支正常计算无需设置它。

## 原版诊断记录与早期缓存实验 · SSCHA 内存与耗时复测

本机 i7-14700K，SSCHA 97b7be62，CellConstructor 1.6.2，Python 3.12.16，Julia 1.13.5，juliacall 0.9.37。使用官方 test_fourier_gradient 的 AuAg 算例，4×4×4 超胞，50 个构型，0 K，固定随机种子。每个进程预热 5 次。计时只包括更新权重和预条件梯度，排除 ASE EMT 求力、编译、显式回收。未测完整松弛、MPI、Hessian 或用户生产算例。

在 sscha 环境下从本目录运行。Linux/glibc 专用，每次测试会在当前目录生成同名 npz 快照，建议使用独立工作目录。

```bash
script="$PWD/bench.py"
mkdir -p raw
cd raw
python "$script" julia
BLOCKS=3 python "$script" legacy
JTHREADS=8 python "$script" eight
LONG=1 BLOCK=250 python "$script" long
LONG=1 BLOCK=250 PYTHON_JULIACALL_HEAP_SIZE_HINT=512M python "$script" hint
CHANGE=1 BLOCK=10 python "$script" change
CHANGE=1 BLOCK=30 PROFILE=1 PYTHON_JULIACALL_HEAP_SIZE_HINT=512M python "$script" profile
CHANGE=1 BLOCK=20 python "$script" control
CHANGE=1 BLOCK=20 CACHE=1 python "$script" cached
python - <<'PY'
import numpy as np
for x,y in [('control','cached'),('julia','legacy'),('long','hint')]:
    a,b = np.load(x+'.npz'), np.load(y+'.npz')
    for k in a:
        print(x,y,k,np.max(np.abs(a[k]-b[k])))
        np.testing.assert_allclose(a[k],b[k],rtol=0,atol=1e-8)
PY
```

measurements.csv 每行记录一组的单步时间中位数、组末 RSS、可选回收后的 RSS 和进程历史峰值。默认第 5、10 组后触发 Python GC、Julia GC 和 malloc_trim，LONG 只在最后触发。legacy 原始测试取前 3 个完整组后提前停止，未做末次回收。部分测试并发执行，微小时间差不宜解读为加速。不同进程的峰值也可能受 GC 时机影响。

- long 的 RSS 从预热后 724 MiB 到 2500 步后 913 MiB，回收后 719 MiB。hint 峰值 845 MiB，long 峰值 955 MiB。512M 是堆回收提示，不能限制进程总内存。
- 固定矩阵时 Julia 与 legacy 的首组末梯度最大绝对差 7.8e-16。Julia 单线程和 8 线程梯度分别约 0.64 和 0.67 ms。该版本的主要 Julia 循环没有显式多线程。
- CHANGE 交替使用原矩阵及其 1.001 倍，保持晶胞与坐标不变。profile.txt 中 30 步的 DiagonalizeSupercell 累计 1.147 秒，占 1.268 秒的 90%。get_min_dist_into_cell 占 0.757 秒，包含重复求逆。
- CACHE 仅在基准进程内替换距离函数，按晶胞与向量的完整 float64 字节缓存，最多 8192 项。200 步命中 284228 次，未命中 1132 次。权重更新从 25.25 降至 10.64 ms，梯度从 0.73 到 0.70 ms。首组末的梯度、权重和输入力快照逐元素相同。缓存主要节省时间，峰值没有降低。变胞、坐标频繁变化或大体系需复测命中率。正式优化可在 CellConstructor 内复用度量张量及其逆，按晶胞和 q 网格复用映射，变更时失效。
