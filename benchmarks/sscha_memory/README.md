# 大超胞优化与复测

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
