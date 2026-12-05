# AI2026 第二次作业：Python 环境配置

第1、2题仅依赖 Python 标准库，安装 Python 后即可按第4节启动计算题网页。第3题请先完成第1～3节的依赖安装、围棋环境编译与环境检查。**第3题必须编译围棋环境**，否则无法运行棋局、自检与实验。

## 1. 准备 Python 环境

推荐使用 **Python 3.10 或 Python 3.11**，并为本次作业创建独立环境。下面两种方式选择一种即可。

### 方式一：使用 Anaconda/Miniconda（推荐）

在终端中进入本项目根目录，执行：

```bash
conda create -n ai2026_hw2 python=3.11 -y
conda activate ai2026_hw2
python -m pip install --upgrade pip
python -m pip install -r code/mcts/requirements.txt
python -m pip install pytest
```

### 方式二：使用 Python 自带的 venv

在项目根目录执行：

```bash
python -m venv .venv
```

激活环境：

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

如果 Windows PowerShell 提示“禁止运行脚本”，可仅为当前终端临时放行后再激活：

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.venv\Scripts\Activate.ps1
```

安装依赖：

```bash
python -m pip install --upgrade pip
python -m pip install -r code/mcts/requirements.txt
python -m pip install pytest
```

建议始终使用 `python -m pip` 安装依赖，避免将依赖安装到其他 Python 环境中。

## 2. 编译 MCTS 棋类环境（必须）

MCTS 部分的围棋底层棋盘由 C++/Cython 实现，因此需要先安装 C/C++ 编译器：

- Windows：安装 Visual Studio Build Tools，并选择“使用 C++ 的桌面开发”。
- macOS：在终端执行 `xcode-select --install`。
- Linux：安装 GCC/G++。Ubuntu 可执行 `sudo apt install build-essential python3-dev`。

确保已激活上一节创建的 Python 环境，然后从项目根目录执行：

```bash
cd code/mcts/env/go
python setup.py build_ext --inplace

cd ../../../..
```

编译成功后，相应目录中会生成 `.so` 文件（Windows 下为 `.pyd` 文件）。编译过程中出现普通 warning 通常不影响使用；若编译失败，请将完整错误信息发给助教。

> 项目中即使已经存在 `.so` 或 `.pyd` 文件，它也可能是在其他操作系统或 Python 版本下编译的，不一定能在你的电脑上使用。请在当前 Python 环境中完成编译；如遇到扩展模块无法导入，请删除原有的 `.so`/`.pyd` 文件和 `build` 目录后重新编译。

## 3. 检查环境

如果电脑上同时安装了多个 Python，请执行：

```bash
python --version
python -c "import sys; print(sys.executable)"
python -m pip --version
```

请确认 Python 解释器与 pip 的路径属于同一个虚拟环境。各题的启动和测试命令请查看对应 `code` 子目录中的 README。


## 4. 开始作答

题面见 `AI2026_HW1_2.pdf`。请在项目根目录执行以下命令：

| 题目 | 启动命令 | 详细说明 |
| --- | --- | --- |
| 第1、2题：计算题 | `python code/calculation/visualizer.py` | `code/calculation/README.md` |
| 第3题：线性模型与 AlphaGoZero | `python code/mcts/visualizer.py` | `code/mcts/README.md` |

第1、2题仅依赖 Python 标准库，可以在编译围棋环境前完成。第3题需先补全题面要求的六处 TODO，再运行自检和实验。两个网页分别使用本机端口8767和8768；使用期间请保持启动服务的终端运行。

所有题目共用一份报告，提交内容与命名见题面末尾“提交格式”。

**计算题数值填写：** 近似结果请四舍五入保留至少 3 位小数；整数和精确有限小数无需补零（如 2、0.5）。也可填写分数（如 1/3）。中间计算尽量保留精度，最后再舍入；ln、exp 等表达式请先用计算器求值。

第3题默认运行50轮自博弈迭代，每轮训练10个 epoch 后比较一次新旧模型。报告选取代表性轮次展示曲线，完整统计随 JSON 导出，无需逐轮抄写。固定案例报告比较初始、第10轮与最终保留模型；第20、30、40轮仅供可选观察。训练期间保持终端运行，耗时随设备而异。

新旧模型比较由程序生成10个不同的合法四手开局，各交换黑白一次，共20局；每轮使用可复现的种子。对 Random 的评测仍从空棋盘开始。无需额外操作或提交材料。
