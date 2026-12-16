# NumPy OpenCLIP 图文双向检索

[查看实验报告 PDF](report/舒江乐_2025681101_OpenCLIP实验报告.pdf)

Python 程序设计期末项目。已补全课程框架的 TODO-01 至 TODO-09（45 处缺失步骤），使用 NumPy 实现 OpenCLIP ViT-B-32 图像与文本 Transformer 前向、余弦检索与双向对比损失。Pillow 仅负责读图及缩放，模型计算不依赖 PyTorch 或 open_clip。

## 环境与运行

验证环境：Windows 11 x64、Python 3.14.2、NumPy 2.4.1、Pillow 12.3.0。CPU 推理使用 4 个 OpenBLAS 线程。其他系统可安装适配该 Python 版本的 NumPy/Pillow，但报告数值与计时来自上述环境。

在本目录执行：

```powershell
python -m pip install -r requirements.txt
python test.py --check
python test.py --text "a vintage car"
python test.py --image "demo_data/images/n24_020d509f-5f3d-5715-8d16-acafa9d4a034.jpg"
python test.py --interactive
```

交互模式直接输入文字或本地图片路径；输入 q 退出。文字返回最佳图片路径，图片返回最佳 caption 和 headline。`--output results` 可导出检索到的图片、文本和 JSON。

## 附件、权重与数据

从原始 `Python_Final_Project.zip` 解压并保留 `openclip.npz`、`data.csv` 与完整 `demo_data`。本仓库不重复包含模型权重和全量数据表；将它们从课程原压缩包解压，放回与 `clip.py` 同一目录即可运行。

- `openclip.npz` 是课程提供的已微调 FP32 权重，共 151,277,313 个参数，本项目未执行训练。
- `data.csv` 保存 20,000 条新闻元数据；默认图库只包含附件内的 10 张本地图像及配对文本。
- `demo_data/reference.npz` 是独立教师参考。程序先自行计算特征，再用参考进行检查，检索不读取教师特征作为候选库。
- `--full-gallery` 需要未随此附件提供的 `../datasets` 和 `../openclip_teacher`，本次未运行。
- 原始 `demo_data/rebuild.py` 还依赖附件中缺少的 `demo_data/data.csv` 与教师目录，因此本次直接使用已有图片，不依赖恢复脚本。

演示样本为课程预先挑选的成功案例，10/10 通过不能解释为完整数据集的准确率。图片和文字来源为 The New York Times / N24News，逐条来源 URL 见 `demo_data/cases.json`。原课程 README 已保存在 `report/sources/assignment_README.md`。

## 文件结构

| 文件 | 职责 |
| --- | --- |
| preprocess_image.py / preprocess_text.py | 保留课程提供的图像预处理与 BPE |
| image_encoder.py | 补全 Patch、注意力、Transformer、视觉编码 |
| text_encoder.py | 补全文本因果前向、EOT 池化、投影 |
| clip.py | 补全余弦相似度与双向对比损失 |
| test.py | 保留课程参考检查、命令行与交互入口 |
| evaluate_report.py | 运行课程检查，记录误差、计时、自由查询和附加数值验证 |
| report/make_figures.py | 从实际计算特征和本地图像绘制报告图 |
| report/build_report.py | 从同一份结构化内容生成 PDF 与 report.tex |
| report/evidence | 原始检查日志、指标、逐条案例、特征及文件哈希 |
| report/report.tex | 可编辑 XeLaTeX 报告源文件 |
| report/舒江乐_2025681101_OpenCLIP实验报告.pdf | 已生成的报告 PDF |
| output/pdf | 重新构建报告的默认输出目录 |

## 实测结果与复现

```powershell
python evaluate_report.py
```

课程指定 10 个案例通过。图像、文本特征相对教师参考的最大绝对误差分别为 4.544854e-7、2.309680e-7，全部 BPE token 一致。还验证了因果遮罩、截断、Patch 顺序、稳定排序和独立 FP64 损失核算。原始数值位于 `report/evidence/metrics.json`。

报告图与 PDF 为可选依赖，核心模型运行不需要 ReportLab 或 Matplotlib：

```powershell
python -m pip install -r report/requirements-report.txt
python report/make_figures.py
python report/build_report.py --latex
```

本次最终 PDF 由 Tectonic（XeLaTeX 兼容引擎）直接编译 `report/report.tex` 生成，按附件 SZU 模板保留封面、章节及教师批阅页；该 LaTeX 已实测编译成功。`--latex` 会使用已安装的 Tectonic 或 XeLaTeX；也可以在 `report` 目录用 XeLaTeX 编译，或将该目录上传 Overleaf 并选择 XeLaTeX。省略 `--latex` 时提供 ReportLab 排版备份，其段落、表格与结果来自同一份内容。字体优先 Noto CJK，Windows 下回退宋体；最终页数已检查为 10 页。

## 提交说明

截图要求提交 PDF（正文不超过 10 页）和含 README 的 GitHub 仓库地址。生成的 PDF 为 8 页正文加封面、批阅页，共 10 页。提交时复制本仓库主页的网址，与报告 PDF 一并按平台要求提交。

## 来源与实现范围

课程框架、权重、预处理、GELU / LayerNorm、测试及演示数据来自原附件；本次新增 45 处计算、证据记录、报告图和报告。CLIP 原理见 <https://arxiv.org/abs/2103.00020>，ViT 见 <https://arxiv.org/abs/2010.11929>，OpenCLIP 上游为 <https://github.com/mlfoundations/open_clip>。
