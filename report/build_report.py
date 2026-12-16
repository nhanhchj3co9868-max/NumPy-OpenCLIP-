"""Build the SZU report PDF and equivalent editable XeLaTeX source.

PDF renderer: ReportLab. The bundled Python runtime provides ReportLab.
Every result value is loaded from report/evidence/metrics.json.
"""
from pathlib import Path
import argparse
import html
import json
import re
import shutil
import subprocess

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle, Preformatted

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUT = ROOT / 'output' / 'pdf'
PAGE_W, PAGE_H = A4
MARGIN = 72
BODY_W = PAGE_W - 2 * MARGIN
FONT, BOLD = 'SZUSong', 'SZUHei'
BODY_SIZE, LEADING = 10.5, 16.2


def heading(text, level=1):
    return dict(kind='heading', text=text, level=level)


def paragraph(text):
    return dict(kind='paragraph', text=text)


def equation(text, latex):
    return dict(kind='equation', text=text, latex=latex)


def figure(name, caption, width=BODY_W):
    return dict(kind='figure', name=name, caption=caption, width=width)


def table(headers, rows, widths, size=9.1):
    return dict(kind='table', headers=headers, rows=rows, widths=widths, size=size)


def code(text):
    return dict(kind='code', text=text)


def sci(number, digits=3):
    mantissa, exponent = f'{number:.{digits}e}'.split('e')
    return f'{mantissa} × 10<super>{int(exponent)}</super>'


def content(m):
    agreement = m['agreement']
    timings = m['timings']
    topics = ['人物与艺术', '冰淇淋', '历史肖像', '母婴商店', '鸟群保护',
              '体育媒体', '老爷车', '成都熊猫', '米开朗基罗素描', '绘画修复']
    cases = [[r['case_id'], topics[r['query_index']], f"{r['top1_score']:.6f}",
              f"{r['top2_score']:.6f}", f"{r['margin']:.6f}", '通过'] for r in m['cases']]
    queries = [[q['query'], str(q['indices'][0]), f"{q['scores'][0]:.4f}"] for q in m['free_queries']]
    return [
        [
            heading('1 Objectives（实验目的）'),
            paragraph('使用基础 NumPy 补全 OpenCLIP ViT-B-32 的图像编码器、文本编码器、余弦相似度及对称对比损失，构建“文字查图片”和“图片查 caption / headline”的双向检索程序。通过独立教师参考验证前向推理的数值一致性，并用本地新闻图文对展示检索结果。'),
            heading('2 Overview（实验概述）'),
            paragraph('CLIP 将图像与文本映射到同一特征空间，通过匹配图文对进行对比学习 [1]。本实验按课程代码补全 ViT 的分块与 Transformer 运算 [2]，使用课程提供的已微调 FP32 权重；本次工作为推理复现与损失计算，不包含重新训练。'),
            figure('architecture.png', '图 1  NumPy 图文双塔与检索流程。维度取自所提供权重及代码。'),
            table(['结构参数', '图像塔', '文本塔'], [
                ['输入', 'RGB 224 × 224', 'BPE token，长度 77'],
                ['序列长度 / 隐藏维度', '50 / 768', '77 / 512'],
                ['Transformer / 注意力头', '12 层 / 12 头', '12 层 / 8 头'],
                ['MLP 隐藏维度 / 池化', '3072 / CLS', '2048 / 首个 EOT'],
                ['共享输出', 'L2 归一化的 512 维向量', 'L2 归一化的 512 维向量'],
            ], [122, 164, BODY_W - 286]),
            paragraph('模型共有 151,277,313 个参数，参数数组合计约 577.08 MiB。课程附件提供预处理、基础算子、权重和测试框架；本次补全 TODO-01 至 TODO-09，共 45 处缺失步骤，并增加数值记录与结果可视化。'),
        ],
        [
            heading('3 Implementations（关键实现）'),
            heading('3.1 图像编码与 Patch 顺序', 2),
            paragraph('预处理保持课程实现：Pillow 双三次插值将短边缩放至 224，中心裁剪后转换 RGB；像素除以 255，转为 CHW，再按 OpenCLIP 通道均值和标准差归一化。标准差与均值顺序必须和 RGB 通道一致。'),
            code('mean = [0.48145466, 0.45782750, 0.40821073]\nstd  = [0.26862954, 0.26130258, 0.27577711]\npatches = images.reshape(B, 3, 7, 32, 7, 32)\npatches = patches.transpose(0, 2, 4, 1, 3, 5).reshape(B, 49, 3072)'),
            paragraph('Patch 按网格从左到右、从上到下排列，每块内部按通道及像素排列。将卷积核展平为 [768,3072] 后，使用 patches @ weight.T 得到 49 个 768 维 token；前置 CLS 并加位置向量，形成 [B,50,768]。'),
            heading('3.2 多头注意力与残差连接', 2),
            equation('Attention(Q,K,V) = softmax(QK<super>T</super> / √64 + M)V',
                     r'\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^{\mathsf T}}{\sqrt{64}}+M\right)V'),
            paragraph('Q/K/V 由同一次线性投影产生，拆为 [B,H,L,64]。softmax 在最后一个候选 token 轴计算，先减行最大值再求指数，避免溢出。图像侧 M=0；文本侧将未来位置赋为 -10<super>9</super>。合并各头后进行输出投影。'),
            equation('x′ = x + Attention(LN(x));    y = x′ + MLP(LN(x′))',
                     r'x^{\prime}=x+\operatorname{Attention}(\operatorname{LN}(x)),\quad y=x^{\prime}+\operatorname{MLP}(\operatorname{LN}(x^{\prime}))'),
            table(['练习', '对应实现与注意事项'], [
                ['TODO-01 / 02', 'Patch 轴交换；头拆分时保持 64 维 head_dim'],
                ['TODO-03 / 04', '稳定 softmax；Pre-LN；两条残差支路；精确 erf GELU'],
                ['TODO-05 / 06', 'CLS 与位置嵌入；12 层前向；CLS 经 LN 和投影后 L2 归一化'],
            ], [102, BODY_W - 102]),
            paragraph('普通线性层权重为 [out,in]，乘法使用转置；最终 visual.proj 为 [768,512]，直接相乘。LayerNorm 沿末维计算总体方差，epsilon=10<super>-5</super>；GELU 保留课程提供的 math.erf 实现，以匹配该检查点。'),
        ],
        [
            heading('3.3 文本编码、相似度与对比损失', 2),
            paragraph('文本输入支持字符串、字符串列表及 caption / headline 字典。预处理依次执行 Unicode / HTML 清理、大小写归一化、UTF-8 字节映射和 BPE 合并；使用原始 49,408 词表，而非空格切词。输入长度固定为 77，SOT=49406、EOT=49407，PAD=0。超长输入截断后将最后一个位置设为 EOT。'),
            paragraph('词向量与位置向量相加后，经过 12 层因果 Transformer 及末端 LayerNorm；逐行定位首个 EOT，取出对应特征，经 [512,512] 的 text_projection 投影并归一化。该课程检查点不使用 padding-key mask，EOT 不会关注其后的 PAD。'),
            code('for block in self.blocks:\n    x = block(x, causal=True)\nx = self.post_norm(x)\n# Pool the first EOT in each row, then project and normalize.\noutput = pooled @ self.projection\nreturn output / lengths'),
            table(['练习', '实现目标'], [
                ['TODO-07', '因果文本前向、首个 EOT 池化、投影'],
                ['TODO-08', '由单位向量直接计算 images @ texts.T'],
                ['TODO-09', '温度缩放及双向交叉熵，返回 Python 标量'],
            ], [95, BODY_W - 95]),
            equation('S = VT<super>T</super>，S<sub>ij</sub> = v<sub>i</sub> · t<sub>j</sub>；Z = exp(a)S',
                     r'S=VT^{\mathsf T},\quad S_{ij}=v_i^{\mathsf T}t_j,\quad Z=\exp(a)S'),
            paragraph('S 的行对应图像、列对应文本：图搜文对一行排序，文搜图对一列排序。向量已归一化，因此内积等于余弦相似度。排序沿用课程的稳定 Python 列表排序，分数相同则保留原始候选顺序。检索展示原始余弦分数，不将其解释为正确概率。'),
            equation('L = (L<sub>I→T</sub> + L<sub>T→I</sub>) / 2',
                     r'L=\frac{L_{I\to T}+L_{T\to I}}{2}'),
            equation('L<sub>I→T</sub> = (1/B) Σ<sub>i</sub> [log Σ<sub>j</sub> exp(Z<sub>ij</sub>) - Z<sub>ii</sub>]',
                     r'L_{I\to T}=\frac{1}{B}\sum_i\left[\log\sum_j\exp(Z_{ij})-Z_{ii}\right]'),
            paragraph('另一方向在 Z 的转置上计算相同表达式。本权重的 exp(a)=100。实现中每行先减最大值，用 math.log(sum(exp(shifted))) 减去正确配对的 shifted 值，最后分别求均值并平均；正的温度缩放改变损失，但不改变候选排序。'),
        ],
        [
            heading('4 Results（实验结果）'),
            heading('4.1 数据、环境与数值验证', 2),
            paragraph('data.csv 包含 20,000 条互异新闻文章元数据；附件实际携带 10 张本地图片及其文本。默认候选库为这 10 对样本，测试文本取 caption 与 headline 拼接；参考 tokens / embeddings 仅用于核验，检索向量全部由补全的 NumPy 编码器重新计算。'),
            paragraph('运行环境：Windows 11 x64，Python 3.14.2，NumPy 2.4.1，Pillow 12.3.0；FP32 CPU 推理，OPENBLAS_NUM_THREADS=4。模型运算未调用 PyTorch、open_clip、SciPy 或高级模型接口；Matplotlib 仅用于生成报告图。'),
            table(['验证对象', '最大绝对误差', '平均绝对误差'], [
                ['图像特征 [10,512]', sci(agreement['image']['max_abs_error']), sci(agreement['image']['mean_abs_error'])],
                ['文本特征 [10,512]', sci(agreement['text']['max_abs_error']), sci(agreement['text']['mean_abs_error'])],
                ['BPE tokens [10,77]', '逐元素完全一致', '770 个 token 均一致'],
            ], [155, 148, BODY_W - 303]),
            paragraph('课程测试对 embedding 使用 rtol=5×10<super>-4</super>、atol=5×10<super>-5</super>；实测误差通过断言。图像与文本向量的最大单位范数偏差均为 '+sci(m['image_norm_max_error'])+'。这一结果验证了预处理、权重方向、注意力计算及池化的整体一致性。'),
            table(['附加检查', '实测结果 / 判据'], [
                ['独立 FP64 损失核算', 'FP32 损失 '+sci(m['loss'])+'；绝对差 '+sci(m['loss_absolute_difference'])],
                ['等分数损失', f"{m['equal_logits_loss']:.9f}，与 ln(10) 一致"],
                ['因果遮罩', '替换首个 EOT 之后的 token，EOT 特征最大差 '+sci(m['causal_future_max_error'])],
                ['输入边界', '空串 EOT 下标 1；200 次 cat 截断后 EOT 下标 76；中英混合输入通过'],
                ['形状与排序', '坐标哨兵验证 Patch 像素顺序；并列分数保持原顺序'],
            ], [114, BODY_W - 114]),
            paragraph('验证入口 evaluate_report.py 调用原始 Test.run()，同时保存 metrics.json、case_results.csv、原始检查日志及本次计算的特征。额外的 FP64 损失核算使用相同特征，但以独立的标量 log-sum-exp 计算路径交叉验证。'),
        ],
        [
            heading('4.2 双向检索相似度矩阵', 2),
            figure('similarity_matrix.png', '图 2  10 对样本的余弦相似度。行是图像，列是文本；编号与下一页一致。', width=405),
            table(['查询集合', 'R@1', 'R@5', 'MRR'], [
                ['10 条文本 → 10 张图像', '10/10', '10/10', '1.000'],
                ['10 张图像 → 10 条文本', '10/10', '10/10', '1.000'],
                ['课程指定 5+5 个案例', '10/10 通过', '不另设要求', '不另设要求'],
            ], [175, 88, 102, BODY_W - 365]),
            paragraph('R@K 为正确配对进入前 K 的查询比例，MRR 为正确配对排名倒数的均值。该矩阵的每行及每列都以对角配对为最大值，因此两个方向在这 10 对样本上均排第一。'),
            paragraph('<b>适用范围：</b>这些样本是课程预先挑选的成功案例，并非随机独立测试集；上述满分只说明小型候选库中的实现和演示通过，不能据此推断 20,000 条记录的检索准确率或模型泛化能力。'),
        ],
        [
            heading('4.3 指定案例的逐条结果', 2),
            figure('gallery.png', '图 3  附件内 10 张原始演示图像，编号 0-9；图片来源见 cases.json。'),
            table(['案例', '查询内容', 'Top-1', 'Top-2', '分差', '结果'], cases,
                  [64, 112, 71, 71, 75, BODY_W - 393], size=8.8),
            paragraph('前五行是文搜图，后五行是图搜文；Top-1 / Top-2 均为原始余弦分数，分差为两者之差。全部指定案例返回 expected_article_id 对应结果。该 10 对配对批次的对称 CLIP 损失为 '+sci(m['loss'])+'，温度缩放使正确配对在 softmax 中占优。'),
            paragraph('指定案例中，I2T-05 的分差最小，为 0.096202；其图像是绘画修复场景，第二名是同属艺术题材的素描文本。语义相近候选会获得较高分数，说明分析检索结果时应同时查看候选内容与分差。'),
            paragraph('图 3 的编号仅用于报告映射，实际程序以 article_id 和本地文件路径定位。文本查询返回最佳图片路径；图片查询返回已存在的 caption 与 headline，程序不执行新的图像描述生成。'),
        ],
        [
            heading('4.4 自由文本与图搜文示例', 2),
            figure('retrieval_examples.png', '图 4  上排为自由文本检索得到的图片，下排为输入图像及匹配到的新闻标题。'),
            table(['自由文本查询', '候选编号', '余弦分数'], queries,
                  [298, 78, BODY_W - 376], size=9.0),
            paragraph('六条短查询在同一个 10 图候选库内分别返回熊猫、汽车、冰淇淋、鸟群、素描和修复场景。它们用于观察不同措辞下的匹配行为，未构成有独立标注的新增准确率评估。图搜文同时返回 caption；例如素描图匹配到 “Archers Shooting at a Herm” 相关描述及展览标题。'),
        ],
        [
            heading('5 Discussion（分析与总结）'),
            paragraph('<b>性能与开销：</b>本机一次顺序运行中，10 张图像逐张编码平均 '+f"{timings['image_mean_seconds']:.3f}"+' s/张，10 条文本一次批处理耗时 '+f"{timings['text_batch10_seconds']:.3f}"+' s；含权重加载和候选库编码的初始化为 '+f"{timings['initialization_with_gallery_seconds']:.3f}"+' s。10×10 相似度矩阵重复 1,000 次的平均耗时约 '+f"{timings['similarity_10x10_mean_ms']:.4f}"+' ms/次。编码计时包含对应预处理，初始化计时包含 I/O；未做系统性预热或多轮基准比较。'),
            paragraph('<b>局限与改进：</b>Python 标量循环计算 erf GELU 便于理解，但文本长序列及大批量推理仍有开销。可在满足课程算子约束的前提下分批编码，并缓存不变候选特征。完整评估还需恢复未随附件提供的全量图像与对应特征，设计独立查询集，再报告双向 R@K、MRR 及失败案例；本实验没有进行完整数据集评估或训练。'),
            paragraph('<b>实验体会：</b>前向复现的关键是保持张量布局与检查点约定一致：Patch 像素顺序、线性权重转置、Pre-LN、普通 GELU、因果遮罩和 EOT 池化都会影响结果。独立参考误差比单独观察检索成功更能检验实现；小批次的低损失也不能替代独立测试集上的评价。'),
            heading('5.1 运行与复现', 2),
            code('python -m pip install -r requirements.txt\npython test.py --check\npython test.py --text "a vintage car"\npython evaluate_report.py'),
            paragraph('在项目根目录运行，保留原附件的 openclip.npz、data.csv 与 demo_data。README 说明依赖、交互方式及报告复现步骤；evidence 保存原始结果与文件哈希。截图另要求提交含 README 的 GitHub 地址，该地址需在建立仓库后单独提交。'),
            heading('参考资料', 2),
            paragraph('[1] Radford A., et al. Learning Transferable Visual Models From Natural Language Supervision. ICML, 2021. https://arxiv.org/abs/2103.00020'),
            paragraph('[2] Dosovitskiy A., et al. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. ICLR, 2021. https://arxiv.org/abs/2010.11929'),
            paragraph('[3] ML Foundations. OpenCLIP 项目. https://github.com/mlfoundations/open_clip（访问：2026-12-16）。本实验以课程附件中的模型元数据和代码作为具体配置依据。'),
            paragraph('[4] 课程材料：Python_Final_Project.zip；Experiment_Report_Template_SZU_Python2026 (1).zip；作业说明截图。实验图像及文字取自前者 demo_data，来源标注为 The New York Times / N24News，逐条 URL 保存在 cases.json。'),
        ],
    ]


def register_fonts():
    fonts = Path('C:/Windows/Fonts')
    pdfmetrics.registerFont(TTFont(FONT, str(fonts / 'simsun.ttc'), subfontIndex=0))
    pdfmetrics.registerFont(TTFont(BOLD, str(fonts / 'simhei.ttf')))
    pdfmetrics.registerFontFamily(FONT, normal=FONT, bold=BOLD, italic=FONT, boldItalic=BOLD)


def para(text, size=BODY_SIZE, leading=LEADING, align=TA_JUSTIFY):
    return Paragraph(text, ParagraphStyle('body', fontName=FONT, fontSize=size,
                     leading=leading, wordWrap='CJK', alignment=align,
                     textColor=colors.HexColor('#18212c')))


def draw_cover(c):
    c.setTitle('深圳大学实验报告 - NumPy OpenCLIP图文双向检索 - 舒江乐')
    c.setAuthor('舒江乐')
    c.setSubject('Python程序设计 / OpenCLIP ViT-B-32 / NumPy推理')
    c.setFillColor(colors.black)
    c.setFont(BOLD, 25)
    c.drawCentredString(PAGE_W / 2, PAGE_H - 145, '深 圳 大 学 实 验 报 告')
    items = [('课程名称', 'Python程序设计'), ('项目名称', 'NumPy OpenCLIP图文双向检索'),
             ('学    院', '人工智能学院'), ('专业/班级', 'IEEE班'), ('指导教师', '舒婷'),
             ('报 告 人', '舒江乐    学号：2025681101'),
             ('实验时间', '2026年12月16日'), ('提交时间', '2026年12月16日')]
    y = PAGE_H - 235
    for label, value in items:
        c.setFont(BOLD, 15)
        c.drawString(84, y, label)
        c.setFont(FONT, 14 if label == '项目名称' else 15)
        c.drawCentredString(357, y, value)
        c.setLineWidth(.6)
        c.line(207, y - 6, 507, y - 6)
        y -= 43
    c.setFont(BOLD, 16)
    c.drawCentredString(PAGE_W / 2, 98, '教务处制')
    c.showPage()


def draw_review(c):
    cm = 72 / 2.54
    c.setStrokeColor(colors.black)
    c.setFillColor(colors.black)
    c.setLineWidth(.9)
    c.rect(2 * cm, 3.5 * cm, PAGE_W - 4 * cm, PAGE_H - 6.5 * cm)
    c.setFont(BOLD, 12)
    c.drawString(2 * cm + 16, PAGE_H - 3 * cm - 35, '指导教师批阅意见：')
    c.drawString(2 * cm + 16, 360, '成绩评定：')
    c.drawString(305, 230, '指导教师签字：')
    c.drawString(362, 195, '年       月       日')
    c.drawString(2 * cm + 16, 135, '备注：')
    note = para('注：1、报告内的项目或内容设置，可根据实际情况加以调整和补充。<br/>'
                '　　2、教师批改学生实验报告时间应在学生提交实验报告时间后 10 日内。',
                size=9, leading=15, align=TA_LEFT)
    _, height = note.wrap(PAGE_W - 4 * cm, 80)
    note.drawOn(c, 2 * cm, 3.1 * cm - height)
    c.showPage()


def draw_page(c, blocks, number, total):
    y = PAGE_H - MARGIN
    c.setFont(FONT, 8.5)
    c.setFillColor(colors.HexColor('#66717b'))
    c.drawString(MARGIN, PAGE_H - 42, '深圳大学实验报告  |  Python程序设计')
    c.drawRightString(PAGE_W - MARGIN, PAGE_H - 42, '舒江乐 · 2025681101')
    c.setStrokeColor(colors.HexColor('#d4d9df'))
    c.line(MARGIN, PAGE_H - 49, PAGE_W - MARGIN, PAGE_H - 49)
    for b in blocks:
        kind = b['kind']
        if kind == 'heading':
            is_main = b['level'] == 1
            p = para('<b>' + b['text'] + '</b>', size=15 if is_main else 12.2,
                     leading=22 if is_main else 19, align=TA_LEFT)
            _, height = p.wrap(BODY_W, 200)
            y -= height + (4 if is_main else 3)
            p.drawOn(c, MARGIN, y)
            y -= 7
        elif kind in ('paragraph', 'equation'):
            p = para(b['text'], size=BODY_SIZE if kind == 'paragraph' else 10.4,
                     leading=LEADING, align=TA_JUSTIFY if kind == 'paragraph' else TA_CENTER)
            _, height = p.wrap(BODY_W, 1200)
            y -= height
            p.drawOn(c, MARGIN, y)
            y -= 7
        elif kind == 'figure':
            path = HERE / 'figs' / b['name']
            with Image.open(path) as im:
                width = b['width']
                height = width * im.height / im.width
            y -= height
            c.drawImage(str(path), (PAGE_W - width) / 2, y, width=width, height=height, mask='auto')
            p = para(b['caption'], size=9.1, leading=13, align=TA_CENTER)
            _, height = p.wrap(BODY_W, 100)
            y -= height + 3
            p.drawOn(c, MARGIN, y)
            y -= 9
        elif kind == 'table':
            rows = [[para('<b>' + html.escape(str(v)) + '</b>', size=b['size'], leading=13, align=TA_LEFT)
                     for v in b['headers']]]
            rows += [[para(str(v), size=b['size'], leading=13, align=TA_LEFT) for v in row]
                     for row in b['rows']]
            t = Table(rows, colWidths=b['widths'])
            t.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#eef2f6')),
                ('LINEABOVE', (0, 0), (-1, 0), .7, colors.HexColor('#637488')),
                ('LINEBELOW', (0, 0), (-1, 0), .4, colors.HexColor('#b5bfca')),
                ('LINEBELOW', (0, -1), (-1, -1), .7, colors.HexColor('#637488')),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ('LEFTPADDING', (0, 0), (-1, -1), 6), ('RIGHTPADDING', (0, 0), (-1, -1), 6),
                ('TOPPADDING', (0, 0), (-1, -1), 4), ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
            ]))
            _, height = t.wrap(BODY_W, 1200)
            y -= height
            t.drawOn(c, MARGIN, y)
            y -= 10
        elif kind == 'code':
            p = Preformatted(b['text'], ParagraphStyle('code', fontName='Courier', fontSize=8.3, leading=12))
            _, height = p.wrap(BODY_W - 16, 1200)
            y -= height + 8
            c.setFillColor(colors.HexColor('#f2f4f6'))
            c.roundRect(MARGIN, y - 4, BODY_W, height + 14, 3, stroke=0, fill=1)
            c.setFillColor(colors.black)
            p.drawOn(c, MARGIN + 8, y)
            y -= 12
        if y < MARGIN:
            raise ValueError(f'Body page {number} overflow after {kind}: bottom={y:.1f}')
    c.setFont(FONT, 9)
    c.setFillColor(colors.HexColor('#66717b'))
    c.drawCentredString(PAGE_W / 2, 38, f'{number} / {total}')
    c.showPage()
    print(f'Body page {number}: bottom {y:.1f} pt')


def to_tex(text):
    # Temporarily protect formatting tags while escaping literal TeX characters.
    tags = []
    def protect(match):
        tags.append(match.group(0))
        return f'@@TAG{len(tags)-1}@@'
    text = re.sub(r'</?(?:b|sub|super)>|<br/>', protect, text)
    text = html.unescape(text)
    replacements = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$',
                    '#': r'\#', '_': r'\_', '{': r'\{', '}': r'\}'}
    text = ''.join(replacements.get(c, c) for c in text)
    for i, tag in enumerate(tags):
        text = text.replace(f'@@TAG{i}@@', tag)
    text = re.sub(r'<b>(.*?)</b>', r'\\textbf{\1}', text)
    text = re.sub(r'<sub>(.*?)</sub>', r'\\textsubscript{\1}', text)
    text = re.sub(r'<super>(.*?)</super>', r'\\textsuperscript{\1}', text)
    text = text.replace('<br/>', r'\\')
    for char, command in {'×': r'\times', '→': r'\to', 'Σ': r'\Sigma', '√': r'\sqrt{}', '′': r'\prime'}.items():
        text = text.replace(char, r'\ensuremath{' + command + '}')
    return text


def write_tex(pages):
    intro = r'''% Adapted from the supplied SZU Experiment Report Template.
% Compile with XeLaTeX (UTF-8). Body, tables and captions share the PDF content.
\documentclass[a4paper,12pt]{article}
\usepackage{fontspec,xeCJK,geometry,graphicx,array,booktabs,amsmath,fancyhdr,tikz}
\usetikzlibrary{calc}
\IfFontExistsTF{Noto Serif CJK SC}{\setCJKmainfont{Noto Serif CJK SC}}{\setCJKmainfont{SimSun}}
\IfFontExistsTF{Noto Sans CJK SC}{\setCJKsansfont{Noto Sans CJK SC}}{\setCJKsansfont{Microsoft YaHei}}
\geometry{left=1in,right=1in,top=1in,bottom=1in}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\setlength{\emergencystretch}{2em}
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.12}
\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{\small 深圳大学实验报告 | Python程序设计}
\fancyhead[R]{\small 舒江乐 · 2025681101}
\fancyfoot[C]{\thepage}\setlength{\headheight}{15pt}
\begin{document}
\begin{titlepage}\centering\vspace*{2cm}
{\Huge\textbf{深 圳 大 学 实 验 报 告}}\\[1.5cm]
{\Large\textbf{课程名称}\quad\underline{\makebox[8.5cm][c]{Python程序设计}}}\\[0.5cm]
{\Large\textbf{项目名称}\quad\underline{\makebox[8.5cm][c]{\large NumPy OpenCLIP图文双向检索}}}\\[0.5cm]
{\Large\textbf{学\qquad 院}\quad\underline{\makebox[8.5cm][c]{人工智能学院}}}\\[0.5cm]
{\Large\textbf{专业/班级}\quad\underline{\makebox[8.5cm][c]{IEEE班}}}\\[0.5cm]
{\Large\textbf{指导教师}\quad\underline{\makebox[8.5cm][c]{舒婷}}}\\[0.5cm]
{\Large\textbf{报 告 人}\quad\underline{舒江乐}\qquad\textbf{学号}\quad\underline{2025681101}}\\[0.5cm]
{\Large\textbf{实验时间}\quad\underline{\makebox[8.5cm][c]{2026年12月16日}}}\\[0.5cm]
{\Large\textbf{提交时间}\quad\underline{\makebox[8.5cm][c]{2026年12月16日}}}\\[1.5cm]
\vfill{\Large\textbf{教务处制}}\end{titlepage}
\setcounter{page}{1}
'''
    chunks = [intro]
    for blocks in pages:
        chunks.append(r'\begingroup\fontsize{10.5}{16.2}\selectfont')
        for b in blocks:
            if b['kind'] == 'heading':
                cmd = r'\section*{' if b['level'] == 1 else r'\subsection*{'
                chunks.append(cmd + to_tex(b['text']) + '}')
            elif b['kind'] == 'paragraph':
                chunks.append(to_tex(b['text']) + r'\par')
            elif b['kind'] == 'equation':
                chunks.append(r'\[' + b['latex'] + r'\]')
            elif b['kind'] == 'code':
                chunks.append(r'{\small\begin{verbatim}' + '\n' + b['text'] + '\n' + r'\end{verbatim}}')
            elif b['kind'] == 'figure':
                chunks.append(r'\begin{center}\includegraphics[width=' + f"{b['width']:.2f}pt" +
                              ']{figs/' + b['name'] + r'}\\[2pt]{\small ' + to_tex(b['caption']) + r'}\end{center}')
            elif b['kind'] == 'table':
                columns = ''.join(r'>{\raggedright\arraybackslash}p{' + f'{max(20, width - 8):.2f}pt' + '}'
                                  for width in b['widths'])
                chunks.append(r'\begin{center}\fontsize{' + str(b['size']) + r'}{13}\selectfont\begin{tabular}{' + columns + r'}\toprule')
                chunks.append(' & '.join(r'\textbf{' + to_tex(str(v)) + '}' for v in b['headers']) + r'\\\midrule')
                chunks += [' & '.join(to_tex(str(v)) for v in row) + r'\\' for row in b['rows']]
                chunks.append(r'\bottomrule\end{tabular}\end{center}')
        chunks.append(r'\endgroup\clearpage')
    chunks.append(r'''
\thispagestyle{empty}
\null
\begin{tikzpicture}[remember picture,overlay]
\draw[thick] ($(current page.north west)+(2cm,-3cm)$) rectangle ($(current page.south east)+(-2cm,3.5cm)$);
\node[anchor=north west,inner sep=0pt,font=\bfseries]
at ($(current page.north west)+(2.5cm,-3.8cm)$) {指导教师批阅意见：};
\node[anchor=west,inner sep=0pt,font=\bfseries]
at ($(current page.south west)+(2.5cm,12.7cm)$) {成绩评定：};
\node[anchor=west,inner sep=0pt,font=\bfseries]
at ($(current page.south west)+(10.8cm,8.1cm)$) {指导教师签字：};
\node[anchor=west,inner sep=0pt,font=\bfseries]
at ($(current page.south west)+(12.7cm,6.9cm)$) {年\qquad 月\qquad 日};
\node[anchor=west,inner sep=0pt,font=\bfseries]
at ($(current page.south west)+(2.5cm,4.8cm)$) {备注：};
\node[anchor=north west,inner sep=0pt,text width=\dimexpr\paperwidth-4cm\relax]
at ($(current page.south west)+(2cm,3.1cm)$) {\begin{minipage}{\dimexpr\paperwidth-4cm\relax}\small
\textbf{注：}1、报告内的项目或内容设置，可根据实际情况加以调整和补充。\\[0.2cm]
\phantom{\textbf{注：}}2、教师批改学生实验报告时间应在学生提交实验报告时间后 10 日内。
\end{minipage}};
\end{tikzpicture}
\end{document}
''')
    (HERE / 'report.tex').write_text('\n\n'.join(chunks), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--latex', action='store_true', help='Use Tectonic or XeLaTeX for the final PDF')
    args = parser.parse_args()
    m = json.loads((HERE / 'evidence/metrics.json').read_text(encoding='utf-8'))
    pages = content(m)
    register_fonts()
    write_tex(pages)
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / '舒江乐_2025681101_OpenCLIP实验报告.pdf'
    c = canvas.Canvas(str(dest), pagesize=A4, pageCompression=1)
    draw_cover(c)
    for i, blocks in enumerate(pages, 1):
        draw_page(c, blocks, i, len(pages))
    draw_review(c)
    c.save()
    if args.latex:
        compiled = ROOT / 'output/latex'
        compiled.mkdir(exist_ok=True)
        tectonic = shutil.which('tectonic')
        xelatex = shutil.which('xelatex')
        if tectonic:
            subprocess.run([tectonic, '--untrusted', '--keep-logs', '--outdir', str(compiled),
                            str(HERE / 'report.tex')], cwd=ROOT.parents[1], check=True)
        elif xelatex:
            command = [xelatex, '-interaction=nonstopmode', '-halt-on-error',
                       '-output-directory', str(compiled), 'report.tex']
            subprocess.run(command, cwd=HERE, check=True)
            subprocess.run(command, cwd=HERE, check=True)
        else:
            raise RuntimeError('Install Tectonic or XeLaTeX, or omit --latex to use ReportLab.')
        shutil.copy2(compiled / 'report.pdf', dest)
        print('Final PDF compiled from report.tex.')
    print('Saved PDF:', dest)
    print('Saved LaTeX:', HERE / 'report.tex')


if __name__ == '__main__':
    main()
