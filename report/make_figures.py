"""Draw static report figures from measured arrays and supplied local images."""
from pathlib import Path
import json
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / 'report' / 'figs'
FIGS.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'Microsoft YaHei', 'font.size': 10,
                     'axes.unicode_minus': False, 'savefig.facecolor': 'white'})
METRICS = json.loads((ROOT / 'report/evidence/metrics.json').read_text(encoding='utf-8'))
DEMO = json.loads((ROOT / 'demo_data/cases.json').read_text(encoding='utf-8'))
FEATURES = np.load(ROOT / 'report/evidence/measured_features.npz', allow_pickle=False)
LABELS = ['人物', '冰淇淋', '历史肖像', '母婴商店', '鸟群', '体育媒体', '老爷车', '熊猫', '素描', '绘画修复']


def save(fig, name):
    fig.savefig(FIGS / (name + '.png'), dpi=210, bbox_inches='tight', pad_inches=0.10)
    plt.close(fig)


def architecture():
    fig, ax = plt.subplots(figsize=(10.2, 3.3))
    ax.set(xlim=(0, 10), ylim=(0, 3.2))
    ax.axis('off')
    visual = ['RGB 图像\n224 × 224', '49 个 Patch + CLS\n50 × 768', '视觉 Transformer\n12 层 / 12 头', 'CLS / LN / 投影\n768 → 512', 'L2 归一化\n图像向量 v']
    textual = ['Caption + Headline\n任意文本', 'Byte-level BPE\n77 × 512', '文本 Transformer\n12 层 / 8 头', 'EOT / LN / 投影\n512 → 512', 'L2 归一化\n文本向量 t']
    for y, blocks, fill, edge in [(2.4, visual, '#e8f1fb', '#346b9f'), (1.05, textual, '#e9f4ee', '#427e60')]:
        for j, value in enumerate(blocks):
            x = j * 2.0 + 0.08
            ax.add_patch(FancyBboxPatch((x, y - .38), 1.68, .76,
                                       boxstyle='round,pad=0.035', linewidth=1.0,
                                       facecolor=fill, edgecolor=edge))
            ax.text(x + .84, y, value, ha='center', va='center', fontsize=10)
            if j < 4:
                ax.add_patch(FancyArrowPatch((x + 1.74, y), (x + 1.96, y),
                                            arrowstyle='-|>', mutation_scale=12, color=edge))
    ax.text(4.95, 1.73, '图像侧：双向可见                  文本侧：仅关注当前位置及之前的 token',
            ha='center', fontsize=9, color='#526171')
    ax.text(4.95, .18, '共享 512 维空间：S = V @ T.T  →  按行检索文本 / 按列检索图像',
            ha='center', fontsize=11, color='#193c60', weight='bold')
    save(fig, 'architecture')


def similarity():
    s = FEATURES['similarity']
    fig, ax = plt.subplots(figsize=(8.2, 5.1))
    im = ax.imshow(s, vmin=.4, vmax=.85, cmap='YlGnBu')
    names = [f'{i} {label}' for i, label in enumerate(LABELS)]
    ax.set_xticks(range(10), names, rotation=45, ha='right', fontsize=9)
    ax.set_yticks(range(10), names, fontsize=9)
    ax.set_xlabel('候选文本（列）', labelpad=6)
    ax.set_ylabel('候选图像（行）')
    for i in range(10):
        for j in range(10):
            ax.text(j, i, f'{s[i,j]:.2f}', ha='center', va='center', fontsize=7.7,
                    color='white' if s[i,j] > .67 else '#18324b',
                    weight='bold' if i == j else 'normal')
    cb = fig.colorbar(im, ax=ax, fraction=.032, pad=.04)
    cb.set_label('余弦相似度', fontsize=9)
    fig.tight_layout()
    save(fig, 'similarity_matrix')


def retrieval_examples():
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.7))
    selected = [(7, '文搜图', 'a panda resting in a tree', METRICS['free_queries'][0]['scores'][0]),
                (6, '文搜图', 'a vintage car', METRICS['free_queries'][1]['scores'][0]),
                (8, '图搜文', 'Met Museum Plans Michelangelo Exhibition', float(FEATURES['similarity'][8,8])),
                (9, '图搜文', 'Preserving the Past for Museum Visitors of the Future', float(FEATURES['similarity'][9,9]))]
    for ax, (index, kind, title, score) in zip(axes.flat, selected):
        row = DEMO['gallery'][index]
        with Image.open(ROOT / 'demo_data' / row['image']) as image:
            ax.imshow(image)
        ax.axis('off')
        ax.set_title(f'{kind} · 候选 {index} · cosine={score:.4f}', fontsize=10, weight='bold', pad=7)
        ax.text(.5, -.05, '\n'.join(textwrap.wrap(title, width=47)),
                transform=ax.transAxes, ha='center', va='top', fontsize=8.7)
    fig.subplots_adjust(hspace=.48, wspace=.12, top=.94, bottom=.10)
    save(fig, 'retrieval_examples')


def gallery():
    fig, axes = plt.subplots(2, 5, figsize=(10, 3.15))
    for i, ax in enumerate(axes.flat):
        row = DEMO['gallery'][i]
        with Image.open(ROOT / 'demo_data' / row['image']) as image:
            ax.imshow(image)
        ax.set_title(f'{i} {LABELS[i]}', fontsize=9, pad=4)
        ax.axis('off')
    fig.subplots_adjust(wspace=.08, hspace=.05, top=.94, bottom=.03)
    save(fig, 'gallery')


if __name__ == '__main__':
    architecture()
    similarity()
    retrieval_examples()
    gallery()
    print('Saved', len(list(FIGS.glob('*.png'))), 'figures to', FIGS)
