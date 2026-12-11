"""Build the six-page course report from the recorded experiment results."""

import argparse
import json
import os
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from analyze import NAMES
from experiment import CLASSES, MAGNITUDES, OFFSETS, ROOT


TITLE = "服装图像平移对分类准确率的影响"
INK = colors.HexColor("#182833")
MUTED = colors.HexColor("#46616e")
ACCENT = colors.HexColor("#0b6b64")
LINE = colors.HexColor("#cad9da")
FAINT = colors.HexColor("#edf5f4")
LIGHT = colors.HexColor("#f4f7f8")
WIDTH = A4[0] - 120


def register_fonts(body, heading):
    pdfmetrics.registerFont(TTFont("Body", body))
    pdfmetrics.registerFont(TTFont("Heading", heading))
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="Heading", italic="Body", boldItalic="Heading")


def style(name, size, leading, *, heading=False, color=INK, before=0, after=0, align=0):
    return ParagraphStyle(name, fontName="Heading" if heading else "Body", fontSize=size,
                          leading=leading, textColor=color, spaceBefore=before, spaceAfter=after,
                          alignment=align, wordWrap="CJK", splitLongWords=True)


def p(text):
    return Paragraph(text, style("BodyText", 11.0, 18.2, after=8))


def heading(text):
    return Paragraph(text, style("Heading2", 13.0, 18, heading=True, color=ACCENT, before=12, after=6))


def title(text):
    return Paragraph(text, style("Heading1", 24, 31, heading=True, after=13))


def note(text):
    return Paragraph(text, style("Note", 9.3, 14.8, color=MUTED, after=6))


def caption(text):
    return Paragraph(text, style("Caption", 9.2, 14.4, color=MUTED, before=4, after=9))


def table(rows, widths, *, center=(), highlight=()):
    cells = []
    for index, row in enumerate(rows):
        cells.append([
            Paragraph(str(value), style("TH" if index == 0 else "TD", 9.8 if index == 0 else 10.2, 15.2,
                                        heading=index == 0 or index in highlight,
                                        color=ACCENT if index == 0 else INK,
                                        align=TA_CENTER if col in center else 0))
            for col, value in enumerate(row)
        ])
    result = Table(cells, colWidths=widths, hAlign="LEFT")
    commands = [("BACKGROUND", (0, 0), (-1, 0), FAINT), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("LINEBELOW", (0, 0), (-1, -1), .45, LINE)]
    commands.extend(("BACKGROUND", (0, row), (-1, row), LIGHT) for row in highlight)
    result.setStyle(TableStyle(commands))
    return result


def figure(path, width):
    image = Image(str(path))
    height = image.imageHeight / image.imageWidth * width
    image.drawWidth = width
    image.drawHeight = height
    return image


def pct(value):
    return f"{value:.2f}%"


def pp(value):
    return f"{value:+.2f} 个百分点"


def paper_link(url, label):
    return f'<link href={quoteattr(url)} color="#0b6b64">{escape(label)}</link>'


def algorithm_flowchart():
    drawing = Drawing(WIDTH, 165)

    def box(x, y, width, height, label, detail=None, fill=LIGHT):
        drawing.add(Rect(x, y, width, height, rx=4, ry=4, fillColor=fill, strokeColor=LINE, strokeWidth=.7))
        center = x + width / 2
        baseline = y + height / 2 - 3 if detail is None else y + height / 2 + 3
        drawing.add(String(center, baseline, label, fontName="Heading", fontSize=9.5,
                           fillColor=INK, textAnchor="middle"))
        if detail:
            drawing.add(String(center, baseline - 13, detail, fontName="Body", fontSize=8.6,
                               fillColor=MUTED, textAnchor="middle"))

    def connector(*points, arrow=True):
        for (x1, y1), (x2, y2) in zip(points, points[1:]):
            drawing.add(Line(x1, y1, x2, y2, strokeColor=ACCENT, strokeWidth=.9))
        if arrow:
            (start_x, start_y), (x, y) = points[-2:]
            length = ((x - start_x) ** 2 + (y - start_y) ** 2) ** .5
            dx, dy = (x - start_x) / length, (y - start_y) / length
            back_x, back_y = x - 4.5 * dx, y - 4.5 * dy
            drawing.add(Polygon([x, y, back_x - 2.2 * dy, back_y + 2.2 * dx,
                                 back_x + 2.2 * dy, back_y - 2.2 * dx],
                                fillColor=ACCENT, strokeColor=None))

    x0, x1, x2, x3 = 0, 122, 244, 369
    w0, w1, w2, w3 = 100, 100, 103, WIDTH - x3
    drawing.add(String(x0, 154, "训练与验证", fontName="Heading", fontSize=9.5, fillColor=ACCENT))
    box(x0, 100, w0, 35, "训练集", "55,000 张")
    box(x1, 125, w1, 22, "输入原图")
    box(x1, 88, w1, 22, "输入随机平移图", fill=FAINT)
    box(x2, 100, w2, 35, "训练 MLP 或 CNN", "交叉熵与 Adam", FAINT)
    box(x3, 100, w3, 35, "验证集选轮", "5,000 张原图")
    connector((x0 + w0, 117.5), (111, 117.5), arrow=False)
    for branch_y in (136, 99):
        connector((111, 117.5), (111, branch_y), (x1, branch_y))
        connector((x1 + w1, branch_y), (233, branch_y), (233, 117.5), arrow=False)
    connector((233, 117.5), (x2, 117.5))
    connector((x2 + w2, 117.5), (x3, 117.5))

    drawing.add(String(x0, 58, "测试与统计", fontName="Heading", fontSize=9.5, fillColor=ACCENT))
    box(x0, 10, w0, 35, "官方测试集", "10,000 张")
    box(x1, 10, w1, 35, "构造测试输入", "原图与 32 种偏移")
    box(x2, 10, w2, 35, "用入选模型推理", "输出预测类别", FAINT)
    box(x3, 10, w3, 35, "按幅度汇总", "准确率与召回率")
    for start, end in ((x0 + w0, x1), (x1 + w1, x2), (x2 + w2, x3)):
        connector((start, 27.5), (end, 27.5))
    validation_center, inference_center = x3 + w3 / 2, x2 + w2 / 2
    connector((validation_center, 100), (validation_center, 72), (inference_center, 72), (inference_center, 45))
    drawing.add(String((validation_center + inference_center) / 2, 78, "保留最佳权重",
                       fontName="Body", fontSize=8.6, fillColor=MUTED, textAnchor="middle"))
    return drawing


def page_one(name, student_id, github, accuracy):
    cnn, enhanced = accuracy[2], accuracy[3]
    source = f"GitHub　{paper_link(github, github)}" if github else "实验代码　随附《实验源码.zip》"
    return [
        Paragraph("深度学习课程设计 · 2026 年秋季", style("Course", 11.0, 15, heading=True, color=ACCENT, after=9)),
        Paragraph(TITLE, style("Title", 25.8, 34, heading=True, after=3)),
        Paragraph("Fashion-MNIST 上的模型对比与平移增强实验", style("Subtitle", 13.5, 20, color=MUTED, after=13)),
        note(f"{escape(name)}　·　{escape(student_id)}"),
        note(source),
        heading("摘要"),
        p(f"服装在图像中的位置会随拍摄构图和裁切改变。本文在 Fashion-MNIST 上比较多层感知机（MLP）与小型卷积网络（CNN），"
          f"并通过有、无随机平移增强的四组实验测量模型对偏移的敏感性。每组独立训练 3 次。未使用增强的 CNN 在原图上准确率为 "
          f"{pct(cnn[0])}，在 4 像素偏移时降至 {pct(cnn[3])}。加入增强后，4 像素偏移下的准确率为 {pct(enhanced[3])}"
          f"（{pp(enhanced[3] - cnn[3])}），原图准确率为 {pct(enhanced[0])}。实验用逐方向和逐类别指标刻画增强的收益与边界。"),
        note("关键词　图像分类　／　卷积神经网络　／　数据增强　／　平移鲁棒性"),
        heading("1　研究问题与应用价值"),
        p("服装商品自动分类面对的一个具体问题是主体在缩略图中的位置不一致。若上传流程改变了裁切位置，即使服装类别不变，模型的预测也可能改变。"
          "本文检验两个问题。使用共享卷积核能否减缓偏移导致的准确率下降？训练时加入小幅平移，能在多大程度上改善更大偏移下的分类？"
          "结果可用于设置图像居中预处理、训练增强范围和偏移压力测试。"),
        heading("2　数据来源与划分"),
        p("Fashion-MNIST 由 Zalando 发布，包含 70,000 张 28 × 28 灰度商品图像和 10 个类别 [1, 2]。"
          "程序按发布方给出的 MD5 校验数据，并将像素除以 255。用种子 2026 按类别打乱原训练集，每类保留 500 张作验证。"),
        caption("表 1　数据划分与用途。"),
        table([["划分", "张数", "每类张数", "用途"],
               ["训练", "55,000", "5,500", "拟合参数，增强仅作用于此"],
               ["验证", "5,000", "500", "按原图准确率选择训练轮次"],
               ["官方测试", "10,000", "1,000", "同时评估原图和固定偏移"]],
              [76, 70, 71, WIDTH - 217], center=(1, 2)),
    ]


def methods_page(params):
    return [
        title("3　方法与技术"),
        heading("3.1　任务定义与模型选型"),
        p("任务是为每张 28 × 28 灰度图像预测一个服装类别。主体平移后，服装类别保持一致，原有边缘和纹理会出现在画布的其他位置。"
          "实验选取 MLP 和 CNN，比较两种处理空间位置的方式，并检验训练时加入平移能否减少偏移造成的误分。"),
        p("MLP 将图像展平成 784 维向量，隐藏层为各输入位置学习权重。相同的轮廓移到新位置后，会占据向量中的不同维度，因此 MLP 可作为依赖绝对输入位置的基线。"
          "CNN 用同一组局部卷积核扫描图像，边缘和纹理等局部特征能在不同位置被同一组权重检测，适合检验局部特征复用能否缓解偏移影响。"),
        heading("3.2　网络结构与分类方式"),
        caption("表 2　模型结构与可训练参数量。"),
        table([["模型", "层与输出维度", "可训练参数"],
               ["MLP", "展平为 784 维 → 全连接得到 64 维 → 全连接输出 10 类", f"{params[0]:,}"],
               ["CNN", "卷积得到 16 × 14 × 14 → 卷积得到 32 × 7 × 7 → 展平为 1,568 维 → 全连接得到 32 维 → 输出 10 类", f"{params[2]:,}"]],
              [61, WIDTH - 155, 94], center=(2,)),
        p("CNN 的两层卷积均使用 3 × 3 卷积核、步长 2、填充 1，通过下采样减少特征图尺寸。两种模型的隐藏层均使用 ReLU，"
          "最终根据 10 个输出分数中的最大值确定类别。步长为 2 的卷积会随偏移改变采样位置，展平接全连接层也保留位置依赖 [3]。"
          "因此，卷积核共享带来的实际收益仍需用偏移测试测量。"),
        heading("3.3　平移增强与消融对照"),
        p("平移增强让模型在不同位置观察同一类别的形状和纹理。两个模型各设有、无增强两组。同一模型的组间差值衡量增强效果。"
          "比较两个无增强模型可观察结构差异。对原图和偏移图分别测试，可检查增强对居中识别和偏移识别的影响。"),
        algorithm_flowchart(),
        caption("图 1　算法流程。两种模型分别走原图和随机平移两条训练分支，入选权重统一在官方测试集上评估。"),
    ]


def implementation_page(metadata):
    seeds = "、".join(str(seed) for seed in metadata["seeds"])
    radius = metadata["augmentation_radius"]
    return [
        title("4　设计与实现"),
        heading("4.1　数据处理与平移实现"),
        p("程序读取原始灰度图和标签，按第 2 节的固定索引划分训练与验证数据。每个训练批次由 28 × 28 单通道图像组成，"
          "像素值缩放到 [0, 1]。原图组直接输入原图，增强组在每轮取出样本后重新采样位移，服装标签沿用原标签。"),
        p(f"以 (dy, dx) 记录纵向和横向位移，正值分别表示向下和向右。增强时对两坐标独立均匀采样 -{radius} 至 +{radius} 的整数，"
          f"共 {(2 * radius + 1) ** 2} 种组合，包含原图 (0, 0)。实现时先给图像四周补零，再按位移读取 28 × 28 的窗口。"
          "以 (2, -3) 为例，图像向下移 2 像素、向左移 3 像素，顶部和右侧补零，底部和左侧越界内容被裁掉。"),
        heading("4.2　训练与模型选择"),
        p("每个批次先前向计算 10 类分数，再用交叉熵衡量真实类别的预测误差，通过反向传播计算梯度，并由 Adam [4] 更新参数。"
          "同一结构的两组在同一个种子下使用相同的初始权重和批次顺序，增强位移由独立的随机数序列生成。"),
        p(f"四组均用种子 {seeds} 独立训练，合计 12 次。每次训练 {metadata['epochs']} 轮，批大小 {metadata['batch_size']}，"
          f"学习率 {metadata['learning_rate']}。每轮结束后用 5,000 张原始验证图评估，保留验证准确率最高轮次的权重，平局取较早轮次。"
          "训练和选轮完成后，再用官方测试集评估这些权重。"),
        note(f"实验环境　Windows 11，AMD Ryzen 7 6800H CPU，{metadata['threads']} 个计算线程。"
             f"Python {metadata['python']}、PyTorch {metadata['torch']} [5]、NumPy {metadata['numpy']}。"),
        heading("4.3　测试流程与指标汇总"),
        p("每个入选模型都预测同一批 10,000 张官方测试图。幅度 d 取横、纵位移绝对值的最大值，先测原图（d = 0），"
          "再测 d = 1、2、4、6 时的四个轴向和四个对角偏移，共 33 种测试输入条件。测试按指定坐标复制有效像素，越界裁掉、空白补零。"
          "4、6 像素用于检验超出训练增强范围时的表现。相同 d 下，对角的实际移动距离大于轴向。"),
        p("每个方向的准确率为预测正确的图像数除以 10,000。先对同一幅度的多个方向取均值，再计算三个种子间的平均值和样本标准差。"
          "4 像素条件下的类别召回率是该类样本预测正确的比例。逐图预测和混淆统计用于定位典型误分。"),
    ]


def results_page(figures, summary):
    accuracy = summary["accuracy_mean"]
    sd = summary["accuracy_sd"]
    mlp, mlp_aug, cnn, cnn_aug = accuracy
    rows = [["模型", "0 px", "1 px", "2 px", "4 px", "6 px"]]
    for i, name in enumerate(NAMES):
        rows.append([name, *[f"{m:.2f}±{s:.2f}" for m, s in zip(accuracy[i], sd[i])]])
    return [
        title("5　结果与对照分析"),
        caption("表 3　测试准确率（%）。均值 ± 样本标准差，三个训练种子。正文差值由未四舍五入的均值计算。"),
        table(rows, [106, *[(WIDTH - 106) / 5] * 5], center=(1, 2, 3, 4, 5), highlight=(4,)),
        Spacer(1, 8),
        figure(figures / "accuracy.png", WIDTH - 11),
        caption("图 2　平移幅度与测试准确率。误差线为种子间样本标准差，阴影从训练增强上限 3 像素起。"),
        heading("5.1　卷积结构缓解了小幅偏移的影响"),
        p(f"在无增强条件下，CNN 和 MLP 的原图准确率分别为 {pct(cnn[0])} 和 {pct(mlp[0])}。"
          f"平移 2 像素时，CNN 下降 {cnn[0] - cnn[2]:.2f} 个百分点，MLP 下降 {mlp[0] - mlp[2]:.2f} 个百分点。"
          f"到 6 像素时，两个基线达到 {pct(cnn[4])} 和 {pct(mlp[4])}。卷积结构在本实验中改善了偏移表现，较大偏移下的损失仍然可见。"),
        heading("5.2　平移增强在训练范围外仍有收益"),
        p(f"4 像素时，增强带来的准确率变化在 MLP 上为 {pp(mlp_aug[3] - mlp[3])}，在 CNN 上为 {pp(cnn_aug[3] - cnn[3])}。"
          f"对应的原图变化为 {pp(mlp_aug[0] - mlp[0])} 和 {pp(cnn_aug[0] - cnn[0])}。"
          f"增强 CNN 在 6 像素时保有 {pct(cnn_aug[4])}，相对其原图仍下降 {cnn_aug[0] - cnn_aug[4]:.2f} 个百分点。"),
    ]


def case_table(figures, cases):
    rows = []
    for case in cases:
        label = CLASSES[case["label"]]
        name = "增强后恢复" if case["case"] == "repair" else "增强后仍误分"
        dy, dx = case["offset"]
        details = (f"<b>{name}　样本 {case['image_id']}</b><br/>"
                   f"真值 {label}，偏移 (dy, dx) = ({dy}, {dx})<br/>"
                   f"原图预测均为 {label}<br/>"
                   f"偏移后，CNN → {CLASSES[case['cn']]}，CNN + 平移增强 → {CLASSES[case['ca']]}<br/>"
                   f"偏移后像素值总和保留 {case['ink_kept']:.1f}%")
        rows.append([figure(figures / f"{case['case']}_original.png", 51),
                     figure(figures / f"{case['case']}_shifted.png", 51),
                     Paragraph(details, style("Detail", 10.1, 14.8))])
    result = Table(rows, colWidths=[67, 67, WIDTH - 134], hAlign="LEFT")
    result.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                                ("BACKGROUND", (0, 0), (-1, -1), LIGHT),
                                ("TOPPADDING", (0, 0), (-1, -1), 6),
                                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                                ("LINEBELOW", (0, 0), (-1, -1), .45, LINE)]))
    return result


def cases_page(figures, summary):
    recall = summary["recall_at_4"]
    weak = min(range(len(CLASSES)), key=lambda index: recall[3][index])
    confusion = summary["cnn_aug_confusion_at_4"][weak]
    wrong = max((i for i in range(len(CLASSES)) if i != weak), key=lambda index: confusion[index])
    gains = [a - b for a, b in zip(recall[3], recall[2])]
    most = max(range(len(CLASSES)), key=lambda index: gains[index])
    return [
        title("6　类别差异与错误案例"),
        p("将分析固定在超出训练幅度上限的 4 像素条件，比较同一 CNN 结构在有、无增强时的错误变化。每类召回率对该类的 1,000 张图像、8 个方向和 3 个训练种子汇总。"),
        figure(figures / "recall.png", WIDTH - 11),
        caption("图 3　4 像素平移下的类别召回率，按增强 CNN 的召回率排序。"),
        p(f"增强后，{CLASSES[most]}的召回率改善最多，由 {pct(recall[2][most])} 升至 {pct(recall[3][most])}。"
          f"{CLASSES[weak]}的召回率最低，为 {pct(recall[3][weak])}。增强 CNN 将 {pct(confusion[wrong])} 的"
          f"真实{CLASSES[weak]}样本预测为{CLASSES[wrong]}，这是该类最常见的误分去向。"),
        case_table(figures, summary["cases"]),
        caption("图 4　左为原图，右为平移图。取种子 17，按测试集索引从 0 起选首个符合条件的样本。"
                "两例原图均正确。第一例增强后修复，第二例两组均错且平移后像素值总和至少保留 90%。"),
        p("案例显示，增强可以修复部分由位置变化触发的错误。第二例在保留大部分像素值的情况下仍然误分，"
          "提示边缘裁切之外，特征采样位置和类间形态相似也值得进一步检查。"),
    ]


def discussion_page(summary):
    base, enhanced = summary["accuracy_mean"][2:]
    clean, shifted4, shifted6 = (enhanced[i] for i in (0, 3, 4))
    clean_cost = base[0] - clean
    offset_gain = shifted4 - base[3]
    crossover = 100 * clean_cost / (clean_cost + offset_gain)
    direction_scores = summary["accuracy_by_direction"][3]
    offsets6 = [i for i, offset in enumerate(OFFSETS) if max(map(abs, offset)) == 6]
    best = max(offsets6, key=lambda index: direction_scores[index])
    worst = min(offsets6, key=lambda index: direction_scores[index])
    retained = summary["mean_ink_retained"]
    return [
        title("7　讨论与结论"),
        heading("7.1　应用取舍与适用范围"),
        p(f"增强 CNN 在原图、4 像素和 6 像素条件分别获得 {pct(clean)}、{pct(shifted4)} 和 {pct(shifted6)} 的准确率。"
          f"6 像素时，同一模型在 (dy, dx) = {OFFSETS[best]} 达到 {pct(direction_scores[best])}，"
          f"在 {OFFSETS[worst]} 降至 {pct(direction_scores[worst])}。部署评估应覆盖可能遇到的裁切方向，并在允许的偏移范围内验证最低可接受准确率。"),
        p(f"若输入只包含原图和 4 像素偏移图，且八个偏移方向等频，可用本实验均值估计增强的收益。"
          f"设偏移图占比为 q，增强的期望准确率增量为 q × {offset_gain:.2f} - (1 - q) × {clean_cost:.2f} 个百分点。"
          f"该增量在 q 超过 {pct(crossover)} 时为正，实际模型选择可用观测到的偏移分布重新估计。"),
        p(f"4、6 像素条件平均保留原图像素值总和的 {retained[3]:.1f}%、{retained[4]:.1f}%。"
          "零填充和裁切同时引入位置变化与内容损失。当前准确率衡量这两种因素的共同影响，分析范围为低分辨率灰度商品图及合成整数平移。"
          "参数量相近让模型规模更易比较，但两种架构同时改变权重共享、下采样和分类头，结构差异应整体解读。"),
        heading("7.2　下一步验证"),
        p("先在扩展画布上平移并保留全部前景，单独测量位置敏感性。再固定训练预算，对比更宽的增强范围与 CNN 的全局平均池化分类头，"
          "同时复测原图准确率和较大偏移下的最差方向准确率。最后加入真实拍摄或裁切样本，评估合成平移结果的适用性。"),
        heading("参考文献"),
        note("[1] Xiao, H., Rasul, K., and Vollgraf, R. Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms. "
             f"2017. {paper_link('https://arxiv.org/abs/1708.07747', 'arXiv:1708.07747')}"),
        note(f"[2] Zalando Research. Fashion-MNIST 官方数据与校验值。{paper_link('https://github.com/zalandoresearch/fashion-mnist', '官方仓库')}"),
        note("[3] Zhang, R. Making Convolutional Networks Shift-Invariant Again. ICML 2019, pp. 7324-7334. "
             f"{paper_link('https://proceedings.mlr.press/v97/zhang19a.html', 'PMLR 97')}"),
        note(f"[4] Kingma, D. P., and Ba, J. Adam: A Method for Stochastic Optimization. ICLR 2015. "
             f"{paper_link('https://arxiv.org/abs/1412.6980', 'arXiv:1412.6980')}"),
        note(f"[5] PyTorch. PyTorch 2.8 文档。{paper_link('https://docs.pytorch.org/docs/2.8/', '官方文档')}"),
        note("AI 辅助工具　OpenAI Codex，用于辅助编写和运行实验代码、整理报告。"),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--student-id", required=True)
    parser.add_argument("--github", default="")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "results" / "figures")
    parser.add_argument("--output", type=Path)
    font_dir = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    parser.add_argument("--body-font", type=Path, default=font_dir / "simsun.ttc")
    parser.add_argument("--heading-font", type=Path, default=font_dir / "simhei.ttf")
    args = parser.parse_args()

    register_fonts(str(args.body_font), str(args.heading_font))
    metadata = json.loads((args.results_dir / "training.json").read_text(encoding="utf-8"))
    summary = json.loads((args.results_dir / "summary.json").read_text(encoding="utf-8"))
    if metadata["seeds"] != [17, 29, 43] or metadata["epochs"] != 8 or len(MAGNITUDES) != 5:
        raise ValueError("Use the full experiment to generate this report")
    params = [run["parameters"] for run in metadata["runs"] if run["seed"] == 17]
    output = args.output or Path.cwd() / f"{args.student_id}-{args.name}.pdf"
    output.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(output), pagesize=A4, leftMargin=54, rightMargin=54, topMargin=58,
                            bottomMargin=56, title=TITLE, author=args.name,
                            subject="深度学习课程设计 / Fashion-MNIST 平移鲁棒性实证研究")
    sections = (
        page_one(args.name, args.student_id, args.github, summary["accuracy_mean"]),
        methods_page(params),
        implementation_page(metadata),
        results_page(args.figure_dir, summary),
        cases_page(args.figure_dir, summary),
        discussion_page(summary),
    )
    story = []
    for page, section in enumerate(sections):
        if page:
            story.append(PageBreak())
        story.extend(section)
    doc.build(story)
    if doc.page != len(sections):
        raise RuntimeError(f"Expected {len(sections)} pages, rendered {doc.page}. Check the page layout.")
    print(output.resolve())


if __name__ == "__main__":
    main()
