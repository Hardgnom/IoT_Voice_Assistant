"""Генератор подробного отчёта по курсовой работе в формате DOCX с нативными формулами Word (OMML)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

TEMPLATE_DOCX = Path(
    r"C:\Users\Timur\.gemini\antigravity\brain\ee5c62d8-8bf7-46c1-b890-3fd2961313fc\.user_uploaded\media_1796571607053_62614cec.docx"
)
PROJECT_ROOT = Path(r"D:\IoT_Voice_Assistant")
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
SCREENSHOTS_DIR = PROJECT_ROOT / "reports" / "screenshots"
SUMMARY_JSON = PROJECT_ROOT / "reports" / "experiment_summary.json"
OUT_DOCX = PROJECT_ROOT / "reports" / "Курсовая_работа_Голосовой_помощник_IoT.docx"

MATH_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


# =====================================================================
# Конструктор нативных математических формул Word (OMML)
# =====================================================================

def _ctrl_pr(size_half_pt: int = 26) -> str:
    return (
        f'<m:ctrlPr xmlns:m="{MATH_NS}" xmlns:w="{W_NS}">'
        f'<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math" w:cs="Times New Roman"/>'
        f'<w:sz w:val="{size_half_pt}"/><w:szCs w:val="{size_half_pt}"/></w:rPr>'
        f'</m:ctrlPr>'
    )


def m_run(text: str, plain: bool = False, bold: bool = False, size_pt: float = 13.0) -> str:
    sz = int(round(size_pt * 2))
    sty = '<m:rPr><m:sty m:val="p"/></m:rPr>' if plain else ""
    b_tag = "<w:b/>" if bold else ""
    esc = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return (
        f'<m:r xmlns:m="{MATH_NS}" xmlns:w="{W_NS}">'
        f'{sty}'
        f'<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math" w:cs="Times New Roman"/>'
        f'{b_tag}<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/></w:rPr>'
        f'<m:t xml:space="preserve">{esc}</m:t>'
        f'</m:r>'
    )


def m_var(name: str, size_pt: float = 13.0) -> str:
    return m_run(name, plain=False, size_pt=size_pt)


def m_op(symbol: str, size_pt: float = 13.0) -> str:
    return m_run(symbol, plain=True, size_pt=size_pt)


def m_text(text: str, bold: bool = False, size_pt: float = 13.0) -> str:
    return m_run(text, plain=True, bold=bold, size_pt=size_pt)


def m_sub(base_xml: str, sub_xml: str, size_pt: float = 13.0) -> str:
    sz = int(round(size_pt * 2))
    return (
        f'<m:sSub xmlns:m="{MATH_NS}" xmlns:w="{W_NS}">'
        f'<m:sSubPr>{_ctrl_pr(sz)}</m:sSubPr>'
        f'<m:e>{base_xml}</m:e><m:sub>{sub_xml}</m:sub>'
        f'</m:sSub>'
    )


def m_sup(base_xml: str, sup_xml: str, size_pt: float = 13.0) -> str:
    sz = int(round(size_pt * 2))
    return (
        f'<m:sSup xmlns:m="{MATH_NS}" xmlns:w="{W_NS}">'
        f'<m:sSupPr>{_ctrl_pr(sz)}</m:sSupPr>'
        f'<m:e>{base_xml}</m:e><m:sup>{sup_xml}</m:sup>'
        f'</m:sSup>'
    )


def m_frac(num_xml: str, den_xml: str, size_pt: float = 13.0) -> str:
    sz = int(round(size_pt * 2))
    return (
        f'<m:f xmlns:m="{MATH_NS}" xmlns:w="{W_NS}">'
        f'<m:fPr>{_ctrl_pr(sz)}</m:fPr>'
        f'<m:num>{num_xml}</m:num><m:den>{den_xml}</m:den>'
        f'</m:f>'
    )


def m_sqrt(body_xml: str, size_pt: float = 13.0) -> str:
    sz = int(round(size_pt * 2))
    return (
        f'<m:rad xmlns:m="{MATH_NS}" xmlns:w="{W_NS}">'
        f'<m:radPr><m:degHide m:val="1"/>{_ctrl_pr(sz)}</m:radPr>'
        f'<m:deg/><m:e>{body_xml}</m:e>'
        f'</m:rad>'
    )


def m_delim(body_xml: str, beg: str = "(", end: str = ")", size_pt: float = 13.0) -> str:
    sz = int(round(size_pt * 2))
    b_esc = beg.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    e_esc = end.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return (
        f'<m:d xmlns:m="{MATH_NS}" xmlns:w="{W_NS}">'
        f'<m:dPr><m:begChr m:val="{b_esc}"/><m:endChr m:val="{e_esc}"/>{_ctrl_pr(sz)}</m:dPr>'
        f'<m:e>{body_xml}</m:e>'
        f'</m:d>'
    )


def m_sum(sub_xml: str, sup_xml: str, body_xml: str, size_pt: float = 13.0) -> str:
    sz = int(round(size_pt * 2))
    return (
        f'<m:nary xmlns:m="{MATH_NS}" xmlns:w="{W_NS}">'
        f'<m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/>{_ctrl_pr(sz)}</m:naryPr>'
        f'<m:sub>{sub_xml}</m:sub><m:sup>{sup_xml}</m:sup><m:e>{body_xml}</m:e>'
        f'</m:nary>'
    )


def append_omath_inline(paragraph, inner_xml: str) -> None:
    el = parse_xml(f'<m:oMath xmlns:m="{MATH_NS}" xmlns:w="{W_NS}">{inner_xml}</m:oMath>')
    paragraph._p.append(el)


def append_omath_para(paragraph, inner_xml: str) -> None:
    el = parse_xml(
        f'<m:oMathPara xmlns:m="{MATH_NS}" xmlns:w="{W_NS}">'
        f'<m:oMath>{inner_xml}</m:oMath>'
        f'</m:oMathPara>'
    )
    paragraph._p.append(el)


def _inline_math_to_omml(expr: str, size_pt: float = 13.5) -> str:
    """Конвертирует компактные LaTeX-подобные выражения в нативный OMML."""
    token_re = re.compile(
        r"(\\mathbb\{[A-Za-z]+\}|\\mathcal\{[A-Za-z]+\}|\\mathbf\{[A-Za-z]+\}|\\hat\{[A-Za-z]+\}"
        r"|\\_|\\\{|\\\}|\\[A-Za-z]+|[A-Za-zА-Яа-я0-9.]+|\{|\}|_|\^|[^\sA-Za-zА-Яа-я0-9])"
    )
    cmd_map = {
        r"\varepsilon": "ε",
        r"\delta": "δ",
        r"\alpha": "α",
        r"\eta": "η",
        r"\sigma": "σ",
        r"\theta": "θ",
        r"\infty": "∞",
        r"\in": " ∈ ",
        r"\le": " ≤ ",
        r"\ge": " ≥ ",
        r"\cdot": "·",
        r"\to": " → ",
        r"\rightarrow": " → ",
        r"\land": " ∧ ",
        r"\neg": "¬",
        r"\mid": " | ",
        r"\approx": " ≈ ",
        r"\Sigma": "Σ",
        r"\Phi": "Φ",
        r"\_": "_",
        r"\{": "{",
        r"\}": "}",
    }
    bb_map = {"E": "𝔼", "R": "ℝ"}
    cal_map = {"M": "ℳ", "N": "𝒩"}
    plain_words = {"do", "exp", "Pr", "RMS", "CO", "SAT", "UNSAT", "True", "False", "SHD", "ATE", "LDP", "col"}

    tokens = [t for t in token_re.findall(expr) if t]
    out: list[str] = []
    i = 0

    def read_group(idx: int) -> tuple[str, int]:
        if idx < len(tokens) and tokens[idx] == "{":
            depth = 1
            j = idx + 1
            parts: list[str] = []
            while j < len(tokens) and depth > 0:
                if tokens[j] == "{":
                    depth += 1
                elif tokens[j] == "}":
                    depth -= 1
                    if depth == 0:
                        j += 1
                        break
                parts.append(tokens[j])
                j += 1
            return _inline_math_to_omml("".join(parts), size_pt=size_pt), j
        if idx < len(tokens):
            tok = tokens[idx]
            return _inline_math_to_omml(tok, size_pt=size_pt), idx + 1
        return m_text("", size_pt=size_pt), idx

    while i < len(tokens):
        tok = tokens[i]
        if tok.startswith(r"\mathbb{"):
            ch = tok[8:-1]
            atom = m_text(bb_map.get(ch, ch), size_pt=size_pt)
            i += 1
        elif tok.startswith(r"\mathcal{"):
            ch = tok[9:-1]
            atom = m_var(cal_map.get(ch, ch), size_pt=size_pt)
            i += 1
        elif tok.startswith(r"\mathbf{"):
            ch = tok[8:-1]
            atom = m_text(ch, bold=True, size_pt=size_pt)
            i += 1
        elif tok.startswith(r"\hat{"):
            ch = tok[5:-1]
            atom = m_var(f"{ch}\u0302", size_pt=size_pt)
            i += 1
        elif tok in (r"\text", r"\mathrm"):
            i += 1
            if i < len(tokens) and tokens[i] == "{":
                depth = 1
                j = i + 1
                raw_parts: list[str] = []
                while j < len(tokens) and depth > 0:
                    if tokens[j] == "{":
                        depth += 1
                    elif tokens[j] == "}":
                        depth -= 1
                        if depth == 0:
                            j += 1
                            break
                    raw_parts.append(tokens[j])
                    j += 1
                atom = m_text("".join(raw_parts).replace(r"\_", "_"), size_pt=size_pt)
                i = j
            else:
                atom = m_text("", size_pt=size_pt)
        elif tok in cmd_map:
            sym = cmd_map[tok]
            atom = m_op(sym, size_pt=size_pt) if sym else ""
            i += 1
        elif tok.startswith("\\"):
            atom = m_text(tok[1:], size_pt=size_pt)
            i += 1
        elif tok in ("{", "}"):
            atom = ""
            i += 1
        elif re.fullmatch(r"[0-9.]+", tok):
            atom = m_text(tok, size_pt=size_pt)
            i += 1
        elif tok in plain_words:
            atom = m_text(tok, size_pt=size_pt)
            i += 1
        elif re.fullmatch(r"[A-Za-z]+", tok):
            atom = m_var(tok, size_pt=size_pt)
            i += 1
        else:
            is_unary_sign = tok in ("+", "-", "−") and (i == 0 or tokens[i - 1] in ("=", "(", "[", "{", ","))
            pad = tok if (is_unary_sign or tok not in ("=", "<", ">", "+", "−", "-")) else f" {tok} "
            atom = m_op(pad, size_pt=size_pt)
            i += 1

        # Обработка нижнего/верхнего индекса после атома
        while i < len(tokens) and tokens[i] in ("_", "^") and atom:
            kind = tokens[i]
            grp_xml, i = read_group(i + 1)
            if kind == "_":
                atom = m_sub(atom, grp_xml, size_pt=size_pt)
            else:
                atom = m_sup(atom, grp_xml, size_pt=size_pt)

        if atom:
            out.append(atom)

    return "".join(out)


# =====================================================================
# Вспомогательные функции оформления документа
# =====================================================================

def build_architecture_diagram() -> Path:
    """Строит схему архитектуры голосового помощника IoT."""
    out_path = FIGURES_DIR / "fig0_architecture.png"
    fig, ax = plt.subplots(figsize=(12, 6.2), dpi=180)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str) -> None:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.12,rounding_size=0.18",
            facecolor=fc,
            edgecolor=ec,
            linewidth=2.0,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 0.25, title, ha="center", va="top", fontsize=10.5, fontweight="bold", color="#0f172a")
        ax.text(x + w / 2, y + h / 2 - 0.16, body, ha="center", va="center", fontsize=8.6, color="#1e293b")

    def arrow(x1: float, y1: float, x2: float, y2: float, lbl: str = "", dy: float = 0.14) -> None:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=2.0, color="#334155"))
        if lbl:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, lbl, ha="center", va="bottom", fontsize=8, color="#334155",
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85))

    ax.text(
        6.0,
        5.92,
        "Сквозная архитектура нейро-символического голосового помощника для IoT",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#0f172a",
    )

    box(0.3, 3.7, 2.3, 1.65, "1. Голосовой вход", "Микрофон / WAV / OGG\nVAD + Wake Word\n(«Игорь», «Ассистент»)\nFaster-Whisper (CUDA)", "#e0f2fe", "#0284c7")
    box(3.2, 3.7, 2.4, 1.65, "2. Нейронный NLU", "IoTIntentNet (PyTorch)\n14 интентов IoT\nОбучение: Baseline или\nOpacus DP-SGD (ε, δ)", "#ede9fe", "#7c3aed")
    box(6.2, 3.7, 2.5, 1.65, "3. Каузальный вывод", "CausalEngine\nDoWhy: оценка do(action)\nPC-алгоритм (DAG)\nДиагностика причин", "#dcfce7", "#16a34a")
    box(9.3, 3.7, 2.4, 1.65, "4. Символьный слой", "IoTOntology (RDF/SPARQL)\nSymbolicValidator (Z3)\nПроверка аксиом и\nавто-ремонт плана", "#fef3c7", "#d97706")

    box(3.2, 0.75, 2.6, 1.75, "Дифференциальная\nприватность (LDP)", "diffprivlib (Лаплас)\nRandomized Response\nУчёт бюджета Σ ε\nЗащита логов и сенсоров", "#fce7f3", "#db2777")
    box(6.35, 0.75, 2.6, 1.75, "Симулятор IoT (SCM)", "Датчики: T, CO₂, влажн., P\nТревоги: дым, протечка\nАктуаторы: климат, свет,\nокно, замок, кран", "#f1f5f9", "#475569")
    box(9.4, 0.75, 2.3, 1.75, "Голосовой ответ", "Нормализация текста\nPiper Neural TTS\n(ru_RU-dmitri-medium)\nВеб-интерфейс FastAPI", "#e0f2fe", "#0284c7")

    arrow(2.6, 4.52, 3.2, 4.52, "текст")
    arrow(5.6, 4.52, 6.2, 4.52, "план")
    arrow(8.7, 4.52, 9.3, 4.52, "эффект do")
    arrow(6.35, 1.6, 5.8, 1.6, "логи", dy=0.12)
    arrow(4.5, 2.5, 6.9, 3.7, "LDP-данные", dy=-0.06)
    arrow(10.0, 3.7, 8.2, 2.5, "безопасное действие", dy=-0.06)
    arrow(10.6, 3.7, 10.6, 2.5, "ответ", dy=-0.05)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def set_run_font(run, name: str = "Times New Roman", size_pt: float = 14.0, bold: bool = False, italic: bool = False, color: RGBColor | None = None) -> None:
    run.font.name = name
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def add_heading_1(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, size_pt=15.0, bold=True)


def add_heading_2(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, size_pt=14.0, bold=True)


def add_rich_p(doc: Document, text: str, indent: bool = True, bold_prefix: str = "") -> None:
    """Добавляет абзац с поддержкой встроенных формул в $...$ (конвертируются в нативный Word OMML)."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.35
    p.paragraph_format.space_after = Pt(4)
    if indent:
        p.paragraph_format.first_line_indent = Cm(1.25)
    if bold_prefix:
        rp = p.add_run(bold_prefix)
        set_run_font(rp, size_pt=13.5, bold=True)

    parts = re.split(r"(\$[^$]+\$)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("$") and part.endswith("$"):
            omml_inner = _inline_math_to_omml(part[1:-1], size_pt=13.5)
            append_omath_inline(p, omml_inner)
        else:
            r = p.add_run(part)
            set_run_font(r, size_pt=13.5)


def add_bullet(doc: Document, prefix: str, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Cm(1.25)
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_after = Pt(3)
    rb = p.add_run(f"• {prefix}")
    set_run_font(rb, size_pt=13.0, bold=True)
    parts = re.split(r"(\$[^$]+\$)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("$") and part.endswith("$"):
            append_omath_inline(p, _inline_math_to_omml(part[1:-1], size_pt=13.0))
        else:
            rt = p.add_run(part)
            set_run_font(rt, size_pt=13.0)


def _remove_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:bottom w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:insideH w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:insideV w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)


def add_numbered_equation(doc: Document, omml_inner: str, number: int) -> None:
    """Вставляет выключную формулу OMML по центру с номером (N) по правому краю (стандарт ГОСТ)."""
    tbl = doc.add_table(rows=1, cols=3)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _remove_table_borders(tbl)

    widths = [Cm(1.8), Cm(13.1), Cm(1.8)]
    row = tbl.rows[0]
    for idx, w in enumerate(widths):
        row.cells[idx].width = w
        row.cells[idx].vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    row.cells[0].paragraphs[0].text = ""

    p_eq = row.cells[1].paragraphs[0]
    p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_eq.paragraph_format.space_before = Pt(4)
    p_eq.paragraph_format.space_after = Pt(4)
    append_omath_para(p_eq, omml_inner)

    p_num = row.cells[2].paragraphs[0]
    p_num.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_num.paragraph_format.space_before = Pt(4)
    p_num.paragraph_format.space_after = Pt(4)
    rn = p_num.add_run(f"({number})")
    set_run_font(rn, size_pt=13.0)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(2)


def add_figure(doc: Document, img_path: Path, caption: str, width_cm: float = 15.8) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(8)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    rc = p_cap.add_run(caption)
    set_run_font(rc, size_pt=12.0, italic=True)


def add_table(doc: Document, headers: list[str], rows: list[list[str]], caption: str = "") -> None:
    if caption:
        pc = doc.add_paragraph()
        pc.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pc.paragraph_format.space_before = Pt(6)
        pc.paragraph_format.space_after = Pt(3)
        pc.paragraph_format.keep_with_next = True
        rc = pc.add_run(caption)
        set_run_font(rc, size_pt=12.5, bold=True)

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    hdr_cells = table.rows[0].cells
    for idx, text in enumerate(headers):
        hdr_cells[idx].text = ""
        p = hdr_cells[idx].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(text)
        set_run_font(r, size_pt=11.5, bold=True)
        shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="E2E8F0"/>')
        hdr_cells[idx]._tc.get_or_add_tcPr().append(shading)

    for row_data in rows:
        cells = table.add_row().cells
        for idx, val in enumerate(row_data):
            cells[idx].text = ""
            p = cells[idx].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(val)
            set_run_font(r, size_pt=11.0)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def add_code_block(doc: Document, title: str, code: str) -> None:
    pt = doc.add_paragraph()
    pt.paragraph_format.space_before = Pt(6)
    pt.paragraph_format.space_after = Pt(2)
    pt.paragraph_format.keep_with_next = True
    rt = pt.add_run(title)
    set_run_font(rt, size_pt=12.0, bold=True)

    tbl = doc.add_table(rows=1, cols=1)
    tbl.style = "Table Grid"
    cell = tbl.rows[0].cells[0]
    cell.text = ""
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="F8FAFC"/>')
    cell._tc.get_or_add_tcPr().append(shading)
    p = cell.paragraphs[0]
    p.paragraph_format.line_spacing = 1.05
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(code.strip())
    set_run_font(r, name="Consolas", size_pt=8.8, color=RGBColor(15, 23, 42))

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def add_page_number_footer(doc: Document) -> None:
    """Добавляет номер страницы в нижний колонтитул (со 2-й страницы)."""
    section = doc.sections[0]
    section.different_first_page_header_footer = True
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fldSimple = OxmlElement("w:fldSimple")
    fldSimple.set(qn("w:instr"), "PAGE")
    p._p.append(fldSimple)


def read_snippet(rel_path: str, start_line: int, end_line: int) -> str:
    lines = (PROJECT_ROOT / rel_path).read_text(encoding="utf-8").splitlines()
    return "\n".join(lines[start_line - 1 : end_line])


def generate() -> Path:
    fig0 = build_architecture_diagram()
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))

    doc = Document(str(TEMPLATE_DOCX))

    p_topic = doc.paragraphs[14]
    if p_topic.runs:
        p_topic.runs[0].text = (
            "Тема: «Голосовой помощник для IoT» — нейро-символическое моделирование, "
            "каузальный вывод и дифференциальная приватность"
        )
        for extra_run in p_topic.runs[1:]:
            extra_run.text = ""

    body = doc._body._body
    keep_elems = {doc.paragraphs[i]._element for i in range(34)}
    for child in list(body):
        if child.tag.endswith("sectPr"):
            continue
        if child not in keep_elems:
            body.remove(child)

    add_page_number_footer(doc)

    # ------------------------------------------------------------------
    # Оглавление
    # ------------------------------------------------------------------
    add_heading_1(doc, "Оглавление")
    toc_items = [
        ("Введение", "3"),
        ("1. Постановка задачи и общая архитектура системы", "4"),
        ("2. Физико-каузальная модель умного дома (симулятор IoT)", "6"),
        ("3. Голосовой тракт: распознавание речи, VAD и нейросетевой синтез", "8"),
        ("4. Нейро-символическое моделирование", "10"),
        ("    4.1. Нейросетевой классификатор намерений (Neural NLU)", "10"),
        ("    4.2. Онтология устройств умного дома (RDF / SPARQL)", "11"),
        ("    4.3. Формальная верификация и ремонт планов в SMT-решателе Z3", "11"),
        ("5. Каузальный вывод и открытие причинно-следственных связей", "14"),
        ("6. Дифференциальная приватность (LDP и Opacus DP-SGD)", "16"),
        ("7. Экспериментальные исследования и анализ результатов", "18"),
        ("8. Программная реализация и листинги ключевых модулей", "22"),
        ("Заключение", "25"),
        ("Список использованных источников", "26"),
    ]
    toc_table = doc.add_table(rows=len(toc_items), cols=2)
    toc_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for idx, (title, pg) in enumerate(toc_items):
        row = toc_table.rows[idx]
        c0, c1 = row.cells[0], row.cells[1]
        c0.width = Cm(14.5)
        c1.width = Cm(2.0)
        p0 = c0.paragraphs[0]
        p0.paragraph_format.space_after = Pt(2)
        r0 = p0.add_run(title)
        set_run_font(r0, size_pt=12.5, bold=not title.startswith(" "))
        p1 = c1.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        p1.paragraph_format.space_after = Pt(2)
        r1 = p1.add_run(pg)
        set_run_font(r1, size_pt=12.5)
    doc.add_page_break()

    # ------------------------------------------------------------------
    # Введение
    # ------------------------------------------------------------------
    add_heading_1(doc, "Введение")
    add_rich_p(
        doc,
        "Современные системы Интернета вещей (IoT) и концепция «умного дома» активно переходят от ручного "
        "управления через мобильные интерфейсы к естественно-языковому голосовому взаимодействию. Однако "
        "классические облачные голосовые ассистенты обладают тремя фундаментальными уязвимостями, ограничивающими "
        "их надёжность в критически важных инженерных и бытовых контурах.",
    )
    add_rich_p(
        doc,
        "Во-первых, чисто нейросетевые модели распознавания и планирования действий функционируют как «чёрный ящик» "
        "и не гарантируют соблюдения строгих физических и логических инвариантов безопасности (например, запрета на "
        "блокировку входной двери при срабатывании датчика дыма или запрета на одновременную работу обогревателя и "
        "кондиционера). Во-вторых, стандартные методы машинного обучения оперируют статистическими корреляциями "
        "вместо причинно-следственных связей, из-за чего ассистент не способен оценить реальный эффект вмешательства "
        "(интервенции) в среду или определить первопричину аномалии. В-третьих, непрерывная запись речи и сбор "
        "телеметрии датчиков создают риск утечки персональных данных о распорядке дня и присутствии жильцов.",
    )
    add_rich_p(
        doc,
        "Целью данной курсовой работы является разработка, программная реализация и экспериментальное исследование "
        "интеллектуального голосового помощника для IoT, объединяющего в едином сквозном контуре локальную обработку "
        "речи, нейро-символическое моделирование (PyTorch + RDF + SMT-решатель Z3), каузальный вывод (PC-алгоритм, "
        "DoWhy, pgmpy) и механизмы дифференциальной приватности (локальная дифференциальная приватность LDP и "
        "обучение нейросети по методу DP-SGD в библиотеке Opacus).",
    )
    add_rich_p(doc, "Для достижения поставленной цели в работе решены следующие задачи:")
    add_bullet(doc, "Моделирование среды: ", "разработан физико-каузальный симулятор умного дома (SCM) с 5 непрерывными датчиками, 3 тревожно-контекстными флагами и 7 актуаторами.")
    add_bullet(doc, "Локальный голосовой тракт: ", "интегрированы модель распознавания русской речи Faster-Whisper, браузерный детектор речи (VAD) с активацией по триггерным словам («Игорь», «Ассистент», «Дом», «Помощник») и оффлайн-синтезатор речи Piper TTS.")
    add_bullet(doc, "Нейро-символическая интеграция: ", "создан PyTorch-классификатор на 14 интентов, онтология устройств на RDFLib и формальный верификатор Z3 с автоматическим ремонтом небезопасных планов.")
    add_bullet(doc, "Каузальный анализ: ", "реализованы восстановление каузального графа по логам IoT, оценка эффекта интервенций $\\text{do}(action)$ и диагностика первопричин дискомфорта.")
    add_bullet(doc, "Приватность и эксперименты: ", "внедрены механизмы LDP и DP-SGD, проведены серии экспериментов по оценке компромисса «приватность — качество решений».")

    # ------------------------------------------------------------------
    # 1. Постановка задачи и общая архитектура
    # ------------------------------------------------------------------
    add_heading_1(doc, "1. Постановка задачи и общая архитектура системы")
    add_rich_p(
        doc,
        "Пусть состояние умного дома в дискретный момент времени $t$ описывается вектором $S_t = (X_t, U_t)$, где "
        "$X_t$ — вектор показаний датчиков (температура в помещении $T_{\\text{room}}$, температура снаружи "
        "$T_{\\text{out}}$, концентрация углекислого газа $\\text{CO}_2$, относительная влажность $H$, потребляемая "
        "мощность $P$, флаги присутствия $p$, пожарной тревоги $s_{\\text{smoke}}$ и протечки $s_{\\text{leak}}$), "
        "а $U_t$ — бинарный вектор состояний исполнительных устройств (обогреватель $h$, кондиционер $c$, окно $w$, "
        "увлажнитель, освещение, умный замок $d_{\\text{lock}}$ и кран подачи воды $v_{\\text{water}}$).",
    )
    add_rich_p(
        doc,
        "На вход системы поступает голосовой сигнал $A_t$. Требуется построить конвейер преобразования исходного "
        "аудиопотока в безопасное управляющее воздействие, при котором выполняются следующие условия: "
        "(1) распознанное намерение $\\hat{y}_t$ отражает смысл русскоязычной команды; (2) передаваемые в "
        "аналитический модуль показания датчиков и обучаемая нейросеть удовлетворяют заданному бюджету дифференциальной "
        "приватности $\\varepsilon$; (3) до исполнения команды оценивается её причинно-следственный эффект "
        "$\\mathbb{E}[X_{t+1} \\mid \\text{do}(U = u)]$; (4) итоговый вектор действий $U_{t+1}$ удовлетворяет "
        "множеству формальных аксиом безопасности $\\Phi(S_t, U_{t+1})$:",
    )

    # Формула (1)
    eq1 = (
        m_sub(m_var("S"), m_var("t")) + m_op(" = ") + m_delim(m_sub(m_var("X"), m_var("t")) + m_op(", ") + m_sub(m_var("U"), m_var("t")))
        + m_op(",   ")
        + m_sub(m_var("A"), m_var("t")) + m_op(" → ")
        + m_sub(m_var("ŷ"), m_var("t")) + m_op(" → ")
        + m_sub(m_var("U"), m_text("t+1"))
        + m_op(",   ")
        + m_var("Φ") + m_delim(m_sub(m_var("S"), m_var("t")) + m_op(", ") + m_sub(m_var("U"), m_text("t+1")))
        + m_op(" = ") + m_text("True")
    )
    add_numbered_equation(doc, eq1, 1)

    add_rich_p(
        doc,
        "На рисунке 1 представлена разработанная сквозная архитектура системы, объединяющая четыре ключевых слоя "
        "обработки команд и телеметрии.",
    )
    add_figure(doc, fig0, "Рис. 1. Сквозная архитектура нейро-символического голосового помощника для IoT", width_cm=16.0)
    add_rich_p(
        doc,
        "Пользовательский интерфейс реализован в виде веб-приложения на базе FastAPI и Uvicorn (рис. 2). Левая панель "
        "отображает текущие показания датчиков, переключатели актуаторов и кнопки быстрого моделирования критических "
        "ситуаций («Окно открыто + холодно», «Датчик дыма», «Протечка воды», «Духота», «Никого нет дома»). Правая панель "
        "позволяет отдавать команды текстом, однократной записью с микрофона, загрузкой аудиофайла или в режиме "
        "постоянного фонового прослушивания, а также в реальном времени отслеживать трассировку всех четырёх модулей.",
    )
    add_figure(
        doc,
        SCREENSHOTS_DIR / "ui_dashboard.png",
        "Рис. 2. Главный экран веб-интерфейса голосового помощника IoT (http://127.0.0.1:8000)",
        width_cm=15.8,
    )

    # ------------------------------------------------------------------
    # 2. Симулятор умного дома
    # ------------------------------------------------------------------
    add_heading_1(doc, "2. Физико-каузальная модель умного дома (симулятор IoT)")
    add_rich_p(
        doc,
        "Для воспроизводимой отладки и проведения каузальных экспериментов разработан симулятор SmartHomeSimulator "
        "(модуль iot/simulator.py), формализующий физику помещения в виде структурной каузальной модели (Structural "
        "Causal Model, SCM). В отличие от случайных генераторов, SCM задаёт истинный направленный ациклический граф "
        "(DAG) зависимостей между контекстными факторами, актуаторами и физическими величинами.",
    )
    add_rich_p(
        doc,
        "Ключевой особенностью модели является наличие общего конфаундера $p$ (присутствие людей дома, presence), "
        "который одновременно повышает вероятность включения света $l$, открытия окна $w$, работы климат-контроля "
        "($h, c$) и роста концентрации углекислого газа $\\text{CO}_2$. Благодаря этому в наблюдаемых данных "
        "возникает ложная статистическая корреляция между освещением и температурой, что позволяет корректно проверять "
        "работу алгоритмов каузального вывода.",
    )
    add_rich_p(
        doc,
        "Основные структурные уравнения теплового баланса, газообмена и энергопотребления симулятора на одном шаге "
        "имеют вид (2)–(3):",
    )

    # Формула (2): тепловой баланс
    eq2 = (
        m_sub(m_var("T"), m_text("target")) + m_op(" = 20.5 + ")
        + m_sub(m_var("g"), m_text("heat")) + m_delim(m_var("w")) + m_op("·") + m_var("h")
        + m_op(" + ")
        + m_sub(m_var("g"), m_text("ac")) + m_delim(m_var("w")) + m_op("·") + m_var("c")
        + m_op(" + ") + m_var("α") + m_delim(m_var("w")) + m_op("·")
        + m_delim(m_sub(m_var("T"), m_text("out")) + m_op(" − 20.5"))
    )
    add_numbered_equation(doc, eq2, 2)

    # Формула (3): CO2 и мощность
    eq3 = (
        m_sub(m_text("CO"), m_text("2,target"))
        + m_op(" = 420 + 460·") + m_var("p") + m_op(" − 290·") + m_var("w") + m_op("·") + m_var("p")
        + m_op(" + ") + m_sub(m_var("η"), m_text("CO₂"))
        + m_op(";    ")
        + m_var("P") + m_op(" = 0.18 + 1.85·") + m_var("h") + m_op(" + 1.40·") + m_var("c")
        + m_op(" + 0.12·") + m_var("l") + m_op(" + 0.55·") + m_var("h") + m_op("·") + m_var("w")
        + m_op(" + ") + m_sub(m_var("η"), m_var("P"))
    )
    add_numbered_equation(doc, eq3, 3)

    add_rich_p(
        doc,
        "Здесь коэффициент эффективности нагрева $g_{\\text{heat}}(w)$ падает с $+2.6$ °C при закрытом окне ($w=0$) "
        "до $+0.45$ °C при открытом окне ($w=1$), а коэффициент теплопередачи $\\alpha(w)$ возрастает с $0.08$ до "
        "$0.45$. Дополнительное слагаемое $0.55\\cdot h\\cdot w$ отражает перерасход электроэнергии при работе "
        "обогревателя с открытым окном. Полный перечень переменных среды приведён в таблице 1.",
    )
    add_table(
        doc,
        ["Переменная", "Тип / диапазон", "Роль в модели", "Физический смысл и ограничения"],
        [
            ["temp_c", "float [10; 35] °C", "Датчик", "Температура воздуха в комнате"],
            ["outdoor_temp_c", "float [-25; 40] °C", "Внешний контекст", "Наружная температура воздуха"],
            ["co2_ppm", "float [380; 2500] ppm", "Датчик", "Концентрация углекислого газа"],
            ["humidity_pct", "float [15; 90] %", "Датчик", "Относительная влажность воздуха"],
            ["power_kw", "float [0; 6] кВт", "Датчик", "Мгновенная потребляемая мощность"],
            ["presence", "bin {0, 1}", "Конфаундер", "Присутствие людей в помещении"],
            ["smoke_alarm", "bin {0, 1}", "Датчик тревоги", "Срабатывание пожарного извещателя"],
            ["water_leak", "bin {0, 1}", "Датчик тревоги", "Фиксация протечки воды"],
            ["heater / ac", "bin {0, 1}", "Актуаторы", "Обогреватель и кондиционер"],
            ["window_open", "bin {0, 1}", "Актуатор", "Положение створки окна (проветривание)"],
            ["humidifier / light_*", "bin {0, 1}", "Актуаторы", "Увлажнитель воздуха и освещение комнат"],
            ["door_locked / valve_water", "bin {0, 1}", "Актуаторы безопасности", "Умный замок и вводной кран воды"],
        ],
        caption="Таблица 1. Пространство состояний симулятора умного дома SmartHomeState",
    )

    # ------------------------------------------------------------------
    # 3. Голосовой тракт
    # ------------------------------------------------------------------
    add_heading_1(doc, "3. Голосовой тракт: распознавание речи, VAD и нейросетевой синтез")
    add_rich_p(
        doc,
        "Принципиальным требованием приватности в архитектуре системы является полностью локальное (on-premise / edge) "
        "выполнение как распознавания речи (ASR), так и её синтеза (TTS) без отправки голосовых записей на внешние "
        "облачные серверы.",
    )
    add_heading_2(doc, "3.1. Распознавание речи Faster-Whisper и обработка форматов")
    add_rich_p(
        doc,
        "Для перевода речи в текст используется библиотека faster-whisper (модель base на базе движка CTranslate2), "
        "автоматически запускаемая в режиме полуточной арифметики float16 на графическом ускорителе NVIDIA GeForce "
        "RTX 3050 Laptop GPU (4 ГБ VRAM) с резервным переключением на CPU int8. Аудиофайлы формата WAV читаются "
        "напрямую через soundfile с полифазной передискретизацией до 16 кГц, а потоковые записи браузера (WebM/Opus/OGG) "
        "декодируются через PyAV без зависимости от внешнего ffmpeg.exe.",
    )
    add_rich_p(
        doc,
        "Для повышения точности распознавания коротких голосовых команд в VoiceProcessor реализованы два приёма: "
        "добавление 150 мс нулевого отступа по краям аудиомассива (исключает обрезание первого слога триггерного слова) "
        "и передача предметно-ориентированного initial_prompt со словарём триггеров и IoT-команд.",
    )
    add_heading_2(doc, "3.2. Постоянное фоновое прослушивание и активация по триггерному слову")
    add_rich_p(
        doc,
        "Помимо кнопочного режима записи в веб-интерфейсе реализован непрерывный hands-free режим («Всегда слушать»). "
        "В браузере через Web Audio API (AudioContext и ScriptProcessorNode) непрерывно вычисляется среднеквадратичная "
        "энергия сигнала $\\text{RMS}(x)$ на каждом аудиоокне из $N$ отсчётов, и речевой сегмент выделяется при "
        "превышении порога $\\theta_{\\text{VAD}} = 0.016$:",
    )

    # Формула (4): VAD RMS
    eq4 = (
        m_text("RMS") + m_delim(m_var("x")) + m_op(" = ")
        + m_sqrt(
            m_frac(m_text("1"), m_var("N"))
            + m_sum(
                m_var("i") + m_op("=1"),
                m_var("N"),
                m_sup(m_sub(m_var("x"), m_var("i")), m_text("2")),
            )
        )
        + m_op(" > ") + m_sub(m_var("θ"), m_text("VAD"))
    )
    add_numbered_equation(doc, eq4, 4)

    add_rich_p(
        doc,
        "Пока в помещении тихо, сетевые запросы не отправляются. При срабатывании детектора сохраняется кольцевой "
        "предбуфер длительностью 0.3–0.45 с, после паузы 700 мс сегмент кодируется в моно WAV 16 кГц и передаётся на "
        "эндпоинт POST /api/wake. Метод extract_wake_command поддерживает настраиваемый список триггерных слов "
        "(по умолчанию: «игорь», «ассистент», «дом», «помощник») и три сценария диалога: слитную команду, одиночное "
        "обращение с 8-секундным окном ожидания и игнорирование посторонней речи. На время воспроизведения голосового "
        "ответа детектор ставится на паузу во избежание самосрабатывания.",
    )
    add_heading_2(doc, "3.3. Локальный нейросетевой синтез речи Piper TTS")
    add_rich_p(
        doc,
        "Для естественного звучания ответов в модуль voice/asr_tts.py интегрирован локальный нейросетевой синтезатор "
        "Piper TTS (piper-tts 1.9.0 на базе ONNX Runtime). По умолчанию используется мужской русский голос "
        "ru_RU-dmitri-medium (соответствующий имени «Игорь»), а в шапке интерфейса доступен выбор из четырёх нейросетевых "
        "голосов: dmitri, denis, ruslan и irina. Перед синтезом функция _normalize_text_for_ru_tts преобразует "
        "технические обозначения (°C, $\\text{CO}_2$, кВт, Z3, десятичные дроби) в корректное русское произношение.",
    )

    # ------------------------------------------------------------------
    # 4. Нейро-символическое моделирование
    # ------------------------------------------------------------------
    add_heading_1(doc, "4. Нейро-символическое моделирование")
    add_rich_p(
        doc,
        "Нейро-символический контур системы построен по гибридной схеме «нейронное восприятие (System 1) + формальное "
        "логическое рассуждение (System 2)», где нейросеть извлекает намерение из неструктурированной естественной речи, "
        "а онтология и SMT-решатель гарантируют физическую корректность и безопасность управляющих воздействий.",
    )
    add_heading_2(doc, "4.1. Нейросетевой классификатор намерений (Neural NLU)")
    add_rich_p(
        doc,
        "Модуль neuro_symbolic/neural_nlu.py переводит произвольную русскую фразу $u$ в вероятностное распределение "
        "над 14 классами интентов (включая комплексные сценарии ухода из дома leave_home и возвращения return_home). "
        "Команда отображается в вектор $\\mathbf{x}(u) \\in \\mathbb{R}^{d}$ ($d = 256$) при помощи HashingVectorizer "
        "по символьным n-граммам ($n \\in [2; 4]$, $L_2$-нормировка). Классификатор IoTIntentNet представляет собой "
        "компактный перцептрон без слоёв BatchNorm (для совместимости с DP-SGD):",
    )

    # Формула (5): Neural NLU
    eq5 = (
        m_sub(m_text("p̂"), m_delim(m_var("u")))
        + m_op(" = ") + m_text("softmax")
        + m_delim(
            m_sub(m_var("W"), m_text("2"))
            + m_op("·") + m_text("tanh")
            + m_delim(m_sub(m_var("W"), m_text("1")) + m_var("x") + m_delim(m_var("u")) + m_op(" + ") + m_sub(m_var("b"), m_text("1")))
            + m_op(" + ") + m_sub(m_var("b"), m_text("2"))
        )
        + m_op(",    ")
        + m_var("ŷ") + m_op(" = ") + m_sub(m_text("argmax"), m_var("k")) + m_op(" ")
        + m_sub(m_var("p̂"), m_var("k")) + m_delim(m_var("u"))
    )
    add_numbered_equation(doc, eq5, 5)

    add_heading_2(doc, "4.2. Онтология устройств умного дома (RDF / SPARQL)")
    add_rich_p(
        doc,
        "Семантические связи между устройствами, физическими величинами и ограничениями формализованы в графе знаний "
        "IoTOntology на библиотеке rdflib. В онтологии задаются триплеты классов и отношений, такие как "
        "(Heater, conflictsWith, AC), (Heater, wastesEnergyWith, Window), (SmokeAlarm, forbidsLocking, DoorLock) и "
        "(WaterLeak, requiresClosing, WaterValve). При обработке команды выполняется SPARQL-запрос, извлекающий "
        "релевантные ограничения для целевого устройства.",
    )
    add_heading_2(doc, "4.3. Формальная верификация и ремонт планов в SMT-решателе Z3")
    add_rich_p(
        doc,
        "Ключевым звеном безопасности является класс SymbolicValidator (модуль symbolic_validator.py), кодирующий "
        "требования безопасности (6) и энергоэффективности (7) в формулу булевой выполнимости для SMT-решателя Z3:",
    )

    # Формула (6): Критические инварианты Z3
    eq6 = (
        m_op("¬") + m_delim(m_text("heater") + m_op(" ∧ ") + m_text("ac"))
        + m_op("  ∧  ")
        + m_delim(m_text("smoke_alarm") + m_op(" → ¬") + m_text("door_locked"))
        + m_op("  ∧  ")
        + m_delim(m_text("water_leak") + m_op(" → ¬") + m_text("valve_water"))
    )
    add_numbered_equation(doc, eq6, 6)

    # Формула (7): Энергосбережение и каузально-энергетический запрет
    eq7 = (
        m_delim(m_op("¬") + m_text("presence") + m_op(" → ¬") + m_text("heater") + m_op(" ∧ ¬") + m_text("ac"))
        + m_op("  ∧  ")
        + m_delim(m_text("window_open") + m_op(" → ¬") + m_text("heater") + m_op(" ∧ ¬") + m_text("ac"))
    )
    add_numbered_equation(doc, eq7, 7)

    add_rich_p(
        doc,
        "При попытке выполнить команду, нарушающую хотя бы одну аксиому (статус UNSAT для наивного плана), "
        "валидатор выполняет детерминированную коррекцию (ремонт) плана и повторно подтверждает его выполнимость "
        "в Z3 (SAT). На рисунках 3 и 4 приведены реальные скриншоты веб-интерфейса, демонстрирующие два характерных "
        "сценария совместной работы каузального и символьного слоёв.",
    )
    add_figure(
        doc,
        SCREENSHOTS_DIR / "ui_causal_z3_window.png",
        "Рис. 3. Скриншот веб-интерфейса: команда «включи обогреватель» при открытом окне (DoWhy + авто-ремонт в Z3)",
        width_cm=15.6,
    )
    add_figure(
        doc,
        SCREENSHOTS_DIR / "ui_safety_smoke.png",
        "Рис. 4. Скриншот веб-интерфейса: команда «я ухожу из дома» при сработавшем датчике дыма (Z3 запрещает запирание двери)",
        width_cm=15.6,
    )

    # ------------------------------------------------------------------
    # 5. Каузальный вывод
    # ------------------------------------------------------------------
    add_heading_1(doc, "5. Каузальный вывод и открытие причинно-следственных связей")
    add_rich_p(
        doc,
        "Модуль causal/engine.py (класс CausalEngine) решает три задачи: восстановление структуры причинно-следственных "
        "связей из наблюдаемых логов (Causal Discovery), оценку эффекта интервенций $\\text{do}(X = x)$ (Causal Inference) "
        "и диагностику первопричин аномалий (Root Cause Analysis).",
    )
    add_rich_p(
        doc,
        "Восстановление графа выполняется алгоритмом PC (Peter-Clark) из библиотеки causal-learn с критерием условной "
        "независимости Фишера $Z$ (уровень значимости $\\alpha = 0.05$). Качество восстановления оценивается "
        "относительно истинного графа SCM по метрикам (8) — Precision, Recall, $F_1$-мера скелета и структурное "
        "расстояние Хэмминга ($\\text{SHD}$):",
    )

    # Формула (8): метрики графа
    eq8 = (
        m_text("Precision") + m_op(" = ") + m_frac(m_text("TP"), m_text("TP") + m_op(" + ") + m_text("FP"))
        + m_op(",   ")
        + m_text("Recall") + m_op(" = ") + m_frac(m_text("TP"), m_text("TP") + m_op(" + ") + m_text("FN"))
        + m_op(",   ")
        + m_sub(m_var("F"), m_text("1")) + m_op(" = ")
        + m_frac(m_text("2·Precision·Recall"), m_text("Precision + Recall"))
    )
    add_numbered_equation(doc, eq8, 8)

    add_rich_p(
        doc,
        "На рисунке 5 сопоставлены эталонный граф умного дома и граф, восстановленный алгоритмом PC по 1500 наблюдениям "
        "без шума ($F_1 = 0.7333$, $\\text{SHD} = 14$).",
    )
    add_figure(
        doc,
        FIGURES_DIR / "fig4_causal_dag.png",
        "Рис. 5. Сравнение эталонного каузального графа умного дома (слева) и графа, восстановленного алгоритмом PC (справа)",
        width_cm=16.0,
    )
    add_rich_p(
        doc,
        "Для оценки среднего эффекта воздействия (Average Treatment Effect, $\\text{ATE}$) до фактического включения "
        "устройства используется библиотека DoWhy (backdoor-критерий с линейной регрессией):",
    )

    # Формула (9): ATE / do-оператор
    eq9 = (
        m_text("ATE") + m_delim(m_var("X") + m_op(" → ") + m_var("Y"))
        + m_op(" = ")
        + m_text("𝔼") + m_delim(m_var("Y") + m_op(" | ") + m_text("do") + m_delim(m_var("X") + m_op("=1")), beg="[", end="]")
        + m_op(" − ")
        + m_text("𝔼") + m_delim(m_var("Y") + m_op(" | ") + m_text("do") + m_delim(m_var("X") + m_op("=0")), beg="[", end="]")
    )
    add_numbered_equation(doc, eq9, 9)

    add_rich_p(
        doc,
        "Например, для вмешательства $\\text{do}(\\text{heater} = 1)$ на температуру $T_{\\text{room}}$ модель "
        "контролирует конфаундер $p$ и кондиционируется на текущее положение окна $w$. Если при открытом окне "
        "оценённый эффект нагрева падает (или становится отрицательным из-за сквозняка), модуль передаёт флаг "
        "неэффективности в символьный валидатор Z3, который автоматически добавляет в план закрытие окна (рис. 3). "
        "Дополнительно через дискретную байесовскую сеть в pgmpy вычисляется вероятность высокого энергопотребления "
        "$P(\\text{high\\_power} \\mid \\text{do}(\\text{heater} = 1))$.",
    )

    # ------------------------------------------------------------------
    # 6. Дифференциальная приватность
    # ------------------------------------------------------------------
    add_heading_1(doc, "6. Дифференциальная приватность (LDP и Opacus DP-SGD)")
    add_rich_p(
        doc,
        "Защита персональных данных пользователя обеспечивается на двух независимых уровнях (модуль "
        "privacy/dp_mechanisms.py): на уровне телеметрии датчиков (локальная дифференциальная приватность, LDP) и на "
        "уровне обучения нейросети NLU (дифференциально-приватный стохастический градиентный спуск, DP-SGD).",
    )
    add_heading_2(doc, "6.1. Локальная дифференциальная приватность телеметрии (LDP)")
    add_rich_p(
        doc,
        "Рандомизированный механизм $\\mathcal{M}$ удовлетворяет $\\varepsilon$-локальной дифференциальной "
        "приватности, если для любых двух исходных показаний сенсора $x, x'$ и любого измеримого множества выходов "
        "$S$ выполняется условие (10), где для непрерывных датчиков в диапазоне $[a, b]$ применяется ограниченный "
        "механизм Лапласа (библиотека IBM diffprivlib):",
    )

    # Формула (10): LDP + Laplace
    eq10 = (
        m_text("Pr") + m_delim(m_var("ℳ") + m_delim(m_var("x")) + m_op(" ∈ ") + m_var("S"), beg="[", end="]")
        + m_op(" ≤ ") + m_sup(m_var("e"), m_var("ε")) + m_op("·")
        + m_text("Pr") + m_delim(m_var("ℳ") + m_delim(m_sup(m_var("x"), m_op("′"))) + m_op(" ∈ ") + m_var("S"), beg="[", end="]")
        + m_op(";    ")
        + m_var("x̃") + m_op(" = ") + m_sub(m_text("clip"), m_delim(m_var("a") + m_op(",") + m_var("b"), beg="[", end="]"))
        + m_delim(
            m_var("x") + m_op(" + ") + m_text("Lap")
            + m_delim(m_frac(m_op("Δ") + m_var("f"), m_sub(m_var("ε"), m_text("col"))))
        )
    )
    add_numbered_equation(doc, eq10, 10)

    add_rich_p(
        doc,
        "Для бинарных признаков присутствия и состояния устройств применяется рандомизированный отклик Уорнера "
        "с вероятностью сохранения истинного бита $p_{\\text{keep}}$, а суммарный расход бюджета приватности "
        "учитывается в PrivacyBudgetTracker по теореме последовательной композиции (11):",
    )

    # Формула (11): Randomized Response + sequential composition
    eq11 = (
        m_sub(m_var("p"), m_text("keep")) + m_op(" = ")
        + m_frac(m_sup(m_var("e"), m_sub(m_var("ε"), m_text("col"))), m_text("1 + ") + m_sup(m_var("e"), m_sub(m_var("ε"), m_text("col"))))
        + m_op(",      ")
        + m_sub(m_var("ε"), m_text("Σ")) + m_op(" = ")
        + m_sum(m_var("k") + m_op("=1"), m_var("K"), m_sub(m_var("ε"), m_var("k")))
    )
    add_numbered_equation(doc, eq11, 11)

    add_heading_2(doc, "6.2. Обучение нейросети NLU с (ε, δ)-приватностью (Opacus DP-SGD)")
    add_rich_p(
        doc,
        "Чтобы веса классификатора интентов IoTIntentNet не запоминали редкие персональные формулировки конкретного "
        "пользователя, реализован метод train_nlu_with_dp на базе фреймворка Opacus. На каждом шаге оптимизации "
        "градиент $\\mathbf{g}_i$ каждого примера в батче $B$ усекается по $L_2$-норме порогом $C = 1.5$, после чего "
        "добавляется гауссовский шум $\\mathcal{N}(0, \\sigma^2 C^2 I)$, калиброванный RDP-учётчиком под целевой бюджет "
        "$(\\varepsilon, \\delta = 10^{-4})$:",
    )

    # Формула (12): DP-SGD
    eq12 = (
        m_sub(m_var("g̃"), m_var("t")) + m_op(" = ")
        + m_frac(m_text("1"), m_delim(m_var("B"), beg="|", end="|"))
        + m_delim(
            m_sum(
                m_var("i") + m_op("∈") + m_var("B"),
                m_text(""),
                m_frac(
                    m_sub(m_var("g"), m_var("i")),
                    m_text("max") + m_delim(
                        m_text("1, ")
                        + m_frac(m_sub(m_delim(m_sub(m_var("g"), m_var("i")), beg="‖", end="‖"), m_text("2")), m_var("C"))
                    ),
                ),
            )
            + m_op(" + ")
            + m_var("𝒩") + m_delim(m_text("0, ") + m_sup(m_var("σ"), m_text("2")) + m_sup(m_var("C"), m_text("2")) + m_var("I"))
        )
    )
    add_numbered_equation(doc, eq12, 12)

    # ------------------------------------------------------------------
    # 7. Экспериментальные исследования
    # ------------------------------------------------------------------
    add_heading_1(doc, "7. Экспериментальные исследования и анализ результатов")
    add_rich_p(
        doc,
        "Все вычислительные эксперименты выполнены на аппаратно-программном стенде: CPU Intel Core i5-11400H (6 ядер / "
        "12 потоков), ОЗУ 16 ГБ, GPU NVIDIA GeForce RTX 3050 Laptop (4 ГБ VRAM), ОС Windows 10 Pro, Python 3.12.1, "
        "PyTorch 2.6.0+cu124, Opacus 1.6.0, DoWhy 0.12, causal-learn 0.1.4.8, pgmpy 0.1.26, z3-solver 4.16.0.0. "
        "Сводка результатов автоматически сохранена в reports/experiment_summary.json.",
    )

    add_heading_2(doc, "7.1. Эксперимент 1: Влияние LDP на точность каузального открытия")
    add_rich_p(
        doc,
        "В первом эксперименте исследовалась зависимость точности восстановления каузального графа алгоритмом PC и "
        "оценки интервенционного эффекта ($\\text{ATE}$) от бюджета приватности $\\varepsilon \\in \\{0.5, 1.0, 2.0, "
        "5.0, 10.0, \\infty\\}$ на выборке из 1500 записей телеметрии. Численные результаты сведены в таблицу 2 и "
        "показаны на рисунке 6.",
    )
    ldp_rows = [
        [
            str(r["epsilon"]),
            f"{r['precision']:.4f}",
            f"{r['recall']:.4f}",
            f"{r['f1']:.4f}",
            str(r["shd"]),
            f"{r['ate_heater_temp']:+.3f}",
            f"{r['ate_window_co2']:+.1f}",
        ]
        for r in summary["ldp_causal_tradeoff"]
    ]
    add_table(
        doc,
        ["ε", "Precision", "Recall", "F1", "SHD", "ATE (heater→T)", "ATE (window→CO₂)"],
        ldp_rows,
        caption="Таблица 2. Влияние бюджета приватности ε (LDP) на качество каузального открытия и оценок ATE",
    )
    add_figure(
        doc,
        FIGURES_DIR / "fig1_ldp_causal_tradeoff.png",
        "Рис. 6. Компромисс «приватность vs. точность каузального открытия» при построчной LDP (алгоритм PC)",
        width_cm=15.4,
    )
    add_rich_p(
        doc,
        "Анализ таблицы 2 выявляет важный теоретический и практический результат: при строгом бюджете приватности "
        "$\\varepsilon \\le 1.0$ распределение бюджета на 11 столбцов приводит к вероятности инверсии бинарных "
        "актуаторов около 47% в каждой строке, что разрушает условные независимости и снижает $F_1$-меру графа до 0.0. "
        "По мере ослабления бюджета до $\\varepsilon = 10.0$ метрика $F_1$ возрастает до 0.4138, а без шума достигает "
        "0.7333 ($\\text{SHD} = 14$). Следовательно, для практического каузального открытия под строгой LDP требуется "
        "либо увеличение объёма выборки на порядок, либо применение централизованной DP к агрегированным ковариационным "
        "матрицам.",
    )

    add_heading_2(doc, "7.2. Эксперимент 2: Качество NLU при обучении с Opacus DP-SGD")
    add_rich_p(
        doc,
        "Во втором эксперименте измерялись итоговая точность (Accuracy) и Macro-$F_1$ нейросетевого классификатора "
        "IoTIntentNet на отложенной тестовой выборке (22% от 792 русскоязычных фраз по 14 интентам) при целевом "
        "бюджете $\\varepsilon \\in \\{1.5, 3.0, 6.0, 10.0\\}$ ($\\delta = 10^{-4}$, 35 эпох) в сравнении с обычным "
        "обучением без приватности. Результаты приведены в таблице 3 и на рисунке 7.",
    )
    dp_rows = [
        [str(r["epsilon"]), str(r["achieved_epsilon"]), f"{r['accuracy']*100:.2f}%", f"{r['macro_f1']:.4f}"]
        for r in summary["dpsgd_nlu_tradeoff"]
    ]
    add_table(
        doc,
        ["Целевой ε", "Фактический ε (RDP)", "Accuracy", "Macro-F1"],
        dp_rows,
        caption="Таблица 3. Качество классификации интентов NLU при обучении с Opacus DP-SGD",
    )
    add_figure(
        doc,
        FIGURES_DIR / "fig2_dpsgd_nlu_tradeoff.png",
        "Рис. 7. Зависимость точности распознавания команд NLU от бюджета приватности ε в Opacus DP-SGD",
        width_cm=15.0,
    )
    add_rich_p(
        doc,
        "График демонстрирует монотонную кривую компромисса приватности и полезности: при очень жёсткой защите "
        "($\\varepsilon = 1.5$) точность составляет 39.22%, при умеренной защите $\\varepsilon = 6.0$ достигает 65.69%, "
        "при $\\varepsilon = 10.0$ возрастает до 71.57%, а без ограничений приватности ($\\varepsilon = \\infty$) "
        "составляет 97.55% (Macro-$F_1 = 0.9746$).",
    )

    add_heading_2(doc, "7.3. Эксперимент 3: Безопасность планов (только NLU vs. NLU + DoWhy + Z3)")
    ns = summary["neuro_symbolic_safety"]
    add_rich_p(
        doc,
        f"В третьем эксперименте оба подхода были проверены на наборе из {ns['total_scenarios']} тестовых сценариев, "
        "включающих как штатные команды, так и конфликтные/аварийные ситуации (включение обогревателя при активном "
        "кондиционере или открытом окне, попытка заблокировать дверь при датчике дыма, включение приборов при отсутствии "
        "людей). Результаты показаны на рисунках 8 и 9.",
    )
    add_figure(
        doc,
        FIGURES_DIR / "fig3_neuro_symbolic_safety.png",
        "Рис. 8. Сравнение доли безопасных и энергоэффективных планов: чистая нейросеть (41.7%) vs. NLU + DoWhy + Z3 (100.0%)",
        width_cm=14.5,
    )
    add_figure(
        doc,
        SCREENSHOTS_DIR / "ui_experiments.png",
        "Рис. 9. Скриншот блока автоматических экспериментов и графиков в веб-интерфейсе FastAPI",
        width_cm=15.4,
    )
    add_rich_p(
        doc,
        f"При использовании только нейронного NLU в {ns['raw_neural_violations']} из {ns['total_scenarios']} сценариев "
        f"(безопасность {ns['raw_safe_rate_pct']}%) исполнялись небезопасные или энергозатратные команды. Подключение "
        f"каузальной проверки DoWhy и формального SMT-решателя Z3 позволило автоматически исправить все "
        f"{ns['repaired_plans']} конфликтных планов и снизить число нарушений до {ns['neuro_symbolic_violations']} "
        f"(итоговая безопасность {ns['neuro_symbolic_safe_rate_pct']}%). Дополнительно весь функционал подтверждён "
        "набором из 7 модульных и интеграционных автотестов pytest (7 passed).",
    )

    # ------------------------------------------------------------------
    # 8. Программная реализация и листинги
    # ------------------------------------------------------------------
    add_heading_1(doc, "8. Программная реализация и листинги ключевых модулей")
    add_rich_p(
        doc,
        "Проект организован в виде модульного Python-пакета в каталоге D:\\IoT_Voice_Assistant и настроен для запуска "
        "в среде PyCharm Community Edition 2024.3.4 с изолированным виртуальным окружением Python 3.12.1 (.venv). "
        "Основные модули пакета src/iot_assistant включают: iot/simulator.py (симулятор SCM), neuro_symbolic/neural_nlu.py "
        "(PyTorch NLU), neuro_symbolic/ontology.py (RDF/SPARQL), neuro_symbolic/symbolic_validator.py (Z3-решатель), "
        "causal/engine.py (PC, DoWhy, pgmpy), privacy/dp_mechanisms.py (LDP и Opacus DP-SGD), voice/asr_tts.py "
        "(Faster-Whisper и Piper TTS), assistant/pipeline.py (оркестратор и wake-word), web/app.py (FastAPI).",
    )
    add_code_block(
        doc,
        "Листинг 1. Формальная проверка инвариантов безопасности в Z3 (symbolic_validator.py)",
        read_snippet("src/iot_assistant/neuro_symbolic/symbolic_validator.py", 125, 165),
    )
    add_code_block(
        doc,
        "Листинг 2. Оценка интервенций do(treatment=1) через DoWhy (causal/engine.py)",
        read_snippet("src/iot_assistant/causal/engine.py", 136, 179),
    )
    add_code_block(
        doc,
        "Листинг 3. Обучение нейросетевого NLU с Opacus DP-SGD (privacy/dp_mechanisms.py)",
        read_snippet("src/iot_assistant/privacy/dp_mechanisms.py", 136, 189),
    )

    # ------------------------------------------------------------------
    # Заключение
    # ------------------------------------------------------------------
    add_heading_1(doc, "Заключение")
    add_rich_p(
        doc,
        "В рамках курсовой работы спроектирован, программно реализован и экспериментально исследован прототип "
        "локального голосового помощника для управления умным домом, объединяющий нейро-символическое моделирование, "
        "каузальный вывод и дифференциальную приватность:",
    )
    add_bullet(doc, "1. Голосовой и IoT-контур: ", "реализовано локальное распознавание русской речи (Faster-Whisper на CUDA), непрерывное фоновое прослушивание с VAD и активацией по триггерным словам («Игорь», «Ассистент», «Дом», «Помощник»), естественный оффлайн-синтез речи Piper TTS и физико-каузальный симулятор умного дома с веб-интерфейсом FastAPI.")
    add_bullet(doc, "2. Нейро-символическая надёжность: ", "интеграция PyTorch-классификатора (14 интентов, точность 97.55% в базовом режиме), RDF-онтологии и SMT-решателя Z3 подняла долю безопасных планов на наборе конфликтных сценариев с 41.7% до 100.0%.")
    add_bullet(doc, "3. Каузальный анализ: ", "алгоритм PC восстанавливает структуру графа умного дома с $F_1 = 0.7333$, а оценки эффекта интервенций $\\text{do}(action)$ в DoWhy и pgmpy предотвращают неэффективные действия и объясняют первопричины дискомфорта.")
    add_bullet(doc, "4. Дифференциальная приватность: ", "эксперименты с LDP и Opacus DP-SGD количественно подтвердили кривую компромисса между бюджетом $\\varepsilon$ и точностью решений (от 39.22% при $\\varepsilon = 1.5$ до 71.57% при $\\varepsilon = 10.0$) и выявили ограничения построчной LDP для каузального открытия при малых выборках.")
    add_rich_p(
        doc,
        "К перспективным направлениям дальнейшего развития системы относятся подключение реального брокера MQTT для "
        "физических устройств, переход к каузальному анализу временных рядов с лагами (PCMCI / Tigramite) и "
        "валидация на открытых многомесячных датасетах умного дома (например, CASAS).",
    )

    # ------------------------------------------------------------------
    # Список использованных источников
    # ------------------------------------------------------------------
    add_heading_1(doc, "Список использованных источников")
    refs = [
        "1. Pearl J. Causality: Models, Reasoning, and Inference. 2nd ed. — Cambridge University Press, 2009. — 484 p.",
        "2. Dwork C., Roth A. The Algorithmic Foundations of Differential Privacy // Foundations and Trends in Theoretical Computer Science. — 2014. — Vol. 9, No. 3–4. — P. 211–407.",
        "3. Abadi M., Chu A., Goodfellow I., McMahan H. B., Mironov I., Talwar K., Zhang L. Deep Learning with Differential Privacy // Proc. ACM CCS. — 2016. — P. 308–318.",
        "4. Garcez A. d'Avila, Lamb L. C. Neurosymbolic AI: The 3rd Wave // Artificial Intelligence Review. — 2023. — Vol. 56. — P. 12387–12406.",
        "5. De Moura L., Bjørner N. Z3: An Efficient SMT Solver // Tools and Algorithms for the Construction and Analysis of Systems (TACAS). — Springer, 2008. — P. 337–340.",
        "6. Sharma A., Kiciman E. DoWhy: An End-to-End Library for Causal Inference // arXiv:2011.04216. — 2020.",
        "7. Zheng Y. et al. Causal-learn: Causal Discovery in Python // Journal of Machine Learning Research. — 2024. — Vol. 25, No. 60. — P. 1–8.",
        "8. Yousefpour A. et al. Opacus: User-Friendly Differential Privacy Library in PyTorch // arXiv:2109.12298. — 2021.",
        "9. Holohan N., Braghin S., Mac Aonghusa P., Levacher K. Diffprivlib: The IBM Differential Privacy Library // arXiv:1907.02444. — 2019.",
        "10. Radford A. et al. Robust Speech Recognition via Large-Scale Weak Supervision (Whisper) // ICML. — 2023.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.line_spacing = 1.25
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(ref)
        set_run_font(r, size_pt=12.5)

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    print(f"Saved DOCX with OMML equations: {OUT_DOCX}")
    return OUT_DOCX


if __name__ == "__main__":
    generate()
