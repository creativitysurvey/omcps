#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_paper_docx.py —— Build a publication-quality Word (.docx) draft from paper/omcps_final_paper.tex.

Uses:
  - pdflatex + pdftoppm (300 DPI) to rasterize Figures 1 & 2 (TikZ / pgfplots) cleanly
  - pandoc --citeproc with a clean numeric CSL style for equations (OMML), tables, and [1] citations
  - python-docx post-processing for US Letter layout, Times New Roman styling, booktabs tables,
    boxed Algorithm 1 formatting, indentation, centered figures, and footer page numbers.

Usage:
  python3 code/scripts/build_paper_docx.py \
    --tex paper/omcps_final_paper.tex \
    --bib paper/references.bib \
    --out paper/omcps_final_paper.docx
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor


PRIMARY_HEX = "184E77"
SOFTBG_HEX = "F2F7FA"
PRIMARY_RGB = RGBColor(24, 78, 119)
TEXT_RGB = RGBColor(20, 20, 20)
MUTED_RGB = RGBColor(90, 90, 90)


NUMERIC_CSL = """<?xml version="1.0" encoding="utf-8"?>
<style xmlns="http://purl.org/net/xbiblio/csl" class="in-text" version="1.0" default-locale="en-US">
  <info>
    <title>Numeric Academic Style</title>
    <id>http://www.zotero.org/styles/numeric-academic</id>
    <category citation-format="numeric"/>
    <updated>2026-12-09T00:00:00+00:00</updated>
  </info>
  <macro name="author">
    <names variable="author">
      <name and="text" initialize-with=". " delimiter=", "/>
      <label form="short" prefix=" (" suffix=")"/>
      <substitute>
        <names variable="editor"/>
        <text variable="title"/>
      </substitute>
    </names>
  </macro>
  <macro name="issued-year">
    <date variable="issued">
      <date-part name="year"/>
    </date>
  </macro>
  <citation collapse="citation-number">
    <sort>
      <key variable="citation-number"/>
    </sort>
    <layout prefix="[" suffix="]" delimiter=", ">
      <text variable="citation-number"/>
    </layout>
  </citation>
  <bibliography et-al-min="16" et-al-use-first="14" second-field-align="flush">
    <sort>
      <key macro="author"/>
      <key variable="issued"/>
      <key variable="title"/>
    </sort>
    <layout suffix=".">
      <text variable="citation-number" prefix="[" suffix="] "/>
      <text macro="author" suffix=". "/>
      <text variable="title" suffix=". "/>
      <choose>
        <if type="article-journal">
          <text variable="container-title" font-style="italic" suffix=", "/>
          <group delimiter=", ">
            <group>
              <text variable="volume"/>
              <text variable="issue" prefix="(" suffix=")"/>
            </group>
            <text variable="page"/>
            <text macro="issued-year"/>
          </group>
        </if>
        <else-if type="paper-conference">
          <group prefix="In " suffix=", " delimiter=", ">
            <text variable="container-title" font-style="italic"/>
            <group prefix="volume ">
              <text variable="volume"/>
            </group>
            <group prefix="pages ">
              <text variable="page"/>
            </group>
            <text variable="publisher"/>
          </group>
          <text macro="issued-year"/>
        </else-if>
        <else>
          <group delimiter=", ">
            <text variable="container-title" font-style="italic"/>
            <text variable="publisher"/>
            <text macro="issued-year"/>
          </group>
        </else>
      </choose>
    </layout>
  </bibliography>
</style>
"""


STANDALONE_PREAMBLE = r"""\documentclass[tikz,border=6pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{mathptmx}
\usepackage{amsmath,amssymb}
\usepackage{tikz}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usetikzlibrary{
  arrows.meta,
  positioning,
  shapes.geometric,
  fit,
  calc
}
\definecolor{primary}{RGB}{24, 78, 119}
\definecolor{accent}{RGB}{180, 62, 42}
\definecolor{softbg}{RGB}{242, 247, 250}
\definecolor{warmbg}{RGB}{253, 246, 240}
\begin{document}
"""


REF_MAP: Dict[str, str] = {
    "sec:intro": "1",
    "sec:related": "2",
    "sec:method": "3",
    "sec:mdp": "3.1",
    "fig:elmcts_arch": "1",
    "sec:reward": "3.2",
    "eq:shaped_reward": "(3.1)",
    "sec:elmcts": "3.3",
    "eq:pw": "(3.2)",
    "eq:max_ucb": "(3.3)",
    "alg:elmcts": "1",
    "sec:theory": "3.4",
    "prop:starvation": "3.1",
    "prop:branching": "3.2",
    "rem:landscape": "3.1",
    "sec:exp": "4",
    "sec:setup": "4.1",
    "sec:synthetic": "4.2",
    "sec:rq1": "4.3",
    "tab:rq1_main": "1",
    "sec:rq2": "4.4",
    "tab:rq2_ablation": "2",
    "sec:rq3": "4.5",
    "fig:scaling_pareto": "2",
    "sec:rq4": "4.6",
    "tab:rq4_xmodel": "3",
    "sec:rq5": "4.7",
    "tab:rq5_errors": "4",
    "sec:limits": "5",
    "sec:conclusion": "6",
}


def render_tikz_png(tikz_code: str, out_png: Path, work_dir: Path, name: str) -> Path:
    tex_path = work_dir / f"{name}.tex"
    pdf_path = work_dir / f"{name}.pdf"
    tex_path.write_text(
        STANDALONE_PREAMBLE + tikz_code + "\n\\end{document}\n",
        encoding="utf-8",
    )
    res = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
        cwd=work_dir,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if res.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(f"Failed rendering {name}.tex:\n{res.stdout[-2000:]}\n{res.stderr}")
    stem = str(out_png.with_suffix(""))
    res2 = subprocess.run(
        ["pdftoppm", "-png", "-r", "300", "-singlefile", str(pdf_path), stem],
        cwd=work_dir,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if res2.returncode != 0 or not out_png.exists():
        raise RuntimeError(f"Failed rasterizing {name}.pdf:\n{res2.stderr}")
    return out_png


EQ_STANDALONE_PREAMBLE = r"""\documentclass[10pt,border=2pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{mathptmx}
\usepackage{amsmath,amssymb}
\DeclareMathOperator*{\argmax}{arg\,max}
\begin{document}
"""


def render_display_eq_png(
    eq_inner: str, tag: str, out_png: Path, work_dir: Path, name: str
) -> Path:
    body = re.sub(r"\\label\{[^}]+\}", "", eq_inner).strip()
    tex_src = (
        EQ_STANDALONE_PREAMBLE
        + "\\begin{minipage}{17.2cm}\n"
        + "{\\setlength{\\abovedisplayskip}{0pt}\\setlength{\\belowdisplayskip}{0pt}\n"
        + f"\\begin{{equation}}\\tag{{{tag}}}\n"
        + body
        + "\n\\end{equation}}\n"
        + "\\end{minipage}\n\\end{document}\n"
    )
    tex_path = work_dir / f"{name}.tex"
    pdf_path = work_dir / f"{name}.pdf"
    tex_path.write_text(tex_src, encoding="utf-8")
    res = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
        cwd=work_dir,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if res.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(f"Failed rendering {name}.tex:\n{res.stdout[-2000:]}\n{res.stderr}")
    stem = str(out_png.with_suffix(""))
    res2 = subprocess.run(
        ["pdftoppm", "-png", "-r", "300", "-singlefile", str(pdf_path), stem],
        cwd=work_dir,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if res2.returncode != 0 or not out_png.exists():
        raise RuntimeError(f"Failed rasterizing {name}.pdf:\n{res2.stderr}")
    return out_png


def _find_figure_block(tex: str, label: str) -> str:
    for m in re.finditer(r"\\begin\{figure\}(?:\[[^\]]*\])?.*?\\end\{figure\}", tex, re.S):
        block = m.group(0)
        if f"\\label{{{label}}}" in block:
            return block
    raise ValueError(f"Could not locate figure block with label {label}")


def convert_algorithm_figure_to_table(fig_block: str) -> str:
    title_m = re.search(r"\\textbf\{Algorithm~\\thealgthm:\}\s*(.+)", fig_block)
    alg_title = title_m.group(1).strip() if title_m else "Error-Localized Progressive-Widening MCTS (EL-MCTS)"
    inp_m = re.search(r"\\textbf\{Input:\}\s*(.+?)\\\\", fig_block)
    out_m = re.search(r"\\textbf\{Output:\}\s*(.+)", fig_block)
    inp_txt = inp_m.group(1).strip() if inp_m else ""
    out_txt = out_m.group(1).strip() if out_m else ""

    tab_m = re.search(r"\\begin\{tabular\}.*?\\end\{tabular\}", fig_block, re.S)
    if not tab_m:
        raise ValueError("Algorithm 1 tabular body not found")
    tab_body = tab_m.group(0)
    tab_body = re.sub(r"\\begin\{tabular\}\{[^\}]+\}", "", tab_body)
    tab_body = tab_body.replace(r"\end{tabular}", "").strip()

    rows: List[str] = [
        f"\\textbf{{Algorithm 1: {alg_title}}} & \\\\",
        f"\\textbf{{Input:}} & {inp_txt} \\\\",
        f"\\textbf{{Output:}} & {out_txt} \\\\",
    ]
    for raw_line in tab_body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = re.match(r"^(\d+:)\s*&\s*(.+?)\s*(?:\\\\)?$", line)
        if not m:
            continue
        num, step = m.group(1), m.group(2)
        step = re.sub(r"\\;\s*\\textit\{//\s*([^}]*)\}", r"  \\textit{// \1}", step)
        # Convert leading indentation macros into markers processed later in python-docx
        indent_lvl = 0
        while True:
            if step.startswith(r"\qquad"):
                indent_lvl += 2
                step = step[len(r"\qquad"):].lstrip()
            elif step.startswith(r"\quad"):
                indent_lvl += 1
                step = step[len(r"\quad"):].lstrip()
            else:
                break
        prefix = f"INDMARKER{indent_lvl} " if indent_lvl > 0 else ""
        rows.append(f"\\textbf{{{num}}} & {prefix}{step} \\\\")

    return (
        "\\begin{table}[h]\n"
        "\\centering\n"
        "\\begin{tabular}{ll}\n"
        + "\n".join(rows)
        + "\n\\end{tabular}\n"
        "\\end{table}"
    )


def build_clean_tex(raw_tex: str, work_dir: Path) -> Path:
    fig1_block = _find_figure_block(raw_tex, "fig:elmcts_arch")
    fig2_block = _find_figure_block(raw_tex, "fig:scaling_pareto")
    alg_block = _find_figure_block(raw_tex, "alg:elmcts")

    tikz1 = re.search(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", fig1_block, re.S).group(0)
    tikz2 = re.search(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", fig2_block, re.S).group(0)
    tikz2_standalone = tikz2.replace(r"width=0.45\textwidth", "width=7.4cm")

    fig1_png = render_tikz_png(tikz1, work_dir / "fig1_arch.png", work_dir, "fig1_arch")
    fig2_png = render_tikz_png(tikz2_standalone, work_dir / "fig2_scaling.png", work_dir, "fig2_scaling")

    cap1 = re.search(r"\\caption\{(.*)\}\s*\\label\{fig:elmcts_arch\}", fig1_block, re.S).group(1).strip()
    cap2 = re.search(r"\\caption\{(.*)\}\s*\\label\{fig:scaling_pareto\}", fig2_block, re.S).group(1).strip()

    tex = raw_tex
    tex = tex.replace(
        fig1_block,
        f"\\begin{{figure}}\n\\centering\n\\includegraphics[width=6.1in]{{{fig1_png.as_posix()}}}\n\\caption{{Figure 1: {cap1}}}\n\\end{{figure}}",
        1,
    )
    tex = tex.replace(
        fig2_block,
        f"\\begin{{figure}}\n\\centering\n\\includegraphics[width=6.1in]{{{fig2_png.as_posix()}}}\n\\caption{{Figure 2: {cap2}}}\n\\end{{figure}}",
        1,
    )
    tex = tex.replace(alg_block, convert_algorithm_figure_to_table(alg_block), 1)

    # Render numbered display equations (3.1)-(3.3) uniformly at 300 DPI via pdflatex
    eq_specs = [
        ("eq:shaped_reward", "3.1", "eq1_reward"),
        ("eq:pw", "3.2", "eq2_pw"),
        ("eq:max_ucb", "3.3", "eq3_ucb"),
    ]
    for eq_lbl, eq_tag, eq_name in eq_specs:
        found_eq = False
        for m in list(re.finditer(r"\\begin\{equation\}(.*?)\\end\{equation\}", tex, re.S)):
            if f"\\label{{{eq_lbl}}}" in m.group(0):
                eq_png = render_display_eq_png(
                    m.group(1), eq_tag, work_dir / f"{eq_name}.png", work_dir, eq_name
                )
                tex = tex.replace(
                    m.group(0),
                    f"\\begin{{center}}\n\\includegraphics[width=6.35in]{{{eq_png.as_posix()}}}\n\\end{{center}}",
                    1,
                )
                found_eq = True
                break
        if not found_eq:
            raise ValueError(f"Could not locate display equation {eq_lbl}")

    # Prefix Table captions explicitly
    table_num_map = {
        "tab:rq1_main": "Table 1: ",
        "tab:rq2_ablation": "Table 2: ",
        "tab:rq4_xmodel": "Table 3: ",
        "tab:rq5_errors": "Table 4: ",
    }
    for lbl, prefix in table_num_map.items():
        tex = re.sub(
            rf"(\\caption\{{)([^\n]+?)(\}}\s*\n\s*\\label\{{{re.escape(lbl)}\}})",
            lambda m, p=prefix: m.group(1) + p + m.group(2) + m.group(3),
            tex,
            count=1,
        )

    # Strip tabular column @{} and table font/tabcolsep overrides inside table blocks
    tex = re.sub(r"\\begin\{table\}\[!t\]", r"\\begin{table}", tex)
    tex = re.sub(r"\\footnotesize\s*\n\s*\\setlength\{\\tabcolsep\}\{[^\}]+\}\s*\n", "", tex)
    tex = re.sub(r"\\begin\{tabular\}\{@\{\}([^@]+)@\{\}\}", r"\\begin{tabular}{\1}", tex)
    tex = re.sub(r"\\;\s*", " ", tex)  # safe spacing in table cells & prose

    # Resolve refs and eqrefs
    tex = re.sub(r"\\eqref\{([^}]+)\}", lambda m: REF_MAP[m.group(1)], tex)
    tex = re.sub(r"\\ref\{([^}]+)\}", lambda m: REF_MAP[m.group(1)], tex)

    # Convert propositions, remarks, proofs
    prop_nums = iter(["3.1", "3.2"])
    tex = re.sub(
        r"\\begin\{proposition\}\[([^\]]+)\](.*?)\\end\{proposition\}",
        lambda m: (
            f"\\noindent\\textbf{{Proposition {next(prop_nums)} ({m.group(1).strip()}).}} "
            f"\\textit{{{re.sub(r'\\\\label\\{[^}]+\\}\\s*', '', m.group(2).strip())}}}"
        ),
        tex,
        flags=re.S,
    )
    tex = re.sub(
        r"\\begin\{remark\}\[([^\]]+)\](.*?)\\end\{remark\}",
        lambda m: (
            f"\\noindent\\textbf{{Remark 3.1 ({m.group(1).strip()}).}} "
            f"\\textit{{{re.sub(r'\\\\label\\{[^}]+\\}\\s*', '', m.group(2).strip())}}}"
        ),
        tex,
        flags=re.S,
    )
    tex = re.sub(
        r"\\begin\{proof\}(.*?)\\end\{proof\}",
        lambda m: f"\\noindent\\textit{{Proof.}} {m.group(1).strip()} $\\square$",
        tex,
        flags=re.S,
    )

    # Normalize inline macros & relations for Pandoc LaTeX->OMML + LibreOffice compatibility
    tex = tex.replace(r"\tfrac", r"\frac")
    tex = tex.replace(r"\mathrm{clip}", r"\operatorname{clip}")
    tex = tex.replace(r"\Big(", "(").replace(r"\Big)", ")")
    tex = tex.replace(r"\big(", "(").replace(r"\big)", ")")
    tex = tex.replace(r"\!", "")
    tex = tex.replace(r"\argmax", r"\operatorname*{arg\,max}")
    tex = tex.replace(r"\argmin", r"\operatorname*{arg\,min}")
    tex = re.sub(r"\^\{\*\}|\^\*", lambda _m: r"^{\star}", tex)
    tex = tex.replace(r"\setminus", r"\mathbin{\backslash}")
    tex = tex.replace(" $<$ ", " < ")
    tex = tex.replace("$>10$-invariant", ">10-invariant")
    tex = tex.replace("W/L/T $= 28/13/109$", "W/L/T = 28/13/109")
    tex = tex.replace("$<10^{-4}$", "<$10^{-4}$")
    tex = tex.replace(r"\allowbreak ", "").replace(r"\allowbreak", "")
    tex = tex.replace(r"\texttt{{-}{-}max-model-len 16384}", r"\verb|--max-model-len 16384|")
    tex = re.sub(r"(?m)^\\quad\s+", "INDMARKER1 ", tex)

    # Convert \paragraph{...} to inline bold heading
    tex = re.sub(
        r"\\paragraph\{([^}]+)\}\s*",
        lambda m: f"\n\\noindent\\textbf{{{m.group(1).strip()}}} ",
        tex,
    )
    tex = re.sub(
        r"\\noindent\\textbf\{Qualitative Case Studies\.\}\s*",
        lambda _m: "\\noindent\\textbf{Qualitative Case Studies.}\n\n\\noindent ",
        tex,
    )

    # Strip outer \textbf{} inside \title{} and clean \author
    tex = re.sub(r"\\title\{\\textbf\{(.*?)\}\}", r"\\title{\1}", tex, flags=re.S)
    tex = tex.replace(r"\small Submission for Double-Blind Review", "Submission for Double-Blind Review")

    # Clean preamble while preserving \title, \author, \date for Pandoc Title/Author metadata
    doc_start = tex.index(r"\begin{document}")
    preamble_src = tex[:doc_start]
    title_m = re.search(r"\\title\{.*?\}(?=\s*\\author)", preamble_src, re.S)
    author_m = re.search(r"\\author\{.*?\}(?=\s*\\date)", preamble_src, re.S)
    date_m = re.search(r"\\date\{[^\}]*\}", preamble_src, re.S)
    if not title_m or not author_m:
        raise ValueError("Could not extract \\title and \\author from LaTeX preamble")
    clean_preamble = (
        "\\documentclass[10pt,letterpaper]{article}\n"
        "\\usepackage{amsmath,amssymb,booktabs,graphicx,xcolor,hyperref}\n"
        f"{title_m.group(0)}\n"
        f"{author_m.group(0)}\n"
        f"{date_m.group(0) if date_m else r'\\date{}'}\n"
    )
    body = tex[doc_start:]

    # Replace bibliography commands with References unnumbered heading
    body = re.sub(
        r"\\bibliographystyle\{[^}]+\}\s*\\bibliography\{[^}]+\}",
        r"\\section*{References}",
        body,
    )
    # Remove any remaining \label{...} cleanly
    body = re.sub(r"\\label\{[^}]+\}", "", body)

    out_tex = work_dir / "paper_clean.tex"
    out_tex.write_text(clean_preamble + body, encoding="utf-8")
    return out_tex


def _set_cell_margins(cell, top=55, bottom=55, left=80, right=80):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_cell_shading(cell, fill_hex: str):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_borders(cell, **borders):
    """Set border edges on a table cell. Each kwarg maps to (val, sz, color)."""
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.find(qn("w:tcBorders"))
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = tcBorders.find(qn(f"w:{edge}"))
        if el is None:
            el = OxmlElement(f"w:{edge}")
            tcBorders.append(el)
        if edge in borders and borders[edge] is not None:
            val, sz, color = borders[edge]
            el.set(qn("w:val"), val)
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), color)
        else:
            el.set(qn("w:val"), "nil")


def _set_row_cant_split(row):
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:cantSplit")) is None:
        trPr.append(OxmlElement("w:cantSplit"))


def _set_row_header(row):
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:tblHeader")) is None:
        trPr.append(OxmlElement("w:tblHeader"))


def _clear_table_borders(table):
    tblPr = table._tbl.tblPr
    existing = tblPr.find(qn("w:tblBorders"))
    if existing is not None:
        tblPr.remove(existing)
    tblBorders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
        '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(tblBorders)


def _set_table_col_widths(tbl, col_widths_in: List[float]) -> None:
    dxa_widths = [int(round(w * 1440)) for w in col_widths_in]
    total_dxa = sum(dxa_widths)
    tblPr = tbl._tbl.tblPr
    for tag in ("w:tblW", "w:tblLayout"):
        existing = tblPr.find(qn(tag))
        if existing is not None:
            tblPr.remove(existing)
    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:w"), str(total_dxa))
    tblW.set(qn("w:type"), "dxa")
    tblPr.append(tblW)
    tblLayout = OxmlElement("w:tblLayout")
    tblLayout.set(qn("w:type"), "fixed")
    tblPr.append(tblLayout)

    old_grid = tbl._tbl.find(qn("w:tblGrid"))
    new_grid = OxmlElement("w:tblGrid")
    for dxa in dxa_widths:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(dxa))
        new_grid.append(gc)
    if old_grid is not None:
        tbl._tbl.replace(old_grid, new_grid)
    else:
        tblPr.addnext(new_grid)

    for tr in tbl._tbl.findall(qn("w:tr")):
        col_pos = 0
        for tc in tr.findall(qn("w:tc")):
            tcPr = tc.get_or_add_tcPr()
            grid_span = tcPr.find(qn("w:gridSpan"))
            span = (
                int(grid_span.get(qn("w:val")))
                if (grid_span is not None and grid_span.get(qn("w:val")))
                else 1
            )
            cell_dxa = (
                sum(dxa_widths[col_pos : col_pos + span])
                if col_pos < len(dxa_widths)
                else dxa_widths[-1]
            )
            old_tcW = tcPr.find(qn("w:tcW"))
            if old_tcW is not None:
                tcPr.remove(old_tcW)
            tcW = OxmlElement("w:tcW")
            tcW.set(qn("w:w"), str(cell_dxa))
            tcW.set(qn("w:type"), "dxa")
            tcPr.append(tcW)
            col_pos += span


def _add_footer_page_number(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run()
    run.font.name = "Times New Roman"
    run.font.size = Pt(9.5)
    run.font.color.rgb = MUTED_RGB
    fld_begin = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>')
    instr = parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> PAGE </w:instrText>')
    fld_sep = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>')
    fld_end = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>')
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(fld_end)


def _apply_font_defaults(run, size_pt: float, bold=None, color=None):
    # Preserve Consolas/Courier New for inline code runs if set by Pandoc Verbatim Char
    is_mono = False
    if run.font.name and any(k in run.font.name.lower() for k in ("consolas", "courier", "mono")):
        is_mono = True
    if not is_mono and run.style and run.style.name and "verbatim" in run.style.name.lower():
        is_mono = True
        run.font.name = "Consolas"
    if not is_mono:
        run.font.name = "Times New Roman"
    run.font.size = Pt(size_pt - 0.5 if is_mono else size_pt)
    if bold is not None:
        run.bold = bold
    if color is not None:
        run.font.color.rgb = color


def _strip_ind_markers_in_para(para) -> int:
    lvl = 0
    for run in para.runs:
        m = re.match(r"^INDMARKER(\d+)\s*", run.text)
        if m:
            lvl = int(m.group(1))
            run.text = run.text[len(m.group(0)):]
            break
    if lvl == 0 and para.text.startswith("INDMARKER"):
        m = re.match(r"^INDMARKER(\d+)\s*", para.text)
        if m:
            lvl = int(m.group(1))
            rem = len(m.group(0))
            for run in para.runs:
                if rem <= 0:
                    break
                take = min(rem, len(run.text))
                run.text = run.text[take:]
                rem -= take
    return lvl


def postprocess_docx(docx_path: Path) -> None:
    doc = docx.Document(str(docx_path))

    # Page setup: US Letter, 1 inch margins (6.5 in printable width)
    for sec in doc.sections:
        sec.page_width = Inches(8.5)
        sec.page_height = Inches(11.0)
        sec.top_margin = Inches(1.0)
        sec.bottom_margin = Inches(1.0)
        sec.left_margin = Inches(1.0)
        sec.right_margin = Inches(1.0)
        _add_footer_page_number(sec)

    # Normal style baseline
    if "Normal" in doc.styles:
        st = doc.styles["Normal"]
        st.font.name = "Times New Roman"
        st.font.size = Pt(10.5)
        st.font.color.rgb = TEXT_RGB

    if "Verbatim Char" in doc.styles:
        vc = doc.styles["Verbatim Char"]
        vc.font.name = "Consolas"
        vc.font.size = Pt(9.5)

    # Paragraph styling
    in_references = False
    for i, p in enumerate(doc.paragraphs):
        sname = p.style.name if p.style else ""
        txt = p.text.strip()

        # Strip accidental section number on References heading
        if "Heading" in sname and re.match(r"^(?:\d+\s+)?References$", txt):
            in_references = True
            for r in p.runs:
                r.text = ""
            if p.runs:
                p.runs[0].text = "References"
            else:
                p.add_run("References")
            txt = "References"

        if sname == "Title":
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(6)
            for r in p.runs:
                _apply_font_defaults(r, 15.0, bold=True, color=PRIMARY_RGB)
        elif sname == "Author":
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(10)
            for r in p.runs:
                _apply_font_defaults(r, 10.5, bold=False, color=MUTED_RGB)
        elif sname == "Abstract Title":
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(4)
            for r in p.runs:
                _apply_font_defaults(r, 11.0, bold=True, color=PRIMARY_RGB)
        elif sname == "Abstract":
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Inches(0.35)
            p.paragraph_format.right_indent = Inches(0.35)
            p.paragraph_format.line_spacing = 1.12
            p.paragraph_format.space_after = Pt(10)
            for r in p.runs:
                _apply_font_defaults(r, 9.5, color=TEXT_RGB)
        elif sname == "Heading 1":
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            for r in p.runs:
                _apply_font_defaults(r, 13.0, bold=True, color=PRIMARY_RGB)
        elif sname == "Heading 2":
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            for r in p.runs:
                _apply_font_defaults(r, 11.5, bold=True, color=PRIMARY_RGB)
        elif sname in ("Caption", "Image Caption", "Table Caption") or re.match(r"^(Figure|Table)\s+\d+:", txt):
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            if re.match(r"^Table\s+\d+:", txt):
                p.paragraph_format.keep_with_next = True
            for r in p.runs:
                _apply_font_defaults(r, 9.5, color=TEXT_RGB)
        elif "Bibliography" in sname or in_references:
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.left_indent = Inches(0.28)
            p.paragraph_format.first_line_indent = Inches(-0.28)
            p.paragraph_format.line_spacing = 1.12
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(3)
            for r in p.runs:
                _apply_font_defaults(r, 9.5, color=TEXT_RGB)
        else:
            # Check if paragraph contains an embedded figure or display equation image
            has_drawing = bool(p._p.findall(".//" + qn("w:drawing")))
            if has_drawing:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(6)
                p.paragraph_format.space_after = Pt(4)
                next_txt = doc.paragraphs[i + 1].text.strip() if i + 1 < len(doc.paragraphs) else ""
                if re.match(r"^Figure\s+\d+:", next_txt):
                    p.paragraph_format.keep_with_next = True
            else:
                is_list = "List" in sname or bool(p._p.pPr is not None and p._p.pPr.find(qn("w:numPr")) is not None)
                if not is_list:
                    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.line_spacing = 1.15
                p.paragraph_format.space_after = Pt(4)
                for r in p.runs:
                    _apply_font_defaults(r, 10.5, color=TEXT_RGB)

    # Constrain embedded figures/equations only if exceeding printable width (6.4 in)
    max_w = Inches(6.4)
    for shape in doc.inline_shapes:
        if shape.width > max_w:
            ratio = float(max_w) / float(shape.width)
            shape.width = int(max_w)
            shape.height = int(shape.height * ratio)

    # Style all tables (Algorithm 1 box vs. booktabs Results tables)
    for tbl in doc.tables:
        if not tbl.rows or not tbl.columns:
            continue
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        _clear_table_borders(tbl)
        first_cell_txt = tbl.rows[0].cells[0].text.strip() if tbl.rows and tbl.rows[0].cells else ""
        is_alg = first_cell_txt.startswith("Algorithm 1")

        if is_alg:
            col_widths_in = [0.65, 5.85]
            # Merge row 0 (title banner) and remove extra empty paragraph from merged second cell
            if len(tbl.rows[0].cells) == 2:
                tbl.rows[0].cells[0].merge(tbl.rows[0].cells[1])
                banner_cell = tbl.rows[0].cells[0]
                while len(banner_cell.paragraphs) > 1 and not banner_cell.paragraphs[-1].text.strip():
                    banner_cell._tc.remove(banner_cell.paragraphs[-1]._p)
            _set_table_col_widths(tbl, col_widths_in)

            n_rows = len(tbl.rows)
            for r_idx, row in enumerate(tbl.rows):
                _set_row_cant_split(row)
                seen_tc = set()
                for c_idx, cell in enumerate(row.cells):
                    if cell._tc in seen_tc:
                        continue
                    seen_tc.add(cell._tc)
                    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                    _set_cell_margins(cell, top=35, bottom=35, left=70, right=70)
                    top_b = ("single", 10, PRIMARY_HEX) if r_idx == 0 else None
                    bot_b = (
                        ("single", 6, PRIMARY_HEX)
                        if r_idx in (0, 2)
                        else (("single", 10, PRIMARY_HEX) if r_idx == n_rows - 1 else None)
                    )
                    left_b = ("single", 10, PRIMARY_HEX) if c_idx == 0 else None
                    right_b = ("single", 10, PRIMARY_HEX) if c_idx == len(row.cells) - 1 else None
                    if r_idx == 0:
                        left_b = ("single", 10, PRIMARY_HEX)
                        right_b = ("single", 10, PRIMARY_HEX)
                        _set_cell_shading(cell, SOFTBG_HEX)
                    _set_cell_borders(cell, top=top_b, bottom=bot_b, left=left_b, right=right_b)

                    for p in cell.paragraphs:
                        ind_lvl = _strip_ind_markers_in_para(p)
                        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                        p.paragraph_format.space_before = Pt(0)
                        p.paragraph_format.space_after = Pt(1)
                        p.paragraph_format.line_spacing = 1.08
                        if r_idx < n_rows - 1:
                            p.paragraph_format.keep_with_next = True
                        if ind_lvl > 0:
                            p.paragraph_format.left_indent = Inches(0.18 * ind_lvl)
                        if r_idx >= 3 and c_idx == 0:
                            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                        for r in p.runs:
                            _apply_font_defaults(
                                r,
                                9.5 if r_idx == 0 else 8.7,
                                bold=(True if r_idx == 0 else None),
                                color=(PRIMARY_RGB if r_idx == 0 else TEXT_RGB),
                            )
        else:
            # Booktabs scientific table
            n_rows = len(tbl.rows)
            n_cols = len(tbl.columns)
            # Allocate exact widths summing to 6.50 in across Table 1..4
            if n_cols == 9:
                col_widths_in = [1.16, 0.42, 0.42, 0.56, 1.54, 0.56, 0.48, 0.80, 0.56]
            elif n_cols == 7 and "Policy Model" in tbl.rows[0].cells[0].text:
                col_widths_in = [2.15, 0.58, 0.68, 0.60, 1.24, 0.50, 0.75]
            elif n_cols == 7:
                col_widths_in = [1.94, 0.56, 1.44, 0.56, 0.58, 0.64, 0.78]
            elif n_cols == 8:
                col_widths_in = [1.30, 0.58, 0.52, 0.80, 0.82, 0.80, 0.96, 0.72]
            else:
                col_widths_in = [6.5 / n_cols] * n_cols
            _set_table_col_widths(tbl, col_widths_in)

            for r_idx, row in enumerate(tbl.rows):
                _set_row_cant_split(row)
                if r_idx == 0:
                    _set_row_header(row)
                for c_idx, cell in enumerate(row.cells):
                    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                    _set_cell_margins(cell, top=45, bottom=45, left=45, right=45)
                    top_b = ("single", 12, PRIMARY_HEX) if r_idx == 0 else None
                    bot_b = (
                        ("single", 6, PRIMARY_HEX)
                        if r_idx == 0
                        else (("single", 12, PRIMARY_HEX) if r_idx == n_rows - 1 else None)
                    )
                    _set_cell_borders(cell, top=top_b, bottom=bot_b, left=None, right=None)
                    if r_idx == 0:
                        _set_cell_shading(cell, SOFTBG_HEX)
                    for p in cell.paragraphs:
                        ind_lvl = _strip_ind_markers_in_para(p)
                        p.paragraph_format.space_before = Pt(0)
                        p.paragraph_format.space_after = Pt(1)
                        p.paragraph_format.line_spacing = 1.05
                        if r_idx < n_rows - 1:
                            p.paragraph_format.keep_with_next = True
                        if ind_lvl > 0:
                            p.paragraph_format.left_indent = Inches(0.14 * ind_lvl)
                        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
                        for r in p.runs:
                            _apply_font_defaults(
                                r,
                                8.5,
                                bold=(True if r_idx == 0 else None),
                                color=(PRIMARY_RGB if r_idx == 0 else TEXT_RGB),
                            )

    doc.save(str(docx_path))


def main() -> int:
    ap = argparse.ArgumentParser(description="Build publication-ready Word (.docx) draft from LaTeX paper.")
    ap.add_argument("--tex", default="paper/omcps_final_paper.tex")
    ap.add_argument("--bib", default="paper/references.bib")
    ap.add_argument("--out", default="paper/omcps_final_paper.docx")
    args = ap.parse_args()

    tex_path = Path(args.tex).resolve()
    bib_path = Path(args.bib).resolve()
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for tool in ("pdflatex", "pdftoppm", "pandoc"):
        if not shutil.which(tool):
            raise RuntimeError(f"Required tool missing on PATH: {tool}")

    raw_tex = tex_path.read_text(encoding="utf-8")

    with tempfile.TemporaryDirectory() as tmp:
        wdir = Path(tmp)
        clean_tex = build_clean_tex(raw_tex, wdir)
        csl_path = wdir / "numeric.csl"
        csl_path.write_text(NUMERIC_CSL, encoding="utf-8")

        raw_docx = wdir / "raw.docx"
        cmd = [
            "pandoc",
            str(clean_tex),
            "--from=latex",
            "--to=docx",
            "--citeproc",
            f"--bibliography={bib_path}",
            f"--csl={csl_path}",
            "--number-sections",
            "-o",
            str(raw_docx),
        ]
        res = subprocess.run(cmd, cwd=wdir, capture_output=True, text=True, timeout=60)
        if res.returncode != 0:
            raise RuntimeError(f"pandoc failed:\n{res.stderr}\n{res.stdout}")
        if res.stderr.strip():
            print("[pandoc stderr]", res.stderr.strip())

        postprocess_docx(raw_docx)
        shutil.copyfile(raw_docx, out_path)

    print(f"Generated Word manuscript: {out_path} ({out_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
