"""Build the Justice Chain project report from the supplied Word template.

The generator preserves the template's front matter, section breaks, styles and
trailing report-formatting pages, replaces the chapter skeleton with the real
chapters, and builds a page-numbered table of contents using a two-pass Word
to PDF page-mapping flow.

Usage:
    python report/build_report.py
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import (
    WD_ALIGN_PARAGRAPH,
    WD_LINE_SPACING,
    WD_TAB_ALIGNMENT,
    WD_TAB_LEADER,
)
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "report"
TEMPLATE = Path(r"D:\Downloads\PROJECT_REPORT_AIML_FORMAT__.docx")
OUT_DOCX = REPORT_DIR / "Justice_Chain_AIML_Project_Report.docx"
OUT_PDF = REPORT_DIR / "Justice_Chain_AIML_Project_Report.pdf"
TEMP_DIR = Path(r"C:\Users\srswa\AppData\Local\Temp\opencode")

sys.path.insert(0, str(REPORT_DIR))
import chapters_a  # noqa: E402
import chapters_b  # noqa: E402


# ---------------------------------------------------------------------------
# Low-level Word helpers
# ---------------------------------------------------------------------------

def set_run_font(
    run,
    name: str = "Times New Roman",
    size: float = 12,
    bold: bool | None = None,
    italic: bool | None = None,
    color: str | None = None,
) -> None:
    run.font.name = name
    run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if color is not None:
        run.font.color.rgb = RGBColor.from_string(color)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), name)


def clear_runs(paragraph) -> None:
    for run in list(paragraph.runs):
        run._element.getparent().remove(run._element)


def rewrite_paragraph(
    paragraph,
    text: str,
    bold: bool | None = None,
    size: float | None = None,
    font: str = "Times New Roman",
    alignment=None,
) -> None:
    clear_runs(paragraph)
    run = paragraph.add_run(text)
    set_run_font(
        run,
        name=font,
        size=size if size is not None else 12,
        bold=bold,
    )
    if alignment is not None:
        paragraph.alignment = alignment


def set_cell_text(cell, text: str, bold: bool = False, size: float = 9.5) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.line_spacing = 1.0
    run = paragraph.add_run(str(text))
    set_run_font(run, size=size, bold=bold)


def shade_cell(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_table_borders(table, color: str = "A6A6A6", size: str = "4") -> None:
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), size)
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), color)
        borders.append(element)
    tbl_pr.append(borders)


def set_table_borders_none(table) -> None:
    tbl_pr = table._tbl.tblPr
    for existing in tbl_pr.findall(qn("w:tblBorders")):
        tbl_pr.remove(existing)
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:val"), "nil")
        element.set(qn("w:sz"), "0")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), "auto")
        borders.append(element)
    tbl_pr.append(borders)


def set_table_cell_margins(table) -> None:
    tbl_pr = table._tbl.tblPr
    margins = OxmlElement("w:tblCellMar")
    for side, width in (("top", "30"), ("left", "70"), ("bottom", "30"), ("right", "70")):
        element = OxmlElement(f"w:{side}")
        element.set(qn("w:w"), width)
        element.set(qn("w:type"), "dxa")
        margins.append(element)
    tbl_pr.append(margins)


def set_repeat_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    tr_pr.append(header)


def set_row_no_split(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    cant_split.set(qn("w:val"), "true")
    tr_pr.append(cant_split)


def add_page_field(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    run = paragraph.add_run()
    set_run_font(run, size=10)
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = " PAGE "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instruction)
    run._r.append(separate)
    run._r.append(text)
    run._r.append(end)


def set_page_number_start(section, start: int = 1) -> None:
    sect_pr = section._sectPr
    pg_num = sect_pr.find(qn("w:pgNumType"))
    if pg_num is None:
        pg_num = OxmlElement("w:pgNumType")
        sect_pr.append(pg_num)
    pg_num.set(qn("w:start"), str(start))


# ---------------------------------------------------------------------------
# Report builder
# ---------------------------------------------------------------------------

class ReportBuilder:
    def __init__(self) -> None:
        self.doc = Document(str(TEMPLATE))
        self.anchor = None
        self.chapter_no = 0
        self.figure_count = 0
        self.table_count = 0
        self.code_count = 0
        self.toc_entries: list[dict] = []
        self._setup_document()

    def _setup_document(self) -> None:
        styles = self.doc.styles
        normal = styles["Normal"]
        normal.font.name = "Times New Roman"
        normal.font.size = Pt(12)
        rpr = normal.element.get_or_add_rPr()
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts")
            rpr.append(rfonts)
        for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rfonts.set(qn(attr), "Times New Roman")

    # -- document positioning -------------------------------------------------
    def _new_paragraph(self, style: str = "Body Text"):
        paragraph = self.doc.add_paragraph()
        try:
            style_object = next(
                item for item in self.doc.styles if item.name == style
            )
            paragraph.style = style_object
        except StopIteration:
            pass
        self.anchor.addprevious(paragraph._p)
        return paragraph

    # -- content blocks -------------------------------------------------------
    def chapter(self, number: int, title: str) -> None:
        self.chapter_no = number
        self.figure_count = 0
        self.table_count = 0
        self.code_count = 0
        heading = f"{number}: {title.upper()}"
        paragraph = self._new_paragraph("Heading 3")
        paragraph.paragraph_format.page_break_before = number not in (1, 7)
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.space_after = Pt(14)
        paragraph.paragraph_format.keep_with_next = True
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        run = paragraph.add_run(heading)
        set_run_font(run, size=14, bold=True)
        self.toc_entries.append(
            {
                "level": 1,
                "display": f"{number}. {title.title()}",
                "search": heading,
                "paragraph": paragraph,
            }
        )

    def section(self, number: str, title: str) -> None:
        text = f"{number} {title}"
        paragraph = self._new_paragraph("Body Text")
        paragraph.paragraph_format.space_before = Pt(11)
        paragraph.paragraph_format.space_after = Pt(4)
        paragraph.paragraph_format.keep_with_next = True
        paragraph.paragraph_format.first_line_indent = Inches(0)
        paragraph.paragraph_format.line_spacing = 1.15
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        run = paragraph.add_run(text)
        set_run_font(run, size=12, bold=True)
        self.toc_entries.append(
            {
                "level": 2,
                "display": text,
                "search": text,
                "paragraph": paragraph,
            }
        )

    def p(self, text: str) -> None:
        paragraph = self._new_paragraph("Body Text")
        paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        paragraph.paragraph_format.first_line_indent = Inches(0.25)
        paragraph.paragraph_format.line_spacing = 1.5
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.space_after = Pt(6)
        run = paragraph.add_run(text)
        set_run_font(run, size=12)

    def bullet(self, text: str) -> None:
        paragraph = self._new_paragraph("Body Text")
        paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        paragraph.paragraph_format.left_indent = Inches(0.42)
        paragraph.paragraph_format.first_line_indent = Inches(-0.22)
        paragraph.paragraph_format.line_spacing = 1.35
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.space_after = Pt(3)
        paragraph.paragraph_format.tab_stops.add_tab_stop(Inches(0.42))
        run = paragraph.add_run("\u2022\t" + text)
        set_run_font(run, size=12)

    def numbered(self, index: int, text: str) -> None:
        paragraph = self._new_paragraph("Body Text")
        paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        paragraph.paragraph_format.left_indent = Inches(0.45)
        paragraph.paragraph_format.first_line_indent = Inches(-0.25)
        paragraph.paragraph_format.line_spacing = 1.35
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.space_after = Pt(3)
        paragraph.paragraph_format.tab_stops.add_tab_stop(Inches(0.45))
        run = paragraph.add_run(f"{index}.\t" + text)
        set_run_font(run, size=12)

    def reference(self, index: int, text: str) -> None:
        paragraph = self._new_paragraph("Body Text")
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.left_indent = Inches(0.45)
        paragraph.paragraph_format.first_line_indent = Inches(-0.45)
        paragraph.paragraph_format.line_spacing = 1.15
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.space_after = Pt(4)
        paragraph.paragraph_format.tab_stops.add_tab_stop(Inches(0.45))
        run = paragraph.add_run(f"[{index}]\t" + text)
        set_run_font(run, size=10.5)

    def figure(self, path: Path, caption: str, width: float = 6.0) -> None:
        self.figure_count += 1
        path = Path(path)
        image_width, image_height = Image.open(path).size
        max_height = 7.15
        if width * image_height / image_width > max_height:
            width = max_height * image_width / image_height
        paragraph = self._new_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_before = Pt(6)
        paragraph.paragraph_format.space_after = Pt(2)
        paragraph.paragraph_format.keep_with_next = True
        run = paragraph.add_run()
        run.add_picture(str(path), width=Inches(width))

        caption_paragraph = self._new_paragraph()
        caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption_paragraph.paragraph_format.space_before = Pt(2)
        caption_paragraph.paragraph_format.space_after = Pt(10)
        caption_paragraph.paragraph_format.keep_together = True
        caption_run = caption_paragraph.add_run(
            f"Figure {self.chapter_no}.{self.figure_count}: {caption}"
        )
        set_run_font(caption_run, size=10)

    def table(
        self,
        caption: str,
        headers: list[str],
        rows: list[list[str]],
        widths: list[float],
        font_size: float = 9,
    ) -> None:
        self.table_count += 1
        caption_paragraph = self._new_paragraph()
        caption_paragraph.paragraph_format.space_before = Pt(8)
        caption_paragraph.paragraph_format.space_after = Pt(4)
        caption_paragraph.paragraph_format.keep_with_next = True
        caption_run = caption_paragraph.add_run(
            f"Table {self.chapter_no}.{self.table_count}: {caption}"
        )
        set_run_font(caption_run, size=9.5, bold=True)

        table = self.doc.add_table(rows=len(rows) + 1, cols=len(headers))
        self.anchor.addprevious(table._tbl)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        set_table_borders(table)
        set_table_cell_margins(table)
        set_repeat_header(table.rows[0])

        for column_index, width in enumerate(widths):
            table.columns[column_index].width = Inches(width)
            for row in table.rows:
                row.cells[column_index].width = Inches(width)

        for column_index, header in enumerate(headers):
            cell = table.rows[0].cells[column_index]
            set_cell_text(cell, header, bold=True, size=font_size)
            shade_cell(cell, "DCE6F1")
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_row_no_split(table.rows[0])

        for row_index, row_values in enumerate(rows, start=1):
            row = table.rows[row_index]
            set_row_no_split(row)
            for column_index, value in enumerate(row_values):
                cell = row.cells[column_index]
                set_cell_text(cell, value, size=font_size)
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                if row_index % 2 == 0:
                    shade_cell(cell, "F5F7FA")

        spacer = self._new_paragraph()
        spacer.paragraph_format.space_before = Pt(0)
        spacer.paragraph_format.space_after = Pt(4)
        spacer.paragraph_format.line_spacing = 1.0

    def code(self, caption: str, code: str) -> None:
        self.code_count += 1
        caption_paragraph = self._new_paragraph()
        caption_paragraph.paragraph_format.space_before = Pt(8)
        caption_paragraph.paragraph_format.space_after = Pt(3)
        caption_paragraph.paragraph_format.keep_with_next = True
        caption_run = caption_paragraph.add_run(
            f"Code {self.chapter_no}.{self.code_count}: {caption}"
        )
        set_run_font(caption_run, size=9.5, bold=True)

        paragraph = self._new_paragraph("Body Text")
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.left_indent = Inches(0.05)
        paragraph.paragraph_format.right_indent = Inches(0.05)
        paragraph.paragraph_format.first_line_indent = Inches(0)
        paragraph.paragraph_format.line_spacing = 1.0
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.space_after = Pt(10)
        paragraph.paragraph_format.keep_together = True
        p_pr = paragraph._p.get_or_add_pPr()
        shading = OxmlElement("w:shd")
        shading.set(qn("w:val"), "clear")
        shading.set(qn("w:color"), "auto")
        shading.set(qn("w:fill"), "F2F2F2")
        p_pr.append(shading)
        borders = OxmlElement("w:pBdr")
        for edge in ("top", "left", "bottom", "right"):
            border = OxmlElement(f"w:{edge}")
            border.set(qn("w:val"), "single")
            border.set(qn("w:sz"), "4")
            border.set(qn("w:space"), "4")
            border.set(qn("w:color"), "BFBFBF")
            borders.append(border)
        p_pr.append(borders)
        run = paragraph.add_run(code)
        set_run_font(run, name="Consolas", size=8.5)


# ---------------------------------------------------------------------------
# Front matter
# ---------------------------------------------------------------------------

def find_paragraph(doc, starts_with: str):
    for paragraph in doc.paragraphs:
        if paragraph.text.strip().startswith(starts_with):
            return paragraph
    raise KeyError(f"Paragraph not found: {starts_with!r}")


def front_matter(builder: ReportBuilder) -> None:
    doc = builder.doc
    guide = "Dr. Durgesh Srivastava"
    guide_full = "Professor, Department of CSE, CUIET, Chitkara University, Punjab"
    students = [
        ("Nakul", "2410990467"),
        ("Manav", "2410990435"),
        ("Manthan", "2410990447"),
    ]

    # Cover -----------------------------------------------------------------
    title = find_paragraph(doc, "NAME OF THE PROJECT")
    rewrite_paragraph(title, "JUSTICE CHAIN", bold=True, size=20)

    cover_guide = find_paragraph(doc, "Under the Guidance of")
    cover_guide_name = find_paragraph(doc, "Name of the Project Guide")
    cover_students = find_paragraph(doc, "Designation of the Project Guide")

    cover_rows = [
        ("Under the Guidance of", "Submitted By"),
        (guide, f"{students[0][0]}  ({students[0][1]})"),
        ("Professor, Department of CSE", f"{students[1][0]}  ({students[1][1]})"),
        ("CUIET, Chitkara University, Punjab", f"{students[2][0]}  ({students[2][1]})"),
    ]
    cover_table = doc.add_table(rows=len(cover_rows), cols=2)
    cover_guide._p.addprevious(cover_table._tbl)
    cover_table.autofit = False
    cover_table.alignment = WD_TABLE_ALIGNMENT.LEFT
    set_table_borders_none(cover_table)
    set_table_cell_margins(cover_table)
    for column_index, width in enumerate((3.75, 2.85)):
        cover_table.columns[column_index].width = Inches(width)
        for row in cover_table.rows:
            row.cells[column_index].width = Inches(width)
    for row_index, (left, right) in enumerate(cover_rows):
        left_cell, right_cell = cover_table.rows[row_index].cells
        set_cell_text(left_cell, left, bold=True, size=12)
        set_cell_text(right_cell, right, bold=True, size=12)
        for cell in (left_cell, right_cell):
            cell.paragraphs[0].paragraph_format.space_after = Pt(8 if row_index == 0 else 2)
    for paragraph in (cover_guide, cover_guide_name, cover_students):
        paragraph._p.getparent().remove(paragraph._p)

    # Certificate -----------------------------------------------------------
    certificate = find_paragraph(doc, "This is to be certified")
    certificate.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    certificate.paragraph_format.line_spacing = 1.15
    rewrite_paragraph(
        certificate,
        "This is to be certified that the project entitled \u201cJustice Chain\u201d has been "
        "submitted for the Bachelor of Computer Science Engineering at Chitkara University, "
        "Punjab during the academic semester June-December 2026 is a bonafide piece of project "
        "work carried out by \u201cNakul (2410990467), Manav (2410990435) and Manthan "
        "(2410990447)\u201d towards the partial fulfillment for the award of the course AIML "
        "(24CSE0316) under the guidance of \u201cDr. Durgesh Srivastava\u201d and supervision.",
        size=12,
    )

    signature = find_paragraph(doc, "Sign. of Project Guide")
    signature.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    signature.paragraph_format.left_indent = Inches(0)
    signature.paragraph_format.right_indent = Inches(0)
    signature.paragraph_format.line_spacing = 1.15
    rewrite_paragraph(
        signature,
        f"Sign. of Project Guide:\n{guide}\n{guide_full}",
        size=11,
    )

    # Declaration -----------------------------------------------------------
    declaration = find_paragraph(doc, "We, NAME AND Roll")
    declaration.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    declaration.paragraph_format.line_spacing = 1.15
    rewrite_paragraph(
        declaration,
        "We, Nakul (2410990467), Manav (2410990435) and Manthan (2410990447), B.E.-2024 of the "
        "Chitkara University, Punjab hereby declare that the AIML Project Report entitled "
        "\u201cJustice Chain\u201d is an original work and data provided in the study is authentic "
        "to the best of our knowledge. This report has not been submitted to any other institution "
        "or university for the award of any degree or diploma.",
        size=12,
    )

    # Declaration signature table ------------------------------------------
    table = doc.tables[1]
    for row_index in (4, 3):
        row = table.rows[row_index]
        table._tbl.remove(row._tr)
    for column_index, (name, roll) in enumerate(students):
        set_cell_text(
            table.rows[0].cells[column_index], f"Sign. of Student {column_index + 1}", bold=True
        )
        set_cell_text(table.rows[1].cells[column_index], name, bold=True)
        set_cell_text(table.rows[2].cells[column_index], f"Roll No. {roll}")

    place_date = find_paragraph(doc, "Place:")
    place_date.paragraph_format.right_indent = Inches(0)
    place_date.paragraph_format.line_spacing = 1.15
    rewrite_paragraph(place_date, "Place: Rajpura, Punjab\nDate: December 2026", size=12)

    # Acknowledgement -------------------------------------------------------
    thanks = find_paragraph(doc, "We are thankful to")
    rewrite_paragraph(
        thanks,
        f"We are thankful to \u201c{guide}\u201d for his support, cooperation, and motivation "
        "provided to us during the training for constant inspiration, presence and blessings.",
        size=12,
    )
    external = find_paragraph(doc, "We also extend")
    rewrite_paragraph(
        external,
        f"We also extend our sincere appreciation to \u201c{guide}, {guide_full}\u201d who "
        "provided his valuable suggestions and precious time in accomplishing our AIML project "
        "report.",
        size=12,
    )

    ack_table = doc.tables[2]
    for column_index, (name, roll) in enumerate(students):
        set_cell_text(ack_table.rows[0].cells[column_index], name, bold=True, size=11)
        set_cell_text(ack_table.rows[1].cells[column_index], f"Roll No. {roll}", bold=True, size=10.5)

    # Remove the fourth student block and the instruction lines ------------
    extra_student = find_paragraph(doc, "Name of the student Roll No")
    extra_student._p.getparent().remove(extra_student._p)

    for paragraph in list(doc.paragraphs):
        if paragraph.text.strip() == "(12 Times New Roman)":
            paragraph._p.getparent().remove(paragraph._p)


# ---------------------------------------------------------------------------
# Chapter replacement and TOC
# ---------------------------------------------------------------------------

def replace_chapters(builder: ReportBuilder) -> None:
    doc = builder.doc
    chapter_start = find_paragraph(doc, "1: INTRODUCTION")
    formatting_anchor = find_paragraph(doc, "REPORT FORMATTING:")

    # Locate the section break that ends the chapter-1-to-6 section.
    section_break = None
    started = False
    for paragraph in doc.paragraphs:
        if paragraph._p is chapter_start._p:
            started = True
            continue
        if started:
            p_pr = paragraph._p.pPr
            if p_pr is not None and p_pr.find(qn("w:sectPr")) is not None:
                section_break = paragraph
                break
    if section_break is None:
        raise RuntimeError("Could not find the chapter section break.")

    # Delete the old chapter skeleton, preserving the section-break paragraph.
    children = list(doc.element.body.iterchildren())
    start_index = children.index(chapter_start._p)
    break_index = children.index(section_break._p)
    anchor_index = children.index(formatting_anchor._p)
    for child in children[start_index:break_index]:
        doc.element.body.remove(child)
    for child in children[break_index + 1:anchor_index]:
        doc.element.body.remove(child)

    # Chapters 1 to 6, before the section break.
    builder.anchor = section_break._p
    chapters_a.chapter_1(builder)
    chapters_a.chapter_2(builder)
    chapters_a.chapter_3(builder)
    chapters_a.chapter_4(builder)
    chapters_b.chapter_5(builder)
    chapters_b.chapter_6(builder)

    # Chapters 7 and 8, before the report-formatting pages.
    builder.anchor = formatting_anchor._p
    chapters_b.chapter_7(builder)
    chapters_b.chapter_8(builder)


def remove_old_toc_and_build(builder: ReportBuilder) -> None:
    doc = builder.doc
    toc_title = find_paragraph(doc, "Table of Contents")
    chapter_start = find_paragraph(doc, "1: INTRODUCTION")

    # The last old TOC entry is followed by an empty paragraph that holds the
    # section break.  Remove the old entries but keep the section-break
    # paragraph so that the TOC section remains separate from the body.
    first_entry = find_paragraph(doc, "Introduction to the project")
    toc_section_break = None
    children = list(doc.element.body.iterchildren())
    start_index = children.index(first_entry._p)
    end_index = children.index(chapter_start._p)
    for child in children[start_index:end_index]:
        p_pr = child.find(qn("w:pPr")) if child.tag.endswith("}p") else None
        if p_pr is not None and p_pr.find(qn("w:sectPr")) is not None:
            toc_section_break = child
            continue
        doc.element.body.remove(child)
    if toc_section_break is None:
        raise RuntimeError("Could not find the TOC section break.")

    builder.anchor = toc_section_break
    # A small label line makes the page numbers explicit.
    label = builder._new_paragraph()
    label.paragraph_format.space_before = Pt(2)
    label.paragraph_format.space_after = Pt(8)
    label.paragraph_format.tab_stops.add_tab_stop(
        Inches(6.25), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS
    )
    label_run = label.add_run("Section\tPage")
    set_run_font(label_run, size=11, bold=True, italic=True)

    for entry in builder.toc_entries:
        paragraph = builder._new_paragraph()
        paragraph.paragraph_format.left_indent = Inches(0.45 if entry["level"] == 2 else 0.0)
        paragraph.paragraph_format.first_line_indent = Inches(0)
        paragraph.paragraph_format.line_spacing = 1.0
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.space_after = Pt(5 if entry["level"] == 1 else 2)
        paragraph.paragraph_format.tab_stops.add_tab_stop(
            Inches(6.25), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS
        )
        text_run = paragraph.add_run(entry["display"] + "\t")
        set_run_font(text_run, size=12, bold=entry["level"] == 1)
        page_run = paragraph.add_run("0")
        set_run_font(page_run, size=12, bold=entry["level"] == 1)
        entry["page_run"] = page_run


# ---------------------------------------------------------------------------
# Sections, footers and page numbering
# ---------------------------------------------------------------------------

def configure_sections(builder: ReportBuilder) -> None:
    doc = builder.doc
    if len(doc.sections) < 9:
        raise RuntimeError(f"Expected 9 sections, found {len(doc.sections)}")

    # Front matter and TOC: no page numbers, no inherited footer.
    for index in range(0, 7):
        section = doc.sections[index]
        section.footer.is_linked_to_previous = False
        for paragraph in section.footer.paragraphs:
            paragraph.clear()

    # Body sections: page numbers at the bottom centre, starting at 1.
    for index in (7, 8):
        section = doc.sections[index]
        section.footer.is_linked_to_previous = False
        section.footer_distance = Inches(0.3)
        section.bottom_margin = Inches(0.6)
        footer = section.footer
        paragraph = footer.paragraphs[0]
        paragraph.clear()
        add_page_field(paragraph)
    set_page_number_start(doc.sections[7], 1)

    # Keep the TOC section unnumbered but with enough room for its content.
    doc.sections[6].footer.is_linked_to_previous = False
    for paragraph in doc.sections[6].footer.paragraphs:
        paragraph.clear()


# ---------------------------------------------------------------------------
# PDF export and page mapping
# ---------------------------------------------------------------------------

def export_pdf(docx_path: Path, pdf_path: Path) -> None:
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    script_path = TEMP_DIR / "justice_chain_export.ps1"
    script = f"""$ErrorActionPreference = 'Stop'
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
$document = $word.Documents.Open("{docx_path}", $false, $true)
$document.SaveAs2("{pdf_path}", 17)
$document.Close($false)
$word.Quit()
"""
    script_path.write_text(script, encoding="utf-8-sig")
    subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script_path),
        ],
        check=True,
        timeout=600,
        capture_output=True,
        text=True,
    )
    if not pdf_path.exists():
        raise RuntimeError("Word did not produce the PDF.")


def normalise(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def map_toc_pages(pdf_path: Path, entries: list[dict]) -> tuple[list[int], int, int]:
    import pymupdf

    document = pymupdf.open(str(pdf_path))
    body_start = None
    for page_index in range(document.page_count):
        page = document[page_index]
        for block in page.get_text("dict").get("blocks", []):
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    if span.get("size", 0) >= 13 and normalise(
                        "1: INTRODUCTION"
                    ) in normalise(span.get("text", "")):
                        body_start = page_index
                        break
                if body_start is not None:
                    break
            if body_start is not None:
                break
        if body_start is not None:
            break
    if body_start is None:
        raise RuntimeError("Could not locate the first body page in the PDF.")

    page_texts = [normalise(document[i].get_text("text")) for i in range(document.page_count)]
    numbers: list[int] = []
    cursor = body_start
    for entry in entries:
        target = normalise(entry["search"])
        found = None
        for page_index in range(cursor, document.page_count):
            if target in page_texts[page_index]:
                found = page_index
                break
        if found is None:
            found = cursor
            print(f"WARNING: could not map {entry['search']!r}; using page {cursor + 1}")
        numbers.append(found - body_start + 1)
        cursor = found
    return numbers, body_start, document.page_count


def update_toc_numbers(entries: list[dict], numbers: list[int]) -> None:
    for entry, number in zip(entries, numbers):
        entry["page_run"].text = str(number)


def validate_output(pdf_path: Path, entries: list[dict], numbers: list[int], body_start: int) -> dict:
    import pymupdf

    document = pymupdf.open(str(pdf_path))
    page_texts = [normalise(document[i].get_text("text")) for i in range(document.page_count)]
    mismatches = []
    for entry, number in zip(entries, numbers):
        target = normalise(entry["search"])
        candidates = [i for i in range(body_start, document.page_count) if target in page_texts[i]]
        relative = [i - body_start + 1 for i in candidates]
        if number not in relative:
            mismatches.append(
                {
                    "heading": entry["search"],
                    "expected_body_page": number,
                    "body_pages_found": relative,
                }
            )
    all_text = "".join(page_texts)
    return {
        "pages": document.page_count,
        "mismatches": mismatches,
        "has_old_brand": "fraudshield" in all_text,
        "has_placeholder_title": "nameoftheproject" in all_text,
        "has_placeholder_guide": "projectguidename" in all_text,
        "has_instruction_line": "12timesnewroman" in all_text,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    if not TEMPLATE.exists():
        raise FileNotFoundError(TEMPLATE)

    builder = ReportBuilder()
    front_matter(builder)
    replace_chapters(builder)
    remove_old_toc_and_build(builder)
    configure_sections(builder)

    builder.doc.save(str(OUT_DOCX))
    print(f"Saved draft: {OUT_DOCX}")

    export_pdf(OUT_DOCX, OUT_PDF)
    numbers, body_start, total_pages = map_toc_pages(OUT_PDF, builder.toc_entries)
    update_toc_numbers(builder.toc_entries, numbers)
    builder.doc.save(str(OUT_DOCX))
    export_pdf(OUT_DOCX, OUT_PDF)

    # One verification pass: if pagination moved, update and export again.
    for _ in range(2):
        new_numbers, _, _ = map_toc_pages(OUT_PDF, builder.toc_entries)
        if new_numbers == numbers:
            break
        numbers = new_numbers
        update_toc_numbers(builder.toc_entries, numbers)
        builder.doc.save(str(OUT_DOCX))
        export_pdf(OUT_DOCX, OUT_PDF)

    report = validate_output(OUT_PDF, builder.toc_entries, numbers, body_start)
    report.update(
        {
            "body_start_pdf_page": body_start + 1,
            "sections": len(builder.doc.sections),
            "tables": len(builder.doc.tables),
            "inline_shapes": len(builder.doc.inline_shapes),
            "toc_entries": [
                {
                    "level": entry["level"],
                    "heading": entry["display"],
                    "page": number,
                }
                for entry, number in zip(builder.toc_entries, numbers)
            ],
        }
    )
    summary_path = REPORT_DIR / "build_summary.json"
    summary_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Final docx: {OUT_DOCX}")
    print(f"Final pdf:  {OUT_PDF}")
    print(f"Pages: {report['pages']} | Sections: {report['sections']} | Tables: {report['tables']}")
    print(f"Body starts on PDF page {body_start + 1}")
    print("TOC:")
    for entry, number in zip(builder.toc_entries, numbers):
        print(f"  {'  ' if entry['level'] == 2 else ''}{entry['display']} .... {number}")
    if report["mismatches"]:
        print("WARNING: TOC mismatches:", report["mismatches"])
    if report["has_old_brand"]:
        print("WARNING: old brand text found in the PDF.")
    if report["has_placeholder_title"] or report["has_placeholder_guide"] or report["has_instruction_line"]:
        print("WARNING: template placeholder text remains.")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
