"""Shared slide helpers in the P167 deck's style (white, Arial, black text and 1pt black outlines)."""
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from lxml import etree

BLACK, WHITE = RGBColor(0, 0, 0), RGBColor(0xFF, 0xFF, 0xFF)


def new_slide(prs, notes):
    layout = next(l for l in prs.slide_layouts if l.name == "DEFAULT")
    slide = prs.slides.add_slide(layout)
    for ph in list(slide.placeholders):
        ph._element.getparent().remove(ph._element)
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = WHITE
    slide.notes_slide.notes_text_frame.text = notes
    return slide


def text(slide, x, y, w, h, paras, size=15, anchor=MSO_ANCHOR.TOP, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        if i:
            para.space_before = Pt(6)
        runs = p if isinstance(p, list) else [p if isinstance(p, tuple) else (p, False)]
        for t, bold in runs:
            r = para.add_run()
            r.text, r.font.name, r.font.size, r.font.bold = t, "Arial", Pt(size), bold
            r.font.color.rgb = BLACK
    return tb


def box(slide, x, y, w, h):
    shp = slide.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.background()
    shp.line.color.rgb = BLACK
    shp.line.width = Pt(1)
    shp.shadow.inherit = False


def arrow(slide, x, y):
    shp = slide.shapes.add_shape(33, Inches(x), Inches(y), Inches(0.35), Inches(0.3))
    shp.fill.solid()
    shp.fill.fore_color.rgb = BLACK
    shp.line.fill.background()
    shp.shadow.inherit = False


def title(slide, t, sub=None):
    text(slide, 0.5, 0.35, 9.0, 0.6, [(t, True)], size=28, anchor=MSO_ANCHOR.MIDDLE)
    if sub:
        text(slide, 0.5, 1.05, 9.0, 0.4, [sub], size=15)


def card(slide, x, y, w, h, heading, body, size=13):
    box(slide, x, y, w, h)
    text(slide, x + 0.2, y + 0.13, w - 0.4, 0.35, [(heading, True)], size=size + 2)
    text(slide, x + 0.2, y + 0.55, w - 0.4, h - 0.65, body if isinstance(body, list) else [body], size=size)


def table(slide, rows, col_w, x, y, row_h=0.4, size=13, bold_col=None):
    tbl = slide.shapes.add_table(len(rows), len(col_w), Inches(x), Inches(y),
                                 Inches(sum(col_w)), Inches(row_h * len(rows))).table
    tbl.first_row = tbl.horz_banding = False
    for j, w in enumerate(col_w):
        tbl.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.fill.background()
            cell.margin_left = cell.margin_right = Inches(0.06 if size < 12 else 0.1)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.text_frame.text = ""
            cell.text_frame.word_wrap = True
            r = cell.text_frame.paragraphs[0].add_run()
            r.text, r.font.name, r.font.size = val, "Arial", Pt(size)
            r.font.bold = i == 0 or j == 0 or j == bold_col
            r.font.color.rgb = BLACK
            tcPr = cell._tc.get_or_add_tcPr()
            for side in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
                ln = etree.SubElement(tcPr, qn(side), w="12700", cap="flat", cmpd="sng")
                etree.SubElement(etree.SubElement(ln, qn("a:solidFill")), qn("a:srgbClr"), val="000000")
            for nf in tcPr.findall(qn("a:noFill")):
                tcPr.remove(nf)
                tcPr.append(nf)


def replace_in_notes(prs, pairs):
    """Replaces text run-by-run in every slide's speaker notes (keeps formatting)."""
    n = 0
    for slide in prs.slides:
        if not slide.has_notes_slide:
            continue
        for p in slide.notes_slide.notes_text_frame.paragraphs:
            for r in p.runs:
                for a, b in pairs:
                    if a in r.text and b not in r.text:
                        r.text, n = r.text.replace(a, b), n + 1
    return n
