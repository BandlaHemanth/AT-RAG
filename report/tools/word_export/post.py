"""Format pandoc's raw.docx into the final thesis document.

python3 post.py raw.docx out.docx [pages.json]
pages.json (optional) maps bookmark -> displayed page number, used to fill the contents and lists.
"""
import copy
import json
import re
import sys

import docx
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Mm, Inches, Cm, RGBColor

SRC, OUT = sys.argv[1], sys.argv[2]
PAGES = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else {}
FONT = 'Times New Roman'
TEXT_W_TW = int(147 / 25.4 * 1440)            # text width 147 mm in twips

T = dict(title='TAE-R: Adaptive Multi-Topic Adequacy Evaluation for Topic-Filtered Retrieval-Augmented Generation',
         name='Hemanth Bandla', regno='2025KPAD1010',
         programme='Master of Technology in Computer Science and Engineering (Specialization in AI and Data Science)',
         dept='Department of Computer Science and Engineering', inst='Indian Institute of Information Technology Kota',
         place='Kota, Rajasthan', guide='Dr. Ajay Nehra', coord='Project Coordinator', month='December 2026')

d = docx.Document(SRC)
_STY = {}


def S(name):
    if not _STY or name not in _STY:
        for st in d.styles:
            _STY.setdefault(st.name, st); _STY.setdefault(st.name.lower(), st)
    return _STY.get(name) or _STY[name.lower()]
body = d.element.body
lists = json.load(open('/home/claude/docx_build/lists.json'))


# ------------------------------------------------------------------ helpers
def set_font(rpr_owner, size=None, bold=None, italic=None):
    f = rpr_owner.font
    f.name = FONT
    rpr = rpr_owner.element.get_or_add_rPr() if hasattr(rpr_owner, 'element') else None
    if size is not None:
        f.size = Pt(size)
    if bold is not None:
        f.bold = bold
    if italic is not None:
        f.italic = italic


def fix_fonts(style_el):
    rpr = style_el.find(qn('w:rPr'))
    if rpr is None:
        rpr = OxmlElement('w:rPr'); style_el.append(rpr)
    fonts = rpr.find(qn('w:rFonts'))
    if fonts is None:
        fonts = OxmlElement('w:rFonts'); rpr.insert(0, fonts)
    for a in list(fonts.attrib):
        del fonts.attrib[a]
    for a in ('ascii', 'hAnsi', 'cs', 'eastAsia'):
        fonts.set(qn('w:' + a), FONT)
    col = rpr.find(qn('w:color'))
    if col is not None:
        rpr.remove(col)


def style(name, size=12, bold=False, italic=False, align=None, before=0, after=0, line=1.5, indent=None,
          keep_next=False, hanging=None, left=None):
    s = S(name)
    fix_fonts(s.element)
    s.font.size = Pt(size); s.font.bold = bold; s.font.italic = italic
    s.font.color.rgb = RGBColor(0, 0, 0)
    pf = s.paragraph_format
    pf.space_before = Pt(before); pf.space_after = Pt(after)
    pf.line_spacing = line
    if align is not None:
        pf.alignment = align
    pf.first_line_indent = indent
    if hanging is not None:
        pf.left_indent = hanging; pf.first_line_indent = -hanging
    if left is not None:
        pf.left_indent = left
    pf.keep_with_next = keep_next
    return s


def add_style(name, style_id, base='Normal'):
    if name in [s.name for s in d.styles]:
        return S(name)
    el = OxmlElement('w:style')
    el.set(qn('w:type'), 'paragraph'); el.set(qn('w:styleId'), style_id)
    n = OxmlElement('w:name'); n.set(qn('w:val'), name); el.append(n)
    b = OxmlElement('w:basedOn'); b.set(qn('w:val'), base); el.append(b)
    d.styles.element.append(el)
    return S(name)


def text_of(p_el):
    return ''.join(t.text or '' for t in p_el.iter(qn('w:t')))


def new_p(before_el, text='', size=None, bold=None, italic=None, align=WD_ALIGN_PARAGRAPH.CENTER, space_before=0,
          space_after=0, style_name='Normal', line=1.0):
    p = OxmlElement('w:p')
    before_el.addprevious(p)
    para = docx.text.paragraph.Paragraph(p, d._body)
    para.style = S(style_name)
    para.alignment = align
    pf = para.paragraph_format
    pf.space_before = Pt(space_before); pf.space_after = Pt(space_after); pf.line_spacing = line
    if text:
        add_runs(para, text, size=size, bold=bold, italic=italic)
    return para


def add_runs(para, text, size=12, bold=None, italic=None):
    """text may contain **bold** segments."""
    for i, part in enumerate(re.split(r'\*\*', text)):
        if not part:
            continue
        r = para.add_run(part)
        r.font.name = FONT
        if size is not None:
            r.font.size = Pt(size)
        if i % 2 == 1:
            r.font.bold = True
        elif bold is not None:
            r.font.bold = bold
        if italic is not None:
            r.font.italic = italic
    return para


def page_break_before(para_el):
    ppr = para_el.find(qn('w:pPr'))
    if ppr is None:
        ppr = OxmlElement('w:pPr'); para_el.insert(0, ppr)
    pb = OxmlElement('w:pageBreakBefore')
    # schema order: pStyle, keepNext, keepLines, pageBreakBefore ...
    anchor = None
    for tag in ('w:keepLines', 'w:keepNext', 'w:pStyle'):
        anchor = ppr.find(qn(tag))
        if anchor is not None:
            break
    if anchor is not None:
        anchor.addnext(pb)
    else:
        ppr.insert(0, pb)


bm_id = [9000]


def add_bookmark(p_el, name):
    bm_id[0] += 1
    s = OxmlElement('w:bookmarkStart'); s.set(qn('w:id'), str(bm_id[0])); s.set(qn('w:name'), name)
    e = OxmlElement('w:bookmarkEnd'); e.set(qn('w:id'), str(bm_id[0]))
    ppr = p_el.find(qn('w:pPr'))
    (ppr.addnext(s) if ppr is not None else p_el.insert(0, s))
    p_el.append(e)


def run_el(text=None, fld=None, instr=None, tab=False, bold=False, size=None):
    r = OxmlElement('w:r')
    rpr = OxmlElement('w:rPr')
    if bold:
        rpr.append(OxmlElement('w:b'))
    if size:
        sz = OxmlElement('w:sz'); sz.set(qn('w:val'), str(int(size * 2))); rpr.append(sz)
    if len(rpr):
        r.append(rpr)
    if fld:
        f = OxmlElement('w:fldChar'); f.set(qn('w:fldCharType'), fld); r.append(f)
    elif instr:
        t = OxmlElement('w:instrText'); t.set(qn('xml:space'), 'preserve'); t.text = instr; r.append(t)
    elif tab:
        r.append(OxmlElement('w:tab'))
    else:
        t = OxmlElement('w:t'); t.set(qn('xml:space'), 'preserve'); t.text = text; r.append(t)
    return r


def entry_paragraph(before_el, style_name, parts, bookmark, bold=False):
    """A contents/list line: parts (list of (text, kind)) + dotted tab + PAGEREF to bookmark."""
    para = new_p(before_el, style_name=style_name, align=WD_ALIGN_PARAGRAPH.LEFT)
    p = para._p
    ppr = p.find(qn('w:pPr'))
    tabs = OxmlElement('w:tabs')
    t1 = OxmlElement('w:tab'); t1.set(qn('w:val'), 'right'); t1.set(qn('w:leader'), 'dot'); t1.set(qn('w:pos'), str(TEXT_W_TW))
    tabs.append(t1)
    ppr.append(tabs)
    h = OxmlElement('w:hyperlink'); h.set(qn('w:anchor'), bookmark); h.set(qn('w:history'), '1')
    for text, kind in parts:
        if kind == 'tab':
            h.append(run_el(tab=True))
        elif kind == 'sub':
            r = run_el(text, bold=bold); va = OxmlElement('w:vertAlign'); va.set(qn('w:val'), 'subscript')
            rpr = r.find(qn('w:rPr')) or OxmlElement('w:rPr')
            if r.find(qn('w:rPr')) is None:
                r.insert(0, rpr)
            rpr.append(va); h.append(r)
        elif kind == 'it':
            r = run_el(text, bold=bold); rpr = r.find(qn('w:rPr'))
            if rpr is None:
                rpr = OxmlElement('w:rPr'); r.insert(0, rpr)
            rpr.append(OxmlElement('w:i')); h.append(r)
        else:
            h.append(run_el(text, bold=bold))
    h.append(run_el(tab=True))
    h.append(run_el(fld='begin', bold=bold))
    h.append(run_el(instr=f' PAGEREF {bookmark} \\h ', bold=bold))
    h.append(run_el(fld='separate', bold=bold))
    h.append(run_el(str(PAGES.get(bookmark, '0')), bold=bold))
    h.append(run_el(fld='end', bold=bold))
    p.append(h)
    return para


def simple_parts(text):
    """Turn \\textit{x}/\\textsubscript{n} remnants (already rendered by pandoc in body) into runs for lists."""
    parts = []
    for tok in re.split(r'(\\textit\{[^}]*\}|\\textsubscript\{[^}]*\})', text):
        if not tok:
            continue
        m = re.match(r'\\textit\{([^}]*)\}', tok)
        if m:
            parts.append((m.group(1), 'it')); continue
        m = re.match(r'\\textsubscript\{([^}]*)\}', tok)
        if m:
            parts.append((m.group(1), 'sub')); continue
        tok = tok.replace('\\%', '%').replace('--', '–').replace('~', ' ')
        parts.append((tok, 'txt'))
    return parts


# ------------------------------------------------------------------ styles
docdef = d.styles.element.find(qn('w:docDefaults'))
for rf in docdef.iter(qn('w:rFonts')):
    for a in list(rf.attrib):
        del rf.attrib[a]
    for a in ('ascii', 'hAnsi', 'cs', 'eastAsia'):
        rf.set(qn('w:' + a), FONT)
J, C, L, R = WD_ALIGN_PARAGRAPH.JUSTIFY, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT
style('Normal', 12, line=1.5)
style('Body Text', 12, align=J, after=3, line=1.5, indent=Pt(18))
style('First Paragraph', 12, align=J, after=3, line=1.5, indent=Pt(0))
style('Compact', 12, align=J, after=1, line=1.5)
style('Heading 1', 16, bold=True, align=C, before=0, after=18, line=1.0, keep_next=True)
style('Heading 2', 14, bold=True, align=L, before=12, after=4, line=1.0, keep_next=True)
style('Heading 3', 12, bold=True, align=L, before=8, after=2, line=1.0, keep_next=True)
style('Image Caption', 11, align=C, before=4, after=10, line=1.0)
style('Table Caption', 11, align=C, before=8, after=4, line=1.0, keep_next=True)
style('Captioned Figure', 12, align=C, before=6, after=0, line=1.0, keep_next=True)
fix_fonts(S('Captioned Figure').element)
add_style('Chapter Label', 'ChapterLabel')
style('Chapter Label', 14, bold=True, align=C, before=0, after=6, line=1.0, keep_next=True)
add_style('Table Text', 'TableText')
style('Table Text', 10.5, align=L, before=1, after=1, line=1.0)
add_style('Reference Item', 'ReferenceItem')
style('Reference Item', 11, align=J, before=0, after=3, line=1.0, hanging=Inches(0.42))
add_style('toc 1', 'TOC1')
style('toc 1', 11, bold=True, align=L, before=1, after=0, line=1.0)
add_style('toc 2', 'TOC2')
style('toc 2', 10.5, align=L, before=0, after=0, line=1.0, left=Inches(0.3))
add_style('table of figures', 'TableofFigures')
style('table of figures', 11, align=L, before=0, after=2, line=1.0, hanging=Inches(0.5))
add_style('Front Title', 'FrontTitle')
style('Front Title', 16, bold=True, align=C, before=0, after=14, line=1.0, keep_next=True)
for name in ('Verbatim Char',):
    if name in [s.name for s in d.styles]:
        st = S(name); st.font.name = 'Courier New'; st.font.size = Pt(10)
        rf = st.element.find(qn('w:rPr')).find(qn('w:rFonts'))
        if rf is not None:
            for a in list(rf.attrib):
                del rf.attrib[a]
            for a in ('ascii', 'hAnsi', 'cs', 'eastAsia'):
                rf.set(qn('w:' + a), 'Courier New')
# heading colours set via theme in pandoc's default styles: strip any colour/theme attributes left
for s in d.styles.element.iter(qn('w:style')):
    for c in list(s.iter(qn('w:color'))):
        c.getparent().remove(c)

# ------------------------------------------------------------------ page breaks, chapter labels, references
paras = list(body.iter(qn('w:p')))
for p in paras:
    txt = text_of(p).strip()
    if txt == 'PAGEBREAKHERE':
        nxt = p.getnext()
        while nxt is not None and nxt.tag == qn('w:p') and not text_of(nxt).strip() and nxt.find('.//' + qn('w:drawing')) is None:
            nxt = nxt.getnext()
        if nxt is not None and nxt.tag == qn('w:p'):
            page_break_before(nxt)
            p.getparent().remove(p)
        else:                                   # before a table or the end: keep a real break
            for r in p.findall(qn('w:r')):
                p.remove(r)
            r = OxmlElement('w:r'); br = OxmlElement('w:br'); br.set(qn('w:type'), 'page'); r.append(br); p.append(r)
    elif re.fullmatch(r'CHAPTERLABEL \d+', txt):
        n = txt.split()[1]
        para = docx.text.paragraph.Paragraph(p, d._body)
        for r in list(p.findall(qn('w:r'))):
            p.remove(r)
        para.style = S('Chapter Label')
        para.add_run(f'CHAPTER {n}')
        p.set('data-chapter', n) if False else None
    elif txt.startswith('BIBITEM '):
        para = docx.text.paragraph.Paragraph(p, d._body)
        para.style = S('Reference Item')
        # first run(s) hold 'BIBITEM [n] '; rewrite the leading text
        first = True
        for t in p.iter(qn('w:t')):
            if first:
                m = re.match(r'BIBITEM \[(\d+)\] ?(.*)', t.text, re.S)
                if m:
                    t.text = m.group(2)
                    t.set(qn('xml:space'), 'preserve')
                    r = t.getparent()
                    r.addprevious(run_el(f'[{m.group(1)}]'))
                    r.addprevious(run_el(tab=True))
                first = False
        add_bookmark(p, f'_Ref_bib_{m.group(1)}')

# ------------------------------------------------------------------ captions: bookmarks, alignment
cap_marks = {}
for p in body.iter(qn('w:p')):
    para = docx.text.paragraph.Paragraph(p, d._body)
    if para.style.name in ('Image Caption', 'Table Caption'):
        m = re.match(r'(Figure|Table) (\d+\.\d+):', text_of(p).strip())
        if m:
            name = f'_Ref_{m.group(1).lower()}_{m.group(2).replace(".", "_")}'
            add_bookmark(p, name); cap_marks[(m.group(1), m.group(2))] = name
            if len(text_of(p)) > 95:
                para.alignment = J

# ------------------------------------------------------------------ tables
def borders(tbl, top=8, bottom=8, header=4, none_inside=True):
    tblPr = tbl._tbl.tblPr
    b = tblPr.find(qn('w:tblBorders'))
    if b is not None:
        tblPr.remove(b)
    b = OxmlElement('w:tblBorders')
    for side, sz in (('top', top), ('left', 0), ('bottom', bottom), ('right', 0), ('insideH', 0), ('insideV', 0)):
        e = OxmlElement(f'w:{side}')
        if sz:
            e.set(qn('w:val'), 'single'); e.set(qn('w:sz'), str(sz)); e.set(qn('w:color'), '000000')
        else:
            e.set(qn('w:val'), 'nil')
        e.set(qn('w:space'), '0')
        b.append(e)
    tblPr.append(b)
    if header and len(tbl.rows) > 1:
        for cell in tbl.rows[0].cells:
            tcPr = cell._tc.get_or_add_tcPr()
            tb = OxmlElement('w:tcBorders'); e = OxmlElement('w:bottom')
            e.set(qn('w:val'), 'single'); e.set(qn('w:sz'), str(header)); e.set(qn('w:color'), '000000'); e.set(qn('w:space'), '0')
            tb.append(e); tcPr.append(tb)


SPECS = re.findall(r'\\begin\{tabular(x?)\}(\{\\\\textwidth\})?\{(.*)', open('/home/claude/docx_build/report_for_pandoc.tex').read())
assert len(SPECS) == len(d.tables), (len(SPECS), len(d.tables))


def col_widths(x, spec):
    cols = re.findall(r'p\{([\d.]+)cm\}|(X)|([lrc])', spec.split('}}')[0] + '}')
    if not x and not all(c[0] for c in cols):
        return None                                   # natural-width numeric table
    pad = 3.5                                          # 2 x tabcolsep (5 pt) in mm
    fixed = [float(c[0]) * 10 + pad if c[0] else None for c in cols]
    total = 147.0 if x else sum(fixed)
    free = [i for i, f in enumerate(fixed) if f is None]
    rest = (total - sum(f for f in fixed if f)) / max(len(free), 1)
    return [f if f is not None else rest for f in fixed]


def set_widths(tbl, mm):
    tw = [int(w / 25.4 * 1440) for w in mm]
    tblPr = tbl._tbl.tblPr
    for tag in ('w:tblW', 'w:tblLayout'):
        e = tblPr.find(qn(tag))
        if e is not None:
            tblPr.remove(e)
    w = OxmlElement('w:tblW'); w.set(qn('w:w'), str(sum(tw))); w.set(qn('w:type'), 'dxa')
    lay = OxmlElement('w:tblLayout'); lay.set(qn('w:type'), 'fixed')
    style_el = tblPr.find(qn('w:tblStyle'))
    (style_el.addnext(w) if style_el is not None else tblPr.insert(0, w))
    w.addnext(lay) if False else None
    jc = tblPr.find(qn('w:jc'))
    (jc.addnext(lay) if jc is not None else w.addnext(lay))
    grid = tbl._tbl.find(qn('w:tblGrid'))
    for gc, v in zip(grid.findall(qn('w:gridCol')), tw):
        gc.set(qn('w:w'), str(v))
    for row in tbl.rows:
        tcs = row._tr.findall(qn('w:tc'))
        k = 0
        for tc in tcs:
            span = tc.tcPr.find(qn('w:gridSpan')) if tc.tcPr is not None else None
            n = int(span.get(qn('w:val'))) if span is not None else 1
            tcPr = tc.get_or_add_tcPr()
            tcw = tcPr.find(qn('w:tcW'))
            if tcw is None:
                tcw = OxmlElement('w:tcW'); tcPr.insert(0, tcw)
            tcw.set(qn('w:w'), str(sum(tw[k:k + n]))); tcw.set(qn('w:type'), 'dxa')
            k += n


FIXED_MM = {'Table 5.5:': [58, 24, 21, 21, 21], 'Table 5.6:': [54, 31, 31, 31]}   # natural tables Word squeezes


def caption_before(tbl):
    prev = tbl._tbl.getprevious()
    return text_of(prev).strip() if prev is not None and prev.tag == qn('w:p') else ''


for i, tbl in enumerate(d.tables):
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    widths = col_widths(SPECS[i][0] == 'x', SPECS[i][2])
    for prefix, mm in FIXED_MM.items():
        if caption_before(tbl).startswith(prefix):
            widths = mm
    if widths:
        set_widths(tbl, widths)
    is_abbrev = i == 0
    for row in tbl.rows:
        tr = row._tr
        trPr = tr.get_or_add_trPr()
        cs = OxmlElement('w:cantSplit'); trPr.append(cs)
        for cell in row.cells:
            for para in cell.paragraphs:
                para.style = S('Normal' if is_abbrev else 'Table Text')
                if is_abbrev:
                    para.paragraph_format.line_spacing = 1.15
                    para.paragraph_format.space_after = Pt(2)
                    para.alignment = L
                for r in para.runs:
                    r.font.size = None
    if is_abbrev:
        borders(tbl, top=0, bottom=0, header=0)
    else:
        borders(tbl)
    # header row repeats on new pages
    first = tbl.rows[0]._tr.get_or_add_trPr()
    if not is_abbrev:
        th = OxmlElement('w:tblHeader'); first.append(th)

# ------------------------------------------------------------------ keep tables together, space after tables, keep lead-ins with equations
for i, tbl in enumerate(d.tables):
    rows = tbl.rows
    if i < 3 and SPECS and False:
        pass
    for row in rows[:-1]:
        for cell in row.cells:
            for para in cell.paragraphs:
                para.paragraph_format.keep_with_next = True
    nxt = tbl._tbl.getnext()
    if nxt is not None and nxt.tag == qn('w:p'):
        docx.text.paragraph.Paragraph(nxt, d._body).paragraph_format.space_before = Pt(8)
for p in body.iter(qn('w:p')):
    nxt = p.getnext()
    if nxt is not None and nxt.tag == qn('w:p') and nxt.find('.//' + qn('w:drawing')) is not None \
            and text_of(p).rstrip().endswith((':', 'then')):
        docx.text.paragraph.Paragraph(p, d._body).paragraph_format.keep_with_next = True

# ------------------------------------------------------------------ marker blocks: title pages, certificate, declaration
def marker(text):
    for p in body.iter(qn('w:p')):
        if text_of(p).strip() == text:
            return p
    raise SystemExit('marker not found: ' + text)


def logo(before_el, width_cm, space_before):
    para = new_p(before_el, space_before=space_before)
    para.add_run().add_picture('/home/claude/docx_build/img/iiitk_logo.png', width=Cm(width_cm))
    return para


def section_break(p_el, kind):
    """Make p_el the last paragraph of a section; kind: 'title' | 'front'."""
    ppr = p_el.find(qn('w:pPr'))
    if ppr is None:
        ppr = OxmlElement('w:pPr'); p_el.insert(0, ppr)
    ppr.append(make_sectpr(kind))


def make_sectpr(kind):
    s = OxmlElement('w:sectPr')
    if kind in ('front', 'body'):
        ref = OxmlElement('w:footerReference'); ref.set(qn('w:type'), 'default'); ref.set(qn('r:id'), FOOTER_RID); s.append(ref)
    ps = OxmlElement('w:pgSz'); ps.set(qn('w:w'), '11906'); ps.set(qn('w:h'), '16838'); s.append(ps)
    pm = OxmlElement('w:pgMar')
    for k, v in (('top', 1418), ('right', 1418), ('bottom', 1418), ('left', 2155), ('header', 709), ('footer', 709), ('gutter', 0)):
        pm.set(qn('w:' + k), str(v))
    s.append(pm)
    if kind in ('front', 'body'):
        pn = OxmlElement('w:pgNumType')
        pn.set(qn('w:fmt'), 'lowerRoman' if kind == 'front' else 'decimal')
        pn.set(qn('w:start'), '2' if kind == 'front' else '1')
        s.append(pn)
    return s


# footer part with a centred PAGE field (shared by the front-matter and body sections)
sec = d.sections[0]
sec.footer.is_linked_to_previous = False
fp = sec.footer.paragraphs[0]
fp.alignment = C
fr = fp._p
for kind, instr in (('begin', None), (None, ' PAGE '), ('separate', None), (None, None), ('end', None)):
    if kind:
        fr.append(run_el(fld=kind, size=12))
    elif instr:
        fr.append(run_el(instr=instr, size=12))
    else:
        fr.append(run_el('1', size=12))
FOOTER_RID = sec._sectPr.find(qn('w:footerReference')).get(qn('r:id'))

# Title pages
m = marker('TITLEPAGES')
new_p(m, T['title'], 18, bold=True, space_before=24, space_after=0, line=1.15)
new_p(m, 'M.Tech Project Report', 14, space_before=40)
new_p(m, 'Submitted by', 14, space_before=40)
new_p(m, T['name'], 16, bold=True, space_before=8)
new_p(m, f"Registration No. {T['regno']}", 14, space_before=2)
logo(m, 3.4, 150)
new_p(m, T['dept'], 14, space_before=22)
new_p(m, T['inst'], 14, bold=True)
new_p(m, T['place'], 14)
new_p(m, T['month'], 14, space_before=6)
t2 = new_p(m, T['title'], 18, bold=True, space_before=0, space_after=0, line=1.15)
page_break_before(t2._p)
new_p(m, 'A project report submitted in partial fulfilment of the requirements', 14, space_before=26)
new_p(m, 'for the award of the degree of', 14)
new_p(m, T['programme'], 14, bold=True, space_before=8, line=1.15)
new_p(m, 'by', 14, space_before=24)
new_p(m, T['name'], 16, bold=True, space_before=6)
new_p(m, f"Registration No. {T['regno']}", 14)
new_p(m, 'Under the supervision of', 14, space_before=24)
new_p(m, T['guide'], 14, bold=True, space_before=6)
new_p(m, T['dept'], 14)
logo(m, 2.8, 70)
new_p(m, T['inst'], 14, bold=True, space_before=16)
new_p(m, T['place'], 14)
last_title = new_p(m, T['month'], 14, space_before=6)
section_break(last_title._p, 'title')
m.getparent().remove(m)


def heading1(before_el, text, page_break=True):
    para = new_p(before_el, text, style_name='Heading 1', align=C)
    para.paragraph_format.space_after = Pt(18)
    if page_break:
        page_break_before(para._p)
    return para


def signature_table(before_el, left_lines, right_lines):
    tbl = d.add_table(rows=1, cols=2)
    before_el.addprevious(tbl._tbl)
    borders(tbl, top=0, bottom=0, header=0)
    for cell, lines, align in ((tbl.rows[0].cells[0], left_lines, L), (tbl.rows[0].cells[1], right_lines, R)):
        cell.width = Cm(7.3)
        first = True
        for line in lines:
            para = cell.paragraphs[0] if first else cell.add_paragraph()
            first = False
            para.alignment = align
            para.paragraph_format.space_after = Pt(0); para.paragraph_format.line_spacing = 1.15
            add_runs(para, line, 12)
    return tbl


m = marker('CERTIFICATEHERE')
heading1(m, 'CERTIFICATE', page_break=False)
new_p(m, f"This is to certify that the project report entitled **“{T['title']}”**, submitted by **{T['name']}** "
         f"(Registration No. {T['regno']}) in partial fulfilment of the requirements for the award of the degree of "
         f"{T['programme']} at the {T['inst']}, is a record of bona fide work carried out by him under my supervision "
         f"and guidance.", 12, align=J, space_after=6, line=1.5)
new_p(m, 'To the best of my knowledge, the work presented in this report has not been submitted, in part or in full, '
         'to any other university or institute for the award of any degree or diploma.', 12, align=J, line=1.5)
gap = new_p(m, '', space_before=60)
signature_table(m, ['______________________', f"**{T['guide']}**", 'Project Guide', 'IIIT Kota'],
                ['______________________', f"**{T['coord']}**", 'IIIT Kota'])
new_p(m, 'Date: ______________', 12, align=L, space_before=50)
new_p(m, f"Place: {T['place']}", 12, align=L, space_before=6)
m.getparent().remove(m)

m = marker('DECLARATIONHERE')
heading1(m, 'DECLARATION', page_break=True)
new_p(m, f"I declare that the work presented in this project report entitled **“{T['title']}”** has been carried "
         f"out by me under the supervision of {T['guide']}, {T['dept']}, {T['inst']}.", 12, align=J, space_after=6, line=1.5)
new_p(m, 'The report is a record of my own work. Where I have used the ideas, results, data or software of other '
         'people, I have acknowledged them and cited the source. This work has not been submitted, in part or in full, '
         'to any other university or institute for the award of any degree or diploma.', 12, align=J, line=1.5)
new_p(m, '', space_before=60)
signature_table(m, ['', '', 'Date: ______________', f"Place: {T['place']}"],
                ['______________________', f"**{T['name']}**", f"Registration No. {T['regno']}"])
m.getparent().remove(m)

# acknowledgement signature: right-aligned name
seen_ack = False
for p in body.iter(qn('w:p')):
    seen_ack = seen_ack or text_of(p).strip() == 'ACKNOWLEDGEMENT'
    if seen_ack and text_of(p).strip() == T['name']:
        para = docx.text.paragraph.Paragraph(p, d._body)
        para.alignment = R; para.paragraph_format.space_before = Pt(48)
        para.paragraph_format.first_line_indent = Pt(0)
        break

m = marker('LISTSHERE')
h = heading1(m, 'LIST OF FIGURES', page_break=True)
for key, num, short in lists:
    if key.startswith('fig:'):
        entry_paragraph(m, 'table of figures', [(num, 'txt'), ('', 'tab')] + simple_parts(short),
                        cap_marks[('Figure', num)])
h2 = heading1(m, 'LIST OF TABLES', page_break=False)
h2.paragraph_format.space_before = Pt(24)
for key, num, short in lists:
    if key.startswith('tab:'):
        entry_paragraph(m, 'table of figures', [(num, 'txt'), ('', 'tab')] + simple_parts(short),
                        cap_marks[('Table', num)])
m.getparent().remove(m)
# the two list headings must also be in the contents: add their bookmarks to toc (inserted after the
# contents were built, so they are added here in document order before the abbreviations entry)

# abstract: slightly tighter spacing so it stays on one page
inside = False
for p in body.iter(qn('w:p')):
    t = text_of(p).strip()
    if t == 'ABSTRACT':
        inside = True; continue
    if inside and (t == 'TABLE OF CONTENTS' or p.find('.//' + qn('w:pageBreakBefore')) is not None):
        break
    if inside:
        docx.text.paragraph.Paragraph(p, d._body).paragraph_format.line_spacing = 1.35
# ------------------------------------------------------------------ headings: bookmarks for the contents
toc_entries = []          # (level, parts, bookmark)
pending_chapter = None
for p in list(body.iter(qn('w:p'))):
    para = docx.text.paragraph.Paragraph(p, d._body)
    sn = para.style.name
    txt = text_of(p).strip()
    if sn == 'Chapter Label':
        pending_chapter = txt.split()[1]
    elif sn == 'Heading 1':
        bm = f'_Toc_h1_{len(toc_entries)}'
        add_bookmark(p, bm)
        parts = [(pending_chapter, 'txt'), ('\u2003', 'txt'), (txt, 'txt')] if pending_chapter else [(txt, 'txt')]
        toc_entries.append((1, parts, bm)); pending_chapter = None
    elif sn == 'Heading 2':
        bm = f'_Toc_h2_{len(toc_entries)}'
        add_bookmark(p, bm)
        toc_entries.append((2, [(txt, 'txt')], bm))

# ------------------------------------------------------------------ contents and lists
m = marker('TOCHERE')
title = new_p(m, 'TABLE OF CONTENTS', style_name='Front Title')
page_break_before(title._p)
first_entry = None
for level, parts, bm in toc_entries:
    e = entry_paragraph(m, 'toc 1' if level == 1 else 'toc 2', parts, bm, bold=(level == 1))
    first_entry = first_entry if first_entry is not None else e
# wrap the entries in a TOC field so Word can rebuild them (References > Update Table)
fe = first_entry._p
hl = fe.find(qn('w:hyperlink'))
for r in (run_el(fld='begin'), run_el(instr=' TOC \\o "1-2" \\h \\z \\u '), run_el(fld='separate')):
    hl.addprevious(r)
last = m.getprevious()
last.append(run_el(fld='end'))
m.getparent().remove(m)

# ------------------------------------------------------------------ front matter / body section break
m = marker('BODYSTARTS')
for r in list(m.findall(qn('w:r'))):
    m.remove(r)
para = docx.text.paragraph.Paragraph(m, d._body)
para.paragraph_format.space_before = Pt(0); para.paragraph_format.space_after = Pt(0)
para.paragraph_format.line_spacing = 1.0
rpr_size = OxmlElement('w:rPr'); sz = OxmlElement('w:sz'); sz.set(qn('w:val'), '2'); rpr_size.append(sz)
ppr = m.find(qn('w:pPr'))
if ppr is None:
    ppr = OxmlElement('w:pPr'); m.insert(0, ppr)
ppr.append(rpr_size)
section_break(m, 'front')
# the body section is the document's final sectPr
final = body.find(qn('w:sectPr'))
body.remove(final)
body.append(make_sectpr('body'))
# chapter 1 no longer needs a page break before (a new section starts on a new page)


# ------------------------------------------------------------------ schema order (Word is strict about element order)
ORDER = {
    'pPr': 'pStyle keepNext keepLines pageBreakBefore framePr widowControl numPr suppressLineNumbers pBdr shd tabs suppressAutoHyphens kinsoku wordWrap overflowPunct topLinePunct autoSpaceDE autoSpaceDN bidi adjustRightInd snapToGrid spacing ind contextualSpacing mirrorIndents suppressOverlap jc textDirection textAlignment textboxTightWrap outlineLvl divId cnfStyle rPr sectPr pPrChange',
    'tblPr': 'tblStyle tblpPr tblOverlap bidiVisual tblStyleRowBandSize tblStyleColBandSize tblW jc tblCellSpacing tblInd tblBorders shd tblLayout tblCellMar tblLook tblCaption tblDescription',
    'trPr': 'cnfStyle divId gridBefore gridAfter wBefore wAfter cantSplit trHeight tblHeader tblCellSpacing jc hidden',
    'tcPr': 'cnfStyle tcW gridSpan hMerge vMerge tcBorders shd noWrap tcMar textDirection tcFitText vAlign hideMark',
    'style': 'name aliases basedOn next link autoRedefine hidden uiPriority semiHidden unhideWhenUsed qFormat locked personal personalCompose personalReply rsid pPr rPr tblPr trPr tcPr tblStylePr',
    'rPr': 'rStyle rFonts b bCs i iCs caps smallCaps strike dstrike outline shadow emboss imprint noProof snapToGrid vanish webHidden color spacing w kern position sz szCs highlight u effect bdr shd fitText vertAlign rtl cs em lang eastAsianLayout specVanish oMath',
    'sectPr': 'headerReference footerReference footnotePr endnotePr type pgSz pgMar paperSrc pgBorders lnNumType pgNumType cols formProt vAlign noEndnote titlePg textDirection bidi rtlGutter docGrid printerSettings sectPrChange',
    'settings': 'writeProtection view zoom removePersonalInformation removeDateAndTime doNotDisplayPageBoundaries displayBackgroundShape printPostScriptOverText printFractionalCharacterWidth printFormsData embedTrueTypeFonts embedSystemFonts saveSubsetFonts saveFormsData mirrorMargins alignBordersAndEdges bordersDoNotSurroundHeader bordersDoNotSurroundFooter gutterAtTop hideSpellingErrors hideGrammaticalErrors activeWritingStyle proofState formsDesign attachedTemplate linkStyles stylePaneFormatFilter stylePaneSortMethod documentType mailMerge revisionView trackRevisions doNotTrackMoves doNotTrackFormatting documentProtection autoFormatOverride styleLockTheme styleLockQFSet defaultTabStop autoHyphenation consecutiveHyphenLimit hyphenationZone doNotHyphenateCaps showEnvelope summaryLength clickAndTypeStyle defaultTableStyle evenAndOddHeaders bookFoldRevPrinting bookFoldPrinting bookFoldPrintingSheets drawingGridHorizontalSpacing drawingGridVerticalSpacing displayHorizontalDrawingGridEvery displayVerticalDrawingGridEvery doNotUseMarginsForDrawingGridOrigin drawingGridHorizontalOrigin drawingGridVerticalOrigin doNotShadeFormData noPunctuationKerning characterSpacingControl printTwoOnOne strictFirstAndLastChars noLineBreaksAfter noLineBreaksBefore savePreviewPicture doNotValidateAgainstSchema saveInvalidXml ignoreMixedContent alwaysShowPlaceholderText doNotDemarcateInvalidXml saveXmlDataOnly useXSLTWhenSaving saveThroughXslt showXMLTags alwaysMergeEmptyNamespace updateFields hdrShapeDefaults footnotePr endnotePr compat docVars rsids mathPr attachedSchema themeFontLang clrSchemeMapping doNotIncludeSubdocsInStats doNotAutoCompressPictures forceUpgrade captions readModeInkLockDown smartTagType schemaLibrary shapeDefaults doNotEmbedSmartTags decimalSymbol listSeparator',
}
ORDER = {k: {t: i for i, t in enumerate(v.split())} for k, v in ORDER.items()}
W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'


def reorder(root):
    for el in root.iter():
        if not isinstance(el.tag, str) or not el.tag.startswith(W):
            continue
        local = el.tag[len(W):]
        if local not in ORDER or (local == 'rPr' and el.getparent() is not None and el.getparent().tag == W + 'rPrChange'):
            continue
        order = ORDER[local]
        kids = list(el)
        def key(item):
            i, c = item
            name = c.tag.split('}')[-1] if isinstance(c.tag, str) else None
            return (order.get(name, 10_000), i)
        ranked = [c for _, c in sorted(enumerate(kids), key=key)]
        if ranked != kids:
            for c in kids:
                el.remove(c)
            for c in ranked:
                el.append(c)
    # duplicate single-use row properties (cantSplit / tblHeader) can appear twice; keep the first
    for trPr in root.iter(W + 'trPr'):
        seen = set()
        for c in list(trPr):
            if c.tag in seen:
                trPr.remove(c)
            seen.add(c.tag)


reorder(d.element)
reorder(d.styles.element)
reorder(d.settings.element)
for sec_ in d.sections:
    reorder(sec_.footer._element) if sec_.footer is not None else None
num = d.part.numbering_part.element
for nsid in num.iter(W + 'nsid'):
    v = nsid.get(W + 'val')
    nsid.set(W + 'val', v.zfill(8)[-8:].upper())
for tmpl in num.iter(W + 'tmpl'):
    v = tmpl.get(W + 'val')
    tmpl.set(W + 'val', v.zfill(8)[-8:].upper())
# ------------------------------------------------------------------ settings: A4, no compatibility surprises
d.core_properties.title = T['title']
d.core_properties.author = T['name']
d.save(OUT)
print('saved', OUT, 'toc entries', len(toc_entries))
