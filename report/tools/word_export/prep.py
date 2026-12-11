"""Turn the LaTeX report into one simplified LaTeX file that pandoc converts faithfully to Word.

Numbers (chapters, sections, figures, tables, equations, references) are taken from the compiled main.aux,
so the Word file uses exactly the numbering of the PDF.
"""
import re
import pathlib

R = pathlib.Path('/home/claude/AT-RAG/report')
B = pathlib.Path('/home/claude/docx_build')
aux = (R / 'main.aux').read_text()

labels = dict(re.findall(r'\\newlabel\{([^}]*)\}\{\{([^}]*)\}', aux))
cites = dict((k, int(v)) for k, v in re.findall(r'\\bibcite\{([^}]*)\}\{\{(\d+)\}', aux))
TIKZ = {'fig:atrag', 'fig:taer', 'fig:tworeasons', 'fig:thresholds'}
WIDE = {'fig:taer', 'fig:tworeasons'}
SHORT = {}           # wrapped in \resizebox{\textwidth} in the report


def cite_text(keys):
    nums = sorted(cites[k.strip()] for k in keys.split(','))
    out, i = [], 0
    while i < len(nums):                          # natbib sort&compress: 3,4,5 -> 3-5
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(f'{nums[i]}--{nums[j]}' if j - i >= 2 else ', '.join(map(str, nums[i:j + 1])))
        i = j + 1
    return '[' + ', '.join(out) + ']'


def strip_group(s, start):
    """Return (content, end) of the balanced {...} group starting at s[start] == '{'."""
    assert s[start] == '{', s[start:start + 30]
    depth = 0
    for i in range(start, len(s)):
        if s[i] == '{':
            depth += 1
        elif s[i] == '}':
            depth -= 1
            if depth == 0:
                return s[start + 1:i], i + 1
    raise ValueError('unbalanced')


def caption_parts(body):
    """(start, short, long, end) of the \\caption[short]{long} in body."""
    at = body.index('\\caption')
    i = at + len('\\caption')
    short = None
    if body[i] == '[':
        j = body.index(']{', i)
        short, i = body[i + 1:j], j + 1
    long, end = strip_group(body, i)
    return at, short, long, end


def chapter_text(path):
    return (R / path).read_text()


def convert_figures(s):
    def fig(m):
        body = m.group(0)
        label = re.search(r'\\label\{([^}]*)\}', body).group(1)
        num = labels[label]
        _, short, caption, _ = caption_parts(body)
        SHORT[label] = short or caption
        if label in TIKZ:
            name = label.replace(':', '_')
            width = '1.0' if label in WIDE else 'NAT'
            img = f'\\includegraphics[width={width}]{{img/{name}.png}}'
        else:
            src = re.search(r'\\includegraphics(\[[^\]]*\])?\{([^}]*)\}', body)
            opt = src.group(1) or ''
            w = re.search(r'width=([0-9.]*)\\textwidth', opt)
            width = w.group(1) if w else '1.0'
            name = pathlib.Path(src.group(2)).stem
            img = f'\\includegraphics[width={width}]{{img/{name}.png}}'
        return (f'\\begin{{figure}}\n\\centering\n{img}\n'
                f'\\caption{{\\textbf{{Figure {num}:}} {caption}}}\n\\end{{figure}}')
    return re.sub(r'\\begin\{figure\}.*?\\end\{figure\}', fig, s, flags=re.S)


def convert_tables(s):
    def tab(m):
        body = m.group(0)
        label = re.search(r'\\label\{([^}]*)\}', body).group(1)
        num = labels[label]
        cap_at, short, caption, end = caption_parts(body)
        SHORT[label] = short or caption
        body = body[:cap_at] + f'\\caption{{\\textbf{{Table {num}:}} {caption}}}' + body[end:]
        return body
    return re.sub(r'\\begin\{table\}.*?\\end\{table\}', tab, s, flags=re.S)


def simplify(s):
    s = re.sub(r'(?<!\\)%.*', '', s)                                  # comments
    s = s.replace('\\phantom{-}', '')
    s = s.replace('\\quad ', '\u2003')   # pandoc drops a number that follows \\quad
    s = s.replace('>{\\raggedright\\arraybackslash}', '')
    s = re.sub(r'\\makecell(\[[a-z]\])?\{([^{}]*)\}', lambda m: m.group(2).replace('\\\\', ' '), s)
    s = re.sub(r'\\cite[pt]?\{([^}]*)\}', lambda m: cite_text(m.group(1)), s)
    s = re.sub(r'(Section|Chapter|Table|Figure|Equation|Tables|Figures|Sections|Chapters)~\\ref',
               r'\1 \\ref', s)
    s = re.sub(r'~', ' ', s)
    s = re.sub(r'\\ref\{([^}]*)\}', lambda m: labels[m.group(1)], s)
    s = re.sub(r'\\eqref\{([^}]*)\}', lambda m: '(' + labels[m.group(1)] + ')', s)
    for cmd in ('vspace', 'vspace*', 'hspace'):
        s = re.sub(r'\\' + re.escape(cmd) + r'\{[^}]*\}', '', s)
    s = re.sub(r'\\rule\{[^}]*\}\{[^}]*\}', '\\\\_\\\\_\\\\_\\\\_\\\\_\\\\_\\\\_\\\\_\\\\_\\\\_\\\\_\\\\_\\\\_\\\\_\\\\_', s)
    s = s.replace('\\noindent', '').replace('\\hfill', '').replace('\\raggedleft', '').replace('\\raggedright', '')
    s = s.replace('\\clearpage', '\n\nPAGEBREAKHERE\n\n')
    s = re.sub(r'\\addcontentsline\{[^}]*\}\{[^}]*\}\{[^}]*\}', '', s)
    s = s.replace('\\phantomsection', '')
    return s


def number_headings(s, chap):
    sec = sub = 0
    out = []
    for line in s.split('\n'):
        m = re.match(r'\s*\\chapter\{(.*)\}\s*$', line)
        if m:
            out += [f'CHAPTERLABEL {chap}', '', f'\\chapter*{{{m.group(1)}}}']
            continue
        m = re.match(r'\s*\\section\{(.*)\}\s*$', line)
        if m:
            sec += 1; sub = 0
            out.append(f'\\section*{{{chap}.{sec}\u2003{m.group(1)}}}')
            continue
        m = re.match(r'\s*\\subsection\{(.*)\}\s*$', line)
        if m:
            sub += 1
            out.append(f'\\subsection*{{{chap}.{sec}.{sub}\u2003{m.group(1)}}}')
            continue
        out.append(line)
    return '\n'.join(out)


def equations(s):
    s = re.sub(r'\\begin\{equation\}.*?\\end\{equation\}', lambda m: '\n\n\\includegraphics[width=EQW]{img/eq_route.png}\n\n', s, flags=re.S)
    s = re.sub(r'\\begin\{align\}.*?\\end\{align\}', lambda m: '\n\n\\includegraphics[width=EQW]{img/eq_measures.png}\n\n', s, flags=re.S)
    return s


def _old_equations(s):
    def eq(m):
        body = m.group(1)
        lab = re.search(r'\\label\{([^}]*)\}', body)
        body = re.sub(r'\\label\{[^}]*\}', '', body).strip()
        tag = f'\\qquad ({labels[lab.group(1)]})' if lab else ''
        return f'\\[ {body} {tag} \\]'
    return re.sub(r'\\begin\{equation\}(.*?)\\end\{equation\}', eq, s, flags=re.S)


def bibliography():
    bbl = (R / 'main.bbl').read_text()
    items = re.split(r'\\bibitem\{([^}]*)\}', bbl)[1:]
    out = []
    for key, text in zip(items[0::2], items[1::2]):
        text = text.replace('\\end{thebibliography}', '')
        text = re.sub(r'\\newblock\s*', ' ', text)
        text = re.sub(r'\{\\em\s+([^{}]*)\}', r'\\emph{\1}', text)
        text = re.sub(r'\\nolinkurl\{([^}]*)\}', lambda m: m.group(1).replace('_', '\\_'), text)
        text = re.sub(r'\s+', ' ', text).strip()
        out.append(f'BIBITEM [{cites[key]}] {text}')
    return '\n\n'.join(out)


macros = '\n'.join(l for l in (R / 'main.tex').read_text().split('\n') if l.startswith('\\newcommand'))
front = 'CERTIFICATEHERE\n\nPAGEBREAKHERE\n\nDECLARATIONHERE\n\nPAGEBREAKHERE\n\n'
for part in ('acknowledgement', 'abstract'):
    t = chapter_text(f'frontmatter/{part}.tex')
    t = re.sub(r'\\begin\{minipage\}\[t\]\{[^}]*\}', '\n\n', t).replace('\\end{minipage}', '\n\n')
    t = t.replace('\\\\[6pt]', '\n\n').replace('\\\\', '\n\n')
    front += simplify(t) + '\n\n'
abbrev = simplify(chapter_text('frontmatter/abbreviations.tex'))

body = ''
for n, ch in enumerate(['ch1_introduction', 'ch2_literature', 'ch3_methodology', 'ch4_implementation',
                        'ch5_results', 'ch6_testing', 'ch7_conclusion'], 1):
    t = chapter_text(f'chapters/{ch}.tex')
    t = convert_figures(t)
    t = convert_tables(t)
    t = equations(t)
    t = number_headings(simplify(t), n)
    body += t + '\n\nPAGEBREAKHERE\n\n'

doc = (macros + '\n\\begin{document}\n\nTITLEPAGES\n\n' + front +
       'TOCHERE\n\nPAGEBREAKHERE\n\nLISTSHERE\n\nPAGEBREAKHERE\n\n' + abbrev + '\n\nBODYSTARTS\n\n' + body +
       '\\chapter*{REFERENCES}\n\n' + bibliography() + '\n\n\\end{document}\n')
(B / 'report_for_pandoc.tex').write_text(doc)
from PIL import Image
TW = 147 / 25.4
def _w(m):
    width, name = m.group(1), m.group(2)
    inch = min(Image.open(B / name).width / 300, TW) if width in ('NAT', 'EQW') else float(width) * TW
    return f'\\includegraphics[width={inch:.3f}in]{{{name}}}'
doc = re.sub(r'\\includegraphics\[width=([0-9.]+|NAT|EQW)\]\{([^}]*)\}', _w, doc)
(B / 'report_for_pandoc.tex').write_text(doc)
import json; (B / 'lists.json').write_text(json.dumps([[k, labels[k], SHORT[k]] for k in SHORT], indent=1))
print('figures', sum(1 for k in labels if k.startswith('fig:')), 'tables', sum(1 for k in labels if k.startswith('tab:')),
      'refs', len(cites), 'chars', len(doc))
left = sorted(set(re.findall(r'\\[a-zA-Z]+', doc)))
print('commands left:', ' '.join(left))


# ---------------------------------------------------------------- inline math -> formatted text (post-pass)
def math_to_text(expr):
    out, i = [], 0
    def group(j):                       # returns (content, next index) for {..} or a single char
        if expr[j] == '{':
            c, e = strip_group(expr, j)
            return c, e
        return expr[j], j + 1
    while i < len(expr):
        c = expr[i]
        if expr.startswith('\\pm', i):
            out.append('±'); i += 3
        elif expr.startswith('\\times', i):
            out.append(' × '); i += 6
        elif expr.startswith('\\ge', i):
            out.append(' ≥ '); i += 3
        elif c in '^_':
            g, i = group(i + 1)
            inner = math_to_text(g)
            out.append(('\\textsuperscript{' if c == '^' else '\\textsubscript{') + inner + '}')
        elif c.isalpha():
            j = i
            while j < len(expr) and expr[j].isalpha():
                j += 1
            out.append('\\textit{' + expr[i:j] + '}'); i = j
        elif c == '-':
            out.append('−'); i += 1
        elif c in '=<':
            out.append(f' {c} '); i += 1
        elif c == ',':
            out.append(', '); i += 1
            while i < len(expr) and expr[i] == ' ':
                i += 1
        elif c == ' ':
            i += 1
        else:
            out.append(c); i += 1
    return ''.join(out).replace('  ', ' ')


doc = (B / 'report_for_pandoc.tex').read_text()
doc = re.sub(r'(?<!\\)\$([^$]+)\$', lambda m: math_to_text(m.group(1)), doc)
(B / 'report_for_pandoc.tex').write_text(doc)
lists = json.loads((B / 'lists.json').read_text())
for item in lists:
    item[2] = re.sub(r'(?<!\\)\$([^$]+)\$', lambda m: math_to_text(m.group(1)), item[2])
(B / 'lists.json').write_text(json.dumps(lists, indent=1))
print('inline math left:', len(re.findall(r'(?<!\\)\$', doc)))
