"""Find the displayed page number of every contents/list bookmark in a rendered PDF of the document.

python3 pages.py doc.docx doc.pdf pages.json
"""
import json
import re
import subprocess
import sys

import docx
from docx.oxml.ns import qn

DOC, PDF, OUT = sys.argv[1:4]
n_pages = int(re.search(r'Pages:\s+(\d+)', subprocess.run(['pdfinfo', PDF], capture_output=True, text=True).stdout).group(1))


def norm(s):
    return re.sub(r'\s+', ' ', s.replace(' ', ' ')).strip()


pages = []
for p in range(1, n_pages + 1):
    txt = subprocess.run(['pdftotext', '-f', str(p), '-l', str(p), '-layout', PDF, '-'], capture_output=True, text=True).stdout
    pages.append([norm(l) for l in txt.split('\n') if l.strip()])

body_start = next(i for i, ls in enumerate(pages) if ls and ls[0] == 'CHAPTER 1')


def roman(n):
    out = ''
    for v, s in ((10, 'x'), (9, 'ix'), (5, 'v'), (4, 'iv'), (1, 'i')):
        while n >= v:
            out += s; n -= v
    return out


def shown(i):                      # i: 0-based physical page
    return str(i - body_start + 1) if i >= body_start else roman(i)    # title pages 0,1 -> i (hidden), cert -> ii


d = docx.Document(DOC)
targets = []
prev_label = None
for p in d.element.body.iter(qn('w:p')):
    text = norm(''.join(t.text or '' for t in p.iter(qn('w:t'))))
    sty = p.find(qn('w:pPr') + '/' + qn('w:pStyle'))
    sty = sty.get(qn('w:val')) if sty is not None else ''
    for bm in p.findall(qn('w:bookmarkStart')):
        name = bm.get(qn('w:name'))
        if name.startswith('_Toc_') or name.startswith('_Ref_figure') or name.startswith('_Ref_table'):
            targets.append((name, text, prev_label))
    prev_label = text if sty == 'ChapterLabel' else None

result, ptr, misses = {}, 2, []
for name, text, label in targets:
    found = None
    for i in range(ptr, n_pages):
        ls = pages[i]
        if name.startswith('_Ref_'):
            key = re.match(r'((Figure|Table) \d+\.\d+:)', text).group(1)
            hit = any(l.startswith(key) for l in ls)
        elif label:
            hit = any(ls[j] == label and j + 1 < len(ls) and ls[j + 1] == text for j in range(len(ls)))
        elif name.startswith('_Toc_h1'):
            hit = text in ls
        else:
            hit = any(l.startswith(text[:40]) and '....' not in l for l in ls)
        if hit:
            found = i
            break
    if found is None:
        misses.append((name, text))
        continue
    result[name] = shown(found)
    if not name.startswith('_Ref_'):
        ptr = found
json.dump(result, open(OUT, 'w'), indent=1)
print('pages found', len(result), 'of', len(targets), 'body starts on physical page', body_start + 1)
for m in misses:
    print('MISSING', m)
