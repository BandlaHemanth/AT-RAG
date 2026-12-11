# Word export of the report

Rebuilds `TAE-R_Project_Report_Hemanth_Bandla.docx` from the LaTeX sources (run `report/build.sh` first so
`main.aux`/`main.bbl` are current). TikZ diagrams and the two display equations are rendered as 300-dpi images;
numbers of chapters, sections, figures, tables and references are taken from `main.aux`.

1. `python3 prep.py` (simplified LaTeX for pandoc; paths inside point to /home/claude/docx_build)
2. `pandoc report_for_pandoc.tex -f latex -t docx -o raw.docx`
3. `python3 post.py raw.docx pass1.docx`, render pass1.docx to PDF with LibreOffice, `python3 pages.py pass1.docx pass1.pdf pages.json`
4. `python3 post.py raw.docx final.docx pages.json` (contents and lists filled with real page numbers)
