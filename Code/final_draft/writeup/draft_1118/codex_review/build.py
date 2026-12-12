"""Run from draft_1118 with python3 codex_review/build.py."""
from pathlib import Path
import re, subprocess
from pypdf import PdfReader, PdfWriter
from pypdf.generic import FloatObject
out=Path('codex_review')
heat='assets/plain_only_20261130/aggregated_flavors/flavor_transitions.pdf'
writer=PdfWriter()
page=writer.add_page(PdfReader(heat).pages[0])
stream=page.get_contents()
# Reflect only the matrix image. Translate text baselines without reflecting glyphs.
moves={314.597792:121.168458,315.636854:122.207521}
moves.update({v:k for k,v in moves.items()})
changed=0
for args,op in stream.operations:
    if op!=b'cm': continue
    if float(args[0])==290.16:
        args[5]=FloatObject(float(args[5])+float(args[3]))
        args[3]=FloatObject(-float(args[3]))
        changed+=1
    elif round(float(args[5]),6) in moves:
        args[5]=FloatObject(moves[round(float(args[5]),6)])
        changed+=1
assert changed==9
page.replace_contents(stream)
writer.write(str(out/'flavor_transitions.pdf'))
table=Path('../../../../novelty_corrected_mapping_controlled/demand-estimates.tex').read_text()
table=re.sub(r'Mean price sensitivity.*?\n','',table)
table=table[:table.index('SD of price sensitivity')]+r'''Mean of $\log(-\alpha_i)$ ($\mu_\alpha$) & 0.5938 & 0.0038 \\
SD of $\log(-\alpha_i)$ ($\sigma_\alpha$) & 1.1562 & 0.0045 \\
'''+table[table.index('Price-control residual'):]
table=table[:table.index(r'\textit{Note:}')]+r'''\textit{Note.} Absolute price sensitivity is lognormal. The last two distribution parameters describe $\log(-\alpha_i)\sim\mathcal N(\mu_\alpha,\sigma_\alpha^2)$. Standard errors condition on the estimated first stage.
\par}
\end{table}
'''
(out/'table6.tex').write_text(table)
draft=Path('mason_draft.tex').read_text()
app=Path('appendix/theory_distribution_sensitivity.tex').read_text()
figs=re.findall(r'\\begin{figure}\[.*?\\end{figure}',draft+app,re.S)
notes={
1:r'Prices are in dollars. Inside and outside refer to the initial choice in period 1 and to the period 1 choice in period 2. Each point gives the optimal price for a known switching type $\gamma$.',
2:r'Panels identify the initial choice. Each curve divides the first price by the second price following the indicated first choice. A ratio above one means the price falls in period 2.',
3:r'Panels identify the initial choice and curves identify the period 1 choice. Each percentage compares profit along that path with profit along the same path for a consumer indifferent to switching ($\gamma=0$).',
8:r'Rows give the previous week and columns the current week. Each cell is the share of transitions from the row flavor to the column flavor. Repeat purchases lie on the rising diagonal. Shares may differ from a row total of one because of rounding.'}
preview=r'''\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage{amsmath,graphicx,caption,booktabs,float}
\begin{document}
\setcounter{table}{5}
\input{codex_review/table6}
\clearpage
\input{codex_review/timing}
\clearpage
'''
for i in [1,2,3,4,5,8,12,13,14,15]:
    f=figs[i-1].replace(heat,'codex_review/flavor_transitions.pdf')
    if i not in notes:
        gamma={5:'-2.5',12:'-1.25',13:'0',14:'1.25',15:'2.5'}
        share=r'Each type has a 20\% share.' if i==4 else r'The type with $\gamma='+gamma[i]+r'$ has a 50\% share. Each other type has a 10\% share.'
        notes[i]=share+' Within each panel the common price applies to all types. The type-known price uses the consumer’s switching preference. Panels distinguish the initial choice in period 1 and the preceding choice in period 2. Prices are in dollars.'
    f=f.replace(r'\end{figure}',r'\caption*{\footnotesize\textit{Note.} '+notes[i]+'}\n'+r'\end{figure}')
    (out/f'figure{i}.tex').write_text(f+'\n')
    preview+=r'\setcounter{figure}{%d}\input{codex_review/figure%d}\clearpage'%(i-1,i)+'\n'
(out/'preview.tex').write_text(preview+r'\end{document}')
subprocess.run(['pdflatex','-halt-on-error','-interaction=batchmode','-output-directory=codex_review','codex_review/preview.tex'],check=True)
