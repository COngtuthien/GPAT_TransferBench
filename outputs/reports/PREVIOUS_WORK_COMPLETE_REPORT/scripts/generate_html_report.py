import re
from html import escape
from report_content import content, pandoc, OUT, TITLE, SUBTITLE

CSS = """
:root {color-scheme:light; --ink:#183045; --muted:#455d70; --border:#d7e2e9; --blue:#126575}
* {box-sizing:border-box}
body {margin:0; color:var(--ink); background:#eef3f6; font:16px/1.62 Georgia,serif}
header {padding:3.8rem max(5vw,1.1rem) 3rem; background:#15354b; color:#fff}
header p {color:#ddedf2; font:1.15rem/1.4 system-ui,sans-serif; margin:.25rem 0}
header h1 {font:700 clamp(2rem,5vw,3.4rem)/1.12 system-ui,sans-serif; margin:0 0 .6rem}
.layout {display:grid; grid-template-columns:minmax(13rem,17rem) minmax(0,1fr); gap:1.4rem; max-width:1450px; margin:auto; padding:1.4rem}
nav {position:sticky; top:.9rem; max-height:calc(100vh - 1.8rem); align-self:start; overflow:auto; background:#fff; border:1px solid var(--border); border-radius:.6rem; padding:1rem; font:.88rem/1.38 system-ui,sans-serif}
nav ul {list-style:none; margin:.4rem 0 0; padding:0}
nav li {margin:.52rem 0}
nav a {text-decoration:none}
main {overflow:hidden; background:white; min-width:0; max-width:100%; padding:clamp(1rem,3vw,2.8rem); border:1px solid var(--border); border-radius:.6rem}
main h1 {font:750 clamp(1.45rem,3.3vw,2.05rem)/1.2 system-ui,sans-serif; padding-top:1.65rem; margin-top:2.3rem; border-top:1px solid var(--border)}
main h1:first-child {margin-top:0; border:0; padding-top:0}
h2 {font:700 1.26rem/1.25 system-ui,sans-serif; margin-top:1.85rem}
a {color:var(--blue); text-underline-offset:.18em}
figure {margin:2rem 0; padding:.75rem; border:1px solid var(--border); border-radius:.4rem}
figure img {display:block; width:100%; height:auto; margin:auto}
figcaption {font:.88rem/1.45 system-ui,sans-serif; color:var(--muted); padding:.65rem .2rem .1rem}
.table-scroll {overflow:auto; margin:.8rem 0 1rem; border:1px solid var(--border); border-radius:.3rem}
table {width:100%; border-spacing:0; font:.82rem/1.4 system-ui,sans-serif; font-variant-numeric:tabular-nums}
td,th {padding:.48rem .53rem; vertical-align:top; border-bottom:1px solid var(--border); overflow-wrap:anywhere}
th {background:#193b53; color:white; text-align:left}
tr:nth-child(even) td {background:#f1f6f8}
.math-scroll {overflow-x:auto; max-width:100%; padding:.65rem 0}
math[display=block] {display:block}
code {overflow-wrap:anywhere}
@media(max-width:760px){.layout{display:block;padding:.55rem}nav{position:static;max-height:15rem;margin-bottom:.65rem}main{padding:.8rem}table{min-width:32rem}}
@media print{body,main{background:white} .layout{display:block} nav{position:static;max-height:none} figure{break-inside:avoid} header{background:white;color:black}header p{color:#333}}
"""

def main():
    body=pandoc(['--from=markdown','--to=html5','--mathml'],content(write_provenance=True))
    body=re.sub(r'(<table\b.*?</table>)',r'<div class="table-scroll" tabindex="0">\1</div>',body,flags=re.S)
    body=re.sub(r'<p>(<math display="block".*?</math>)</p>',r'<div class="math-scroll" tabindex="0">\1</div>',body,flags=re.S)
    headings=re.findall(r'<h1 id="([^"]+)">(.+?)</h1>',body,flags=re.S)
    nav=''.join(f'<li><a href="#{key}">{title}</a></li>' for key,title in headings)
    (OUT/'Previous_Work_Complete_Report.html').write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(TITLE)} — {escape(SUBTITLE)}</title><style>{CSS}</style></head>
<body><header><h1>{escape(TITLE)}</h1><p>{escape(SUBTITLE)}</p></header>
<div class="layout"><nav aria-label="Table of contents"><strong>Contents</strong><ul>{nav}</ul></nav>
<main>{body}</main></div></body></html>
""")

if __name__=='__main__':
    main()
