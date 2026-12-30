# %% [markdown]
# Render the manuscript using its YAML bibliography and the existing letter
# template. Keep captions with figures and use compact type for wide tables.
# %%
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED
from xml.dom.minidom import parseString
from html.parser import HTMLParser

start = Path(globals().get('__file__',Path.cwd())).resolve()
root = next(p for p in (start,*start.parents) if (p/'paper_new2.md').exists())
out = root/'results/paper_new2'
word = out/'paper_new2.docx'
html = out/'paper_new2.html'
base = ['pandoc','paper_new2.md','--citeproc','--fail-if-warnings']
subprocess.run([*base,'--reference-doc',out/'letter_reference.docx','-o',word],cwd=root,check=True)
subprocess.run([*base,'--standalone','--strip-comments','--embed-resources','-o',html],cwd=root,check=True)

# %% [markdown]
# Preserve Pandoc's merged header cells and all text. Widths are relative
# weights in manuscript order, scaled to the 6.5-inch text area.
# %%
with ZipFile(word) as source:
    parts = {name:source.read(name) for name in source.namelist()}
doc = parseString(parts['word/document.xml'])
widths = [[22,17,17,17,18,9],[16,17,10,10,10,11,26],[15,12,14,13,13,16,17],
          [17,15,13,11,11,11,11,11],[17,10,21,23,13,16],[15,15,10,17,10,17,16],
          [18,12,15,15,15,12,13],[17,14,14,14,14,14,14],[16,11,12,12,12,12,12,12],[17,16,12,20,17,18]]
def child(parent,name,**attrs):
    node = next((v for v in parent.childNodes if v.nodeName=='w:'+name),None)
    if node is None:
        node = doc.createElement('w:'+name)
        parent.insertBefore(node,parent.firstChild)
    for k,v in attrs.items():
        node.setAttribute('w:'+k,str(v))
    return node

for table,weights in zip(doc.getElementsByTagName('w:tbl'),widths,strict=True):
    for col,w in zip(table.getElementsByTagName('w:gridCol'),weights,strict=True):
        col.setAttribute('w:w',str(round(9360*w/sum(weights))))
    rows = table.getElementsByTagName('w:tr')
    for i,row in enumerate(rows):
        child(child(row,'trPr'),'cantSplit')
        for p in row.getElementsByTagName('w:p'):
            prop = child(p,'pPr')
            child(prop,'spacing',before=20,after=20,line=240,lineRule='auto')
            if i<len(rows)-1:
                child(prop,'keepNext')
            for r in p.getElementsByTagName('w:r'):
                child(child(r,'rPr'),'sz',val=18)
for p in doc.getElementsByTagName('w:p'):
    text = ''.join(t.firstChild.data for t in p.getElementsByTagName('w:t') if t.firstChild)
    if text.startswith('Table ') or p.getElementsByTagName('w:drawing'):
        child(child(p,'pPr'),'keepNext')
    if text.startswith(('Table ','Figure ')):
        child(child(p,'pPr'),'keepLines')
        for r in p.getElementsByTagName('w:r'):
            child(child(r,'rPr'),'sz',val=20)
parts['word/document.xml'] = doc.toxml(encoding='UTF-8')
assert len(doc.getElementsByTagName('w:drawing'))==6
assert b'paper_new2_missing' not in parts['word/document.xml']
assert b'superscript' in parts['word/document.xml']
with ZipFile(word,'w',ZIP_DEFLATED) as target:
    for name,data in parts.items():
        target.writestr(name,data)

# %%
class VisibleText(HTMLParser):
    def handle_data(self,data):
        assert 'paper_new2_missing' not in data and '[@' not in data

page = html.read_text()
VisibleText().feed(page)
assert page.count('<img ')==6 and page.count('<table')==len(widths)
assert '<sup>2</sup>' in page and 'id="refs"' in page
