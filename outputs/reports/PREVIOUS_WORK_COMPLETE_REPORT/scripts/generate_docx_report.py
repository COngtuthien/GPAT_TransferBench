from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from report_content import content, pandoc, OUT

def main():
    with TemporaryDirectory() as directory:
        tmp=Path(directory)/'pandoc.docx'
        pandoc(['--from=markdown','--to=docx','--toc','--toc-depth=1','--resource-path=.',f'--output={tmp}'],content())
        doc=Document(tmp)
    # A cached link list remains useful in readers that do not refresh fields.
    toc=doc.element.body.xpath('./w:sdt/w:sdtContent')[0]
    field_paragraph=toc.findall(qn('w:p'))[1]
    field_run=field_paragraph.find(qn('w:r'))
    end=next(x for x in field_run.findall(qn('w:fldChar')) if x.get(qn('w:fldCharType'))=='end')
    field_run.remove(end)
    for heading in (p for p in doc.paragraphs if p.style.style_id=='Heading1'):
        anchor=heading._p.getprevious().get(qn('w:name'))
        assert anchor
        para=OxmlElement('w:p')
        props=OxmlElement('w:pPr')
        spacing=OxmlElement('w:spacing')
        spacing.set(qn('w:after'),'80')
        props.append(spacing)
        para.append(props)
        link=OxmlElement('w:hyperlink')
        link.set(qn('w:anchor'),anchor)
        run=OxmlElement('w:r')
        rpr=OxmlElement('w:rPr')
        color=OxmlElement('w:color')
        color.set(qn('w:val'),'126575')
        rpr.append(color)
        run.append(rpr)
        label=OxmlElement('w:t')
        label.text=heading.text
        run.append(label)
        link.append(run)
        para.append(link)
        toc.append(para)
    end_paragraph=OxmlElement('w:p')
    end_run=OxmlElement('w:r')
    end_run.append(end)
    end_paragraph.append(end_run)
    toc.append(end_paragraph)
    section=doc.sections[0]
    section.page_width=Cm(21)
    section.page_height=Cm(29.7)
    section.left_margin=section.right_margin=section.top_margin=section.bottom_margin=Cm(2.5)
    page_number=OxmlElement('w:fldSimple')
    page_number.set(qn('w:instr'),' PAGE ')
    footer=section.footer.paragraphs[0]
    footer._p.append(page_number)
    footer.alignment=2
    update=OxmlElement('w:updateFields')
    update.set(qn('w:val'),'true')
    doc.settings.element.append(update)
    for style in doc.styles:
        if style.type==1:
            style.font.name='Times New Roman'
            style.font.size=Pt(11)
    normal=doc.styles['Normal']
    normal.paragraph_format.line_spacing=1.17
    normal.paragraph_format.space_after=Pt(6)
    for name,size in [('Title',30),('Subtitle',16),('Heading 1',18),('Heading 2',14)]:
        style=doc.styles[name]
        style.font.size=Pt(size)
        style.font.color.rgb=RGBColor.from_string('18374D')
        style.paragraph_format.keep_with_next=True
    doc.styles['Heading 1'].paragraph_format.page_break_before=True
    for style in doc.styles:
        if style.style_id in ('Caption','ImageCaption','TableCaption'):
            style.font.size=Pt(9)
            style.paragraph_format.keep_with_next=False
    for p in doc.paragraphs:
        if p.text.startswith('T') and p.text[1:3].isdigit() and p.text[3:4]=='.':
            p.paragraph_format.keep_with_next=True
            p.paragraph_format.space_before=Pt(9)
        if p._p.xpath('.//w:drawing'):
            p.alignment=1
            p.paragraph_format.keep_with_next=True
    for shape in doc.inline_shapes:
        ratio=min(1,Cm(15.8)/shape.width,Cm(18.8)/shape.height)
        shape.width=int(shape.width*ratio)
        shape.height=int(shape.height*ratio)
    def section_break(wide):
        p=OxmlElement('w:p')
        props=OxmlElement('w:pPr')
        sect=deepcopy(section._sectPr)
        typ=OxmlElement('w:type')
        typ.set(qn('w:val'),'nextPage')
        sect.insert(2,typ)
        if wide:
            sz=sect.find(qn('w:pgSz'))
            sz.set(qn('w:w'),'16838')
            sz.set(qn('w:h'),'11906')
            sz.set(qn('w:orient'),'landscape')
        props.append(sect)
        p.append(props)
        return p
    for table in doc.tables:
        cols=len(table.columns)
        if cols>=9:
            table._tbl.getprevious().getprevious().addprevious(section_break(False))
            table._tbl.getnext().addnext(section_break(True))
            for col in table.columns:
                col.width=Cm(24.7/cols)
        for j,row in enumerate(table.rows):
            trPr=row._tr.get_or_add_trPr()
            trPr.append(OxmlElement('w:cantSplit'))
            if j==0 and trPr.find(qn('w:tblHeader')) is None:
                trPr.append(OxmlElement('w:tblHeader'))
            for cell in row.cells:
                if cols>=9:
                    cell.width=Cm(24.7/cols)
                shade=OxmlElement('w:shd')
                shade.set(qn('w:fill'),'18374D' if j==0 else ('F0F5F8' if j%2==0 else 'FFFFFF'))
                cell._tc.get_or_add_tcPr().append(shade)
                for p in cell.paragraphs:
                    p.paragraph_format.space_after=Pt(3)
                    p.paragraph_format.space_before=Pt(2)
                    p.paragraph_format.line_spacing=1.08
                    for r in p.runs:
                        r.font.size=Pt(8 if cols>=7 else 9)
                        if j==0:
                            r.bold=True
                            r.font.color.rgb=RGBColor.from_string('FFFFFF')
    doc.core_properties.title='GPAT-TransferBench v1.0 — Complete previous-work scientific results compendium'
    doc.core_properties.subject='Audited previous-work detector and generator results'
    doc.save(OUT/'Previous_Work_Complete_Report.docx')

if __name__=='__main__':
    main()
