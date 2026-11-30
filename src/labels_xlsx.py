"""Typed label export from original client CSV, using a blank workbook layout."""
from pathlib import Path
import zipfile,re,html
from xlsx_stream import sheet_path


def write_labels(template,target,ids,labels):
    target=Path(target);temp=target.with_suffix('.xlsx.part')
    with zipfile.ZipFile(template) as z,zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as out:
        member=sheet_path(z,'y');text=z.read(member).decode('utf-8')
        m=re.search(r'<(?P<p>\w+:)?sheetData\b[^>]*>',text);p=m.group('p') or '';end=re.search(r'</'+p+r'sheetData\s*>',text)
        header=text[:m.end()];header=re.sub(r'(<(?:\w+:)?dimension\s+ref=")[^"]+("\s*/>)',r'\g<1>A1:B'+str(len(ids)+1)+r'\2',header)
        row=re.search(r'<'+p+r'row\b[^>]*\br="1"[^>]*>.*?</'+p+r'row>',text[m.end():end.start()],re.S)
        for name in z.namelist():
            if name!=member:out.writestr(name,z.read(name))
        with out.open(member,'w') as stream:
            stream.write((header+row.group()).encode())
            for i,(cid,label) in enumerate(zip(ids,labels),2):
                assert int(label) in [0,1]
                stream.write((f'<{p}row r="{i}"><{p}c t="inlineStr"><{p}is><{p}t>{html.escape(str(cid))}</{p}t></{p}is></{p}c><{p}c><{p}v>{int(label)}</{p}v></{p}c></{p}row>').encode())
            stream.write(text[end.start():].encode())
    temp.replace(target)
