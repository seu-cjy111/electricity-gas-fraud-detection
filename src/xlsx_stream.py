"""Stream the full dataset into an Artifact Tool-authored workbook template.

The authoring engine has no streaming XLSX export API. The existing template
owns sheets, styles, dictionary, freeze panes and notes; only its X data body
is filled through bounded-memory OpenXML streaming for221million values.
"""
from pathlib import Path
import argparse,json,re,zipfile,time,html
import xml.etree.ElementTree as ET
import numpy as np


def sheet_path(z,name):
    ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
    book=ET.fromstring(z.read('xl/workbook.xml'));sheet=next(s for s in book.find('s:sheets',ns) if s.attrib['name']==name)
    rid=sheet.attrib['{'+ns['r']+'}id'];rels=ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
    target=next(r.attrib['Target'] for r in rels if r.attrib['Id']==rid)
    return target.lstrip('/') if target.startswith('/') else 'xl/'+target


def export(template,target,arrays,ids,progress_file=None):
    assert len(ids)==len(arrays[0]) and sum(a.shape[1] for a in arrays)==1636
    target=Path(target);temporary=target.with_suffix('.xlsx.part');start=time.monotonic()
    with zipfile.ZipFile(template) as original,zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4,allowZip64=True) as out:
        member=sheet_path(original,'X');data=original.read(member).decode('utf-8')
        match=re.search(r'<(?P<prefix>\w+:)?sheetData\b[^>]*>',data);assert match
        prefix=match.group('prefix') or '';end=re.search(r'</'+prefix+r'sheetData\s*>',data)
        header=data[:match.end()];footer=data[end.start():]
        header=re.sub(r'(<(?:\w+:)?dimension\s+ref=")[^"]+("\s*/>)',r'\g<1>A1:BJY'+str(len(ids)+1)+r'\2',header)
        first=re.search(r'<'+prefix+r'row\b[^>]*\br="1"[^>]*>.*?</'+prefix+r'row>',data[match.end():end.start()],re.S)
        assert first
        for name in original.namelist():
            if name!=member:out.writestr(name,original.read(name))
        with out.open(member,'w',force_zip64=True) as stream:
            stream.write((header+first.group()).encode('utf-8'))
            for index,cid in enumerate(ids):
                parts=[f'<{prefix}row r="{index+2}"><{prefix}c t="inlineStr"><{prefix}is><{prefix}t>{html.escape(str(cid))}</{prefix}t></{prefix}is></{prefix}c>']
                for block in arrays:
                    for v in block[index]:
                        parts.append(f'<{prefix}c/>' if np.isnan(v) else f'<{prefix}c><{prefix}v>{float(v):.9g}</{prefix}v></{prefix}c>')
                parts.append(f'</{prefix}row>');stream.write(''.join(parts).encode('utf-8'))
                if index%5000==0:
                    state=dict(stage='writing_full_X',customers=index,total=len(ids),seconds=round(time.monotonic()-start,1))
                    print(json.dumps(state),flush=True)
                    if progress_file:Path(progress_file).write_text(json.dumps(state),encoding='utf-8')
            stream.write(footer.encode('utf-8'))
    temporary.replace(target);print('Full X workbook complete',target.stat().st_size,flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--here',type=Path,default=Path(__file__).resolve().parent);a=ap.parse_args();h=a.here
    info=json.loads((h/'full_info.json').read_text(encoding='utf-8'));arrays=[np.load(p,mmap_mode='r') for p in info['array_paths']]
    export(h/'X_template.xlsx',h/'release_data/X.xlsx',arrays,np.load(h/'client_ids.npy'),h/'progress.json')


if __name__=='__main__':main()
