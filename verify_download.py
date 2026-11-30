"""Verify the published Release asset hashes without loading models or Excel."""
from pathlib import Path
import json,hashlib,argparse


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--assets',type=Path,default=Path('data'));a=ap.parse_args()
    manifest=json.loads((Path(__file__).resolve().parent/'RELEASE_MANIFEST.json').read_text(encoding='utf-8'))
    for name,ref in manifest['assets'].items():
        p=a.assets/name
        if not p.exists():print('Not downloaded:',name);continue
        h=hashlib.sha256()
        with p.open('rb') as stream:
            for b in iter(lambda:stream.read(4*1024*1024),b''):h.update(b)
        assert h.hexdigest()==ref['sha256'],name
        print('Verified:',name)


if __name__=='__main__':main()
