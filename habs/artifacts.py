"""Identités de sources et écritures atomiques des étapes reprenables."""
import hashlib
import json
from pathlib import Path


def file_hash(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''): digest.update(block)
    return digest.hexdigest()


def source_identity(path, *, full=False):
    path=Path(path); s=path.stat()
    return dict(path=str(path.resolve()),size=s.st_size,mtime_ns=s.st_mtime_ns,
                **({'sha256':file_hash(path)} if full else {}))


def write_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False))
    tmp.replace(path)
