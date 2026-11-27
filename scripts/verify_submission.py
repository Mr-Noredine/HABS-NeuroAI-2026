"""Vérifie l'archive Git exacte, sans appel réseau ni soumission GPU."""
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile


def main():
    source=Path(__file__).resolve().parent.parent
    required=['process.py','noesis_trace/__init__.py','noesis_trace/extraction.py','noesis_trace/traces.py',
              'noesis_trace/protocole.py','noesis_trace/modele.py','noesis_trace/regles.py',
              'noesis_trace/pipeline.py','noesis_trace/signaux_gates.py','gates/extract.py',
              'tests/test_noesis_trace.py']
    with tempfile.TemporaryDirectory(prefix='habs-submission-') as name:
        temporary=Path(name);archive=temporary/'source.tar';unpacked=temporary/'source';unpacked.mkdir()
        with archive.open('wb') as stream:
            subprocess.run(['git','archive','--format=tar','HEAD'],cwd=source,stdout=stream,check=True)
        with tarfile.open(archive) as packed:
            packed.extractall(unpacked,filter='data')
        missing=[p for p in required if not (unpacked/p).is_file()]
        if missing: raise RuntimeError(f'Fichiers absents du commit soumis : {missing}')
        code='''from pathlib import Path
import json
import sys
import process
from noesis_trace.pipeline import __file__ as module_path
assert Path(module_path).resolve().is_relative_to(Path.cwd())
process.process(Path(sys.argv[1]),Path('out/preflight'))
status=json.loads(Path('out/preflight/status.json').read_text())
assert status['status']=='DEMO_ONLY',status
examples=json.loads(Path('out/preflight/sample_features.json').read_text())
assert examples and examples[0]['features']
print('Archive du commit : modules NOESIS-Trace et lecture BDF vérifiés')
'''
        # sample/ is intentionally export-ignore; it belongs to the checkout,
        # while every Python module and the config must come from the archive.
        subprocess.run([sys.executable,'-c',code,str(source/'sample')],cwd=unpacked,check=True,timeout=120)


if __name__=='__main__': main()
