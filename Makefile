.PHONY: smoke pe analysis all verify

smoke:
	bash scripts/run_all.sh smoke

pe:
	bash scripts/run_all.sh pe

analysis:
	bash scripts/run_all.sh analysis

all:
	bash scripts/run_all.sh all

verify:
	python -c "import json,hashlib,pathlib; m=json.loads(pathlib.Path('configs/artifact_manifest.json').read_text()); bad=[k for k,v in m['files'].items() if not pathlib.Path(k).exists() or hashlib.sha256(pathlib.Path(k).read_bytes()).hexdigest()!=v['sha256']]; print('MANIFEST OK:',len(m['files']),'files verified') if not bad else (_ for _ in ()).throw(SystemExit(f'MISMATCH: {bad}'))"
