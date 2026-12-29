"""Organize all 26 original assignment files without changing source bytes."""
from pathlib import Path
import hashlib
import json


def main():
    root=Path.cwd()
    source=root/'archive/original-project'
    inventory=json.loads((root/'docs/original-artifacts-manifest.json').read_text())
    records=[];plan=[]
    for item in inventory['files']:
        relative=Path(item['original_relative_path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise SystemExit('Invalid original manifest path; nothing copied.')
        original=source/relative
        if not original.is_file() or hashlib.sha256(original.read_bytes()).hexdigest()!=item['sha256']:
            raise SystemExit(f'Original changed or missing: {relative}; nothing copied.')
        mapped=Path('editor/launch.json') if relative.as_posix()=='.vscode/launch.json' else relative
        destination=Path('artifacts/original')/mapped
        target=root/destination
        if target.exists() and (not target.is_file() or target.read_bytes()!=original.read_bytes()):
            raise SystemExit(f'Existing destination differs: {destination}; nothing copied.')
        plan.append((original,target))
        records.append({**item,'organized_relative_path':destination.as_posix(),
                        'disposition':'byte-preserved original course artifact'})
    manifest={'files':records,'original_file_count':len(records),
              'editor_mapping':'Original .vscode/launch.json is stored as editor/launch.json to avoid local-editor ignore rules.'}
    text=json.dumps(manifest,indent=2)+'\n'
    manifest_path=root/'docs/organized-originals-manifest.json'
    if manifest_path.exists() and manifest_path.read_text()!=text:
        raise SystemExit('Existing organized manifest differs; nothing copied.')
    copied=0
    for original,target in plan:
        if not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(original.read_bytes());target.chmod(0o644);copied+=1
    manifest_path.write_text(text,encoding='utf-8')
    print(f'Original files inventoried: {len(records)}; newly copied: {copied}.')
    print('Original archive remains unchanged. Historical artifact bytes match their SHA-256 records.')


if __name__=='__main__':main()
