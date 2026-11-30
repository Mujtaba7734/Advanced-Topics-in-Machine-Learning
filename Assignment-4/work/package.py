"""Build user-facing Kaggle input archives from this working folder."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

root=Path(__file__).resolve().parents[1]
outputs=root.parent/"outputs"
outputs.mkdir(exist_ok=True)
code=outputs/"Assignment-4-code.zip"
with ZipFile(code,"w",ZIP_DEFLATED) as archive:
    for name in ("pa4","tests","kaggle"):
        for path in (root/name).rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                archive.write(path,(Path("Assignment-4")/path.relative_to(root)).as_posix())
    for name in ("README.md","AUDIT.md","requirements.txt","monitor_kaggle.py","auto_repair_kaggle.py"):
        archive.write(root/name,(Path("Assignment-4")/name).as_posix())
assets=root/"work"/"atml-pa4-datasets"
asset_zip=outputs/"atml-pa4-datasets.zip"
with ZipFile(asset_zip,"w",ZIP_DEFLATED) as archive:
    for path in assets.rglob("*"):
        if path.is_file() and not any(part in (".git","__pycache__") for part in path.parts):
            archive.write(path,(Path("atml-pa4-datasets")/path.relative_to(assets)).as_posix())
print(code,code.stat().st_size)
print(asset_zip,asset_zip.stat().st_size)
