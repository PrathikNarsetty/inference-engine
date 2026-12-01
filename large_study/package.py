"""Package measurements, figures and the source needed to reproduce them."""
from pathlib import Path
import hashlib
from zipfile import ZipFile, ZIP_DEFLATED

from results import OUT
from brief import build

def package():
    pdf = build()
    files = [Path(name) for name in (
        "large_modal.py", "modal_gpu.py", "modal_tools/export_gpt2.py",
        "study/plan.py", "cuda/smoke.cu",
    )]
    files += sorted(Path("large_study").glob("*.py"))
    files += sorted(p for p in Path("study/linear_traversal").glob("*") if p.is_file())
    files += [Path("large_study/report-requirements.txt"), pdf]
    files += sorted(OUT.glob("*.json")) + sorted(OUT.glob("*.csv"))
    files += sorted((OUT / "figures").glob("*.png"))
    target = OUT / "GPT-2 Large raw results.zip"
    with ZipFile(target, "w", ZIP_DEFLATED) as bundle:
        for path in files:
            bundle.write(path, path.as_posix())
        bundle.write("large_study/REPRODUCE.md", "REPRODUCE.md")
        bundle.writestr("MANIFEST.sha256", "".join(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.as_posix()}\n" for path in files
        ))
    with ZipFile(target) as bundle:
        assert bundle.testzip() is None
    print(target)

if __name__ == "__main__":
    package()
