"""Embed the current code and data in TrustworthinessDebt_Colab.ipynb.

Usage: python build_notebook.py           refresh the embedded copy after a code change
       python build_notebook.py --check   only test that the embedded copy is up to date"""
import base64
import glob
import hashlib
import io
import json
import os
import re
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
NOTEBOOK = os.path.join(HERE, "TrustworthinessDebt_Colab.ipynb")
PATTERNS = ["*.py", "requirements*.txt", "LICENSE", "tdebt/*.py", "tests/*.py", "data/*"]


def package():
    """Zip archive with fixed dates, so that equal files give an equal archive."""
    names = sorted({os.path.relpath(p, HERE).replace(os.sep, "/")
                    for q in PATTERNS for p in glob.glob(os.path.join(HERE, q)) if os.path.isfile(p)})
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for name in names:
            info = zipfile.ZipInfo(name, date_time=(2027, 1, 1, 0, 0, 0))
            with open(os.path.join(HERE, name), "rb") as f:
                z.writestr(info, f.read().replace(b"\r\n", b"\n"), compress_type=zipfile.ZIP_LZMA)
    return names, buffer.getvalue()


def main():
    names, data = package()
    values = {"PACKAGE": base64.b64encode(data).decode(), "PACKAGE_SHA256": hashlib.sha256(data).hexdigest()}
    with open(NOTEBOOK, encoding="utf-8") as f:
        nb = json.load(f)
    cell = next(c for c in nb["cells"] if "PACKAGE_SHA256 = " in "".join(c["source"]))
    old = "".join(cell["source"])
    new = old
    for key, value in values.items():
        new = re.sub(r'(?m)^%s = ".*"$' % key, lambda m: '%s = "%s"' % (key, value), new)
    if "--check" in sys.argv:
        print("embedded copy is up to date" if new == old else "embedded copy is OUT OF DATE: run python build_notebook.py")
        sys.exit(new != old)
    cell["source"] = new.splitlines(keepends=True)
    with open(NOTEBOOK, "w", encoding="utf-8", newline="\n") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print("embedded", len(names), "files,", len(values["PACKAGE"]) // 1024, "KB:", ", ".join(names))


if __name__ == "__main__":
    main()
