"""Builds kore-query.zip from package/ (query.py is refreshed first).

Replaces the ad-hoc rezip flow. Run:  python build_zip.py
Sets the unix executable bit on run.sh inside the zip — required by the
Lambda Web Adapter, and lost by naive zipping on Windows.
"""

import os
import shutil
import zipfile

EXECUTABLE = {"run.sh"}


def main() -> None:
    shutil.copyfile("query.py", os.path.join("package", "query.py"))
    count = 0
    with zipfile.ZipFile("kore-query.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for dirpath, _dirnames, filenames in os.walk("package"):
            for fn in sorted(filenames):
                full = os.path.join(dirpath, fn)
                rel = os.path.relpath(full, "package").replace(os.sep, "/")
                info = zipfile.ZipInfo.from_file(full, rel)
                info.compress_type = zipfile.ZIP_DEFLATED
                mode = 0o755 if rel in EXECUTABLE else 0o644
                info.external_attr = (0o100000 | mode) << 16
                with open(full, "rb") as fh:
                    zf.writestr(info, fh.read())
                count += 1
    print(f"wrote {count} entries to kore-query.zip")


if __name__ == "__main__":
    main()
