#!/usr/bin/env python3
"""bundle_macos.py — make a self-contained macOS OpenSplat folder for redistribution.

Copies every non-system dylib the binary needs (transitively) into <dest>/lib, points all
references at @rpath, sets the binary's rpath to @executable_path/lib (dylibs: @loader_path),
ad-hoc re-signs everything, then fails if any absolute non-system path is left.

Usage:
  scripts/bundle_macos.py <opensplat> <default.metallib> <dest-dir> <lib-search-dir>...

Example (LibTorch first, then Homebrew):
  scripts/bundle_macos.py build/pkg/out/opensplat output/default.metallib dist/opensplat \\
      build/libtorch/lib /opt/homebrew/lib

Build the binary with -DCMAKE_EXE_LINKER_FLAGS=-Wl,-dead_strip_dylibs so unused OpenCV
modules (highgui, videoio, ...) are not pulled in.
"""
import os
import shutil
import subprocess
import sys

SYSTEM = ("/usr/lib/", "/System/")


def out(*cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def refs(path):
    """Load commands of `path` (for a dylib this skips its own install id)."""
    lines = out("otool", "-L", path).splitlines()[1:]
    found = [l.strip().split(" (")[0] for l in lines]
    own = os.path.basename(path)
    return [r for r in found if not (path.endswith(".dylib") and os.path.basename(r) == own)]


def rpaths(path):
    lines = out("otool", "-l", path).splitlines()
    return [lines[i + 2].split()[1] for i, l in enumerate(lines) if "LC_RPATH" in l]


def locate(ref, origin, search):
    """Resolve `ref` as dyld would for the file originally at `origin`: its own rpaths
    (@loader_path = origin's directory) first, then the given search dirs."""
    if not ref.startswith("@"):
        return ref
    name = ref.split("/", 1)[1] if ref.startswith("@rpath/") else os.path.basename(ref)
    here = os.path.dirname(origin)
    own = [rp.replace("@loader_path", here).replace("@executable_path", here) for rp in rpaths(origin)]
    for d in [here] + own + search:
        cand = os.path.join(d, name)
        if os.path.exists(cand):
            return cand
    sys.exit(f"cannot resolve {ref} in {search}")


def main():
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    binary, metallib, dest, search = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    lib = os.path.join(dest, "lib")
    if os.path.exists(lib):
        shutil.rmtree(lib)
    os.makedirs(lib)
    exe = os.path.join(dest, "opensplat")
    shutil.copy2(binary, exe)
    shutil.copy2(metallib, os.path.join(dest, "default.metallib"))

    todo, files = [(exe, os.path.realpath(binary))], [exe]
    while todo:
        f, origin = todo.pop()
        for r in refs(f):
            if r.startswith(SYSTEM):
                continue
            name = os.path.basename(r)
            target = os.path.join(lib, name)
            if not os.path.exists(target):
                src = os.path.realpath(locate(r, origin, search))
                shutil.copyfile(src, target)
                os.chmod(target, 0o755)
                todo.append((target, src))
                files.append(target)

    for f in files:
        args = []
        for r in refs(f):
            if not r.startswith(SYSTEM) and r != "@rpath/" + os.path.basename(r):
                args += ["-change", r, "@rpath/" + os.path.basename(r)]
        want = "@executable_path/lib" if f == exe else "@loader_path"
        have = rpaths(f)
        for rp in have:
            if rp != want:
                args += ["-delete_rpath", rp]
        if want not in have:
            args += ["-add_rpath", want]
        if f != exe:
            args += ["-id", "@rpath/" + os.path.basename(f)]
        subprocess.run(["install_name_tool", *args, f], check=True, capture_output=True)

    for f in files[1:] + [exe]:  # dylibs before the binary that depends on them
        out("codesign", "-f", "-s", "-", f)

    leaks = [(f, r) for f in files for r in refs(f) + rpaths(f)
             if r.startswith("/") and not r.startswith(SYSTEM)]
    if leaks:
        sys.exit("absolute paths left:\n" + "\n".join(f"{f}: {r}" for f, r in leaks))
    size = sum(os.path.getsize(f) for f in files)
    print(f"bundled {len(files) - 1} dylibs, {size / 1e6:.0f} MB total -> {dest}")


if __name__ == "__main__":
    main()
