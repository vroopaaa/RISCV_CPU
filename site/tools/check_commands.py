#!/usr/bin/env python3
"""Runs the commands shown on cruda.html and demo.html exactly as written, in a
clone of the repo, the way a visitor would.

  python3 site/tools/check_commands.py CLONE_DIR

Every <pre class="cmd"> is run in page order with bash, from the clone's top
folder, unless it has data-skip (its value says why). Files a page offers for
download are put there first. Every <pre class="screen" data-shown> must appear
word for word in the output of the commands before it. Every <code class="call">
must compile as a call in a C program that includes nn.h. The log goes to
site/tools/measured/commands.txt.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
import check_site as cs  # noqa: E402


def main():
    clone = os.path.abspath(sys.argv[1])
    log, problems, ran = [], [], 0
    for page in ("cruda.html", "demo.html"):
        tree = cs.load(cs.SITE, page)
        if tree is None:
            problems.append(f"{page}: missing")
            continue
        output = ""
        calls = []
        for element in tree.walk():
            classes = element.attrs.get("class", "").split()
            if element.tag == "a" and "download" in element.attrs:
                shutil.copy(os.path.join(cs.SITE, element.attrs["href"]), clone)
            if element.tag == "code" and "call" in classes:
                calls.append(element.text())
            if element.tag == "pre" and "cmd" in classes:
                command = element.text().strip("\n")
                if "data-skip" in element.attrs:
                    log.append(f"$ {command}\n(not run: {element.attrs['data-skip']})\n")
                    continue
                start = time.time()
                result = subprocess.run(["bash", "-e", "-c", command], cwd=clone, text=True,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                ran += 1
                output += result.stdout
                log.append(f"$ {command}\n{result.stdout}(exit code {result.returncode}, {time.time() - start:.0f} s)\n")
                print(f"{'ok  ' if result.returncode == 0 else 'FAIL'} {command.splitlines()[0]}")
                if result.returncode != 0:
                    problems.append(f"{page}: {command.splitlines()[0]} ended with exit code {result.returncode}")
            if element.tag == "pre" and "data-shown" in element.attrs:
                if element.text().strip("\n") not in output:
                    problems.append(f"{page}: the output shown as {element.text().strip()[:40]!r}… was not printed")
        if calls:
            problems += check_calls(page, calls)
    with open(os.path.join(cs.TOOLS, "measured", "commands.txt"), "w", encoding="utf-8") as f:
        f.write(f"The commands of cruda.html and demo.html, run in a fresh clone at commit {cs.REF}.\n\n" + "\n".join(log))
    for problem in problems:
        print(problem)
    print(f"{ran} commands run, {len(problems)} problem(s)")
    return 1 if problems or not ran else 0


def check_calls(page, calls):
    body = "\n".join(f"    {call}" for call in calls)
    source = ('#include "nn.h"\nextern int8_t X[], W[], Y[], A[], B[], S[], P[], gamma[];\n'
              "extern int32_t bias[], beta[];\nextern uint16_t exp_table[];\nextern int8_t table[];\n"
              f"void calls(uint32_t M, uint32_t K, uint32_t N, uint32_t rows, uint32_t cols, uint32_t shift) {{\n{body}\n}}\n")
    with tempfile.NamedTemporaryFile("w", suffix=".c") as f:
        f.write(source)
        f.flush()
        result = subprocess.run(["riscv64-unknown-elf-gcc", "-march=rv32im", "-mabi=ilp32", "-Wall", "-Wextra", "-Werror",
                                 "-fsyntax-only", "-fno-builtin", "-I", os.path.join(cs.REPO, "CRUDA/include"), f.name],
                                capture_output=True, text=True)
    if result.returncode != 0:
        return [f"{page}: an example call does not compile:\n{result.stderr}"]
    print(f"ok   {len(calls)} example calls compile")
    return []


if __name__ == "__main__":
    sys.exit(main())
