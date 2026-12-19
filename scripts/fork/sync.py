#!/usr/bin/env python3
"""Upstream changes to the originals of the fork's copies (copies.txt).

    sync.py                         commits upstream made to each original since the copy's commit
    sync.py --diff [copy ...]       the same as one diff per original
    sync.py --mark <commit> copy..  record that the copies have every upstream change up to <commit>
    sync.py --ref <ref>             the upstream ref to compare with (default: github.com/master, else origin/master)
    sync.py --seams [--since REF]   where upstream edited the same lines the fork edited in its own files
    sync.py --seams --path PREFIX   only the seams under PREFIX (repeatable)

copies.txt has one line per copy: copy, original, commit, component and, optionally, a line range of the original
in the form git log -L takes (/start-regex/,/end-regex/) when the copy holds only a part of it.

--seams answers a different question than the list above: the fork's own files cannot conflict, but the lines it
patched inside upstream files can. It compares the line ranges of both sides in the coordinates of the merge base, so
a file both sides edited far apart stays out of the report. The default --since is the merge base of HEAD and the
upstream ref, which is the upstream commit of the last merge, so there is nothing to keep up to date. A seam with no
conflict is the interesting case: git merges it silently, and "silently" is what has to be read here.

Run `git fetch <remote> master` first. Nothing here changes a source file: porting a change into a copy is done by
hand, then --mark records it.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

SRC_SUFFIX = (".c", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".inc", ".comp", ".py")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIST = HERE / "copies.txt"


def git(*args, check=True):
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    if check and r.returncode != 0:
        sys.exit(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


def read_list():
    rows = []
    for line in LIST.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            parts = line.split(None, 4)
            # an optional fifth column limits the original to a line range, as git log -L takes it
            rows.append(parts + [""] * (5 - len(parts)))
    return rows


def default_ref():
    for ref in ("github.com/master", "upstream/master", "origin/master"):
        if subprocess.run(["git", "rev-parse", "--verify", "-q", ref], cwd=ROOT, capture_output=True).returncode == 0:
            return ref
    sys.exit("no upstream ref found, pass --ref")


def mark(rows, commit, copies):
    full = git("rev-parse", "--short=9", commit).strip()
    lines = LIST.read_text(encoding="utf-8").splitlines(keepends=True)
    hit = set()
    for i, line in enumerate(lines):
        parts = line.split()
        if len(parts) >= 4 and not line.lstrip().startswith("#") and parts[0] in copies:
            lines[i] = line.replace(parts[2], full.ljust(len(parts[2])), 1)
            hit.add(parts[0])
    missing = set(copies) - hit
    if missing:
        sys.exit(f"not in copies.txt: {' '.join(sorted(missing))}")
    LIST.write_text("".join(lines), encoding="utf-8")
    print(f"marked {len(hit)} copies at {full}")


HUNK = re.compile(r"@@ -(\d+)(?:,(\d+))? \+")


def edited(rev_a, rev_b):
    return {f.strip() for f in git("diff", "--name-only", rev_a, rev_b).splitlines() if f.strip()}


def old_ranges(rev_a, rev_b, path):
    """the line ranges the diff rev_a..rev_b touches, counted in rev_a, where both sides start"""
    out = []
    for line in git("diff", "-U0", "--no-color", rev_a, rev_b, "--", path).splitlines():
        m = HUNK.match(line)
        if not line.startswith("@@") or not m:
            continue
        start = int(m.group(1))
        count = int(m.group(2)) if m.group(2) is not None else 1
        if start:  # 0 means the file is new on one side, it has no lines to overlap on
            out.append((start, start + max(count - 1, 0)))
    return out


def upstream_log(since, ref, path, span):
    out = git("log", "--oneline", "--no-patch", "-L", f"{span[0]},{span[1]}:{path}", f"{since}..{ref}",
              check=False).strip()
    return out.splitlines() if out else []


def conflicts(ref):
    """the files git itself will ask about, so the report can tell them from the ones it merges on its own"""
    out = git("merge-tree", "--write-tree", "--name-only", "HEAD", ref, check=False).splitlines()
    hit = set()
    for line in out[1:]:  # the first line is the id of the written tree, the names follow until a blank one
        if not line.strip():
            break
        hit.add(line.strip())
    # a version of git without --name-only leaves only the messages to read
    for line in out:
        m = re.search(r"Merge conflict in (.*)$", line) or \
            re.search(r"^CONFLICT \([^)]*\): (\S+) (?:deleted|added|renamed) in", line)
        if m:
            hit.add(m.group(1).strip())
    return hit


def seams(ref, since, prefixes):
    since = since or git("merge-base", "HEAD", ref).strip()[:9]
    ours = {f for f in edited(since, "HEAD") if f.endswith(SRC_SUFFIX)}
    theirs = {f for f in edited(since, ref) if f.endswith(SRC_SUFFIX)}
    if prefixes:
        ours = {f for f in ours if any(f.startswith(p) for p in prefixes)}
    both = sorted(ours & theirs)

    conf = conflicts(ref)
    rows = []
    for path in both:
        theirs_spans = old_ranges(since, ref, path)
        moved = max((b - a for a, b in theirs_spans), default=0) > 400  # one hunk over a function block: a rewrite
        hits = []
        for mine in old_ranges(since, "HEAD", path):
            for theirs_span in theirs_spans:
                if max(mine[0], theirs_span[0]) <= min(mine[1], theirs_span[1]):
                    hits.append((mine, theirs_span))
                    break
        if hits:
            rows.append((path, hits, moved))

    silent = [r for r in rows if r[0] not in conf]
    print(f"seams: {len(both)} files edited by both sides since {since[:9]}, {len(rows)} of them overlap")
    print(f"git will ask about {len(conf)} files in all, {len(silent)} of the overlaps merge without a question\n")
    for path, hits, moved in sorted(rows, key=lambda r: (r[0] in conf, -len(r[1]))):
        kind = "rewritten by upstream" if moved else ("conflict" if path in conf else "silent")
        print(f"{path}  ({kind}, {len(hits)} seam{'' if len(hits) == 1 else 's'})")
        if moved:
            continue  # every seam overlaps one big hunk, listing them says nothing a diff of the file does not
        for mine, theirs_span in hits[:6]:
            print(f"  ours {mine[0]}-{mine[1]}  upstream {theirs_span[0]}-{theirs_span[1]}")
            for c in upstream_log(since, ref, path, mine)[:4]:
                print(f"    {c}")
    print("\noverlapping lines only. a seam also breaks when upstream changes what our seam calls, not where it sits:")
    print("read the files above by hand, and run sync.py for the copies, which git cannot conflict at all")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref")
    ap.add_argument("--diff", action="store_true")
    ap.add_argument("--mark", metavar="COMMIT")
    ap.add_argument("--seams", action="store_true", help="our in-place edits against the same lines upstream edited")
    ap.add_argument("--since", help="the upstream commit to count from (default: the merge base of HEAD and --ref)")
    ap.add_argument("--path", action="append", default=[], help="only seams under this path, repeatable")
    ap.add_argument("copies", nargs="*")
    a = ap.parse_args()
    rows = read_list()
    if a.mark:
        mark(rows, a.mark, a.copies)
        return
    ref = a.ref or default_ref()
    if a.seams:
        seams(ref, a.since, a.path)
        return
    for copy, original, commit, component, lines in rows:
        if a.copies and copy not in a.copies:
            continue
        if lines:
            out = git("log", "-L", f"{lines}:{original}", "--oneline", "-s", "--no-merges", f"{commit}..{ref}")
            log = "\n".join(x for x in out.splitlines() if x[:1].isalnum() and " " in x and len(x.split()[0]) >= 7).strip()
        else:
            log = git("log", "--oneline", "--no-merges", f"{commit}..{ref}", "--", original).strip()
        print(f"{copy} <- {original} ({component}, at {commit}): " + (f"{len(log.splitlines())} upstream commits" if log else "up to date"))
        if log and not a.diff:
            print("    " + log.replace("\n", "\n    "))
        if log and a.diff:
            print(git("log", "-L", f"{lines}:{original}", "--no-merges", f"{commit}..{ref}") if lines
                  else git("diff", commit, ref, "--", original))


if __name__ == "__main__":
    main()
