#!/usr/bin/env python3
"""Download the iHARP englacial-layer training set from the organizers' public Google Drive folder.

Standard library only, so it runs before the virtualenv exists and in Colab.

    python scripts/download_data.py --manifest data/manifest.txt --out data/train

Manifest: one line per pair, `stem raw_id raw_bytes mask_id mask_bytes`.
Files go to <out>/Raw-Images/<stem>.png and <out>/Expert-Mask-Images/<stem>.png.

Each file is checked for the PNG signature and for the exact byte size in the manifest.
If Google answers with an HTML page (quota, sign-in or a bot check) the script stops at
once with exit code 2 and does not try to get around it.
"""
import argparse
import os
import sys
import time
import urllib.error
import urllib.request

PNG_SIG = b"\x89PNG\r\n\x1a\n"
URL = "https://drive.google.com/uc?export=download&id={id}"


class HtmlInsteadOfPng(Exception):
    pass


def file_ok(path, size):
    if not os.path.isfile(path) or os.path.getsize(path) != size:
        return False
    with open(path, "rb") as f:
        return f.read(8) == PNG_SIG


def fetch(file_id, timeout=60):
    req = urllib.request.Request(URL.format(id=file_id), headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # follows redirects
        ctype = resp.headers.get("Content-Type", "")
        body = resp.read()
    head = body[:512].lstrip().lower()
    if "text/html" in ctype.lower() or head.startswith(b"<!doctype") or head.startswith(b"<html"):
        raise HtmlInsteadOfPng("Content-Type=%r, first bytes=%r" % (ctype, body[:200]))
    return body


def download_one(file_id, path, size, retries, pause):
    """Returns 'skip' or 'ok'. Raises on HTML or after the retries are used up."""
    if file_ok(path, size):
        return "skip"
    last = None
    for attempt in range(1, retries + 1):
        try:
            body = fetch(file_id)
            if body[:8] != PNG_SIG:
                raise ValueError("not a PNG (first bytes %r)" % body[:16])
            if len(body) != size:
                raise ValueError("size %d != manifest %d" % (len(body), size))
            tmp = path + ".part"
            with open(tmp, "wb") as f:
                f.write(body)
            os.replace(tmp, path)
            return "ok"
        except HtmlInsteadOfPng:
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError, OSError) as e:
            last = e
            print("    attempt %d/%d failed: %s" % (attempt, retries, e), flush=True)
            time.sleep(pause * 3 * attempt)
    raise RuntimeError("gave up after %d attempts: %s" % (retries, last))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True, help="directory that will hold Raw-Images/ and Expert-Mask-Images/")
    ap.add_argument("--pause", type=float, default=1.0, help="seconds between requests")
    ap.add_argument("--retries", type=int, default=4)
    args = ap.parse_args()

    raw_dir = os.path.join(args.out, "Raw-Images")
    mask_dir = os.path.join(args.out, "Expert-Mask-Images")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)

    rows = []
    with open(args.manifest) as f:
        for line in f:
            p = line.split()
            if len(p) == 5:
                rows.append((p[0], p[1], int(p[2]), p[3], int(p[4])))
    print("manifest: %d pairs" % len(rows), flush=True)

    n_ok = n_skip = 0
    failed = []
    for i, (stem, rid, rsize, mid, msize) in enumerate(rows, 1):
        for kind, fid, size, d in (("raw", rid, rsize, raw_dir), ("mask", mid, msize, mask_dir)):
            path = os.path.join(d, stem + ".png")
            try:
                status = download_one(fid, path, size, args.retries, args.pause)
            except HtmlInsteadOfPng as e:
                print("STOP: Google returned an HTML page instead of a PNG for %s (%s): %s" % (stem, kind, e))
                print("downloaded %d, already present %d, failed %d" % (n_ok, n_skip, len(failed)))
                return 2
            except RuntimeError as e:
                print("[%2d/%d] %s %-4s FAILED: %s" % (i, len(rows), stem, kind, e), flush=True)
                failed.append((stem, kind))
                continue
            if status == "ok":
                n_ok += 1
                print("[%2d/%d] %s %-4s ok (%d bytes)" % (i, len(rows), stem, kind, size), flush=True)
                time.sleep(args.pause)
            else:
                n_skip += 1
    print("downloaded %d, already present %d, failed %d" % (n_ok, n_skip, len(failed)))
    for stem, kind in failed:
        print("  failed: %s %s" % (stem, kind))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
