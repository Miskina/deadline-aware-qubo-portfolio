"""Downloads the paper's data from its Zenodo record, checks it and unpacks it into the data folder. Needs no account.

    .venv/bin/python scripts/download_data.py                 everything
        [LINK] [--parts results processed ...] [--archives downloads] [--data data] [--keep]

Without LINK: the paper's record, version 1; before it is published, the draft's share link if the file .zenodo_link holds one (not in
git). LINK can be a DOI, a record's address or a share link in quotes. A share link's token is sent along and never printed.
A stopped download goes on where it was. An archive is checked before it is unpacked, every file while it is; the archives are deleted
afterwards unless --keep is given."""
import argparse
import shutil
import sys
import urllib.error
import urllib.request
from http.cookiejar import CookieJar
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import unpack_release

from qubo_portfolio import paths
from qubo_portfolio.data import archives

LISTS = (archives.ARCHIVES, *unpack_release.LISTS)
DOI = "10.5281/zenodo.25482285"      # version 1
DRAFT = paths.REPO / ".zenodo_link"
TRIES, BLOCK = 5, 1 << 20


class Record:
    """The files of a record. The link's own parameters (a draft's token) go with every request."""

    def __init__(self, link: str) -> None:
        if link.startswith("10."):
            link = f"https://doi.org/{link}"
        self.open = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar())).open
        try:
            with self.open(link, timeout=60) as page:   # a DOI leads to the record; a draft's link opens the session
                self.link = urlsplit(page.geturl())._replace(query=urlsplit(link).query)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise SystemExit(f"the record does not open ({getattr(e, 'code', type(e).__name__)}). Is the link complete, and in quotes? A draft's DOI works only once it is published.") from None

    def address(self, name: str) -> str:
        query = urlencode({**dict(parse_qsl(self.link.query)), "download": "1"})
        return urlunsplit((self.link.scheme, self.link.netloc, f"{self.link.path.rstrip('/')}/files/{name}", query, ""))

    def fetch(self, name: str, target: Path) -> None:
        """Into `target`; goes on after what an earlier try left in <target>.part."""
        part, problem = target.with_name(target.name + ".part"), ""
        for _ in range(TRIES):
            have = part.stat().st_size if part.exists() else 0
            request = urllib.request.Request(self.address(name), headers={"Range": f"bytes={have}-"} if have else {})
            try:
                with self.open(request, timeout=60) as r:
                    with open(part, "ab" if r.status == 206 else "wb") as f:
                        shutil.copyfileobj(r, f, BLOCK)
                        size = f.tell()
                    total = r.headers.get("Content-Range", "").rpartition("/")[2] if r.status == 206 else r.headers.get("Content-Length")
                if total and size != int(total):
                    problem = "the connection ended early"
                    continue
                part.replace(target)
                return
            except urllib.error.HTTPError as e:
                problem = f"the server answers {e.code}"
                if e.code == 416:     # nothing after what is there: start again
                    part.unlink()
                elif e.code < 500:
                    break
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                problem = type(e).__name__
        raise SystemExit(f"{name}: not downloaded; {problem}. Is the link complete, and in quotes?")


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("link", nargs="?")
    a.add_argument("--parts", nargs="+", default=[])
    a.add_argument("--archives", type=Path, default=paths.REPO / "downloads")
    a.add_argument("--data", type=Path, default=paths.DATA)
    a.add_argument("--keep", action="store_true")
    args = a.parse_args()
    record = Record(args.link or (DRAFT.read_text().strip() if DRAFT.exists() else "") or DOI)
    args.archives.mkdir(parents=True, exist_ok=True)
    for name in LISTS:
        record.fetch(name, args.archives / name)
    rows = {r["archive"].removesuffix(".tar.zst"): r for r in archives.read_rows(args.archives / archives.ARCHIVES)}
    if unknown := set(args.parts) - set(rows):
        raise SystemExit(f"no such part: {sorted(unknown)}; the parts are {sorted(rows)}")
    for part in args.parts or rows:
        r, target = rows[part], args.archives / rows[part]["archive"]
        if not target.exists():
            print(f"{part}: downloading {int(r['bytes']) / 1e6:,.0f} MB", flush=True)
            record.fetch(r["archive"], target)
        unpack_release.unpack_parts(args.archives, args.data, [part])
        if not args.keep:
            target.unlink()


if __name__ == "__main__":
    sys.exit(main())
