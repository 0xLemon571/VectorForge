"""Command line for the semantic-search application.

    python -m app.ingest                                   # once: build the index (see ingest.py)
    python -m app search "how do rockets reach orbit" -k 5 [--nprobe 8] [--exact] [--compare]
    python -m app shell                                    # interactive; type :help
    python -m app evaluate [--n-heldout 500] [--text-queries]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, TextIO

from app.ingest import DEFAULT_DIR
from app.search import SemanticSearch, format_response

HELP = """\
Type a sentence to search. Commands:
  :k N           number of results (now {k})
  :nprobe N      IVF lists probed per query (now {nprobe}); higher = slower, closer to exact
  :exact on|off  brute-force search instead of IVF (now {exact})
  :compare on|off  also run exact search and report the overlap (now {compare})
  :help  :quit"""


def compare_text(search: SemanticSearch, ivf, exact) -> str:
    return (f"  vs exact: {search.overlap(ivf, exact):.0%} of the IVF results are in the exact top-{len(exact.hits)}; "
            f"index search {ivf.search_ms:.2f} ms (IVF) vs {exact.search_ms:.2f} ms (exact)")


def run_shell(search: SemanticSearch, lines: Iterable[str], out: TextIO = sys.stdout,
              k: int = 5, nprobe: int = 8) -> None:
    """Read commands/queries from `lines` (any iterable, so tests can drive it)."""
    state = {"k": k, "nprobe": nprobe, "exact": False, "compare": False}
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        try:
            if line in (":quit", ":q", ":exit"):
                return
            if line == ":help":
                print(HELP.format(**{**state, "exact": "on" if state["exact"] else "off",
                                     "compare": "on" if state["compare"] else "off"}), file=out)
            elif line.startswith(":"):
                cmd, _, arg = line[1:].partition(" ")
                arg = arg.strip()
                if cmd in ("k", "nprobe"):
                    value = int(arg)
                    if value < 1:
                        raise ValueError(f":{cmd} must be >= 1")
                    state[cmd] = value
                elif cmd in ("exact", "compare"):
                    if arg not in ("on", "off"):
                        raise ValueError(f":{cmd} takes on or off")
                    state[cmd] = arg == "on"
                else:
                    raise ValueError(f"unknown command :{cmd} (try :help)")
                print(f"  {cmd} = {arg}", file=out)
            else:
                resp = search.search(line, state["k"], state["nprobe"], exact=state["exact"])
                print(format_response(resp), file=out)
                if state["compare"] and not state["exact"]:
                    print(compare_text(search, resp, search.search(line, state["k"], exact=True)), file=out)
        except ValueError as e:
            print(f"  error: {e}", file=out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m app", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DIR)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search", help="run one query")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--nprobe", type=int, default=8)
    s.add_argument("--exact", action="store_true", help="brute-force instead of IVF")
    s.add_argument("--compare", action="store_true", help="also run exact search and report overlap")
    sub.add_parser("shell", help="interactive search")
    e = sub.add_parser("evaluate", help="held-out recall/latency on real embeddings; writes app/results/")
    e.add_argument("--n-heldout", type=int, default=500)
    e.add_argument("--text-queries", action="store_true", help="also run the hand-written queries (loads the model)")
    e.add_argument("--repeats", type=int, default=5)
    a = p.parse_args(argv)

    try:
        if a.cmd == "evaluate":
            from app.evaluate import run

            result = run(a.data_dir, n_heldout=a.n_heldout, text_queries=a.text_queries, repeats=a.repeats)
            print(Path("app/results/summary.md").read_text())
            return 0
        search = SemanticSearch.load(a.data_dir)
        search.warmup()  # untimed: model load and first-call effects would distort the reported ms
        if a.cmd == "shell":
            print(f"{len(search.docs):,} posts loaded. Type a sentence, or :help")
            run_shell(search, iter(lambda: input("> "), None) if sys.stdin.isatty() else sys.stdin)
            return 0
        resp = search.search(a.query, a.k, a.nprobe, exact=a.exact)
        print(format_response(resp))
        if a.compare and not a.exact:
            print(compare_text(search, resp, search.search(a.query, a.k, exact=True)))
        return 0
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except (EOFError, KeyboardInterrupt):
        return 0


if __name__ == "__main__":
    sys.exit(main())
