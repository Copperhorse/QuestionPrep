#!/usr/bin/env python3
"""
Report (and optionally fix) drift between SQLite and Chroma.

    uv run python scripts/reconcile_chroma.py            # report only
    uv run python scripts/reconcile_chroma.py --fix      # also delete orphan embeddings

Exit status: 0 = consistent, 1 = drift found (and not fixed), 2 = could not run.
Stop the API first if you use --fix, so nothing is indexed or deleted while it runs.
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("QP_DATA_DIR") or ROOT / "data")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(DATA / "rag_staging.db"))
    ap.add_argument("--chroma-dir", default=str(DATA / "chroma_store"))
    ap.add_argument("--fix", action="store_true", help="delete orphan embeddings")
    args = ap.parse_args()

    if not Path(args.db).exists():
        print(f"SQLite DB not found: {args.db}", file=sys.stderr)
        return 2
    if not Path(args.chroma_dir).exists():
        print(f"Chroma directory not found: {args.chroma_dir}", file=sys.stderr)
        return 2

    import chromadb
    from qp_core.reconcile import COLLECTION_NAME, compare, delete_orphans

    client = chromadb.PersistentClient(path=args.chroma_dir)
    collection = client.get_or_create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
    report = compare(collection, args.db)

    print(f"Chroma documents: {report.chroma_total}")
    print(f"Orphan embeddings (file not in SQLite): {len(report.orphan_ids)}")
    for fid in sorted(report.orphan_file_ids):
        print(f"  file_id={fid or '<missing metadata>'}")
    print(f"Files with questions but no embeddings: {len(report.unindexed_file_ids)}")
    for fid in report.unindexed_file_ids:
        print(f"  {fid}   (re-index with VectorIndexer().index_file('{fid}'))")
    if report.pending_deletions:
        print(f"Pending deletions (retried by the API on start-up / next delete): {len(report.pending_deletions)}")
        for fid in report.pending_deletions:
            print(f"  {fid}")

    if args.fix and report.orphan_ids:
        removed = delete_orphans(collection, report)
        print(f"Deleted {removed} orphan embedding(s).")
        return 1 if report.unindexed_file_ids else 0
    return 0 if report.clean else 1


if __name__ == "__main__":
    sys.exit(main())
