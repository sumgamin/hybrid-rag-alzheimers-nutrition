"""Ingestion command line.

    python -m ingest download   # search PMC and save full-text papers to data/
    python -m ingest chunk      # split papers into chunks -> data/chunks.jsonl
    python -m ingest upload     # save chunk text to Supabase `chunks`
    python -m ingest embed      # embed chunks -> chunk_embeddings_<EMBED_DIM>
    python -m ingest all        # all of the above, in order

Every step can be re-run safely: downloaded papers are cached and chunks that
already have a vector are skipped.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.config import get_settings

from .chunking import Chunk, chunk_paper
from .jats import Paper, parse_articleset

DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"          # original XML, for reference
PAPERS_DIR = DATA_DIR / "papers"    # parsed papers (JSON)
CHUNKS_FILE = DATA_DIR / "chunks.jsonl"
FETCH_BATCH = 20                    # papers per NCBI request


def cmd_download(settings) -> None:
    from .pmc import PMCClient

    PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    have = {p.stem for p in PAPERS_DIR.glob("*.json")}
    if len(have) >= settings.max_papers:
        print(f"Already have {len(have)} papers (MAX_PAPERS={settings.max_papers}). Skipping download.")
        return

    client = PMCClient(settings.ncbi_email, settings.ncbi_api_key)
    # Ask for extra IDs: some open-access records have no full-text body.
    ids = client.search(settings.pmc_query, settings.min_year, retmax=settings.max_papers * 3)
    print(f"PMC search returned {len(ids)} candidate papers.")
    todo = [i for i in ids if f"PMC{i}" not in have]

    saved = len(have)
    for start in range(0, len(todo), FETCH_BATCH):
        if saved >= settings.max_papers:
            break
        batch = todo[start : start + FETCH_BATCH]
        for paper, raw in parse_articleset(client.fetch_xml(batch)):
            if saved >= settings.max_papers or paper.pmcid in have:
                continue
            (RAW_DIR / f"{paper.pmcid}.xml").write_bytes(raw)
            (PAPERS_DIR / f"{paper.pmcid}.json").write_text(json.dumps(paper.to_dict(), ensure_ascii=False, indent=1))
            have.add(paper.pmcid)
            saved += 1
        print(f"  saved {saved}/{settings.max_papers} papers")
    print(f"Done: {saved} papers in {PAPERS_DIR}/")


def load_papers() -> list[Paper]:
    files = sorted(PAPERS_DIR.glob("*.json"))
    if not files:
        sys.exit("No papers found. Run `python -m ingest download` first.")
    return [Paper.from_dict(json.loads(f.read_text())) for f in files]


def cmd_chunk(settings) -> None:
    papers = load_papers()
    total = 0
    with CHUNKS_FILE.open("w", encoding="utf-8") as out:
        for paper in papers:
            for chunk in chunk_paper(paper, settings.chunk_tokens, settings.chunk_overlap):
                out.write(json.dumps(chunk.__dict__, ensure_ascii=False) + "\n")
                total += 1
    print(f"Chunked {len(papers)} papers into {total} chunks "
          f"({settings.chunk_tokens} tokens, {settings.chunk_overlap} overlap) -> {CHUNKS_FILE}")


def load_chunks() -> list[Chunk]:
    if not CHUNKS_FILE.exists():
        sys.exit("No chunks found. Run `python -m ingest chunk` first.")
    with CHUNKS_FILE.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]


def cmd_upload(settings) -> None:
    from .store import make_supabase, upload_chunks

    client = make_supabase(settings.supabase_url, settings.supabase_service_key)
    n = upload_chunks(client, load_chunks())
    print(f"Uploaded {n} chunks to Supabase table `chunks`.")


def cmd_embed(settings) -> None:
    from .store import embed_and_upload, make_embedder, make_supabase

    client = make_supabase(settings.supabase_url, settings.supabase_service_key)
    embedder = make_embedder(settings.openai_api_key, settings.embed_model, settings.embed_dim)
    chunks = load_chunks()
    n = embed_and_upload(client, embedder, chunks, settings.embeddings_table, settings.embed_dim)
    print(f"Embedded {n} new chunks ({settings.embed_model}, {settings.embed_dim} dims) "
          f"-> `{settings.embeddings_table}` ({len(chunks) - n} already there).")


COMMANDS = {"download": cmd_download, "chunk": cmd_chunk, "upload": cmd_upload, "embed": cmd_embed}


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m ingest", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=[*COMMANDS, "all"])
    args = parser.parse_args()
    settings = get_settings()
    steps = list(COMMANDS) if args.step == "all" else [args.step]
    for step in steps:
        print(f"== {step} ==")
        COMMANDS[step](settings)


if __name__ == "__main__":
    main()
