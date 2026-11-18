#!/usr/bin/env python3
"""Idempotent delta sync: a copy of the old Railway schema -> the relay-242 Postgres (2026-11-18).

Copies every row of every table in SCHEMA from SOURCE to TARGET by primary key. Rows already on 242 are left
alone (242 is the live copy), unless --update is given, which overwrites them with the source's version.
Safe to re-run: a second run inserts 0 rows. Never prints row data.

user_id re-map: --user-map FILE (JSON {"old id": "new id"}) rewrites every column named user_id. Ids not in
the map are kept as they are and listed (count only) so nobody's data is guessed onto someone else.
The 2026-11-18 map is the identity: account.osmike.com kept the old mikeoscomputers user ids.

  SOURCE_DATABASE_URL  the source (ops/sync_from_railway.sh restores a fresh Railway dump into a staging db)
  DATABASE_URL         the 242 database (the app's own env)
  --schema NAME        defaults to the service schema below
  --dry-run            only count what would be inserted
"""
import argparse, asyncio, json, os, sys
import asyncpg

PK_SQL = """
select c.relname, array_agg(a.attname order by k.ord)
from pg_constraint p join pg_class c on c.oid=p.conrelid
join pg_namespace n on n.oid=c.relnamespace
cross join unnest(p.conkey) with ordinality k(attnum, ord)
join pg_attribute a on a.attrelid=c.oid and a.attnum=k.attnum
where p.contype='p' and n.nspname=$1 group by c.relname order by c.relname"""
# parents before children (foreign keys)
ORDER = {"venues": 0, "reviews": 1, "stories": 0, "city_stories": 0, "story_jobs": 1, "chapter_audio": 2, "segment_audio": 2}


def q(name):
    return '"' + name.replace('"', '""') + '"'


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--schema", default=os.environ.get("SYNC_SCHEMA"))
    ap.add_argument("--user-map")
    ap.add_argument("--update", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not a.schema:
        sys.exit("--schema is required")
    umap = json.load(open(a.user_map)) if a.user_map else {}
    src = await asyncpg.connect(os.environ["SOURCE_DATABASE_URL"])
    dst = await asyncpg.connect(os.environ["DATABASE_URL"])
    total, unmapped = 0, set()
    tables = sorted(await dst.fetch(PK_SQL, a.schema), key=lambda r: (ORDER.get(r[0], 0), r[0]))
    for table, pk in tables:
        cols = [r[0] for r in await dst.fetch(
            "select column_name from information_schema.columns where table_schema=$1 and table_name=$2 order by ordinal_position",
            a.schema, table)]
        scols = {r[0] for r in await src.fetch(
            "select column_name from information_schema.columns where table_schema=$1 and table_name=$2", a.schema, table)}
        if not scols:
            print(f"{a.schema}.{table}: not on source, skipped"); continue
        cols = [c for c in cols if c in scols]
        fq = f"{q(a.schema)}.{q(table)}"
        rows = [list(r) for r in await src.fetch(f"select {','.join(map(q, cols))} from {fq}")]
        if "user_id" in cols:
            ui = cols.index("user_id")
            for r in rows:
                if r[ui] is None:
                    continue
                old = str(r[ui])
                if old in umap:
                    r[ui] = type(r[ui])(umap[old]) if not isinstance(r[ui], str) else umap[old]
                elif umap:
                    unmapped.add(old)
        have = {tuple(r) for r in await dst.fetch(f"select {','.join(map(q, pk))} from {fq}")}
        idx = [cols.index(k) for k in pk]
        new = [r for r in rows if tuple(r[i] for i in idx) not in have]
        upd = [r for r in rows if tuple(r[i] for i in idx) in have] if a.update else []
        if not a.dry_run and (new or upd):
            ph = ",".join(f"${i+1}" for i in range(len(cols)))
            nonpk = [c for c in cols if c not in pk]
            conflict = (f"do update set {','.join(f'{q(c)}=excluded.{q(c)}' for c in nonpk)}"
                        if a.update and nonpk else "do nothing")
            sql = f"insert into {fq} ({','.join(map(q, cols))}) values ({ph}) on conflict ({','.join(map(q, pk))}) {conflict}"
            async with dst.transaction():
                await dst.executemany(sql, [tuple(r) for r in new + upd])
        n_after = await dst.fetchval(f"select count(*) from {fq}")
        print(f"{a.schema}.{table}: source={len(rows)} inserted={len(new)} updated={len(upd)} target_now={n_after}"
              + (" (dry run)" if a.dry_run else ""))
        total += len(new)
    if unmapped:
        print(f"WARNING: {len(unmapped)} user id(s) not in the map were kept unchanged")
    print(f"done: {total} new rows")
    await src.close(); await dst.close()


asyncio.run(main())
