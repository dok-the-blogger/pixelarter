# Pixelarter Curator

Curator is an optional CPU workspace for preparing the next dataset. It reads the current corpus, a separate inbox, protected evaluation sets and an optional Pixelarter Lab digest. The collector stores originals, source manifests and receipts locally. Analysis produces previews, measurements, decisions and proposed additions. A build leaves training manifests, model weights, active roles and evaluation sets untouched.

## First use

Install Pixelarter as described in the [README](../README.md). Keep the workspace outside the source checkout. The sample configuration starts with an empty reference collection. Replace the sample path below with your own workspace.

```sh
mkdir -p ~/pixelarter/curator/inbox
cp configs/curator/standalone.json ~/pixelarter/curator/curator.json
python -m pixelarter.curator ~/pixelarter/curator --fetch configs/curator/opengameart.jsonl
pixelarter lab serve --lab-dir ~/pixelarter/lab --device cpu --open-browser
```

In the live Lab, open **Куратор**. The server discovers a sibling directory named `curator` next to `lab`. A standalone Lab can also serve its own Curator workspace. The authenticated server uses the same local session as Wild. Reopen the Lab if it was running an older revision. New PNGs can be uploaded from the gallery. For batches, put local works under `inbox/` and click **Пересчитать**.

- **Подборка** starts with up to 24 unrated candidates. It rotates faded interiors, natural openings, dither, parallel lines and dots, visual novelty and isolated pixels. The score penalizes repeated groups, credits and collections. Rebuild after rating to get the next selection.
- **Источники** compares counts before and after technical screening, available credits, opportunities for synthetic damage and cases worth protecting. Search the pool by platform, tag, source, artist or selection reason. Sort by the number of viable positions when looking for specific examples.
- **Кандидаты** shows a balanced queue, or one representative of each visual group. Click an image to zoom from 1× to 16× and compare the closest reference. Use the arrow keys to navigate. Press 1 for more like this, 2 for usable, 3 for exclude, 4 for a quality reference. Press the same key to clear a decision.
- **Корпус** lets the reviewer use old work as examples of their taste. Ratings never edit existing training data. **Уточнить данные** records an author, source, optional source group for manual entries, terms, era and topical tags on a separate local overlay.
- **Покрытие** shows measured techniques and the counts for explicit subject labels. Inspect annotation coverage before interpreting zeros. A high need means a shortfall against a configurable target or a measured Lab weakness.
- **Отсев** explains technical rejections, exact duplicates and possible variations. No original file is removed.
- **Черновик** shows the proposed additions from the last build. After voting, click **Пересчитать** to apply decisions. No ratings means no proposed additions. Use **В обучение по источнику** in the candidate filter to inspect the source-only route before voting. The detail view and the draft table explain the group and selection decision.

The offline view is `curator.html`. A Lab build with an empty registry and a Curator configuration also puts it at `index.html`. In file mode, decisions live in the browser. Use **Скачать оценки** and import the JSON in live Lab, or run the following command with the same collection present.

```sh
python -m pixelarter.curator ~/pixelarter/curator --import-feedback ~/Downloads/curator-feedback.json
```

## Inputs and sources

In live Lab **Найти ещё 24** requests a new batch. **Автосбор** enables daily acquisition for the local workspace (off by default). A running Lab server checks at startup and hourly, including with the browser closed. The gallery also checks on opening. An automatic run requires at least 24 hours since the last completed attempt. Stopping Lab suspends checks. Reopening it catches up once. The offline HTML has no collector. Turning off automatic acquisition prevents future runs. An in-flight batch may finish. Manual runs bypass the timer. Use a single live server per workspace and avoid concurrent CLI imports.

The built-in feeds are BitmapFonts (`fonts`), ZX Spectrum previews (`zx`), libretro snapshots (`gb`, `gg`, `ngc`), Pixilart Daily (`kt`), Pixel Art & Sprites (`ak`), LPC walk sheets (`lpc`) and SpriteCollab portraits (`pmd`). The collector reads public GitHub trees, PNGs and attribution records at pinned revisions. It uses no account credentials. Local images and votes stay on disk. Review source credits separately from game and platform labels. LPC uses CREDITS.csv and SpriteCollab uses current credits for the Normal pose. Unknown authors remain blank.

Source selection rotates feeds, limits repeated known credits and prefers tags with gaps in the preceding report. A regional game variant, a walk cycle or a base portrait represents one source group. Each run attempts up to twice the requested count, with 8 MiB per response and 64 MiB of new PNGs per batch. The CLI accepts 1–1000 files. API limits, feed failures, duplicate files or exhausted sources can reduce the yield. Broken records move behind less frequently failed entries until the next source revision. The report `last-harvest.json` records errors and counts. Inspect the pinned metadata in `inbox/batch-*/sources.jsonl`. The collector skips seen origins, checks available Git blob IDs and removes exact byte repeats before the separate native-grid check. Downloads are staged outside the inbox until the batch and its manifest can be moved together.

```sh
python -m pixelarter.curator ~/pixelarter/curator --collect --limit 24
python -m pixelarter.curator ~/pixelarter/curator --collect --feed pmd --feed gb --limit 48
```

### Optional Demozoo catalog

Place a reviewed metadata snapshot at `demozoo/priority.jsonl` in the local Curator workspace. Its presence enables the **Ещё 24 из Demozoo** button and includes up to four entries in each mixed collection. The existing daily setting applies. The **Demozoo** filter shows results in the gallery. To request just this feed from the CLI, run

```sh
python -m pixelarter.curator ~/pixelarter/curator --collect --feed demozoo --limit 24
```

Use one UTF-8 JSON object per line. The following synthetic example illustrates the required fields.

```json
{"id":1,"title":"Example","authors":{"42":"Example Artist"},"tags":["pixelart"],"choices":[{"path":"/parties/2020/example/entry.zip","size":12345,"kind":"zip"}]}
```

Use Demozoo graphics IDs and individual artist IDs. Optional fields include `date`, `platforms` as ID/name pairs, `stages_tag` and the file's `sha1` in each choice. Update the snapshot locally to discover new entries. The collector derives the public work page and the archive.scene.org download URL from the ID and a bounded path. It checks the expected size and available SHA-1, and records the snapshot and file SHA-256 digests. Catalog URLs cannot change the destination. An **Эталон** vote prioritizes pending works credited to any of the artists on that entry. Clearing the vote removes the preference. Use `author_aliases` to link namespaced artist IDs such as `demozoo:42` with existing reference credits where appropriate.

Curator prefers a direct PNG. For ZIPs it reads PNGs in memory, skips shared downloads and ambiguous finals, and keeps recognized process images separately under `demozoo/stages/<work id>/` with a member and hash index. Paths from an archive never become local paths. Nested archives and executable files are ignored. An archive may contain up to 256 entries totaling 64 MiB uncompressed. Only stored and deflated entries are supported. Each incoming PNG is limited to 8 MiB and 32 megapixels (binary units). Large exact integer enlargements are reduced only when every pixel block is uniform. A work exceeding 4,194,304 pixels after this step stays out of automatic analysis. To reserve originals for manual inspection outside the inbox, list their relative `path` and `origin` (e.g. `demozoo:1`) in a JSON array in `demozoo/review/review.json` beside the files.

Only one selected final enters the regular duplicate, pixel structure, protected set and owner review checks. Stage images do not count as independent works. Inspect `last-harvest.json` for skipped downloads and the `demozoo` section of `curator-summary.json` for screening results. Keep the catalog, source files, intermediate images and reviews private.

### Other catalog sources

OpenGameArt and Wikimedia Commons remain available through explicit CLI commands. The [starter catalog](../configs/curator/opengameart.jsonl) contains source links and expected digests. Only the Commons command sends a search term to Commons.

```sh
python -m pixelarter.curator ~/pixelarter/curator --fetch configs/curator/opengameart.jsonl --tag портреты --limit 5
python -m pixelarter.curator ~/pixelarter/curator --commons "night city" --limit 8
```

The local catalog search sorts matches by gaps from the preceding report. Commons discovery checks up to 50 search results for PNGs per request. It preserves the query as a hint. A query alone cannot establish subject labels. Each invocation attempts at most the selected limit of new downloads, one file at a time, with an 8 MiB response cap. Known URLs are skipped and failures are reported. An empty result is possible.

For manual acquisition, supply `inbox/sources.jsonl` with a row for each inbox-relative path. The optional `metadata.jsonl` adds or overrides records. For reference or protected sets use paths relative to the parent of the Curator workspace. A stable `author_id` can unify credits across spellings. Add `sha256` to bind a record to the original bytes. Store creation era and publication date separately.

```json
{"path":"demo/landscape.png","title":"Dawn","author":"Example Artist","author_id":"example-artist","source":"own collection","license":"owned","cleared":true,"era":"2020s","tags":["природа","горы"]}
```

License and clearance fields are optional archival metadata. They do not affect local discovery, ranking or draft export. A downloaded file retains its source metadata even if it fails the technical screen. `annotations.json` and `feedback.json` key edits and ratings by logical pixel SHA-256, so renames and lossless rescaling preserve them. File-backed annotations override raw metadata. Retain all three metadata files with the originals.

### Topic labels

Adult-themed pixel art is eligible. The Curator applies the same technical, duplicate, provenance, review and split checks to all topics. NSFW and LEWD are ordinary tags and carry no penalty. Like other scarce topics they can raise a work's priority. A positive rating is still required for export. The built-in feeds cover specific collections and file patterns, so the available themes depend on their catalogs.

**Покрытие** counts works tagged NSFW or LEWD in the reference corpus, candidate pool and proposed train additions. A work with both labels counts once per set. Counts use explicit tags only, ignoring case and surrounding whitespace. Zero labels tell us nothing about the actual images. To tag a work, use **Уточнить данные** and rebuild. The training manifest and configured reference catalogs contribute string labels from their `tags` arrays alongside legacy categories. An explicit local tag list overrides imported labels, including when cleared.

## Connect a reference corpus

An example of a fully configured `curator.json` follows. All paths below are relative to the common parent. Use only datasets that exist on the machine. A missing configured reference, missing evaluation file or unavailable named Lab measurement stops the build. Leave out the digest and model together to use coverage alone.

```json
{
  "schema_version": 1,
  "train": ["datasets/merged/training.jsonl"],
  "protect": ["datasets/calib_art/works", "corpus-v3/holdout-v3/pixelart", "corpus-v3/calib/pixelart"],
  "catalogs": ["corpus-v3/manifest.json", "datasets/corpus-v4/manifest.jsonl"],
  "lab_digest": "lab-experiment/art/ai_digest.json",
  "model": "stage86-gaps",
  "author_aliases": {"example alias": "example-artist"},
  "unseen_authors": ["held-out-author"],
  "unseen_fraction": 0.2,
  "topics": ["город", "природа", "портреты", "механизмы"],
  "target_per_topic": 12,
  "max_per_author": 8,
  "max_per_source_group": 8,
  "limit": 300
}
```

The worker accepts .pixelart directories or JSONL manifests under `datasets` and `corpus-v1` through `corpus-v4`. It reads v2/v3 sample credits and v4 source records. A platform, title or directory name does not establish authorship. Credit strings can represent collectives. Normalize aliases explicitly if a contributor appears under multiple labels. The independent split is only as reliable as the supplied credits and reference sets.

### Eligibility and quotas

Only positive ratings (`star`, `more`, `use`) can produce draft rows. The curator applies the following rules on every rebuild.

| Work | Training additions | Calib Unseen |
| --- | --- | --- |
| Credited with a source | Subject to the author split and contributor quotas | Only for reserved test authors with verified independence |
| Unknown artist with a source and stable group | Training only, with a separate quota per group | Never |
| Missing source, or an unknown artist with no identifiable group | Hold for metadata | Hold for metadata |
| Protected artist, source group or duplicate | Exclude | Exclude |

For an unsigned work, the source group describes its provenance. An empty artist ID stays empty. Game catalogs share title keys across regional versions and platforms. GitHub repositories share project keys across revisions. Collection pages use their canonical host and path. For local batches, record the source and give related items the same `source_group`, e.g. `{"source":"Archive 2001","source_group":"game:Sky","author":""}`. Plain group labels default to collections. Explicit `game:`, `project:` and `collection:` prefixes are supported. A loose file name or hardware label alone cannot establish provenance.

`max_per_source_group` limits unsigned additions in each group, defaulting to `max_per_author` (8 unless configured). Credited additions retain the per-contributor cap. Both routes use the same overall `limit`. Stronger ratings receive priority. The report includes `train_by_source` counts before votes and quotas, plus the actual selected count. Check `admission` and `source_group` in the draft. The value `train_by_source` is never an artist ID.

Existing training authors stay on the training side. New authors are reserved for evaluation by a stable SHA-256 partition or explicit list. A protected author or group blocks the work. A shared training group, a conflict between coauthors, or an explicit test author already present in training prevents independent admission. For LPC and SpriteCollab, contributor checks include every credited member. When training includes unsigned works, including selected additions in this draft, test independence remains unverified. The curator holds the affected evaluation rows for review. Keep partition settings fixed across versions and include previous independent sets in `protect`.

The separate manifests `draft/train-additions.jsonl` and `draft/calib-unseen.jsonl` refer to canonical copies under `normalized/`. An empty selection produces an empty file. Consume drafts only after a successful rebuild and review. Nothing automatically promotes or merges them. The inputs remain in place.

## Measurements and selection

Use **Кандидаты → Проверить структуру** for possible posterization, mixed textures or weak evidence. **Отсев** separates random noise from duplicates. See the [structure screen and replay results](curator-structure.md) for the decision rules, cache update and known misses.

- The existing strict lossless screen normalizes integer enlargements and tests the logical grid. Semi-transparent images, animated files, lossy images and uncertain grids stay out. A .pixelart file is decoded on its native logical grid. The current corpus remains visible even when a historical grid fails the audit.
- Exact matches use visible RGB, dimensions and the visibility mask. A dHash distance up to eight bits against a reference, protected work or earlier candidate, including a mirrored view, flags a possible variant. The hash uses a neutral gray canvas for transparency. A close match between two masked works also requires equal dimensions and at least 90% silhouette intersection over union, allowing reflection, except against protected works where screening stays conservative. This heuristic can flag distinct sparse scenes. Rated candidates take precedence over newly discovered variants, after the training and protected references. Check the reported counterpart.
- Craft measurements include 4-neighbor isolation, diagonal motifs, 2×2 checkerboards, repeated checks, edge density, distinct color pairs and transition entropy in bits. The width estimate measures bounded horizontal and vertical runs of 1–4 pixels. Thin-line opportunities use the Stage 8.6 stroke generator's exact eligibility mask for lengths 1–5. Overlapping positions count separately. These indicators describe technique at the pixel level.
- The source report separates all overlapping 3–5 px candidates, interiors, interiors retaining a distinct RGB code with 75% background and a deterministic greedy packing on the native grid. Packing reserves the anchors and a one-pixel halo, following the trainer. This gives one feasible placement on a whole image. Training samples random crops, fractions between 65% and 85%, event orders, and other damage. Measure the actual event frequency separately. Natural openings use the bridge generator for dash, dot and parallel cases. The crossbar count is a heuristic for one-cell channels with support on opposite sides. These counters can overlap.
- For local visual features put [the official SqueezeNet 1.1 weights](https://download.pytorch.org/models/squeezenet1_1-b8a52dc0.pth) in the workspace as `squeezenet1_1-b8a52dc0.pth`. The loader checks the full SHA-256 before a CPU weights-only load. With no checkpoint, the gallery identifies the fallback as RGB 6×6. A joint vector combines appearance with separate craft statistics. MiniBatchKMeans uses seed 42 and up to 128 groups. Group numbers can change with the collection.
- The ranking combines distance from the corpus (26%), scarcity of similar groups (14%), author diversity (12%), unmet category targets (16%), measured restoration failures (12%), spaced faded strokes (5%), opening and crossbar density (3%) and preference (12%). The selected model's short and long gap recall, interior recall, false joins and authorial 1 px recall raise priority only with measured nonzero denominators. A ridge regressor starts after six rated works spanning two or more ratings. The queue rotates groups and reserves every fifth position for the most novel remaining unrated work. Rejected works remain inspectable. A recommendation score does not measure improvement in the restoration model. Verify any dataset change in a controlled training comparison.

## Lab integration

Regular Lab builds without `curator.json` do no curation. For a separate CPU build in Workspace, create a dedicated Lab directory containing `curator.json`, an `inbox` and a `models.json` with an empty models array. Run the normal `pixelarter_lab` handler against that directory with device `cpu` and no paired or Wild suites. Check `ai_digest.json` under `curator` alongside `curator-summary.json`, `curator-picks.json` and the full `curator-report.json`. The live gallery refresh also works with **Пересчитать**. Original data, overlays, reports, cache, normalized copies and previews belong in the local workspace outside Git.
