# Pixelarter Curator

Curator is an optional CPU workspace for preparing the next dataset. It reads the current corpus, a separate inbox, protected evaluation sets and an optional Pixelarter Lab digest. The only outputs are local previews, measurements, decisions and proposed additions. A build leaves training manifests, model weights, active roles and evaluation sets untouched.

## First use

Install Pixelarter as described in the [README](../README.md). Keep the workspace outside the source checkout. The sample configuration starts with an empty reference collection. Replace the sample path below with your own workspace.

```sh
mkdir -p ~/pixelarter/curator/inbox
cp configs/curator/standalone.json ~/pixelarter/curator/curator.json
python -m pixelarter.curator ~/pixelarter/curator --fetch configs/curator/opengameart.jsonl
pixelarter lab serve --lab-dir ~/pixelarter/lab --device cpu --open-browser
```

In the live Lab, open **Куратор**. The server discovers a sibling directory named `curator` next to `lab`. A standalone Lab can also serve its own Curator workspace. The authenticated server uses the same local session as Wild. Reopen the Lab if it was running an older revision. New PNGs can be uploaded from the gallery. For batches, put local works under `inbox/` and click **Пересчитать**.

- **Кандидаты** shows a balanced queue, or one representative of each visual group. Click an image to zoom from 1× to 16× and compare the closest reference. Use the arrow keys to navigate. Press 1 for more like this, 2 for usable, 3 for exclude, 4 for a quality reference. Press the same key to clear a decision.
- **Корпус** lets the reviewer use old work as examples of their taste. Ratings never edit existing training data. **Уточнить данные** records an author, source, terms, era and topical tags on a separate local overlay.
- **Покрытие** shows measured techniques and the counts for explicit subject labels. Inspect annotation coverage before interpreting zeros. A high need means a shortfall against a configurable target or a measured Lab weakness.
- **Отсев** explains technical rejections, exact duplicates and possible variations. No original file is removed.
- **Черновик** shows the proposed additions from the last build. After voting, click **Пересчитать** to apply decisions. No ratings means no proposed additions.

The offline view is `curator.html`. A Lab build with an empty registry and a Curator configuration also puts it at `index.html`. In file mode, decisions live in the browser. Use **Скачать оценки** and import the JSON in live Lab, or run the following command with the same collection present.

```sh
python -m pixelarter.curator ~/pixelarter/curator --import-feedback ~/Downloads/curator-feedback.json
```

## Inputs and sources

The collector supports reviewed public PNG records from OpenGameArt and Wikimedia Commons. The [starter catalog](../configs/curator/opengameart.jsonl) contains links, SHA-256 digests and the CC0 option listed by each source. It contains no artwork. Check the original source and terms for the intended use. Only explicit CLI fetches contact those services. Search terms go to Commons. Local works and decisions stay on disk.

```sh
python -m pixelarter.curator ~/pixelarter/curator --fetch configs/curator/opengameart.jsonl --tag портреты --limit 5
python -m pixelarter.curator ~/pixelarter/curator --commons "night city" --limit 8
```

The local catalog search sorts matches by gaps from the preceding report. Commons discovery checks up to 50 search results for CC0 PNGs per request. It preserves the query as a hint. A query alone cannot establish subject labels. Each invocation attempts at most the selected limit of new downloads, one file at a time, with an 8 MiB response cap. Known URLs are skipped and failures are reported. An empty result is possible.

For manual acquisition, supply `inbox/sources.jsonl` with a row for each inbox-relative path. The optional `metadata.jsonl` adds or overrides records. For reference or protected sets use paths relative to the parent of the Curator workspace. A stable `author_id` can unify credits across spellings. Add `sha256` to bind a record to the original bytes. Store creation era and publication date separately.

```json
{"path":"demo/landscape.png","title":"Dawn","author":"Example Artist","author_id":"example-artist","source":"own collection","license":"owned","cleared":true,"era":"2020s","tags":["природа","горы"]}
```

Use `cleared: true` only for known permitted uses. A downloaded file retains its source metadata even if it fails the technical screen. `annotations.json` and `feedback.json` key edits and ratings by logical pixel SHA-256, so renames and lossless rescaling preserve them. File-backed annotations override raw metadata. Retain all three metadata files with the originals.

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
  "limit": 300
}
```

The worker accepts .pixelart directories or JSONL manifests under `datasets` and `corpus-v1` through `corpus-v4`. It reads v2/v3 sample credits and v4 source records. A platform, title or directory name does not establish authorship. Credit strings can represent collectives. Normalize aliases explicitly if a contributor appears under multiple labels. The independent split is only as reliable as the supplied credits and reference sets.

Each approved author receives one destination. Protected authors, missing credits, missing terms, unconfirmed uses and excess works stay out of the proposals. CC0 and CC0-1.0 are the recognized catalog labels, other terms require an explicit local clearance. Already trained authors remain on the training side. New author IDs are reserved for testing by a stable SHA-256 partition or explicit list. With incomplete training attribution, reserved works remain marked unverified. An explicit test author already present in training is also blocked. Keep the partition settings fixed across versions and include previous independent sets in `protect`.

The separate manifests `draft/train-additions.jsonl` and `draft/calib-unseen.jsonl` refer to canonical copies under `normalized/`. An empty selection produces an empty file. Consume drafts only after a successful rebuild and review. Nothing automatically promotes or merges them. The inputs remain in place.

## Measurements and selection

- The existing strict lossless screen normalizes integer enlargements and tests the logical grid. Semi-transparent images, animated files, lossy images and uncertain grids stay out. A .pixelart file is decoded on its native logical grid. The current corpus remains visible even when a historical grid fails the audit.
- Exact matches use visible RGB, dimensions and the visibility mask. A dHash distance up to eight bits against a reference, protected work or earlier candidate, including a mirrored view, flags a possible variant. This heuristic can flag distinct sparse scenes. Check the reported counterpart.
- Craft measurements include 4-neighbor isolation, diagonal motifs, 2×2 checkerboards, repeated checks, edge density, distinct color pairs and transition entropy in bits. The width estimate measures bounded horizontal and vertical runs of 1–4 pixels. Thin-line opportunities use the Stage 8.6 stroke generator's exact eligibility mask for lengths 1–5. Overlapping positions count separately. These are indicators of technique, not manual segmentation.
- For local visual features put [the official SqueezeNet 1.1 weights](https://download.pytorch.org/models/squeezenet1_1-b8a52dc0.pth) in the workspace as `squeezenet1_1-b8a52dc0.pth`. The loader checks the full SHA-256 before a CPU weights-only load. With no checkpoint, the gallery identifies the fallback as RGB 6×6. A joint vector combines appearance with separate craft statistics. MiniBatchKMeans uses seed 42 and up to 128 groups. Group numbers can change with the collection.
- The ranking combines distance from the corpus (26%), scarcity of similar groups (14%), author diversity (12%), unmet category targets (16%), measured restoration failures (20%) and preference (12%). The selected model's short and long gap recall and authorial 1 px recall raise priority only with measured nonzero denominators. A ridge regressor starts after six rated works spanning two or more ratings. The queue rotates groups and reserves every fifth position for the most novel remaining unrated work. Rejected works remain inspectable. A recommendation score does not measure improvement in the restoration model. Verify any dataset change in a controlled training comparison.

## Lab integration

Regular Lab builds without `curator.json` do no curation. For a separate CPU build in Workspace, create a dedicated Lab directory containing `curator.json`, an `inbox` and a `models.json` with an empty models array. Run the normal `pixelarter_lab` handler against that directory with device `cpu` and no paired or Wild suites. Check `ai_digest.json` under `curator` and the full `curator-report.json`. The live gallery refresh also works with **Пересчитать**. Original data, overlays, reports, cache, normalized copies and previews belong in the local workspace outside Git.
