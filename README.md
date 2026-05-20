# Helios Dynamic UMAP Tweet Embedding Example

This repo builds a Helios-ready, graph-only UMAP XNET from the tweet CSV in `Data/Ukraine_tweets.csv`.

The pipeline:

1. Reads all unique tweet texts.
2. Embeds them with `sentence-transformers/all-mpnet-base-v2` using Apple MPS when available.
3. Builds a Helios dynamic UMAP fuzzy graph with `helios_network.HeliosUMAP.fit_graph_network(...)`.
4. Clusters the MPNET embeddings with scalable MiniBatchKMeans by default.
5. Names clusters with fighting-words log-odds z-scores over 1-, 2-, and 3-grams.
6. Saves a graph-only `.xnet` for Helios Web dynamic UMAP mode.

The exported XNET intentionally omits `_helios_visuals_position` and `umap_embedding`; Helios Web should run the interactive dynamic UMAP force model from `umap=true`, `umap_weight`, `umap_mass`, and the graph-level UMAP metadata.

## Setup From A Standalone Clone

Clone this repo and `helios-network-v2` next to each other:

```sh
git clone git@github.com:filipinascimento/helios-embedding-example.git
git clone git@github.com:filipinascimento/helios-network-v2.git

python3 -m venv helios-embedding-example/.venv
helios-embedding-example/.venv/bin/pip install -r helios-embedding-example/requirements.txt
helios-embedding-example/.venv/bin/pip install -e helios-network-v2/python --no-build-isolation
```

If editable install is blocked by a local macOS SDK issue, use the already-built local extension:

```sh
export PYTHONPATH="$PWD/helios-network-v2/python/src:$PWD/helios-network-v2/python/build/cp313-local"
```

When working inside the broader Helios checkout, run the same commands from the directory that contains `helios-embedding-example` and `helios-network-v2`.

## Generate The XNET

```sh
python helios-embedding-example/create_tweet_umap_xnet.py \
  --csv helios-embedding-example/Data/Ukraine_tweets.csv \
  --output helios-embedding-example/output/ukraine_tweets_dynamic_umap.xnet \
  --cluster-report helios-embedding-example/output/ukraine_tweets_clusters.json \
  --cluster-count 48
```

The script caches MPNET embeddings in `helios-embedding-example/cache/` so repeated runs do not re-embed unchanged tweet text.

## Load With Helios CLI

The CLI already supports importing `.xnet` via `--network` / `network.load`. Because this file carries the UMAP graph metadata, `helios-web-next` auto-selects the dynamic UMAP force model when the `gpu-force` layout is used.

```sh
cd helios-cli
npm run build
SESSION_JSON=$(node bin/helios.js session start \
  --mode headed \
  --renderer webgpu \
  --layout gpu-force \
  --network ../helios-embedding-example/output/ukraine_tweets_dynamic_umap.xnet)
SESSION=$(python3 -c 'import json,sys; print(json.load(sys.stdin)["sessionId"])' <<< "$SESSION_JSON")
node bin/helios.js call "$SESSION" scene.getState
```

On Apple Silicon, use `--renderer webgpu` in headed mode for the Mac GPU path.
