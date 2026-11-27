# CS224W Final Project: Codebase Walkthrough

## 1. Project Overview

The repository aims to reconstruct a missing seismic waveform station from the waveforms, locations, and graph connectivity of the remaining stations in an earthquake event. The task is framed as node-level waveform reconstruction on a PyG graph:

- Nodes: seismic stations
- Node features: 6000 samples × 3 components (East, North, Vertical)
- Node metadata: normalized 3D station coordinates
- Graph edges: links between stations
- Edge features: relative position, distance, and travel-delay attributes
- Target: one randomly/explicitly masked station waveform
- Optional auxiliary targets: P arrival, S arrival, and back-azimuth

The project document specifies three implementation goals:

1. Reconstruct masked seismic waveforms using graph machine learning.
2. Compare a GCN baseline, STAR encoder variants, GNO decoder variants, and auxiliary heads.
3. Report time-domain, log-STFT spectral, and amplitude-envelope losses; auxiliary targets are used for training but not evaluation.

The intended final submission is:

- A private Medium blog-post draft
- The team's Medium account name
- A reproducible Google Colab notebook
- Code, documentation, and a visual narrative of motivation, preprocessing, models, experiments, and results

## 2. Current Status

### Completed

- All Python files passed `python -m compileall -q .` in prior validation.
- Fixed GNO integration through the shared encoder/decoder interface; single-graph and two-graph smoke tests are recorded.
- Retrained the wrapped baseline for 20 epochs and evaluated all 121 test graphs.
- Verified baseline prediction/target alignment over the test split with batch size 2.

Baseline checkpoint: `trained_models/overfit_baseline_model.pth`. Test losses:

| Metric | Mean ± standard deviation |
|---|---:|
| Time | 0.2386 ± 0.1701 |
| Spectral | 1.1276 ± 0.2912 |
| Envelope | 0.2208 ± 0.1641 |

### Important caveats

- The old `trained_models/seismic_baseline_model.pth` checkpoint is intentionally unsupported; use the newly trained wrapped checkpoint.
- STAR-only, STAR+GNO, and overfit STAR+GNO checkpoints are present, but their loading and evaluation against current model code have not been verified.
- Preprocessing source and saved data disagree on edge-feature width: current code emits 3 columns, while saved raw/processed splits contain 5. The baseline does not consume `edge_attr`; reconcile this before regenerating data.
- Data regeneration is not fully deterministic yet: event IDs are converted from a set before the seeded split shuffle, and node masking uses Torch randomness without a recorded seed.
- No automated Python test suite exists. The baseline batch-shape check was manual.

## 3. Data Pipeline

### Raw processing

`data_processing/data_processing.py`:

1. Reads `raw_data/chunk2.csv` and `raw_data/chunk2.hdf5`.
2. Keeps local earthquake traces with all three-component SNR thresholds met and at least five stations per event.
3. Deduplicates station/source pairs and removes events whose station start times span more than 60 seconds.
4. Aligns waveforms to a common event-relative time origin.
5. Truncates or pads each aligned waveform to 6000 samples.
6. Builds radius/KNN station graphs and edge attributes.
7. Splits event IDs 70/15/15 after a seeded shuffle. Because IDs come from a set, regeneration may not reproduce the same split across runs.
8. Saves raw PyG graph lists to `data/*_seismic_graphs.pt`.

The checked-in data contains 804 graphs: 562 train, 121 validation, and 121 test. Node counts are mostly 5–6; the largest observed graph has 9 nodes. Every graph is 6000 samples × 3 channels.

### Normalization and masking

`normalize_event_graph` in `data_processing/data_utils.py` performs event-level normalization:

- Waveforms are Z-scored using event context stations.
- ECEF coordinates are centered and scaled per event.
- Relative positions/distance are divided by 200 km.
- Travel delay is divided by 33 seconds.
- P/S arrivals are divided by 6000 to produce [0,1] targets.
- Back-azimuth is converted to `[sin(angle), cos(angle)]`.

The current edge builder emits `[dx, dy, dz]`, but the checked-in graph files contain 5D edge attributes. The normalizer scales edge attributes only when they have at least five columns, so the source and saved data schema must be reconciled before regenerating the splits.

`apply_node_masking` then:

- Selects one station if `num_mask=1` is used.
- Copies its original waveform into `data.y`.
- Replaces that node’s input waveform with zeros.
- Sets `target_mask[node] = True`.
- Sets `mask_channel[node] = 0` and observed nodes to 1.

The masking convention is consistent across decoders: 0 means target/missing; 1 means observed/context.

## 4. Model Architecture

`SeismicGNN` in `models/seismic_gnn.py` is the shared wrapper:

1. The encoder produces one hidden vector per node.
2. The decoder uses `mask_channel` to reconstruct only target node(s).
3. With `--use_aux`, P-arrival, S-arrival, and 2D back-azimuth heads are also returned.

### Baseline

`BaselineEncoder`:

1. Appends the mask channel to each waveform.
2. Applies temporal 1D convolutions and adaptive pooling.
3. Encodes station coordinates.
4. Concatenates temporal and coordinate features.
5. Runs two GCN message-passing layers.

`BaselineConvDecoder`:

1. Selects target-node embeddings.
2. Maps them to a 128 × 150 latent sequence.
3. Upsamples successively to 6000 samples.
4. Applies a residual waveform refinement convolution.

This is the baseline encoder/decoder implementation currently in the repository, but it is a convolutional upsampling decoder rather than the two-layer linear decoder described in the project document. The higher-level baseline name remains valid for a GNN + decoder ablation, but the final report must disclose this implementation choice.

The saved baseline model has 6.36 million parameters for its encoder/decoder pair.

### STAR

`STAREncoder`:

1. Creates temporal features with a 1D CNN.
2. Encodes coordinates with an MLP.
3. Applies temporal and spatial/custom STAR-style attention/fusion blocks.
4. Produces a 256-dimensional node latent.

The spatial attention helper converts `edge_index` into a dense adjacency. It is the most experimental encoder and currently lacks broad batched validation.

The project document says STAR should encode temporal and spatial dimensions in parallel and then pass the spatio-temporal embedding to the GNO. The repository adapts the STAR temporal/spatial blocks, but `models/star/star.py` and related utilities contain copied experimental code and old dimension assumptions that still need controlled verification.

### GNO

`GNO_Decoder`:

1. Finds observed and target nodes.
2. Computes target-to-observed relative coordinates.
3. Maps relative coordinates through a kernel network.
4. Aggregates projected observed-node values.
5. Concatenates the target latent and integral feature and decodes a waveform.

The GNO uses PyG's `batch` indices to keep integral aggregation within each event.

The project document explicitly gives STAR + GNO + auxiliary heads as the experimental target architecture. GNO-only and STAR+GNO are therefore not optional implementation details; they are required for the planned ablation table.

## 5. Training and Loss

`train.py` loads the processed datasets and creates PyG loaders. For each batch:

1. Moves the graph batch to CPU or CUDA.
2. Calls the model.
3. Aligns `batch.y` with the target-only prediction.
4. Computes a time/spectral/envelope reconstruction loss.
5. Optionally adds P, S, and back-azimuth MSE losses.
6. Backpropagates with gradient clipping at norm 1 and saves the best validation checkpoint.

The default reconstruction loss is:

- Smooth L1 time-domain loss
- Log-magnitude STFT L1 loss
- Mean absolute amplitude-envelope loss
- Defaults: 1.0 × time + 0.5 × spectral + 1.0 × envelope

Auxiliary loss weights are 0.5 P, 0.5 S, and 0.2 back-azimuth.

`batch_overfit.py` is a useful capacity/integration sanity test. It repeatedly trains on 1–16 fixed graphs and saves the lowest-loss state.

## 6. Evaluation and Visualization

`eval.py` currently prints mean ± standard deviation for:

- Time-domain loss
- Spectral loss
- Envelope loss

The current baseline results are summarized in Section 2. The cross-correlation, peak-amplitude, and arrival-time metric code remains commented out. These metrics are not required by the project document, which prioritizes the decomposed reconstruction losses. A controlled comparison across architectures is still outstanding.

`visualize_reconstruction.py` plots the three E/N/Z channels for the selected masked station.

## 7. Project-Specification Alignment

| Document requirement | Current alignment |
|---|---|
| STEAD local earthquake filtering and active-station filtering | Implemented, although code uses `source_id`/`trace_name` while the document uses event_id terminology. |
| Three-component 6000-sample, 100 Hz waveforms | Implemented in the checked-in data. |
| Graph nodes with lat/lon/elevation or 3D coordinates | Implemented with ECEF 3D coordinates. |
| Dense graph / nearest neighbors or radius topology | `build_event_edges` applies a 200 km radius and caps each node at 6 neighbors. Sampled 5–6-node graphs are complete; verify the full dataset and intended policy against the project specification. |
| Per-graph waveform and position normalization | Implemented in `normalize_event_graph`. |
| Edge and P/S linear scaling | P/S arrivals are divided by 6000. Edge-feature scaling needs reconciliation with the saved 5D edge schema (see Data Pipeline). |
| Back-azimuth sine/cosine decomposition | Implemented. |
| GCN encoder + basic decoder baseline | GCN and a conv upsampling decoder are implemented, rather than the document's fully linear decoder. |
| STAR encoder and GNO decoder | STAR is adapted and GNO is implemented; GNO argument dispatch is fixed in `SeismicGNN`, and single/batched smoke tests pass. |
| P/S/back-azimuth auxiliary heads | Implemented in `SeismicGNN`, but not exercised as a final test metric. |
| Smooth-L1 + log-STFT + envelope loss | Implemented. |
| Decomposed reported metrics | Baseline test losses are now recorded; no controlled multi-architecture comparison or final report exists yet. |
| Ablation study | No verified completed ablation results are available. |
| Blog post and reproducible Colab | No blog or Colab deliverable is present. |

## 8. Remaining Work

There are no open baseline-checkpoint or GNO-interface blockers. Remaining tasks are grouped by outcome and ordered by dependency.

### A. Reproducibility and data integrity

1. Reconcile the current 3-column edge builder with the saved 5-column edge data before regenerating datasets.
2. Make splits reproducible: sort event IDs before shuffling and record the seed used for node masking.
3. Confirm SNR filtering, deduplication, event criteria, and radius/KNN topology against the project specification.
4. Add a preprocessing command/split summary and preserve unmasked data or a denormalization path for visualizations.

### B. Model verification and experiments

5. Add automated tests for baseline, STAR-only, GNO-only, and STAR+GNO: batch sizes 1 and greater than 1, single/multiple targets, and checkpoint round trips.
6. Add regression coverage for GNO graph separation and verify STAR's dense attention mask and memory use with PyG batches.
7. Verify auxiliary target shapes and decide whether auxiliary losses supervise all nodes or observed nodes only; `obs_mask` is currently absent, so training defaults to all nodes.
8. Run fixed-batch overfit checks for STAR/GNO variants.
9. Run controlled comparisons using the same splits and masking: GNN+Conv, STAR+Conv, GNN+GNO, STAR+GNO, and STAR+GNO with auxiliary heads. Report the three reconstruction losses; the extra correlation/amplitude/arrival metrics are optional.

### C. Cleanup and deliverables

10. Repair or retire stale scripts, including `models/baseline_model_train.py`, obsolete model modules, and unfinished STAR utilities.
11. Standardize CLI model names and checkpoint naming; remove outdated command examples.
12. Add train/validation/test curves and qualitative three-component reconstructions.
13. Expand `README.md` with setup, preprocessing, training, evaluation, and visualization instructions.
14. Write the final methods/results report with actual ablations, architecture diagrams, loss definitions, and references.
15. Create the required reproducible Colab notebook and private Medium draft, including team names and the Medium account name.

## Appendix: Repository Map

| Path | Purpose |
|---|---|
| `data_processing/data_processing.py` | Filters STEAD metadata and HDF5 traces, aligns traces by event time, creates station graphs, and makes event splits. |
| `data_processing/data_utils.py` | Implements trace processing, graph construction, waveform/coordinate/edge normalization, and masking. |
| `data_processing/data_postprocessing.py` | Normalizes saved graph datasets and writes processed versions. |
| `data_processing/filter_easy_dataset.py` | Creates a small/medium-complexity subset for debugging. |
| `utils.py` | Defines the public model factory and masking helpers. |
| `train.py` | Main batched training and validation entry point. |
| `batch_overfit.py` | Trains on a fixed small set of graphs for sanity checking. |
| `eval.py` | Reports test-set reconstruction losses. |
| `visualize_reconstruction.py` | Plots a reconstructed target waveform against ground truth. |
| `loss_functions/reconstruction_loss.py` | Combined time, spectral, and amplitude-envelope loss. |
| `models/seismic_gnn.py` | Shared encoder/decoder wrapper with optional auxiliary heads. |
| `models/baseline_model.py` | Temporal CNN, coordinate MLP, GCN encoder, and convolutional waveform decoder. |
| `models/star_encoder_only.py` | Temporal CNN/transformer and STAR-style spatial attention encoder. |
| `models/gno.py` | Coordinate-conditioned neural integral operator decoder. |
| `trained_models/` | Saved baseline, STAR-only, and STAR+GNO checkpoints. |
