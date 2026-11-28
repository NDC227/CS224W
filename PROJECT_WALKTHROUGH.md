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
- Retrained the wrapped baseline for 20 epochs and evaluated all 121 test graphs using the original counts-derived processed data.
- Verified baseline prediction/target alignment over the test split with batch size 2.
- Trained the baseline for 5 epochs on origin-aligned velocity data and evaluated all 121 test graphs. `train.py` now defaults to 5 epochs; pass `--epochs` to choose another duration.

Historical counts-derived, earliest-start baseline checkpoint: `trained_models/overfit_baseline_model.pth`. Test losses:

| Metric | Mean ± standard deviation |
|---|---:|
| Time | 0.2386 ± 0.1701 |
| Spectral | 1.1276 ± 0.2912 |
| Envelope | 0.2208 ± 0.1641 |

Legacy earliest-start velocity baseline checkpoint: `trained_models/baseline_velocity_model.pth`. Test losses:

| Metric | Mean ± standard deviation |
|---|---:|
| Time | 0.1823 ± 0.1403 |
| Spectral | 1.1789 ± 0.3295 |
| Envelope | 0.2025 ± 0.1566 |

Origin-aligned velocity baseline checkpoint: `trained_models/baseline_velocity_origin_model.pth`. The best validation checkpoint from the 5-epoch run was tested on the origin-aligned test split:

| Metric | Mean ± standard deviation |
|---|---:|
| Time | 0.1769 ± 0.1319 |
| Spectral | 1.2381 ± 0.4174 |
| Envelope | 0.2053 ± 0.1542 |

### Important caveats

- The old `trained_models/seismic_baseline_model.pth` checkpoint is intentionally unsupported; use the newly trained wrapped checkpoint.
- The historical counts-derived baseline and legacy velocity baseline use earliest-start timing. Current canonical counts data and the new velocity baseline use origin-relative timing; the two timing versions are separate datasets and their results are not directly interchangeable.
- The regular STAR-only and STAR+GNO checkpoints do not load with the current model code. The overfit STAR+GNO checkpoint does load, but is not a full-data result; no GNO-only checkpoint is present.
- Processed graphs store one randomly selected masked station per event, and training reuses that mask every epoch. The Google Doc instead proposes on-the-fly dynamic masking.
- The Google Doc proposes holding out 15% of physical station locations for spatial out-of-distribution testing. The checked-in splits are event-based; a coordinate-overlap check found 36 of 39 distinct test locations also occur in training.
- The original `data_processing.py` path still filters raw counts without removing instrument response. Use the separate velocity-conversion workflow and its processed outputs for physical-unit experiments.
- Earlier datasets and checkpoints are retained as `*_earliest_start` snapshots (counts) and `*_velocity` outputs/checkpoint; current regenerated datasets use catalog origin time.
- The raw-data builder and saved graphs have different `edge_attr` widths (3 versus 5). Current model paths do not use `edge_attr`, so this does not affect the baseline or require regenerating data.
- The checked-in train/validation/test splits are the canonical datasets for experiments; reuse them rather than regenerating splits.
- A focused `unittest` module covers the new orientation transform and preserving an existing target mask; there is no broad project test suite. The baseline batch-shape check was manual.

## 3. Data Pipeline

### Raw processing

`data_processing/data_processing.py`:

1. Reads `raw_data/chunk2.csv` and `raw_data/chunk2.hdf5`.
2. Keeps local earthquake traces with all three-component SNR thresholds met and at least five stations per event.
3. Deduplicates station/source pairs and removes events whose station start times span more than 60 seconds.
4. Aligns waveforms to each event's catalog origin time.
5. Truncates or pads each aligned waveform to 6000 samples.
6. Builds radius/KNN station graphs and edge attributes.
7. Creates 70/15/15 event-level splits.
8. Saves raw PyG graph lists to `data/*_seismic_graphs.pt`.

The checked-in data contains 804 graphs: 562 train, 121 validation, and 121 test. These saved splits are the source of truth for experiments. Node counts are mostly 5–6; the largest observed graph has 9 nodes. Every graph is 6000 samples × 3 channels.

The current 6000-sample window starts at `source_origin_time` and covers the next 60 seconds at 100 Hz. Traces starting before the origin are cropped; traces starting after it are zero-padded. P/S picks are shifted onto the same timeline; the 21 S picks outside the window are marked unavailable and excluded from auxiliary S-arrival loss.

### Normalization and masking

`normalize_event_graph` in `data_processing/data_utils.py` performs event-level normalization:

- Waveforms are Z-scored using event context stations.
- ECEF coordinates are centered and scaled per event.
- Relative positions/distance are divided by 200 km.
- Travel delay is divided by 33 seconds.
- P/S arrivals are divided by 6000 to produce [0,1] targets.
- Back-azimuth is converted to `[sin(angle), cos(angle)]`.

The current edge builder emits `[dx, dy, dz]`, but the checked-in graph files contain 5D edge attributes. The normalizer scales edge attributes only when they have at least five columns. This is deferred cleanup: current models do not consume `edge_attr`, and reprocessing the existing raw graph files does not rebuild these features.

STEAD's upstream README labels raw waveform amplitudes as counts and demonstrates converting them with ObsPy `remove_response` using a station response inventory. The original raw graph pipeline does not perform that conversion; the separate workflow below does.

### Physical-unit conversion

`data_processing/convert_to_velocity.py` now converts the saved event splits from counts to ground velocity in m/s. It removes each station/channel response, handles rotated horizontal sensor axes using StationXML orientation, then detrends and applies the existing 0.5–20 Hz bandpass. Response metadata is obtained from EarthScope FDSN, with NOA EIDA as a fallback for the Greek stations.

The initial conversion produced earliest-start outputs under the `velocity` tag. After switching the raw graph pipeline to origin-relative timing, the converter produced separate origin-aligned outputs under `velocity_origin`; both versions are retained. The origin-aligned conversion processed all 4,176 graph nodes across the same 804 events:

- Raw converted graphs: `data/{train,val,test}_seismic_graphs_velocity_origin.pt`
- Normalized and masked model inputs: `data/{train,val,test}_seismic_graphs_velocity_origin_processed.pt`
- Response metadata cache and conversion manifest: `data/response_cache/` and `data/velocity_origin_conversion_manifest.json`

The original event-to-split assignments, station order, and each graph's previously selected masked node are preserved. Earlier counts graphs and processed inputs are kept with the `_earliest_start` suffix. `train.py` accepts `--train_data_path`, `--val_data_path`, and `--checkpoint_path`; use those options to train on the origin-aligned velocity outputs without overwriting earlier checkpoints.

To rebuild the origin-aligned counts graphs and their normalized inputs from the raw STEAD files, run these from the repository root:

```powershell
python data_processing\data_processing.py
python data_processing\data_postprocessing.py
```

Then generate the origin-aligned velocity outputs and train the baseline:

```powershell
python -m data_processing.convert_to_velocity --output-tag velocity_origin
python train.py --train_data_path data/train_seismic_graphs_velocity_origin_processed.pt --val_data_path data/val_seismic_graphs_velocity_origin_processed.pt --checkpoint_path trained_models/baseline_velocity_origin_model.pth
```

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
| STEAD local earthquake filtering and active-station filtering | Implemented: local earthquakes, SNR threshold, and at least five stations. Code uses `source_id`/`trace_name` rather than the document’s `event_id` terminology. |
| Three-component 6000-sample, 100 Hz waveforms | Implemented in the checked-in data. |
| Physical-unit conversion and signal preprocessing | Complete in the separate velocity-conversion workflow: origin-aligned graph traces were converted to m/s using response metadata. The original raw-count preprocessing path remains available. |
| Event-relative waveform timing | Implemented: sample zero is `source_origin_time`; traces are cropped or padded onto the 60-second event-origin window, with P/S labels shifted to match. |
| Graph nodes with lat/lon/elevation or 3D coordinates | Implemented with ECEF 3D coordinates. |
| Dense graph / nearest neighbors or radius topology | `build_event_edges` applies a 200 km radius and caps each node at 6 neighbors. Sampled 5–6-node graphs are complete; verify the full dataset and intended policy against the project specification. |
| Event split and unseen-station test | The event split exists. The proposed 15% station-location holdout is not implemented; most test locations also appear in training. |
| Dynamic masking | One random target is stored per event during preprocessing; training does not resample the target each epoch. |
| Per-graph waveform and position normalization | Implemented in `normalize_event_graph`. |
| Edge and P/S linear scaling | Finite P/S arrivals are divided by 6000; out-of-window phase picks are marked missing. Edge features are scaled when the stored schema has at least five columns; current models do not use them. |
| Back-azimuth sine/cosine decomposition | Implemented. |
| GCN encoder + basic decoder baseline | GCN and a conv upsampling decoder are implemented, rather than the document's fully linear decoder. |
| STAR encoder and GNO decoder | STAR is adapted and GNO is implemented; GNO argument dispatch is fixed, and single/batched smoke tests pass. Full-data current-code comparisons remain outstanding. |
| P/S/back-azimuth auxiliary heads | Implemented in `SeismicGNN`; the auxiliary model has not been evaluated, and training currently supervises all nodes by default. |
| Smooth-L1 + log-STFT + envelope loss | Implemented. |
| Decomposed reported metrics | Historical counts-derived, legacy earliest-start velocity, and current origin-aligned velocity baseline losses are recorded. No controlled multi-architecture comparison has been evaluated yet. |
| Ablation study | No verified completed ablation results are available. |
| Blog post and reproducible Colab | Required final deliverables remain outstanding. Existing notebooks are exploratory data-processing/validation notebooks, not an end-to-end Colab for Projects 1+2. |

## 8. Remaining Work

The baseline checkpoint and GNO interface blockers are closed. The remaining items below are based on the linked Google Doc; optional cleanup is separated from project deliverables.

### A. Resolve protocol differences

1. Decide how to handle the Google Doc’s 15% unseen-station holdout. The fixed event split does not provide it. Either add a separate fixed spatial-OOD evaluation set or limit the report’s generalization claim to unseen events.
2. Decide whether to implement on-the-fly dynamic masking, as specified, or explicitly report the current fixed-per-event masking as a deviation.

### B. Model verification and experiments

3. Train and evaluate STAR+baseline decoder, GCN+GNO, STAR+GNO, and STAR+GNO+auxiliary heads on the same origin-aligned velocity splits before comparing architectures. The baseline has been retrained for 5 epochs; the historical counts-derived and earliest-start results use different data timing. The existing regular STAR-only/STAR+GNO checkpoints fail to load, and the GNO-only checkpoint is absent.
4. Produce the required comparison of time, spectral, and envelope losses. Cross-correlation, peak-amplitude, and arrival-time metrics are not required.
5. Resolve auxiliary supervision scope. The training code currently applies auxiliary losses to all nodes by default; the Google Doc also describes prediction at the masked target, so the intended target set needs confirmation.

### C. Cleanup and deliverables

6. Create the required Google Colab for Projects 1+2, with working setup, data/model use, evaluation, and documentation. The two existing notebooks cover processing and validation only.
7. Complete the private blog draft and provide the Medium account name. Include motivation, dataset/preprocessing, model choices, actual comparison results, visualizations, code snippets, citations, and a Colab link.
8. Add figures that make the results clear; train/validation/test curves are useful but not a separately stated requirement.

### Optional engineering improvements

- Add automated tests for batching and checkpoint round trips; these support the Colab correctness requirement but are not separately listed as a deliverable.
- Clean up unused scripts and CLI examples only where they could mislead users of the final Colab.
- The edge-feature width mismatch and deterministic split generation do not block work on the canonical saved splits; current models do not consume `edge_attr`.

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
