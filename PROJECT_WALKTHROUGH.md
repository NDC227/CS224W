# CS224W Project Codebase Walkthrough and Status Report

## 1. Project Goal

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

## 2. Repository Map

| Path | Purpose |
|---|---|
| `data_processing/data_processing.py` | Filters STEAD metadata and HDF5 traces, aligns traces by event time, creates station graphs, and makes 70/15/15 event splits. |
| `data_processing/data_utils.py` | Implements trace processing, graph construction, waveform/coordinate/edge normalization, and masking. |
| `data_processing/data_postprocessing.py` | Normalizes saved graph datasets and writes the processed versions. |
| `data_processing/filter_easy_dataset.py` | Creates a small/medium-complexity subset for debugging. |
| `utils.py` | Defines the public model factory and simple masking helpers. |
| `train.py` | Main batched training/evaluation entry point. |
| `batch_overfit.py` | Sanity check that trains on a fixed small set of graphs. |
| `eval.py` | Test-set reconstruction loss and currently inactive metric computations. |
| `visualize_reconstruction.py` | Plots one reconstructed target waveform against ground truth. |
| `loss_functions/reconstruction_loss.py` | Combined time, spectral, and amplitude-envelope loss. |
| `models/seismic_gnn.py` | Shared encoder/decoder wrapper with optional auxiliary heads. |
| `models/baseline_model.py` | Temporal CNN + MLP coordinates + GCN encoder and convolutional waveform decoder. |
| `models/star_encoder_only.py` | Temporal CNN/transformer and STAR-style spatial attention encoder. |
| `models/gno.py` | Coordinate-conditioned neural integral operator decoder. |
| `trained_models/` | Saved baseline, STAR-only, and STAR+GNO checkpoints. |

## 3. End-to-End Data Flow

### 3.1 Raw processing

`data_processing/data_processing.py`:

1. Reads `raw_data/chunk2.csv` and `raw_data/chunk2.hdf5`.
2. Keeps local earthquake traces with all three-component SNR thresholds met and at least five stations per event.
3. Deduplicates station/source pairs and removes events whose station start times span more than 60 seconds.
4. Aligns waveforms to a common event-relative time origin.
5. Truncates or pads each aligned waveform to 6000 samples.
6. Builds a complete station graph and edge attributes.
7. Splits event IDs randomly with seed 42: 70% train, 15% validation, 15% test.
8. Saves raw PyG graph lists to `data/*_seismic_graphs.pt`.

The checked-in data contains 804 graphs: 562 train, 121 validation, and 121 test. Node counts are mostly 5–6; the largest observed graph has 9 nodes. Every graph is 6000 samples × 3 channels.

### 3.2 Normalization and masking

`normalize_event_graph` in `data_processing/data_utils.py` performs event-level normalization:

- Waveforms are Z-scored using event context stations.
- ECEF coordinates are centered and scaled per event.
- Relative positions/distance are divided by 200 km.
- Travel delay is divided by 33 seconds.
- P/S arrivals are divided by 6000 to produce [0,1] targets.
- Back-azimuth is converted to `[sin(angle), cos(angle)]`.

`apply_node_masking` then:

- Selects one station if `num_mask=1` is used.
- Copies its original waveform into `data.y`.
- Replaces that node’s input waveform with zeros.
- Sets `target_mask[node] = True`.
- Sets `mask_channel[node] = 0` and observed nodes to 1.

The masking convention is consistent across decoders: 0 means target/missing; 1 means observed/context.

## 4. Model Walkthrough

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

The GNO is supposed to operate graph-wise when a batch contains more than one event.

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

The phase-correlated cross-correlation, peak-amplitude error, and arrival-time metric code is present but commented out. It does not currently produce a complete test report with all planned metrics.

The project document specifies each component of the reconstruction loss as a reportable metric. These decomposed values are more important than adding unrelated waveform metrics. The implemented cross-correlation, PAE, and arrival metrics are useful only if they are part of an explicitly planned deliverable; the document does not require them for evaluation, and auxiliary heads are explicitly excluded from final evaluation.

`visualize_reconstruction.py` plots the three E/N/Z channels for the selected masked station.

## 7. Verified Data/Checkpoint Status

- All Python files compile successfully with `python -m compileall -q .`.
- The data splits are event-based and generated with deterministic seed 42.
- Three checkpoint files are present:
  - `trained_models/seismic_baseline_model.pth`
  - `trained_models/star_only_model.pth`
  - `trained_models/star_gno_model.pth`
- A baseline test run was blocked because `seismic_baseline_model.pth` uses old, unwrapped parameter names such as `temporal_encoder.*`, while the current `SeismicGNN` expects `encoder.temporal_encoder.*`.
- The STAR-only and STAR+GNO checkpoints use wrapped `encoder.*`/`decoder.*` keys and are structurally closer to the current API.
- The project document is now accessible. It requires an ablation from GNN + basic decoder through STAR + GNO + auxiliary heads, decomposed waveform-loss reporting, and final blog/Colab deliverables.

## 7.1 Project-Document Requirements and Repository Alignment

| Document requirement | Current alignment |
|---|---|
| STEAD local earthquake filtering and active-station filtering | Implemented, although code uses `source_id`/`trace_name` while the document uses event_id terminology. |
| Three-component 6000-sample, 100 Hz waveforms | Implemented in the checked-in data. |
| Graph nodes with lat/lon/elevation or 3D coordinates | Implemented with ECEF 3D coordinates. |
| Dense graph / nearest neighbors or radius topology | Repository currently builds a complete graph in `build_event_edges`; the intended threshold/KNN policy should be verified against the selected filtered graph set. |
| Per-graph waveform and position normalization | Implemented in `normalize_event_graph`. |
| Edge and P/S linear scaling | Implemented by max-radius/delay scaling and division by 6000 samples. |
| Back-azimuth sine/cosine decomposition | Implemented. |
| GCN encoder + basic decoder baseline | GCN and a conv upsampling decoder are implemented, rather than the document's fully linear decoder. |
| STAR encoder and GNO decoder | STAR is adapted and GNO is implemented; GNO argument dispatch is fixed in `SeismicGNN`, and single/batched smoke tests pass. |
| P/S/back-azimuth auxiliary heads | Implemented in `SeismicGNN`, but not exercised as a final test metric. |
| Smooth-L1 + log-STFT + envelope loss | Implemented. |
| Decomposed reported metrics | Training/evaluation code exists, but no final architecture comparison or report has been produced. |
| Ablation study | No verified completed ablation results are available. |
| Blog post and reproducible Colab | No blog or Colab deliverable is present. |

## 8. Known Problems and Left to Do

### P0: Fix before normal model runs

1. **GNO integration in `SeismicGNN.forward` is fixed.**
   - All decoders now use the common interface:
     `decoder(h, mask_channel, pos=pos, batch=batch)`.
   - `GNO_Decoder` accepts that interface and uses `pos` and `batch` for
     graph-aware coordinate integration.
   - The baseline and GNO decoders both pass a direct single-graph smoke test,
     and GNO passes a two-graph batched smoke test.

2. **Restore baseline checkpoint compatibility or retrain baseline.**
   - The legacy checkpoint is keyed as `BaselineEncoder` state directly plus an old decoder.
   - The current wrapper adds `encoder.` and `decoder.` prefixes.
   - Add an explicit compatibility loader, or retrain and save the current wrapped state dict.

3. **Run a complete baseline evaluation after the checkpoint fix.**
   - There are currently no verified test metrics from this codebase.
   - Confirm that target and prediction shapes remain aligned for batched evaluation.

### P1: Complete evaluation

4. **Reactivate and verify all intended metrics in `eval.py`.**
   - Phase-aligned cross-correlation
   - Relative peak-amplitude error
   - P/S arrival-time error
   - Reconstruction loss means and standard deviations
   - Per-architecture comparison table

5. **Verify auxiliary-head behavior.**
   - Confirm target/observed masking semantics.
   - `obs_mask` is not attached during preprocessing, so current training defaults to all nodes.
   - Validate P/S and back-azimuth target shapes across batch sizes.
   - Add clear arrival metrics in sample/second units.

6. **Add test coverage and shape tests.**
   - Baseline, STAR-only, GNO-only, STAR+GNO
   - Batch size 1 and batch size >1
   - Single and multiple target nodes
   - CPU and CUDA, if available
   - Checkpoint save/load round trips

### P2: Harden batching and implementation

7. **Review graph batching in STAR and GNO.**
   - The STAR adjacency is dense and does not carry explicit graph-batch boundaries.
   - GNO is intended to separate graph batches, but the adapter/forward call must first be corrected.

8. **Remove or update stale scripts.**
   - `models/baseline_model_train.py` imports `BaselineSeismicGNN`, which is not in `baseline_model.py`.
   - It calls `ReconstructionLoss(pred, true, target_mask)` with an obsolete signature.
   - `models/seismic_recon_model.py`, `models/gcn_model.py`, `models/st_gt.py`, and unused STAR copied modules need to be marked experimental or removed.

9. **Clean CLI inconsistencies.**
   - `train.py`/`batch_overfit.py` accept `experimental`, but `utils.build_model` rejects it.
   - Example comments refer to `baseline_aux`, while argparse supports `baseline` plus `--use_aux`.
   - Evaluation comments refer to checkpoint names that do not exist.
   - Standardize the model names and checkpoint naming.

10. **Make preprocessing reproducible and transparent.**
    - Include a rerun command and split summary.
    - Confirm SNR filtering, deduplication, event criteria, and edge construction are document-aligned.
    - Preserve an unmasked copy or explicit denormalization helper for visual outputs.

### P3: Experimental/narrative work

11. **Run STAR-only and STAR+GNO controlled comparisons.**
    - Include GNN+Conv baseline, STAR+Conv, GNN+GNO, and STAR+GNO.
    - Add STAR+GNO+auxiliary heads as the final experimental configuration.
    - Keep all architectures on the same event splits and masking policy.
12. **Run overfit experiments before full training; diagnose capacity if losses do not move.**
13. **Add train/validation/test curves and final qualitative reconstructions.**
14. **Write a final-methods report using actual values and ablations.**
    - Include motivation, STEAD data description, preprocessing, graph construction, model architecture diagrams, loss definitions, and ablation table.
    - Use 3-component reconstruction plots and clearly separate training-only auxiliary targets from evaluation metrics.
    - Add paper references for STEAD, STAR, GNO, and any preprocessing formulas used.
15. **Update `README.md` with installation, preprocessing, training, evaluation, and visualization commands.**
16. **Create the required reproducible Colab notebook and private Medium draft.**
    - Include team names at the beginning of the blog in the required format.
    - Provide setup, data download/preprocessing, model loading, evaluation, and visualization steps.
    - Include the Medium account name for submission.

## 9. Suggested Next Session

The immediate implementation order should be:

1. Fix GNO argument dispatch.
2. Add baseline checkpoint compatibility or retrain baseline.
3. Run baseline and GNO-only smoke tests.
4. Reactivate metrics and establish a real architecture comparison table.
5. Create 3–5 plots for the project deliverable.
6. Reconcile the implementation with the Google Doc once read access is granted.
