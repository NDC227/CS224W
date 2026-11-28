import torch
from tqdm import tqdm
from pathlib import Path

from data_utils import *

for dataset_path in ["data/train_seismic_graphs.pt", "data/val_seismic_graphs.pt", "data/test_seismic_graphs.pt"]:
    dataset = torch.load(dataset_path, weights_only=False)
    processed_path = dataset_path.split(".")[0] + "_processed.pt"
    previous_masks = None

    if Path(processed_path).exists():
        previous_dataset = torch.load(processed_path, weights_only=False)
        if len(dataset) != len(previous_dataset):
            raise ValueError(f"Raw/processed graph counts differ for {dataset_path}")
        previous_masks = []
        for raw_graph, processed_graph in zip(dataset, previous_dataset):
            if str(raw_graph.source_id) != str(processed_graph.source_id):
                raise ValueError(
                    f"Raw/processed event order differs at {raw_graph.source_id}"
                )
            if not hasattr(processed_graph, "target_mask"):
                raise ValueError(
                    f"Processed graph {processed_graph.source_id} has no target mask"
                )
            previous_masks.append(processed_graph.target_mask)

    normalized_dataset = [normalize_event_graph(data) for data in tqdm(dataset)]
    if previous_masks is None:
        masked_dataset = [
            apply_node_masking(data, num_mask=1)
            for data in tqdm(normalized_dataset)
        ]
    else:
        masked_dataset = [
            apply_node_masking(data, num_mask=1, target_mask=target_mask)
            for data, target_mask in tqdm(zip(normalized_dataset, previous_masks))
        ]

    torch.save(masked_dataset, processed_path)