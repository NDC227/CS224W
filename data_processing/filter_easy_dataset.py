from pathlib import Path
import torch
from torch_geometric.data import Data


def is_easy_graph(
    data: Data,
    min_nodes: int = 4,
    max_nodes: int = 8,
    min_edges: int = 1,
    max_edge_dist_km: float = 150.0,
) -> bool:
    """Returns True if a PyG Data graph meets simple complexity criteria."""
    if not hasattr(data, "x") or data.x is None or data.x.ndim != 3:
        return False

    num_nodes = data.x.size(0)
    if not (min_nodes <= num_nodes <= max_nodes):
        return False

    num_edges = data.edge_index.size(1) if getattr(data, "edge_index", None) is not None else 0
    if num_edges < min_edges:
        return False

    # edge_attr[:, 3] stores Euclidean distance d_ij in km (from step 2)
    if getattr(data, "edge_attr", None) is not None and data.edge_attr.numel() > 0:
        if data.edge_attr.size(1) >= 4:
            max_dist = data.edge_attr[:, 3].max().item()
            if max_dist > max_edge_dist_km:
                return False

    return True


def filter_split_file(
    input_path: Path,
    output_path: Path,
    min_nodes: int = 4,
    max_nodes: int = 8,
    min_edges: int = 1,
    max_edge_dist_km: float = 150.0,
) -> tuple[int, int]:
    """Loads a split .pt list of Data objects, filters it, and saves a new .pt file."""
    dataset = torch.load(input_path, map_location="cpu", weights_only=False)
    filtered = [
        g for g in dataset
        if is_easy_graph(
            g,
            min_nodes=min_nodes,
            max_nodes=max_nodes,
            min_edges=min_edges,
            max_edge_dist_km=max_edge_dist_km,
        )
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(filtered, output_path)
    return len(dataset), len(filtered)


if __name__ == "__main__":
    input_dir = Path("data")
    output_dir = Path("data/splits")

    splits = {
        "train": (f"{input_dir}/train_seismic_graphs_processed.pt", output_dir / "train.pt"),
        "val": (f"{input_dir}/val_seismic_graphs_processed.pt", output_dir / "val.pt"),
        "test": (f"{input_dir}/test_seismic_graphs_processed.pt", output_dir / "test.pt"),
    }

    for split_name, (in_file, out_file) in splits.items():
        if not in_file.exists():
            print(f"[{split_name}] Missing file: {in_file}")
            continue
        orig_n, kept_n = filter_split_file(
            in_file,
            out_file,
            min_nodes=4,
            max_nodes=8,
            min_edges=1,
            max_edge_dist_km=150.0,
        )
        print(f"[{split_name}] Kept {kept_n}/{orig_n} graphs -> {out_file}")