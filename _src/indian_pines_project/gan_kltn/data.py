from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.io import loadmat
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler


CLASS_NAMES = (
    "Alfalfa",
    "Corn-notill",
    "Corn-mintill",
    "Corn",
    "Grass-pasture",
    "Grass-trees",
    "Grass-pasture-mowed",
    "Hay-windrowed",
    "Oats",
    "Soybean-notill",
    "Soybean-mintill",
    "Soybean-clean",
    "Wheat",
    "Woods",
    "Buildings-Grass-Trees-Drives",
    "Stone-Steel-Towers",
)

# Original DIP label -> official Indian Pines ground-truth label.
DIP_REMAP = np.asarray([0, 2, 3, 5, 6, 8, 10, 11, 12, 14, 1, 4, 7, 9, 13, 15, 16])

EXPECTED_TRAIN_COUNTS = np.asarray(
    [21, 753, 426, 138, 209, 376, 16, 228, 10, 469, 1390, 311, 125, 720, 287, 49]
)
EXPECTED_TEST_COUNTS = np.asarray(
    [25, 675, 404, 99, 274, 354, 12, 250, 10, 503, 1065, 282, 80, 545, 99, 44]
)


@dataclass
class PreparedData:
    x_train: np.ndarray
    y_train: np.ndarray
    train_coords: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    test_coords: np.ndarray
    reduced_cube: np.ndarray
    ground_truth: np.ndarray
    metadata: dict[str, Any]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            x_train=self.x_train,
            y_train=self.y_train,
            train_coords=self.train_coords,
            x_test=self.x_test,
            y_test=self.y_test,
            test_coords=self.test_coords,
            reduced_cube=self.reduced_cube,
            ground_truth=self.ground_truth,
            metadata=np.asarray(json.dumps(self.metadata, ensure_ascii=False)),
        )

    @classmethod
    def load(cls, path: str | Path) -> "PreparedData":
        with np.load(path, allow_pickle=False) as z:
            return cls(
                x_train=z["x_train"],
                y_train=z["y_train"],
                train_coords=z["train_coords"],
                x_test=z["x_test"],
                y_test=z["y_test"],
                test_coords=z["test_coords"],
                reduced_cube=z["reduced_cube"],
                ground_truth=z["ground_truth"],
                metadata=json.loads(str(z["metadata"].item())),
            )


def _find_file(root: Path, filename: str) -> Path:
    exact = list(root.rglob(filename))
    if exact:
        return exact[0]
    wanted = filename.casefold()
    matches = [p for p in root.rglob("*.mat") if p.name.casefold() == wanted]
    if not matches:
        raise FileNotFoundError(f"Không tìm thấy {filename} bên dưới {root}")
    return matches[0]


def _first_data_array(path: Path, preferred_key: str) -> np.ndarray:
    content = loadmat(path)
    if preferred_key in content:
        return np.asarray(content[preferred_key])
    candidates = [v for k, v in content.items() if not k.startswith("__") and isinstance(v, np.ndarray)]
    if len(candidates) != 1:
        raise KeyError(f"Không xác định được biến dữ liệu trong {path}; có các khóa: {list(content)}")
    return np.asarray(candidates[0])


def load_indian_pines(data_dir: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    root = Path(data_dir)
    cube_path = _find_file(root, "indian_pines_corrected.mat")
    gt_path = _find_file(root, "indian_pines_corrected_gt.mat")
    dip_path = _find_file(root, "indianpines_disjoint_dset.mat")
    cube = _first_data_array(cube_path, "indian_pines_corrected").astype(np.float32)
    gt = _first_data_array(gt_path, "indian_pines_gt").astype(np.int16)
    dip_raw = _first_data_array(dip_path, "indianpines_disjoint_dset").astype(np.int16)
    if cube.shape[:2] != gt.shape or gt.shape != dip_raw.shape:
        raise ValueError(f"Kích thước không khớp: cube={cube.shape}, gt={gt.shape}, DIP={dip_raw.shape}")
    return cube, gt, dip_raw


def protocol_b_masks(gt: np.ndarray, dip_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if dip_raw.min() < 0 or dip_raw.max() >= len(DIP_REMAP):
        raise ValueError("Nhãn DIP nằm ngoài miền 0..16")
    dip = DIP_REMAP[dip_raw]
    train_mask = (dip > 0) & (gt > 0) & (dip == gt)
    test_mask = (gt > 0) & ~train_mask
    return train_mask, test_mask, dip


def _counts(labels_zero_based: np.ndarray) -> np.ndarray:
    return np.bincount(labels_zero_based, minlength=len(CLASS_NAMES))


def verify_protocol_b(train_mask: np.ndarray, test_mask: np.ndarray, gt: np.ndarray) -> None:
    train_counts = _counts(gt[train_mask] - 1)
    test_counts = _counts(gt[test_mask] - 1)
    if not np.array_equal(train_counts, EXPECTED_TRAIN_COUNTS):
        raise ValueError(f"Số mẫu train sai giao thức B: {train_counts.tolist()}")
    if not np.array_equal(test_counts, EXPECTED_TEST_COUNTS):
        raise ValueError(f"Số mẫu test sai giao thức B: {test_counts.tolist()}")


def _extract_patches(cube: np.ndarray, coords: np.ndarray, patch_size: int) -> np.ndarray:
    if patch_size % 2 != 1:
        raise ValueError("patch_size phải là số lẻ")
    margin = patch_size // 2
    padded = np.pad(cube, ((margin, margin), (margin, margin), (0, 0)), mode="constant")
    patches = np.empty((len(coords), patch_size, patch_size, cube.shape[-1], 1), dtype=np.float32)
    for i, (row, col) in enumerate(coords):
        patches[i, ..., 0] = padded[row : row + patch_size, col : col + patch_size]
    return patches


def _coords_hash(coords: np.ndarray) -> str:
    normalized = np.ascontiguousarray(coords, dtype="<i8")
    return hashlib.sha256(normalized.tobytes()).hexdigest()


def prepare_indian_pines(
    data_dir: str | Path,
    *,
    n_components: int = 40,
    patch_size: int = 11,
    random_state: int = 42,
    preprocessor_path: str | Path | None = None,
) -> PreparedData:
    cube, gt, dip_raw = load_indian_pines(data_dir)
    train_mask, test_mask, dip = protocol_b_masks(gt, dip_raw)
    verify_protocol_b(train_mask, test_mask, gt)

    train_coords = np.argwhere(train_mask).astype(np.int16)
    test_coords = np.argwhere(test_mask).astype(np.int16)
    train_spectra = cube[train_mask].astype(np.float64)

    # Leakage-safe fit: PCA and scaling parameters see only the 5,528 train centers.
    pca = PCA(n_components=n_components, random_state=random_state)
    train_reduced = pca.fit_transform(train_spectra)
    scaler = MinMaxScaler(feature_range=(-1.0, 1.0)).fit(train_reduced)
    all_reduced = pca.transform(cube.reshape(-1, cube.shape[-1]).astype(np.float64))
    reduced_cube = scaler.transform(all_reduced).reshape(*cube.shape[:2], n_components).astype(np.float32)

    x_train = _extract_patches(reduced_cube, train_coords, patch_size)
    x_test = _extract_patches(reduced_cube, test_coords, patch_size)
    y_train = (gt[train_mask] - 1).astype(np.int64)
    y_test = (gt[test_mask] - 1).astype(np.int64)

    metadata = {
        "protocol": "B: DIP>0 and GT>0 and remapped_DIP==GT",
        "n_components": n_components,
        "patch_size": patch_size,
        "random_state": random_state,
        "train_size": int(len(y_train)),
        "test_size": int(len(y_test)),
        "train_counts": _counts(y_train).tolist(),
        "test_counts": _counts(y_test).tolist(),
        "train_coords_sha256": _coords_hash(train_coords),
        "test_coords_sha256": _coords_hash(test_coords),
        "dip_positive": int((dip > 0).sum()),
        "dip_gt_zero": int(((dip > 0) & (gt == 0)).sum()),
        "dip_gt_mismatch": int(((dip > 0) & (gt > 0) & (dip != gt)).sum()),
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
    }
    if preprocessor_path is not None:
        out = Path(preprocessor_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pca": pca, "scaler": scaler, "metadata": metadata}, out)

    return PreparedData(
        x_train=x_train,
        y_train=y_train,
        train_coords=train_coords,
        x_test=x_test,
        y_test=y_test,
        test_coords=test_coords,
        reduced_cube=reduced_cube,
        ground_truth=gt,
        metadata=metadata,
    )


def stratified_development_split(
    labels: np.ndarray, *, validation_fraction: float = 0.2, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Per-class split using round(n*ratio), with at least two validation samples."""
    rng = np.random.default_rng(seed)
    train_parts: list[np.ndarray] = []
    validation_parts: list[np.ndarray] = []
    for class_id in range(len(CLASS_NAMES)):
        indices = np.flatnonzero(labels == class_id)
        indices = rng.permutation(indices)
        n_val = max(2, int(np.floor(len(indices) * validation_fraction + 0.5)))
        n_val = min(n_val, len(indices) - 1)
        validation_parts.append(indices[:n_val])
        train_parts.append(indices[n_val:])
    return np.concatenate(train_parts), np.concatenate(validation_parts)


def build_knn_graphs(
    x_train: np.ndarray, y_train: np.ndarray, *, k: int = 3
) -> dict[int, np.ndarray]:
    """Build deterministic same-class k-NN graphs using float64 Euclidean distance."""
    from scipy.spatial.distance import cdist

    graphs: dict[int, np.ndarray] = {}
    majority = int(np.argmax(_counts(y_train)))
    for class_id in range(len(CLASS_NAMES)):
        if class_id == majority:
            continue
        class_x = np.asarray(x_train[y_train == class_id].reshape(-1, np.prod(x_train.shape[1:])), dtype=np.float64)
        if len(class_x) <= k:
            raise ValueError(f"Lớp {class_id + 1} không đủ mẫu để lấy {k} láng giềng")
        distance = cdist(class_x, class_x, metric="euclidean")
        np.fill_diagonal(distance, np.inf)
        # Stable sort makes the support index the tie-breaker.
        graphs[class_id] = np.argsort(distance, axis=1, kind="stable")[:, :k].astype(np.int32)
    return graphs

