"""Segmentation, topology and seam quality in the pipeline's physical frame."""

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from math import isfinite, pi
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix  # type: ignore[import-untyped]
from scipy.sparse.csgraph import connected_components  # type: ignore[import-untyped]
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

from em_recon.config import Index3, Length3
from em_recon.meshing.mesh_types import TriangleMesh
from em_recon.skeleton.kimimaro_skel import SkeletonResult, skeletonize_labels


@dataclass(frozen=True, slots=True)
class VOIResult:
    voi_split: float
    voi_merge: float
    voi_total: float


def variation_of_information(
    gt_labels: NDArray[Any], pred_labels: NDArray[Any], *, ignore_background: bool = True
) -> VOIResult:
    """Split = H(Pred|GT), merge = H(GT|Pred), in bits. Ignore GT background only."""
    if gt_labels.shape != pred_labels.shape:
        raise ValueError("GT and prediction shapes differ")
    gt, pred = gt_labels.ravel(), pred_labels.ravel()
    if ignore_background:
        keep = gt != 0
        gt, pred = gt[keep], pred[keep]
    if not gt.size:
        return VOIResult(0.0, 0.0, 0.0)
    _, gi, gn = np.unique(gt, return_inverse=True, return_counts=True)
    _, pj, pn = np.unique(pred, return_inverse=True, return_counts=True)
    pairs, counts = np.unique(np.column_stack((gi, pj)), axis=0, return_counts=True)
    probs = counts / gt.size
    split = float(probs @ np.log2(gn[pairs[:, 0]] / counts))
    merge = float(probs @ np.log2(pn[pairs[:, 1]] / counts))
    return VOIResult(split, merge, split + merge)


@dataclass(frozen=True, slots=True)
class ERLResult:
    erl_nm: float
    num_gt_objects: int
    num_splits: int
    num_merges: int


def _components(size: int, edges: NDArray[Any]) -> tuple[int, NDArray[np.int32]]:
    a, b = edges.T
    graph = coo_matrix((np.ones(len(a), dtype=np.bool_), (a, b)), shape=(size, size)).tocsr()
    count, membership = connected_components(graph, directed=False)
    return int(count), membership


def expected_run_length(
    gt_skeleton_edges_or_labels: Sequence[SkeletonResult]
    | Mapping[int, SkeletonResult]
    | NDArray[np.uint64],
    pred_labels: NDArray[Any],
    resolution_nm: Length3,
    *,
    voxel_offset: Index3 = (0, 0, 0),
) -> ERLResult:
    """Length-weighted ERL: sum of squared correct run lengths / all GT cable length.

    A run is connected cable with unchanged nonzero predicted ID. A predicted
    ID annotating multiple GT objects invalidates all of its runs. Edges are
    scored by endpoint labels (supply densely sampled skeletons).
    """
    if pred_labels.ndim != 3 or min(resolution_nm) <= 0 or not np.isfinite(resolution_nm).all():
        raise ValueError("ERL requires a ZYX prediction and finite positive resolution")
    skeletons: Iterable[SkeletonResult]
    if isinstance(gt_skeleton_edges_or_labels, np.ndarray):
        if gt_skeleton_edges_or_labels.shape != pred_labels.shape:
            raise ValueError("GT and prediction shapes differ")
        skeletons = skeletonize_labels(
            gt_skeleton_edges_or_labels, resolution_nm, voxel_offset=voxel_offset
        ).values()
    elif isinstance(gt_skeleton_edges_or_labels, Mapping):
        skeletons = gt_skeleton_edges_or_labels.values()
    else:
        skeletons = gt_skeleton_edges_or_labels
    owners: dict[int, set[int]] = defaultdict(set)
    samples = []
    objects = set()
    for skeleton in skeletons:
        objects.add(skeleton.label_id)
        voxels = np.floor(skeleton.vertices_nm[:, ::-1] / resolution_nm - voxel_offset).astype(
            np.intp
        )
        in_bounds = np.all((voxels >= 0) & (voxels < pred_labels.shape), axis=1)
        ids = np.zeros(len(voxels), dtype=pred_labels.dtype)
        ids[in_bounds] = pred_labels[tuple(voxels[in_bounds].T)]
        for prediction in np.unique(ids[ids != 0]).tolist():
            owners[prediction].add(skeleton.label_id)
        samples.append((skeleton, ids))
    merged = {label for label, sources in owners.items() if len(sources) > 1}
    weighted = total = 0.0
    splits = 0
    for skeleton, ids in samples:
        a, b = skeleton.edges.T
        lengths = np.linalg.norm(skeleton.vertices_nm[a] - skeleton.vertices_nm[b], axis=1)
        total += float(lengths.sum())
        same = ids[a] == ids[b]
        splits += int(np.count_nonzero(~same))
        valid = same & (ids[a] != 0) & ~np.isin(ids[a], list(merged))
        if np.any(valid):
            _, membership = _components(len(ids), skeleton.edges[valid])
            runs = np.bincount(membership[a[valid]], weights=lengths[valid])
            weighted += float(runs @ runs)
    return ERLResult(weighted / total if total else 0.0, len(objects), splits, len(merged))


@dataclass(frozen=True, slots=True)
class GeometryQCResult:
    non_manifold_edges: int
    open_boundary_edges: int
    watertight: bool
    euler_characteristic: int
    num_components: int
    relative_volume_drift: float | None


def check_mesh_geometry(
    mesh: TriangleMesh, pre_smoothing_volume_nm3: float | None = None
) -> GeometryQCResult:
    _, counts = mesh.edge_face_counts()
    opened = int(np.count_nonzero(counts == 1))
    if pre_smoothing_volume_nm3 is not None and pre_smoothing_volume_nm3 <= 0:
        raise ValueError("pre-smoothing volume must be positive")
    drift = (
        None
        if pre_smoothing_volume_nm3 is None
        else (
            abs(abs(mesh.signed_volume_nm3()) - pre_smoothing_volume_nm3) / pre_smoothing_volume_nm3
        )
    )
    return GeometryQCResult(
        int(np.count_nonzero(counts > 2)),
        opened,
        opened == 0,
        len(mesh.vertices_nm) - len(counts) + len(mesh.faces),
        mesh.num_connected_components(),
        drift,
    )


@dataclass(frozen=True, slots=True)
class SeamContinuityResult:
    max_seam_gap_nm: float | None  # None when a boundary has no counterpart.
    unmatched_boundary_vertices: int
    passed: bool
    inconclusive: bool = False


def _component_boundary_rims(
    mesh: TriangleMesh,
    edges: NDArray[np.uint32],
    open_edges: NDArray[np.uint32],
) -> list[list[NDArray[np.float64]]]:
    """Group open boundary loops by the connected mesh component that owns them."""
    if not len(open_edges):
        return []
    _, mesh_comp = _components(len(mesh.vertices_nm), edges)
    vertex_ids, inverse = np.unique(open_edges, return_inverse=True)
    local_edges = inverse.reshape(-1, 2)
    rim_count, rim_membership = _components(len(vertex_ids), local_edges)
    by_comp: dict[int, list[NDArray[np.float64]]] = {}
    for rim_id in range(rim_count):
        v_ids = vertex_ids[rim_membership == rim_id]
        owner = int(mesh_comp[v_ids[0]])
        by_comp.setdefault(owner, []).append(mesh.vertices_nm[v_ids])
    return list(by_comp.values())


@dataclass(frozen=True, slots=True)
class _FacingRim:
    points: NDArray[np.float64]
    transverse: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    distance: float

    def overlaps(self, other: "_FacingRim", tolerance: float) -> bool:
        return bool(
            np.all(
                np.maximum(self.lower, other.lower)
                <= np.minimum(self.upper, other.upper) + tolerance
            )
        )


@dataclass(frozen=True, slots=True)
class _ComponentRims:
    front: list[_FacingRim]
    far: list[_FacingRim]
    distance: float


def _rims_match(a: _FacingRim, b: _FacingRim, tolerance: float) -> bool:
    if not len(a.points) or not len(b.points):
        return False
    d_ab, _ = cKDTree(b.points).query(a.points)
    d_ba, _ = cKDTree(a.points).query(b.points)
    return float(d_ab.max()) <= tolerance and float(d_ba.max()) <= tolerance


def _front_rims(components: list[_ComponentRims], tolerance: float) -> list[_FacingRim]:
    # Keep each connected mesh component's cut-facing rim(s), excluding only
    # continuation segments whose front rim is welded to a nearer component's
    # far rim (same tube chain, e.g. [2, 3] behind [1, 2] at x=1). Never hide
    # an independent nested branch based on bounding-box overlap alone.
    ordered = sorted(components, key=lambda comp: comp.distance)
    known_far: list[_FacingRim] = []
    active: list[_FacingRim] = []
    for comp in ordered:
        for front_rim in comp.front:
            if not any(_rims_match(front_rim, far_rim, tolerance) for far_rim in known_far):
                active.append(front_rim)
        known_far.extend(comp.far)
    return active


def _rim_gap(rim: _FacingRim, tree: cKDTree, tolerance: float) -> tuple[float, int]:
    distances, _ = tree.query(rim.points)
    return float(distances.max()), int(np.count_nonzero(distances > tolerance))


def check_seam_continuity(
    chunk_meshes: Sequence[TriangleMesh],
    boundary_planes_nm: Sequence[tuple[int, float]],
    tolerance_nm: float,
) -> SeamContinuityResult:
    """Compare open seam vertices across opposite sides of XYZ axis planes."""
    if not isfinite(tolerance_nm) or tolerance_nm < 0:
        raise ValueError("expected a finite nonnegative seam tolerance")
    if any(axis not in (0, 1, 2) or not isfinite(value) for axis, value in boundary_planes_nm):
        raise ValueError("expected (XYZ axis index, finite plane offset)")
    groups: dict[tuple[int, float, int], tuple[list[_ComponentRims], list[_ComponentRims]]] = {}
    exact_keys: set[tuple[int, float, int]] = set()
    label_sides: dict[tuple[int, float, int], set[int]] = {}
    unmatched = 0
    for mesh in chunk_meshes:
        if not len(mesh.vertices_nm):
            continue
        edges, counts = mesh.edge_face_counts()
        open_edges = edges[counts == 1]
        boundary = (
            mesh.vertices_nm[np.unique(open_edges)]
            if len(open_edges)
            else np.empty((0, 3), dtype=np.float64)
        )
        comp_rim_lists = _component_boundary_rims(mesh, edges, open_edges)
        for axis, value in boundary_planes_nm:
            lo, hi = float(mesh.vertices_nm[:, axis].min()), float(mesh.vertices_nm[:, axis].max())
            on_plane = np.isclose(boundary[:, axis], value, atol=1e-8, rtol=0)
            if lo < value - 1e-8 and hi > value + 1e-8:
                # This mesh already spans the plane; an opening on it is a crack.
                unmatched += int(np.count_nonzero(on_plane))
                continue
            side = int(hi - value > value - lo)
            key = (axis, value, mesh.label_id)
            label_sides.setdefault(key, set()).add(side)
            transverse_axes = [i for i in range(3) if i != axis]
            for comp_rims in comp_rim_lists:
                facing: list[_FacingRim] = []
                for rim in comp_rims:
                    distances = np.abs(rim[:, axis] - value)
                    distance = float(distances.min())
                    if distance <= 1e-8:
                        exact_keys.add(key)
                        rim = rim[distances <= 1e-8]
                    projected = rim[:, transverse_axes]
                    facing.append(
                        _FacingRim(
                            rim, projected, projected.min(axis=0), projected.max(axis=0), distance
                        )
                    )
                min_dist = min(r.distance for r in facing)
                front = [r for r in facing if r.distance <= min_dist + 1e-8]
                far = [r for r in facing if r.distance > min_dist + 1e-8]
                groups.setdefault(key, ([], []))[side].append(_ComponentRims(front, far, min_dist))
    gap = 0.0
    missing = unmatched > 0
    # Only labels present on both sides of a plane (or with an explicit cut on the plane)
    # define a seam across that plane; one-sided remote objects do not cross the plane.
    seam_keys = {key for key, sides in label_sides.items() if len(sides) == 2} | exact_keys
    for key in seam_keys:
        candidates = groups.get(key, ([], []))
        lower, upper = (_front_rims(rims, tolerance_nm) for rims in candidates)
        if not lower or not upper:
            unmatched += sum(len(rim.points) for rim in (*lower, *upper))
            missing = True
            continue
        lower_trees = [(rim, cKDTree(rim.transverse), cKDTree(rim.points)) for rim in lower]
        upper_trees = [(rim, cKDTree(rim.transverse), cKDTree(rim.points)) for rim in upper]
        exact_pairs: list[tuple[float, int, int]] = []
        for i, (a, a_tree, _) in enumerate(lower_trees):
            if a.distance > 1e-8:
                continue
            for j, (b, b_tree, _) in enumerate(upper_trees):
                if b.distance <= 1e-8 and a.overlaps(b, tolerance_nm):
                    separation = max(
                        float(a_tree.query(b.transverse)[0].max()),
                        float(b_tree.query(a.transverse)[0].max()),
                    )
                    if separation <= tolerance_nm:
                        exact_pairs.append((separation, i, j))
        paired_lower: set[int] = set()
        paired_upper: set[int] = set()
        for _, i, j in sorted(exact_pairs):
            if i in paired_lower or j in paired_upper:
                continue
            paired_lower.add(i)
            paired_upper.add(j)
            for matched_rim, tree in ((lower[i], upper_trees[j][2]), (upper[j], lower_trees[i][2])):
                distance, count = _rim_gap(matched_rim, tree, tolerance_nm)
                gap = max(gap, distance)
                unmatched += count
        for side_rims, opposite, paired in (
            (lower, upper_trees, paired_lower),
            (upper, lower_trees, paired_upper),
        ):
            for i, unmatched_rim in enumerate(side_rims):
                if i in paired:
                    continue
                matches = [
                    (
                        float(transverse_tree.query(unmatched_rim.transverse)[0].max()),
                        other.distance,
                        tree,
                    )
                    for other, transverse_tree, tree in opposite
                    if unmatched_rim.overlaps(other, tolerance_nm)
                    or max(unmatched_rim.distance, other.distance) <= 1e-8
                ]
                if not matches:
                    unmatched += len(unmatched_rim.points)
                    missing = True
                    continue
                _, _, tree = min(matches, key=lambda match: match[:2])
                distance, count = _rim_gap(unmatched_rim, tree, tolerance_nm)
                gap = max(gap, distance)
                unmatched += count
    return SeamContinuityResult(
        None if missing else gap, unmatched, not missing and unmatched == 0, missing
    )


@dataclass(frozen=True, slots=True)
class SpineNeckQCResult:
    connected: bool
    num_components: int
    passed: bool


def _containing_components(
    mesh: TriangleMesh, point: Length3, membership: NDArray[np.int32]
) -> set[int]:
    # Signed solid angle distinguishes a removed head from a head that is
    # merely closer to the shaft than to any other object.
    a, b, c = (mesh.vertices_nm[mesh.faces] - point).transpose(1, 0, 2)
    na, nb, nc = (np.linalg.norm(v, axis=1) for v in (a, b, c))
    dot = np.einsum
    numerator = dot("ij,ij->i", a, np.cross(b, c))
    denominator = (
        na * nb * nc
        + dot("ij,ij->i", a, b) * nc
        + dot("ij,ij->i", b, c) * na
        + dot("ij,ij->i", c, a) * nb
    )
    angles = np.bincount(
        membership[mesh.faces[:, 0]], weights=2 * np.arctan2(numerator, denominator)
    )
    return set(np.flatnonzero(np.abs(angles) > 2 * pi).tolist())


def assert_spine_neck_preserved(
    mesh: TriangleMesh, spine_head_point_nm: Length3, shaft_point_nm: Length3
) -> SpineNeckQCResult:
    edges, _ = mesh.edge_face_counts()
    count, membership = _components(len(mesh.vertices_nm), edges)
    connected = bool(
        _containing_components(mesh, spine_head_point_nm, membership)
        & _containing_components(mesh, shaft_point_nm, membership)
    )
    return SpineNeckQCResult(connected, count, connected and count == 1)


def _report_tree(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _report_tree(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _report_tree(child) for key, child in value.items()}
    if isinstance(value, (tuple, list)):
        return [_report_tree(child) for child in value]
    if isinstance(value, np.generic):
        return _report_tree(value.item())
    if (
        value is None
        or isinstance(value, (str, bool, int))
        or (isinstance(value, float) and isfinite(value))
    ):
        return value
    raise ValueError(f"not a finite QC value: {value!r}")


def to_syndb_measurement_observations(
    dataset_id: str, qc_report: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Project scalar metrics with stable dotted names; omit null/text diagnostics."""
    rows: list[dict[str, Any]] = []

    def visit(path: str, node: Any) -> None:
        if isinstance(node, dict):
            for key, child in sorted(node.items()):
                visit(f"{path}.{key}" if path else key, child)
        elif isinstance(node, list):
            for index, child in enumerate(node):
                visit(f"{path}.{index}", child)
        elif isinstance(node, (int, float)):
            metric = path.rsplit(".", 1)[-1]
            unit = "nm" if metric.endswith("_nm") else "bit" if metric.startswith("voi_") else "1"
            rows.append(
                {"dataset_id": dataset_id, "metric_name": path, "value": float(node), "unit": unit}
            )

    visit("", _report_tree(qc_report))
    return rows


def to_syndb_hitl_qc_summary(qc_report: Mapping[str, Any]) -> dict[str, Any]:
    """An informational attachment. Release approval is not a QC output."""
    return {"qc_report": _report_tree(qc_report), "authorizes_release": False}
