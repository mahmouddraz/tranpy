"""Physical OSM tower lines for the grid map, display only."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gridbuilder.flags import as_flags
from tranpy.core.optional import require

__all__ = [
    "MATCH_M",
    "MIN_RUN_M",
    "SHORT_WAY_KM",
    "TOWER_COLUMNS",
    "assign_runs",
    "read_tower_ways",
    "split_by_towers",
    "tower_circuits_220_380",
]

CRS = "EPSG:4326"
METRIC_CRS = "EPSG:3035"
TOWER_KV = (220_000, 380_000)
MATCH_M = 60.0
SAMPLE_M = 25.0
MIN_RUN_M = 150.0
SHORT_WAY_KM = 0.5
PARALLEL_SHARE = 0.3
TOWER_COLUMNS = (
    "osm_id",
    "name",
    "ref",
    "operator",
    "voltages",
    "max_kv",
    "mixed_voltage",
    "circuits_tag",
    "circuits_max",
    "cables",
    "location",
    "construction",
    "disused",
)


def _text(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value)


def _number(value: Any) -> float:
    try:
        return float(str(value).split(";")[0])
    except (TypeError, ValueError):
        return float("nan")


def _kv_parts(voltages: str) -> list[int]:
    out = []
    for part in voltages.split(";"):
        try:
            out.append(int(float(part)))
        except ValueError:
            out.append(0)
    return out


def tower_circuits_220_380(
    voltages: str, circuits: Any, cables: Any, *, upper: bool = False
) -> float:
    """Count 220/380 kV circuits on a way, NaN if unknown."""
    kv = _kv_parts(voltages)
    hv = [k in TOWER_KV for k in kv]
    circ = [_number(c) for c in _text(circuits).split(";")] if _text(circuits) else []
    cab = [_number(c) // 3 for c in _text(cables).split(";")] if _text(cables) else []
    if all(hv):
        counts = [
            float(sum(parts))
            for parts in (circ, cab)
            if parts and len(parts) in (1, len(kv)) and all(np.isfinite(parts))
        ]
        if not counts:
            return float("nan")
        return max(counts) if upper else counts[0]
    aligned = [p for p in (circ, cab) if len(p) == len(kv) and all(np.isfinite(p))]
    if not aligned:
        return float("nan")
    use = aligned if upper else aligned[:1]
    return float(sum(max(p[i] for p in use) for i, h in enumerate(hv) if h))


def read_tower_ways(path: str | Path, *, overpass: Sequence[str | Path] = ()) -> Any:
    """Read 220/380 kV OSM power line ways as GeoDataFrame."""
    gpd = require("geopandas", "grid")
    geom = require("shapely.geometry", "grid")
    src = gpd.read_parquet(path).to_crs(CRS)
    frame = pd.DataFrame(
        {
            "osm_id": src["id"].astype("int64"),
            "name": src["name"].map(_text),
            "ref": src["ref"].map(_text),
            "operator": src["operator"].map(_text),
            "voltages": src["voltages"].map(_text),
            "circuits_raw": src["circuits"],
            "cables": src["cables"].map(_text),
            "location": src["location"].map(_text),
            "construction": as_flags(src["construction"]),
            "disused": as_flags(src["disused"]),
        }
    )
    frames = [gpd.GeoDataFrame(frame, geometry=src.geometry.to_numpy(), crs=CRS)]
    for extra in overpass:
        rows, shapes = [], []
        for e in json.loads(Path(extra).read_text(encoding="utf-8"))["elements"]:
            tags = e.get("tags", {})
            if e.get("type") != "way" or tags.get("power") != "line" or len(e["geometry"]) < 2:
                continue
            rows.append(
                {
                    "osm_id": int(e["id"]),
                    "name": tags.get("name", ""),
                    "ref": tags.get("ref", ""),
                    "operator": tags.get("operator", ""),
                    "voltages": tags.get("voltage", ""),
                    "circuits_raw": tags.get("circuits"),
                    "cables": tags.get("cables", ""),
                    "location": tags.get("location", "overhead"),
                    "construction": False,
                    "disused": False,
                }
            )
            shapes.append(geom.LineString([(q["lon"], q["lat"]) for q in e["geometry"]]))
        if rows:
            frames.append(gpd.GeoDataFrame(pd.DataFrame(rows), geometry=shapes, crs=CRS))
    ways = pd.concat(frames, ignore_index=True).drop_duplicates("osm_id", keep="first")
    kv = ways["voltages"].map(_kv_parts)
    ways = ways[[any(k in TOWER_KV for k in v) for v in kv]].copy()
    kv = ways["voltages"].map(_kv_parts)
    ways["max_kv"] = [max(k for k in v if k in TOWER_KV) / 1000 for v in kv]
    ways["mixed_voltage"] = [any(k not in TOWER_KV for k in v) for v in kv]
    ways["circuits_tag"] = [
        tower_circuits_220_380(v, c, b)
        for v, c, b in zip(ways["voltages"], ways["circuits_raw"], ways["cables"], strict=True)
    ]
    ways["circuits_max"] = [
        tower_circuits_220_380(v, c, b, upper=True)
        for v, c, b in zip(ways["voltages"], ways["circuits_raw"], ways["cables"], strict=True)
    ]
    ways = ways[[*TOWER_COLUMNS, "geometry"]].reset_index(drop=True)
    return gpd.GeoDataFrame(ways, geometry="geometry", crs=CRS)


def assign_runs(
    circuit_m: Any, ways_m: Any, way_length_m: Sequence[float]
) -> list[tuple[float, float, int]]:
    """Assign stretches of a metric circuit line to ways."""
    shapely = require("shapely", "grid")
    length = float(circuit_m.length)
    if length <= 0:
        return [(0.0, length, -1)]
    dist = np.append(np.arange(0.0, length, SAMPLE_M), length)
    pts = shapely.line_interpolate_point(circuit_m, dist)
    tree = shapely.STRtree(ways_m)
    pi, wi = tree.query_nearest(pts, max_distance=MATCH_M, all_matches=False)
    label = np.full(len(dist), -1, dtype=int)
    label[pi] = wi

    def runs_of(lab: np.ndarray) -> list[list[int]]:
        out: list[list[int]] = []
        for i, v in enumerate(lab.tolist()):
            if out and out[-1][2] == v:
                out[-1][1] = i
            else:
                out.append([i, i, v])
        return out

    def span(r: list[int]) -> float:
        lo = dist[r[0] - 1] if r[0] else dist[0]
        hi = dist[r[1] + 1] if r[1] + 1 < len(dist) else dist[-1]
        return float(hi - lo) / 2.0 + float(dist[r[1]] - dist[r[0]]) / 2.0

    for r in runs_of(label):
        w = r[2]
        if w >= 0 and span(r) < MIN_RUN_M and span(r) < 0.5 * way_length_m[w]:
            label[r[0] : r[1] + 1] = -1
    runs = runs_of(label)
    for k, r in enumerate(runs):
        if r[2] == -1 and span(r) < MIN_RUN_M and len(runs) > 1:
            fill = runs[k - 1][2] if k else runs[k + 1][2]
            label[r[0] : r[1] + 1] = fill
    out = []
    runs = runs_of(label)
    for k, (a, b, w) in enumerate(runs):
        start = 0.0 if k == 0 else float(dist[a - 1] + dist[a]) / 2.0
        end = length if k == len(runs) - 1 else float(dist[b] + dist[b + 1]) / 2.0
        out.append((start, end, w))
    return out


def _canonical_forward(coords: Sequence[tuple[float, float]]) -> bool:
    (x0, y0), (x1, y1) = coords[0], coords[-1]
    dx, dy = x1 - x0, y1 - y0
    return dx > 0 if abs(dx) > 0.3 * abs(dy) else dy > 0


def split_by_towers(lines: Any, towers: Any) -> tuple[Any, Any]:
    """Cut drawn circuits at tower-line boundaries and slot them."""
    gpd = require("geopandas", "grid")
    shapely = require("shapely", "grid")
    ops = require("shapely.ops", "grid")
    lines = lines.reset_index(drop=True)
    ways_m = towers.to_crs(METRIC_CRS).geometry.to_numpy()
    way_len = shapely.length(ways_m).tolist()
    lines_m = lines.to_crs(METRIC_CRS).geometry.to_numpy()
    eligible = (
        ~lines["hvdc"].astype(bool) & ~lines["route_quality"].isin(["straight", "in_station"])
    ).to_numpy()
    runs: list[list[tuple[float, float, int]]] = []
    carried: dict[int, set[int]] = {}
    for i, g in enumerate(lines_m):
        r = assign_runs(g, ways_m, way_len) if eligible[i] and len(ways_m) else []
        runs.append(r)
        for _, _, w in r:
            if w >= 0:
                carried.setdefault(w, set()).add(i)
    kv = lines["voltage_kv"].astype(float).tolist()
    names = lines["name"].astype(str).tolist()
    slot: dict[tuple[int, int], tuple[int, int]] = {}
    for w, members in carried.items():
        order = sorted(members, key=lambda i: (-kv[i], names[i], i))
        for k, i in enumerate(order):
            slot[(w, i)] = (k, len(order))
    forward = [_canonical_forward(list(g.coords)) for g in towers.geometry]
    rows: list[dict[str, Any]] = []
    shapes: list[Any] = []
    for i, row in enumerate(lines.drop(columns="geometry").to_dict("records")):
        g = lines.geometry.iloc[i]
        if not runs[i] or all(w < 0 for _, _, w in runs[i]):
            rows.append({**row, "tower_way": "", "piece": 0, "pieces": 1, "label_piece": True})
            shapes.append(g)
            continue
        total = float(lines_m[i].length)
        parts: list[tuple[float, float, tuple[int, int], bool, list[str]]] = []
        for start, end, w in runs[i]:
            if w >= 0:
                k, n = slot[(w, i)]
                way = ways_m[w]
                p0 = shapely.line_interpolate_point(lines_m[i], start)
                p1 = shapely.line_interpolate_point(lines_m[i], end)
                along = shapely.line_locate_point(way, p1) >= shapely.line_locate_point(way, p0)
                rev = along != forward[w]
                ids = [str(int(towers["osm_id"].iat[w]))]
            else:
                k, n, rev, ids = 0, 1, False, []
            last = parts[-1] if parts else None
            if last is not None and last[2] == (k, n) and last[3] == rev:
                parts[-1] = (last[0], end, (k, n), rev, last[4] + ids)
            else:
                parts.append((start, end, (k, n), rev, ids))
        lengths = [b - a for a, b, *_ in parts]
        longest = int(np.argmax(lengths))
        for p, (start, end, (k, n), rev, ids) in enumerate(parts):
            piece = ops.substring(g, start / total, end / total, normalized=True)
            if piece.geom_type != "LineString" or piece.length == 0:
                continue
            if rev:
                piece = type(piece)(list(piece.coords)[::-1])
            rows.append(
                {
                    **row,
                    "circuit_no": k,
                    "circuits": n,
                    "tower_way": ";".join(dict.fromkeys(ids)),
                    "piece": p,
                    "pieces": len(parts),
                    "label_piece": p == longest,
                }
            )
            shapes.append(piece)
    pieces = gpd.GeoDataFrame(pd.DataFrame(rows), geometry=shapes, crs=lines.crs)

    out = towers.copy()
    on_way = [
        sorted(carried.get(w, set()), key=lambda i: (-kv[i], names[i])) for w in range(len(out))
    ]
    out["model_circuits"] = [len(m) for m in on_way]
    out["model_names"] = ["; ".join(names[i] for i in m) for m in on_way]
    out["model_eics"] = ["; ".join(_text(lines["eic"].iat[i]) for i in m) for m in on_way]
    out["model_kv"] = ["; ".join(f"{kv[i]:g}" for i in m) for m in on_way]
    tag = out["circuits_tag"].astype(float)
    upper = np.fmax(out["circuits_max"].astype(float), tag) if "circuits_max" in out else tag
    model = out["model_circuits"]
    out["length_km"] = (shapely.length(ways_m) / 1000.0).round(3)
    way_kv = [set(_kv_parts(v)) for v in out["voltages"].map(_text)]
    out["other_voltage_circuits"] = [
        sum(1 for i in m if round(kv[i] * 1000) not in way_kv[w]) for w, m in enumerate(on_way)
    ]
    out["parallel_way"] = ""
    more = np.flatnonzero((model > upper).to_numpy() & (out["length_km"] >= SHORT_WAY_KM))
    tree = shapely.STRtree(ways_m)
    ids = out["osm_id"].astype("int64").to_numpy()
    parallel = out.columns.get_loc("parallel_way")
    for m in more.tolist():
        for j in tree.query(shapely.buffer(ways_m[m], MATCH_M)).tolist():
            if j == m:
                continue
            band = shapely.buffer(ways_m[j], MATCH_M)
            if shapely.length(shapely.intersection(ways_m[m], band)) >= PARALLEL_SHARE * way_len[m]:
                out.iat[m, parallel] = str(ids[j])
                break
    pickup = (model - out["other_voltage_circuits"] <= upper) | (out["parallel_way"] != "")
    out["mismatch"] = np.select(
        [
            out["length_km"] < SHORT_WAY_KM,
            model == 0,
            tag.isna(),
            model < tag,
            (model > upper) & pickup,
            model > upper,
        ],
        ["", "no_model_circuit", "no_tag", "model_fewer", "neighbour_pickup", "model_more"],
        "",
    )
    return pieces, out


def empty_tower_lines() -> Any:
    """Return an empty tower lines layer."""
    gpd = require("geopandas", "grid")
    cols = [
        *TOWER_COLUMNS,
        "length_km",
        "model_circuits",
        "model_names",
        "model_eics",
        "model_kv",
        "other_voltage_circuits",
        "parallel_way",
        "mismatch",
    ]
    return gpd.GeoDataFrame(
        pd.DataFrame({c: pd.Series(dtype=object) for c in cols}), geometry=[], crs=CRS
    )
