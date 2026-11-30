from __future__ import annotations

import math

import pytest

gpd = pytest.importorskip("geopandas")
geom = pytest.importorskip("shapely.geometry")

from gridbuilder.map.towers import (  # noqa: E402
    split_by_towers,
    tower_circuits_220_380,
)

TRUNK = [(8.0, 52.0), (8.1, 52.0)]
BRANCH = [(8.1, 52.0), (8.1, 52.05)]
SPUR = [(8.1, 52.0), (8.2, 52.0)]


def _towers():
    return gpd.GeoDataFrame(
        {
            "osm_id": [1, 2, 3],
            "name": ["trunk", "branch", "spur"],
            "ref": ["4132", "", ""],
            "operator": ["", "", ""],
            "voltages": ["380000;220000", "220000", "380000"],
            "max_kv": [380.0, 220.0, 380.0],
            "mixed_voltage": [False, False, False],
            "circuits_tag": [2.0, 1.0, 2.0],
            "cables": ["6", "3", "6"],
            "location": ["overhead"] * 3,
            "construction": [False] * 3,
            "disused": [False] * 3,
        },
        geometry=[geom.LineString(c) for c in (TRUNK, BRANCH, SPUR)],
        crs="EPSG:4326",
    )


def _lines():
    a = geom.LineString([TRUNK[0], TRUNK[1], SPUR[1]])
    b = geom.LineString([BRANCH[1], (8.1, 52.00018), (8.0, 52.00018)])
    c = geom.LineString([(9.0, 50.0), (9.1, 50.0)])
    return gpd.GeoDataFrame(
        {
            "mrid": ["a", "b", "c"],
            "name": ["A 380", "B 220", "C"],
            "eic": ["EA", "EB", "EC"],
            "voltage_kv": [380.0, 220.0, 380.0],
            "hvdc": [False, False, False],
            "route_quality": ["verified", "mapped", "mapped"],
            "circuit_no": [0, 0, 0],
            "circuits": [1, 1, 1],
        },
        geometry=[a, b, c],
        crs="EPSG:4326",
    )


def test_tower_circuit_count_from_tags() -> None:
    assert tower_circuits_220_380("380000", 2, "6") == 2
    assert tower_circuits_220_380("380000", None, "6") == 2
    assert tower_circuits_220_380("380000;110000", None, "6;6") == 2
    assert tower_circuits_220_380("380000;220000;110000", None, "6;3;6") == 3
    assert math.isnan(tower_circuits_220_380("380000;110000", 4, "12"))
    assert tower_circuits_220_380("380000", 1, "6") == 1
    assert tower_circuits_220_380("380000", 1, "6", upper=True) == 2
    assert tower_circuits_220_380("380000;110000", "1;2", "6;6", upper=True) == 2


def test_circuits_side_by_side_on_shared_tower_line() -> None:
    pieces, towers = split_by_towers(_lines(), _towers())
    on_trunk = pieces[pieces["tower_way"] == "1"].set_index("mrid")
    assert sorted(on_trunk["circuit_no"]) == [0, 1]
    assert set(on_trunk["circuits"]) == {2}
    assert on_trunk.loc["a", "circuit_no"] == 0
    for mrid in "ab":
        xs = [p[0] for p in on_trunk.loc[mrid].geometry.coords]
        assert xs[-1] > xs[0]
    a_spur = pieces[(pieces["mrid"] == "a") & (pieces["tower_way"] == "3")]
    b_branch = pieces[(pieces["mrid"] == "b") & (pieces["tower_way"] == "2")]
    assert a_spur["circuits"].tolist() == [1] and b_branch["circuits"].tolist() == [1]
    assert pieces.groupby("mrid")["label_piece"].sum().tolist() == [1, 1, 1]
    a_len = pieces[pieces["mrid"] == "a"].to_crs(3035).length.sum()
    assert a_len == pytest.approx(_lines().to_crs(3035).length.iloc[0], rel=1e-3)
    c = pieces[pieces["mrid"] == "c"]
    assert len(c) == 1 and c["tower_way"].iat[0] == ""

    t = towers.set_index("osm_id")
    assert t.loc[1, "model_circuits"] == 2 and t.loc[1, "mismatch"] == ""
    assert t.loc[1, "model_names"] == "A 380; B 220"
    assert t.loc[2, "model_eics"] == "EB" and t.loc[2, "mismatch"] == ""
    assert t.loc[3, "model_circuits"] == 1 and t.loc[3, "mismatch"] == "model_fewer"


def test_mismatch_rule() -> None:
    towers = _towers()
    towers.loc[0, ["voltages", "circuits_tag", "cables"]] = ["380000", 1.0, "3"]
    towers["circuits_max"] = towers["circuits_tag"]
    _, t = split_by_towers(_lines(), towers)
    t = t.set_index("osm_id")
    assert t.loc[1, "other_voltage_circuits"] == 1
    assert t.loc[1, "mismatch"] == "neighbour_pickup"
    short = _towers().assign(geometry=[geom.LineString([(8.0, 52.0), (8.004, 52.0)])] * 3)
    _, t = split_by_towers(_lines(), short)
    assert (t["mismatch"] == "").all()


def test_parallel_circuits_side_by_side_up_to_the_station_edge() -> None:
    import pandas as pd

    from gridbuilder.map.stations import layout_stations

    lines = _lines().assign(bus1=["w|380", "y|220", "c1|380"], bus2=["z|380", "w|220", "c2|380"])
    pieces, towers = split_by_towers(lines, _towers())
    station = geom.box(7.998, 51.999, 8.002, 52.001)
    footprints = gpd.GeoDataFrame({"site": ["w"], "source": ["osm"]}, geometry=[station], crs=4326)
    layers = {
        "lines": pieces,
        "tower_lines": towers,
        "substations": gpd.GeoDataFrame(
            {
                "site": ["w"],
                "name": ["W"],
                "kind": ["substation"],
                "symbol": ["coupling"],
                "max_kv": [380.0],
                "voltages_kv": ["220/380"],
                "transformers": [0],
                "tso": ["TenneT"],
            },
            geometry=[geom.Point(8.0, 52.0)],
            crs=4326,
        ),
        "transformers": gpd.GeoDataFrame(
            pd.DataFrame(columns=["site", "kv_hv", "kv_lv", "slot", "site_transformers"]),
            geometry=[],
            crs=4326,
        ),
        "buses": pd.DataFrame({"bus": ["w|380", "w|220"], "site": ["w", "w"]}),
    }
    out = layout_stations(layers, footprints)
    got = out["lines"]
    assert set(got["mrid"]) == set(pieces["mrid"])
    metric = got.to_crs(3035)
    box = gpd.GeoSeries([station], crs=4326).to_crs(3035).iat[0]
    assert len(out["station_levels"]) == 0
    for mrid in "ab":
        mine = metric[(got["mrid"] == mrid) & (got["station_end"] == "w")]
        assert len(mine) == 1
        coords = list(mine.geometry.iat[0].coords)
        end = min(map(geom.Point, (coords[0], coords[-1])), key=box.exterior.distance)
        assert box.exterior.distance(end) < 1.0
        assert mine.geometry.iat[0].intersection(box).length < 1.0
    assert "bundle" not in got
    trunk = got[got["tower_way"] == "1"]
    assert len(trunk) and set(trunk["circuits"]) == {2}
    away = gpd.GeoDataFrame(
        {"site": ["w"], "source": ["osm"]},
        geometry=[geom.box(8.006, 52.004, 8.009, 52.006)],
        crs=4326,
    )
    moved = layout_stations(layers, away)
    assert moved["station_footprints"]["source"].iat[0] == "box at circuit ends"
    assert set(moved["lines"]["station_end"]) >= {"w"}
