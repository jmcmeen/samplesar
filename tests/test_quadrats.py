"""Equal-area patches as sampling units: designs.quadrats."""

import warnings

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import box

import samplesar
from samplesar._islands import geodesic_area


def scattered(n=400, seed=0, species=30):
    """Points scattered over about 110 by 110 km at the equator."""
    rng = np.random.default_rng(seed)
    return samplesar.sources.dataframe(
        pd.DataFrame(
            {
                "species": [f"s{i}" for i in rng.integers(0, species, n)],
                "lon": rng.uniform(0, 1, n),
                "lat": rng.uniform(0, 1, n),
            }
        )
    )


def corners():
    """Four clusters at the corners of a square about 100 km on a side,
    holding 1, 2, 3 and 4 species."""
    rows = []
    for (lon, lat), count in zip(
        [(0, 0), (0.9, 0), (0, 0.9), (0.9, 0.9)], (1, 2, 3, 4), strict=True
    ):
        for i in range(8):
            rows.append(
                {
                    "species": f"{lon}-{lat}-{i % count}",
                    "lon": lon + 0.01 * (i % 3),
                    "lat": lat + 0.01 * (i // 3),
                }
            )
    return samplesar.sources.dataframe(pd.DataFrame(rows))


def test_grid_with_a_known_answer():
    # Two columns and two rows of 60 km patches cover the 100 km square,
    # one cluster in each.
    made = samplesar.designs.quadrats(corners(), 60)
    table = made.to_frame()
    assert table["region"].tolist() == [
        "60 km (0, 0)",
        "60 km (0, 1)",
        "60 km (1, 0)",
        "60 km (1, 1)",
    ]
    assert table["species"].tolist() == [1, 3, 2, 4]
    assert table["n_points"].tolist() == [8, 8, 8, 8]
    assert table["size_km"].tolist() == [60.0] * 4
    assert table["area"].tolist() == pytest.approx([3600.0] * 4, rel=1e-5)
    assert made.label == "quadrats (4 patches, 1 size)"
    assert made.layout == "grid"
    assert made.sizes == [60.0]
    assert isinstance(made, samplesar.Quadrats)
    assert isinstance(made, samplesar.Islands)


def test_every_point_is_in_one_patch_of_each_size():
    sample = scattered()
    made = samplesar.designs.quadrats(sample, [7, 15, 40])
    for side in made.sizes:
        names = [name for name in made.regions if made.squares[name][0] == side]
        members = np.concatenate([made._members[name] for name in names])
        assert sorted(members.tolist()) == list(range(sample.n_points))


def test_membership_matches_brute_force():
    sample = scattered(150, seed=2)
    xy = sample.xy
    for made in (
        samplesar.designs.quadrats(sample, [9, 25]),
        samplesar.designs.quadrats(sample, [9, 25], n=6, seed=4),
    ):
        for name in made.regions:
            side, x0, y0 = made.squares[name]
            expected = [
                i for i, (x, y) in enumerate(xy) if x0 <= x < x0 + side and y0 <= y < y0 + side
            ]
            assert made._members[name].tolist() == expected
            # The patch's outline holds the same points, give or take its edge.
            outline = made.regions[name]
            near = outline.buffer(1e-6)
            assert {
                i for i, p in enumerate(sample.points) if near.contains(shapely.Point(p))
            } >= set(expected)
            outside = [i for i in range(sample.n_points) if i not in set(expected)]
            assert not any(
                outline.buffer(-1e-6).contains(shapely.Point(sample.points[i])) for i in outside
            )
            inner = [
                i
                for i in expected
                if outline.buffer(-1e-6).contains(shapely.Point(sample.points[i]))
            ]
            assert len(expected) - len(inner) <= 1


def test_grid_is_centered_and_covers_the_sample():
    sample = scattered()
    made = samplesar.designs.quadrats(sample, 25)
    xy = sample.xy
    x0, y0 = made.origins[25.0]
    cols = 1 + max(col for col, _ in made.cells.values())
    rows = 1 + max(row for _, row in made.cells.values())
    assert x0 < xy[:, 0].min() and x0 + cols * 25 > xy[:, 0].max()
    assert y0 < xy[:, 1].min() and y0 + rows * 25 > xy[:, 1].max()
    assert xy[:, 0].min() - x0 == pytest.approx(x0 + cols * 25 - xy[:, 0].max())
    assert xy[:, 1].min() - y0 == pytest.approx(y0 + rows * 25 - xy[:, 1].max())


def test_a_single_point_gets_one_patch():
    sample = samplesar.sources.dataframe(
        pd.DataFrame({"species": ["a"], "lon": [5.0], "lat": [5.0]})
    )
    table = samplesar.designs.quadrats(sample, 10).to_frame()
    assert table["region"].tolist() == ["10 km (0, 0)"]
    assert table["species"].tolist() == [1]


def test_random_patches_are_reproducible_and_apart():
    sample = scattered()
    made = samplesar.designs.quadrats(sample, [5, 10], n=12, seed=7)
    again = samplesar.designs.quadrats(sample, [5, 10], n=12, seed=7)
    other = samplesar.designs.quadrats(sample, [5, 10], n=12, seed=8)
    assert made.squares == again.squares
    assert made.to_frame().equals(again.to_frame())
    assert made.squares != other.squares
    assert made.layout == "random"
    assert list(made.regions)[:2] == ["5 km #1", "5 km #2"]
    assert len(made.regions) == 24
    xy = sample.xy
    low, high = xy.min(axis=0), xy.max(axis=0)
    for side in (5.0, 10.0):
        placed = [(x, y) for s, x, y in made.squares.values() if s == side]
        assert len(placed) == 12
        for i, (x, y) in enumerate(placed):
            assert low[0] <= x and x + side <= high[0]
            assert low[1] <= y and y + side <= high[1]
            for u, v in placed[:i]:
                assert abs(x - u) >= side or abs(y - v) >= side


def test_patch_areas_are_true_areas():
    sample = scattered()
    made = samplesar.designs.quadrats(sample, 20, n=5, seed=1)
    table = made.to_frame()
    assert table["area"].tolist() == pytest.approx([400.0] * 5, rel=1e-5)
    for name, outline in made.regions.items():
        assert geodesic_area(outline) == pytest.approx(table.set_index("region")["area"][name])
    # Under a CRS of the sample's own the patches are still measured truly.
    utm = samplesar.sources.dataframe(
        pd.DataFrame(
            {"species": ["a", "b", "c"], "x": [500_000, 560_000, 530_000], "y": [0, 40_000, 20_000]}
        ),
        lon_col="x",
        lat_col="y",
        crs=32631,
    )
    areas = samplesar.designs.quadrats(utm, 30).to_frame()["area"]
    assert areas.tolist() == pytest.approx([900.0] * len(areas), rel=2e-3)


def test_mask_measures_and_drops_patches():
    sample = corners()
    plain = samplesar.designs.quadrats(sample, 60)
    west_edge = plain.regions["60 km (1, 0)"].bounds[0]
    # Land covers the western column and the western quarter of the eastern one.
    land = box(-5, -5, west_edge + 0.25 * 60 / 111.3, 5)
    made = samplesar.designs.quadrats(sample, 60, mask=land)
    assert list(made.regions) == ["60 km (0, 0)", "60 km (0, 1)"]
    kept = samplesar.designs.quadrats(sample, 60, mask=land, min_fraction=0.1).to_frame()
    assert kept["region"].tolist() == [f"60 km ({c}, {r})" for c in (0, 1) for r in (0, 1)]
    assert kept["region_area"].tolist() == pytest.approx([3600.0] * 4, rel=1e-5)
    assert kept["area"].tolist() == pytest.approx([3600, 3600, 900, 900], rel=0.02)
    # A patch wholly outside the mask is left out even with min_fraction=0.
    none = samplesar.designs.quadrats(
        sample, 60, mask=box(-5, -5, west_edge - 0.01, 5), min_fraction=0
    )
    assert list(none.regions) == ["60 km (0, 0)", "60 km (0, 1)"]
    with pytest.raises(ValueError, match="within the mask"):
        samplesar.designs.quadrats(sample, 60, mask=box(50, 50, 51, 51))
    with pytest.raises(ValueError, match="fit within the mask"):
        samplesar.designs.quadrats(sample, 20, n=3, seed=0, mask=box(50, 50, 51, 51))


def test_fit_needs_more_than_one_size():
    sample = scattered()
    with pytest.raises(ValueError, match="one size"):
        samplesar.designs.quadrats(sample, 20).fit()
    made = samplesar.designs.quadrats(sample, [10, 20, 40])
    data = made.sar_data()
    assert data.columns.tolist() == ["area", "species"]
    assert len(data) == int((made.to_frame()["n_observations"] > 0).sum())
    assert 0 < made.fit("power").params["z"] < 1
    with pytest.raises(ValueError, match="one size"):
        made.select([name for name in made.regions if name.startswith("10 km")]).fit()


def test_select_drop_and_sample_of_keep_the_patches():
    sample = scattered()
    made = samplesar.designs.quadrats(sample, [20, 40])
    table = made.to_frame().set_index("region")
    some = made.select(["40 km (1, 1)", "20 km (0, 0)"])
    assert isinstance(some, samplesar.Quadrats)
    assert some.to_frame()["region"].tolist() == ["40 km (1, 1)", "20 km (0, 0)"]
    assert (
        some.to_frame()["species"].tolist()
        == table["species"][["40 km (1, 1)", "20 km (0, 0)"]].tolist()
    )
    less = made.drop(["20 km (0, 0)"])
    assert isinstance(less, samplesar.Quadrats)
    assert len(less.regions) == len(made.regions) - 1
    inside = made.sample_of("40 km (1, 1)")
    assert inside.n_points == table["n_points"]["40 km (1, 1)"]
    with pytest.raises(ValueError, match="only its own patches"):
        made.add({"more": box(0, 0, 1, 1)})


def test_plots():
    made = samplesar.designs.quadrats(scattered(), [20, 40])
    assert "with observations" in samplesar.plot.islands(made, labels=False).get_title()
    assert samplesar.plot.curve(made).get_xlabel() == "Area (km²)"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"size_km": 0}, "positive"),
        ({"size_km": [10, -1]}, "positive"),
        ({"size_km": "10"}, "number of km, got '10'"),
        ({"size_km": {10: 1}}, "got a mapping"),
        ({"size_km": [30.0000001, 30.0000002]}, "first six digits"),
        ({"size_km": 1e-300}, "cells; the most"),
        ({"size_km": 10, "n": 2, "seed": "a"}, "seed must be"),
        ({"size_km": True}, "number of km"),
        ({"size_km": []}, "No patch size"),
        ({"size_km": [10, 10.0]}, "must differ"),
        ({"size_km": float("nan")}, "positive"),
        ({"size_km": 10, "n": 0}, "positive whole number"),
        ({"size_km": 10, "n": 2.5}, "positive whole number"),
        ({"size_km": 10, "n": 10**6}, "the most patches"),
        ({"size_km": 0.1}, "cells; the most"),
        ({"size_km": 500, "n": 2}, "larger than the sample's extent"),
        ({"size_km": 50, "n": 9, "seed": 0}, "fit without overlapping"),
        ({"size_km": 10, "min_fraction": 1.5}, "from 0 to 1"),
        ({"size_km": 10, "min_fraction": "half"}, "from 0 to 1"),
        ({"size_km": 10, "mask": shapely.Point(0, 0)}, "polygon"),
    ],
)
def test_bad_arguments(kwargs, message):
    with pytest.raises(ValueError, match=message):
        samplesar.designs.quadrats(scattered(), **kwargs)


def test_needs_a_sample():
    with pytest.raises(ValueError, match="needs a Sample"):
        samplesar.designs.quadrats(None, 10)


def test_sizes_as_arrays_and_scalars():
    sample = scattered()
    for sizes in (np.array(30.0), np.float64(30), np.array([30.0]), pd.Series([30.0]), 30):
        assert samplesar.designs.quadrats(sample, sizes).sizes == [30.0]


def test_one_size_draws_without_a_fit():
    sample = scattered()
    for made in (
        samplesar.designs.quadrats(sample, 20),
        samplesar.designs.quadrats(sample, 10, n=5, seed=1),
    ):
        ax = samplesar.plot.curve(made)
        assert len(ax.lines) == 0
        assert "with observations" in samplesar.plot.islands(made, labels=False).get_title()
    # Two sizes, but observations in patches of one only: still nothing to fit.
    lone = samplesar.sources.dataframe(
        pd.DataFrame({"species": list("abc"), "lon": [0, 1, 0], "lat": [0, 0, 1]})
    )
    made = samplesar.designs.quadrats(lone, [5, 80])
    assert made._sizes_with_data() == 2
    emptied = made.select([n for n in made.regions if n.startswith("5 km") or n == "80 km (1, 1)"])
    assert len(emptied.sizes) == 2
    assert emptied.to_frame().set_index("region")["n_points"]["80 km (1, 1)"] == 0
    with pytest.raises(ValueError, match="one size"):
        emptied.fit()
    assert len(samplesar.plot.curve(emptied).lines) == 0


def test_patches_across_the_antimeridian_or_a_pole_are_refused():
    rng = np.random.default_rng(0)
    east = samplesar.sources.dataframe(
        pd.DataFrame(
            {
                "species": ["a"] * 20,
                "lon": [*rng.uniform(178, 179.9, 19), 179.95],
                "lat": rng.uniform(0, 1, 20),
            }
        )
    )
    with pytest.raises(ValueError, match="antimeridian or covers a pole"):
        samplesar.designs.quadrats(east, 50)
    polar = samplesar.sources.dataframe(
        pd.DataFrame(
            {
                "species": ["a"] * 40,
                "lon": rng.uniform(-180, 180, 40),
                "lat": rng.uniform(85, 89.9, 40),
            }
        )
    )
    with pytest.raises(ValueError, match="antimeridian or covers a pole"):
        samplesar.designs.quadrats(polar, 200)


def test_a_design_built_directly_holds_only_patches():
    made = samplesar.designs.quadrats(scattered(), 40)
    with pytest.raises(ValueError, match="only patches"):
        samplesar.Quadrats(
            sample=made.sample, regions=made.regions, squares=made.squares, units={"x": (1.0, 2)}
        )
    with pytest.raises(ValueError, match="No square"):
        samplesar.Quadrats(sample=made.sample, regions=made.regions)


def _brute(made, side, order, min_observations=1):
    """accumulate, the slow way: every combination, or every nearest-first walk."""
    from itertools import combinations

    sample = made.sample
    table = made.to_frame()
    table = table[(table["size_km"] == side) & (table["n_observations"] >= min_observations)]
    names = table["region"].tolist()
    areas = dict(zip(table["region"], table["area"], strict=True))
    held = {name: set(sample.subset(made._members[name]).data["species"]) for name in names}
    rows = []
    for k in range(1, len(names) + 1):
        if order == "any":
            groups = list(combinations(names, k))
        else:
            groups = []
            for start in names:
                # Whole cells apart in a grid, so equally near patches tie exactly.
                place = (
                    made.cells if side in made.origins else {n: made.squares[n][1:] for n in names}
                )
                x, y = place[start]
                near = sorted(
                    names,
                    key=lambda n: (
                        n != start,
                        (place[n][0] - x) ** 2 + (place[n][1] - y) ** 2,
                        names.index(n),
                    ),
                )
                groups.append(near[:k])
        rows.append(
            (
                k,
                np.mean([sum(areas[n] for n in group) for group in groups]),
                np.mean([len(set().union(*(held[n] for n in group))) for group in groups]),
            )
        )
    return rows


@pytest.mark.parametrize("order", ["any", "nearest"])
@pytest.mark.parametrize("n", [None, 5])
def test_accumulate_matches_brute_force(order, n):
    sample = scattered(120, seed=5, species=25)
    # 9.3 km cells: distances between their centers differ in the last bit
    # where they are equal, which must not decide the order.
    sizes = {"any": [30, 45], "nearest": [9.3, 45]}[order] if n is None else [15, 30]
    made = samplesar.designs.quadrats(sample, sizes, n=n, seed=2)
    curve = made.accumulate(order=order)
    assert curve.columns.tolist() == ["size_km", "patches", "area", "species"]
    for side in made.sizes:
        got = curve[curve["size_km"] == side]
        expected = _brute(made, side, order)
        assert got["patches"].tolist() == [k for k, _, _ in expected]
        assert got["area"].tolist() == pytest.approx([a for _, a, _ in expected])
        assert got["species"].tolist() == pytest.approx([s for _, _, s in expected])


def test_accumulate_with_a_known_answer():
    # Four patches holding 1, 3, 2 and 4 species, none shared.
    made = samplesar.designs.quadrats(corners(), 60)
    curve = made.accumulate()
    assert curve["patches"].tolist() == [1, 2, 3, 4]
    assert curve["species"].tolist() == pytest.approx([2.5, 5.0, 7.5, 10.0])
    assert curve["area"].tolist() == pytest.approx([3600, 7200, 10800, 14400], rel=1e-5)
    # Nearest first, the two equally near neighbors of a patch in the design's
    # order: the pairs hold 1 + 3, 3 + 1, 2 + 1 and 4 + 3 species.
    near = made.accumulate(order="nearest")
    assert near["species"].tolist() == pytest.approx([2.5, 4.5, 7.5, 10.0])


def test_neighbors_share_species():
    # Species change from west to east, so neighbors add fewer new ones.
    rng = np.random.default_rng(0)
    lon = rng.uniform(0, 2, 600)
    sample = samplesar.sources.dataframe(
        pd.DataFrame(
            {
                "species": [f"s{int(x * 10) + int(rng.integers(0, 3))}" for x in lon],
                "lon": lon,
                "lat": rng.uniform(0, 0.3, 600),
            }
        )
    )
    made = samplesar.designs.quadrats(sample, 20)
    anywhere, near = made.accumulate(), made.accumulate(order="nearest")
    assert (near["species"] <= anywhere["species"] + 1e-9).all()
    assert near["species"].iloc[2] < anywhere["species"].iloc[2] - 1
    # Both end with every patch, and so with every species in them.
    assert near["species"].iloc[-1] == pytest.approx(anywhere["species"].iloc[-1])
    assert anywhere["species"].iloc[-1] == pytest.approx(sample.n_species)
    assert anywhere["species"].is_monotonic_increasing


def test_accumulate_sizes_and_effort():
    sample = scattered()
    made = samplesar.designs.quadrats(sample, [10, 20, 40])
    assert made.accumulate(20)["size_km"].unique().tolist() == [20.0]
    assert made.accumulate([40, 10])["size_km"].unique().tolist() == [40.0, 10.0]
    table = made.to_frame()
    busy = int(((table["size_km"] == 10) & (table["n_observations"] >= 5)).sum())
    assert len(made.accumulate(10, min_observations=5)) == busy
    assert len(made.accumulate(10, min_observations=0)) == int((table["size_km"] == 10).sum())
    assert made.accumulate([40, 10], min_observations=40)["size_km"].unique().tolist() == [40.0]
    with pytest.raises(KeyError, match="No patches of 15 km"):
        made.accumulate(15)
    with pytest.raises(ValueError, match="order must be"):
        made.accumulate(order="random")
    with pytest.raises(ValueError, match="observation"):
        made.accumulate(min_observations=10**6)


def test_accumulate_finds_a_size_however_it_was_computed():
    made = samplesar.designs.quadrats(scattered(), [0.3 * 100, 45])
    for asked in (30, 0.1 * 100 + 0.2 * 100, np.float32(0.3) * 100, np.float64(30)):
        assert made.accumulate(asked)["size_km"].unique().tolist() == [made.sizes[0]]


def test_neighbors_can_find_more_species_than_any_patches():
    # Species alternate along a row of patches, so a neighbor always adds one.
    sample = samplesar.sources.dataframe(
        pd.DataFrame({"species": list("ababab"), "lon": np.arange(6) * 0.1, "lat": [0.0] * 6})
    )
    made = samplesar.designs.quadrats(sample, 11.1)
    assert made.to_frame()["n_points"].tolist() == [1] * 6
    assert made.accumulate()["species"].tolist() == pytest.approx([1.0, 1.6, 1.9, 2.0, 2.0, 2.0])
    assert made.accumulate(order="nearest")["species"].tolist() == pytest.approx(
        [1.0, 2, 2, 2, 2, 2]
    )


def pair(gap_km=20.0):
    """Two species a set distance apart along the equator, three points each."""
    lon = gap_km / 111.32
    return samplesar.sources.dataframe(
        pd.DataFrame(
            {
                "species": ["a", "a", "a", "b", "b", "b"],
                "lon": [0.0, 0.0, 0.0, lon, lon, lon],
                "lat": [0.0, 0.001, 0.002, 0.0, 0.001, 0.002],
            }
        )
    )


def test_no_offset_keeps_the_centered_grid():
    sample = scattered()
    made = samplesar.designs.quadrats(sample, [7, 25])
    assert made.offset == (0.0, 0.0)
    for zero in (0, 0.0, (0, 0), [0.0, -0.0], np.array([0.0, 0.0]), np.float64(0)):
        same = samplesar.designs.quadrats(sample, [7, 25], offset=zero)
        assert same.origins == made.origins
        assert same.squares == made.squares
        pd.testing.assert_frame_equal(same.to_frame(), made.to_frame())
    # The origin is exactly where the centered grid puts it.
    xy = sample.xy
    low, high = xy.min(axis=0), xy.max(axis=0)
    for side in (7.0, 25.0):
        counts = (np.floor((high - low) / side) + 1).astype(np.int64)
        assert made.origins[side] == tuple((low - (counts * side - (high - low)) / 2.0).tolist())


def test_whole_patches_of_offset_give_the_same_grid():
    sample = scattered()
    made = samplesar.designs.quadrats(sample, [7, 25])
    for whole in (1, (2, -1), [-3.0, 1.0]):
        same = samplesar.designs.quadrats(sample, [7, 25], offset=whole)
        assert same.offset == (0.0, 0.0)
        assert same.squares == made.squares
        assert {k: v.tolist() for k, v in same._members.items()} == {
            k: v.tolist() for k, v in made._members.items()
        }
    # Only the fraction counts: 1.25 and -0.75 are a quarter of a patch.
    quarter = samplesar.designs.quadrats(sample, 25, offset=(0.25, 0))
    for same in (1.25, -0.75):
        assert samplesar.designs.quadrats(sample, 25, offset=(same, 0)).squares == quarter.squares


@pytest.mark.parametrize("offset", [0.5, (0.25, 0.0), (0.0, 0.9), (0.999, 0.001)])
def test_a_shifted_grid_moves_by_its_offset_and_covers_the_sample(offset):
    sample = scattered(150, seed=2)
    xy = sample.xy
    centered = samplesar.designs.quadrats(sample, [9, 25])
    made = samplesar.designs.quadrats(sample, [9, 25], offset=offset)
    shift = np.broadcast_to(np.asarray(offset, dtype=float), 2)
    assert made.offset == pytest.approx(tuple(shift))
    for side in made.sizes:
        moved = (np.asarray(made.origins[side]) - np.asarray(centered.origins[side])) / side
        assert np.mod(moved - shift + 0.5, 1) - 0.5 == pytest.approx([0, 0], abs=1e-9)
        names = [name for name in made.regions if made.squares[name][0] == side]
        members = np.concatenate([made._members[name] for name in names])
        assert sorted(members.tolist()) == list(range(sample.n_points))
        assert min(made.cells[name][0] for name in names) == 0
        assert min(made.cells[name][1] for name in names) == 0
    for name in made.regions:
        side, x0, y0 = made.squares[name]
        expected = [i for i, (x, y) in enumerate(xy) if x0 <= x < x0 + side and y0 <= y < y0 + side]
        assert made._members[name].tolist() == expected


def test_half_a_patch_of_offset_splits_two_species():
    # The two species, 20 km apart, share the centered 30 km patch; moved
    # half a patch east, an edge falls between them.
    sample = pair()
    centered = samplesar.designs.quadrats(sample, 30)
    table = centered.to_frame()
    assert table["n_points"].tolist() == [6]
    assert table["species"].tolist() == [2]
    shifted = samplesar.designs.quadrats(sample, 30, offset=(0.5, 0))
    table = shifted.to_frame()
    assert table["region"].tolist() == ["30 km (0, 0)", "30 km (1, 0)"]
    assert table["n_points"].tolist() == [3, 3]
    assert table["species"].tolist() == [1, 1]
    assert shifted.accumulate()["species"].tolist() == pytest.approx([1.0, 2.0])


def test_offset_spread_is_zero_where_the_grid_cannot_matter():
    sample = scattered()
    # Whole patches of offset are the centered grid each time.
    spread = samplesar.designs.quadrat_offsets(sample, [10, 30, 50], offsets=[0, 1, (2, -1)])
    assert spread.offsets == ((0.0, 0.0),) * 3
    assert len(spread.designs) == 3
    assert spread.fits.index.name == "offset"
    assert {"offset_x", "offset_y", "n_fitted", "c", "z", "r_squared"} <= set(spread.fits.columns)
    fits = spread.fit_spread()
    assert fits.index.tolist() == ["c", "z", "r_squared"]
    assert fits["n"].tolist() == [3, 3, 3]
    assert fits["range"].tolist() == [0.0, 0.0, 0.0]
    curves = spread.curve_spread()
    assert (curves["range"] == 0).all()
    assert (curves["n"] == 3).all()
    # A single species is one species however the points are split.
    lone = samplesar.sources.dataframe(
        pd.DataFrame(
            {"species": ["a"] * 50, "lon": np.linspace(0, 1, 50), "lat": np.linspace(0, 1, 50)}
        )
    )
    spread = samplesar.designs.quadrat_offsets(lone, 30, offsets=3)
    assert len(spread.offsets) == 9
    assert (spread.curves["species"] == 1).all()
    assert (spread.curve_spread()["range"] == 0).all()
    # One size: nothing to fit, and no parameters in the table.
    assert spread.fits.columns.tolist() == ["offset_x", "offset_y"]
    assert spread.fit_spread().empty


def test_offset_spread_shows_a_result_that_moves():
    # Centered, the two species share a patch; at each shift east an edge
    # falls between them.
    spread = samplesar.designs.quadrat_offsets(
        pair(), 30, offsets=[0, (0.25, 0), (0.5, 0), (0.75, 0)]
    )
    assert spread.offsets == ((0, 0), (0.25, 0), (0.5, 0), (0.75, 0))
    curves = spread.curve_spread().set_index("patches")
    assert curves.loc[1, ["n", "min", "max", "mean", "range"]].tolist() == [4, 1, 2, 1.25, 1]
    assert curves.loc[2, ["n", "min", "max"]].tolist() == [3, 2, 2]
    assert spread.curves.columns.tolist() == [
        "offset",
        "offset_x",
        "offset_y",
        "size_km",
        "patches",
        "area",
        "species",
    ]
    # The fit moves too.
    wide = samplesar.designs.quadrat_offsets(scattered(), [10, 30, 50], offsets=2)
    z = wide.fit_spread().loc["z"]
    assert z["range"] > 0.01
    assert z["min"] <= z["q025"] <= z["median"] <= z["q975"] <= z["max"]
    assert z["mean"] == pytest.approx(wide.fits["z"].mean())
    for i, design in enumerate(wide.designs):
        assert wide.fits.loc[i, "z"] == pytest.approx(design.fit("power").params["z"])
        pd.testing.assert_frame_equal(
            wide.curves[wide.curves["offset"] == i]
            .drop(columns=["offset", "offset_x", "offset_y"])
            .reset_index(drop=True),
            design.accumulate(),
        )


def test_offset_spread_options():
    sample = scattered()
    drawn = samplesar.designs.quadrat_offsets(sample, 30, random=5, seed=3)
    again = samplesar.designs.quadrat_offsets(sample, 30, random=5, seed=3)
    assert len(drawn.offsets) == 5
    assert drawn.offsets == again.offsets
    assert all(0 <= x < 1 and 0 <= y < 1 for x, y in drawn.offsets)
    assert drawn.offsets != samplesar.designs.quadrat_offsets(sample, 30, random=5).offsets
    assert len(samplesar.designs.quadrat_offsets(sample, 30).offsets) == 16
    unfitted = samplesar.designs.quadrat_offsets(
        sample, [10, 30], offsets=[0, (0.5, 0.5)], model=None
    )
    assert unfitted.fits.columns.tolist() == ["offset_x", "offset_y"]
    near = samplesar.designs.quadrat_offsets(sample, 30, offsets=[0.5], order="nearest")
    pd.testing.assert_frame_equal(
        near.curves.drop(columns=["offset", "offset_x", "offset_y"]),
        samplesar.designs.quadrats(sample, 30, offset=0.5).accumulate(order="nearest"),
    )
    busy = samplesar.designs.quadrat_offsets(sample, 30, offsets=[0], min_observations=5)
    assert busy.designs[0].offset == (0.0, 0.0)
    pd.testing.assert_frame_equal(
        busy.curves.drop(columns=["offset", "offset_x", "offset_y"]),
        samplesar.designs.quadrats(sample, 30).accumulate(min_observations=5),
    )


def test_an_offset_that_cannot_be_fitted_is_missing():
    # Centered, each size has one patch: two rows, too few to fit. Shifted
    # half a patch east, each has two.
    spread = samplesar.designs.quadrat_offsets(pair(), [30, 60], offsets=[0, (0.5, 0)])
    assert spread.fits["n_fitted"].tolist() == [2, 4]
    assert spread.fits["z"].isna().tolist() == [True, False]
    assert spread.fit_spread().loc["z", "n"] == 1
    assert spread.fit_spread().loc["z", "range"] == 0


@pytest.mark.parametrize(
    ("offset", "message"),
    [
        ("half", "fraction of a patch's side"),
        ({0: 1}, "fraction of a patch's side"),
        ((0.1, 0.2, 0.3), "got 3 values"),
        ((0.1,), "got 1 values"),
        (float("nan"), "finite"),
        ((0.1, float("inf")), "finite"),
        (True, "fraction of a patch's side, got True"),
        ((0.1, "a"), "fraction of a patch's side, got 'a'"),
    ],
)
def test_bad_offsets(offset, message):
    with pytest.raises(ValueError, match=message):
        samplesar.designs.quadrats(scattered(), 30, offset=offset)


def test_offset_needs_a_grid():
    with pytest.raises(ValueError, match="no grid to shift"):
        samplesar.designs.quadrats(scattered(), 10, n=3, seed=0, offset=0.5)
    # A whole number of patches is no shift at all.
    assert samplesar.designs.quadrats(scattered(), 10, n=3, seed=0, offset=1).layout == "random"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"offsets": 0}, "positive whole number"),
        ({"offsets": True}, "sequence of offsets"),
        ({"offsets": "a"}, "sequence of offsets"),
        ({"offsets": 2.5}, "sequence of offsets"),
        ({"offsets": []}, "No offsets"),
        ({"offsets": [0.1, "a"]}, "fraction of a patch's side"),
        ({"offsets": 2, "random": 3}, "not both"),
        ({"random": 0}, "positive whole number"),
        ({"random": 2.0}, "positive whole number"),
        ({"random": 2, "seed": "a"}, "seed must be"),
        ({"model": "nope"}, "no model 'nope'"),
        ({"order": "random"}, "order must be"),
        ({"size_km": 0}, "positive"),
    ],
)
def test_bad_offset_spread_arguments(kwargs, message):
    kwargs = {"size_km": 30, **kwargs}
    with pytest.raises(ValueError, match=message):
        samplesar.designs.quadrat_offsets(scattered(100), **kwargs)


def test_two_plain_numbers_are_refused_as_offsets():
    sample = scattered(100)
    flats = ((0.25, 0), [0.25, 0.0], np.array([0.25, 0.0]), [np.array(0.25), np.array(0.0)])
    for flat in flats:
        with pytest.raises(
            ValueError,
            match=r"Write \[\(0.25, 0.0\)\] for one, or \[\(0.25, 0.25\), \(0.0, 0.0\)\] for two",
        ):
            samplesar.designs.quadrat_offsets(sample, 30, offsets=flat)
    # The suggested spelling keeps the value exactly.
    with pytest.raises(ValueError, match=r"\[\(0.123456789, 0.0\)\]"):
        samplesar.designs.quadrat_offsets(sample, 30, offsets=(0.123456789, 0))
    one = samplesar.designs.quadrat_offsets(sample, 30, offsets=[(0.25, 0)])
    assert one.offsets == ((0.25, 0.0),)
    two = samplesar.designs.quadrat_offsets(sample, 30, offsets=[(0.25, 0.25), (0, 0)])
    assert two.offsets == ((0.25, 0.25), (0.0, 0.0))
    # One or three plain numbers can only be offsets, each the same both ways.
    three = samplesar.designs.quadrat_offsets(sample, 30, offsets=[0, 0.25, 0.5])
    assert three.offsets == ((0, 0), (0.25, 0.25), (0.5, 0.5))


def test_offsets_are_limited():
    sample = scattered(100)
    for kwargs in ({"offsets": 21}, {"random": 401}, {"offsets": [0.5] * 401}):
        with pytest.raises(ValueError, match="the most is 400"):
            samplesar.designs.quadrat_offsets(sample, 30, **kwargs)


def test_fit_spread_warns_when_every_fit_failed():
    # Two sizes, but one patch of each at both offsets (the centered grid
    # twice): two rows, never enough to fit.
    spread = samplesar.designs.quadrat_offsets(pair(), [60, 90], offsets=[0, (1, 2)])
    assert spread.fits.columns.tolist() == ["offset_x", "offset_y", "n_fitted"]
    with pytest.warns(UserWarning, match="couldn't be fitted at any offset"):
        assert spread.fit_spread().empty
    # Nothing asked for: no warning.
    quiet = samplesar.designs.quadrat_offsets(pair(), [60, 90], offsets=[0], model=None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert quiet.fit_spread().empty


def test_a_set_is_not_an_offset():
    with pytest.raises(ValueError, match="an \\(east, north\\) pair"):
        samplesar.designs.quadrats(scattered(), 30, offset={0.25, 0.5})
    with pytest.raises(ValueError, match="sequence of offsets"):
        samplesar.designs.quadrat_offsets(scattered(100), 30, offsets={0.25, 0.5, 0.75})
