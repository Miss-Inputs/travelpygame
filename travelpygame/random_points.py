from contextlib import nullcontext
from typing import TYPE_CHECKING

import numpy
import shapely
from geopandas import GeoDataFrame, GeoSeries
from tqdm.auto import tqdm

from .util.geom_utils import contains_any, contains_any_array

if TYPE_CHECKING:
	from numpy.typing import NDArray

type RandomSeed = (
	numpy.random.Generator | numpy.random.BitGenerator | numpy.random.SeedSequence | int | None
)
"""Acceptable input types for a random seed."""


def _ensure_rng(random: RandomSeed) -> numpy.random.Generator:
	if isinstance(random, numpy.random.Generator):
		return random
	return numpy.random.default_rng(random)


def random_point_in_bbox(
	min_x: float, min_y: float, max_x: float, max_y: float, random: RandomSeed = None
) -> shapely.Point:
	"""Uniformly generates a point somewhere in a bounding box."""
	random = _ensure_rng(random)
	x = random.uniform(min_x, max_x)
	y = random.uniform(min_y, max_y)
	return shapely.Point(x, y)


def random_points_in_bbox(
	n: int, min_x: float, min_y: float, max_x: float, max_y: float, random: RandomSeed = None
) -> 'NDArray':
	"""Uniformly generates points somewhere in a bounding box."""
	random = _ensure_rng(random)
	x = random.uniform(min_x, max_x, n)
	y = random.uniform(min_y, max_y, n)
	points = shapely.points(x, y)
	assert not isinstance(points, shapely.Point), 'points was a scalar Point'
	return points


def random_point_in_poly(
	poly: shapely.Polygon | shapely.MultiPolygon | GeoSeries | GeoDataFrame,
	random: RandomSeed = None,
	*,
	use_tqdm: bool = False,
	**tqdm_kwargs,
) -> shapely.Point:
	"""
	Uniformly-ish generates a point somewhere within a polygon.
	This won't choose anywhere directly on the edge (I think). If poly is a MultiPolygon, it will be inside one of the components, but the distribution of which one might not necesarily be uniform.

	Arguments:
		poly: shapely Polygon or MultiPolygon
		random: Optionally a numpy random generator or seed, otherwise default_rng is used
	"""
	if isinstance(poly, (GeoDataFrame, GeoSeries)):
		min_x, min_y, max_x, max_y = poly.total_bounds
	else:
		min_x, min_y, max_x, max_y = poly.bounds
		shapely.prepare(poly)

	random = _ensure_rng(random)

	t = tqdm(**tqdm_kwargs) if use_tqdm else nullcontext()
	with t:
		while True:
			if isinstance(t, tqdm):
				t.update(1)
			point = random_point_in_bbox(min_x, min_y, max_x, max_y, random)
			if contains_any(poly, point):
				return point


def random_points_in_poly(
	poly: shapely.Polygon | shapely.MultiPolygon | GeoSeries | GeoDataFrame,
	n: int,
	random: RandomSeed = None,
	*,
	use_tqdm: bool = False,
	**tqdm_kwargs,
) -> list[shapely.Point]:
	"""
	Uniformly-ish generates several points somewhere within a polygon.
	This won't choose anywhere directly on the edge (I think). If poly is a MultiPolygon, it will be inside one of the components, but the distribution of which one might not necesarily be uniform.

	Arguments:
		poly: shapely Polygon or MultiPolygon
		n: How many points to generate
		random: Optionally a numpy random generator or integer seed, otherwise default_rng is used
	Returns:
		List of shapely.Point
	"""
	if isinstance(poly, (GeoDataFrame, GeoSeries)):
		min_x, min_y, max_x, max_y = poly.total_bounds
	else:
		min_x, min_y, max_x, max_y = poly.bounds
		shapely.prepare(poly)
	random = _ensure_rng(random)
	t = tqdm(**tqdm_kwargs, total=n) if use_tqdm else nullcontext()

	out: list[shapely.Point] = []
	with t:
		while len(out) < n:
			points = random_points_in_bbox(n - len(out), min_x, min_y, max_x, max_y, random)
			contains = contains_any_array(poly, points)
			contained_points = points[contains].tolist()
			contained_points = contained_points[: n - len(out)]
			if isinstance(t, tqdm):
				t.update(len(contained_points))
			out += contained_points
	return out


def random_balanced_points(
	gdf: GeoDataFrame | GeoSeries,
	n: int,
	random: RandomSeed | None = None,
	*,
	use_tqdm: bool = False,
	**tqdm_kwargs,
) -> list[shapely.Point]:
	"""Random points, with every row in gdf having an equal chance of being selected."""
	if isinstance(gdf, GeoDataFrame):
		gdf = gdf.geometry
	random = _ensure_rng(random)

	size = gdf.size
	boxen = gdf.bounds.to_numpy()
	out = []
	t = tqdm(total=n, **tqdm_kwargs) if use_tqdm else nullcontext()
	# It occurs to me that this should just be some kind of callback function instead, but I'll think about it

	with t:
		while len(out) < n:
			# Do I really want to be sampling one at a time? I didn't think that far ahead. Oh well
			i = random.integers(0, size).item()
			poly = gdf.iloc[i]

			min_x, min_y, max_x, max_y = boxen[i]

			while True:
				point = random_point_in_bbox(min_x, min_y, max_x, max_y, random)
				if contains_any(poly, point):
					break

			if isinstance(t, tqdm):
				t.update(1)
			out.append(point)

	return out


def random_points_outside_poly(
	poly: shapely.Polygon | shapely.MultiPolygon,
	n: int,
	random: RandomSeed = None,
	bbox: tuple[float, float, float, float] | None = None,
) -> list[shapely.Point]:
	"""
	Arguments:
		bbox: Generate coords anywhere in this bbox (min_x, min_y, max_x, max_y) instead of just the bounding box of `poly`
	"""
	if bbox:
		min_x, min_y, max_x, max_y = bbox
	else:
		min_x, min_y, max_x, max_y = poly.bounds
	shapely.prepare(poly)

	random = _ensure_rng(random)

	out: list[shapely.Point] = []
	while len(out) < n:
		points = random_points_in_bbox(n - len(out), min_x, min_y, max_x, max_y, random)
		contains = contains_any_array(poly, points)
		not_contained_points: list[shapely.Point] = points[~contains].tolist()
		not_contained_points = not_contained_points[: n - len(out)]
		out += not_contained_points
	return out

def random_points_maybe_outside_poly(
	poly: shapely.Polygon | shapely.MultiPolygon,
	n: int,
	outside_chance: float,
	random: RandomSeed = None,
	bbox: tuple[float, float, float, float] | None = None,
) -> list[shapely.Point]:
	"""Generates points that are sometimes outside a polygon but sometimes inside it, depending on the value of `outside_chance`.
	Note that the return value will always have the inside points at the start then the outside points at the end, so shuffle them yourself if that ends up being an issue.
	
	Arguments:
		bbox: Generate coords anywhere in this bbox (min_x, min_y, max_x, max_y) instead of just the bounding box of `poly`
	"""
	shapely.prepare(poly)
	random = _ensure_rng(random)
	outside_amount = random.binomial(n, outside_chance)
	inside_amount = n - outside_amount
	
	inside = random_points_in_poly(poly, inside_amount, random, use_tqdm=False)
	outside = random_points_outside_poly(poly, outside_amount, random, bbox)

	return inside + outside
