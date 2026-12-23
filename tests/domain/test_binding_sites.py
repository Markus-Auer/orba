from dataclasses import replace

import pytest

from orba.application.average_shape_ports import ShapeRaster
from orba.application.manage_binding_sites import position_site, validate_sites
from orba.domain.binding_sites import BindingSiteMap, GridSettings, PointPosition


@pytest.mark.parametrize("x,y,column,row,cx,cy", [
    (0, 0, 0, 0, 5, 5), (9.999, 9.999, 0, 0, 5, 5), (10, 10, 1, 1, 15, 15),
    (-.001, -.001, -1, -1, -5, -5), (-10, -10, -1, -1, -5, -5), (-10.001, 0, -2, 0, -15, 5),
])
def test_clicked_cell_center_including_signed_boundaries(x, y, column, row, cx, cy):
    point, provenance = GridSettings().cell_center(PointPosition(x, y))
    assert point == PointPosition(cx, cy)
    assert (provenance['column'], provenance['row']) == (column, row)


def raster(mask=b'\x01'*400):
    return ShapeRaster((0, 0), 20, 20, mask, b'\0'*1600, b'\0'*1600)


def test_point_ids_numbering_gaps_grid_changes_and_free_positions():
    definition = replace(BindingSiteMap.empty('job'), shape_id='shape')
    definition = position_site(definition, raster(), PointPosition(1, 1), 'grid')
    first = definition.sites[0]
    assert first.position == PointPosition(5, 5)
    definition = replace(definition, grid=GridSettings(2))
    assert definition.sites[0] == first
    definition = position_site(definition, raster(), PointPosition(2.125, 3.75), 'free')
    assert definition.sites[-1].position == PointPosition(2.125, 3.75)
    definition = definition.renumber(first.site_id, 7)
    definition = position_site(definition, raster(), PointPosition(8, 8), 'free')
    assert definition.sites[-1].number == 8
    definition = definition.renumber(first.site_id, 2, swap=True)
    assert [s.number for s in definition.sites] == [2, 7, 8]
    assert definition.sites[0].site_id == first.site_id
    with pytest.raises(ValueError, match='already used'):
        definition.renumber(first.site_id, 7)


def test_holes_boundaries_invalid_cell_centers_and_duplicate_positions():
    definition = replace(BindingSiteMap.empty('job'), shape_id='shape')
    mask = bytearray(b'\x01'*400)
    mask[5*20+5] = 0
    geometry = raster(bytes(mask))
    assert geometry.contains(PointPosition(-.5, 0))
    assert not geometry.contains(PointPosition(19.5, 0))
    assert not geometry.contains(PointPosition(5, 5))
    with pytest.raises(ValueError, match='cell center'):
        position_site(definition, geometry, PointPosition(1, 1), 'grid')
    definition = position_site(definition, geometry, PointPosition(1, 1), 'free')
    with pytest.raises(ValueError, match='already exists'):
        position_site(definition, geometry, PointPosition(1, 1), 'free')
    with pytest.raises(ValueError, match='inside'):
        position_site(definition, geometry, PointPosition(30, 1), 'free')
    invalid = replace(definition, sites=(replace(definition.sites[0], position=PointPosition(5, 5)),))
    with pytest.raises(ValueError, match='outside'):
        validate_sites(invalid, geometry)


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_point_rejected(value):
    with pytest.raises(ValueError):
        PointPosition(value, 1)


@pytest.mark.parametrize("radius", [0, -.5, .99, float('nan'), float('inf'), True])
def test_invalid_expected_radius_cannot_enter_domain(radius):
    definition = position_site(replace(BindingSiteMap.empty('job'), shape_id='shape'),
                               raster(), PointPosition(1, 1), 'free')
    with pytest.raises(ValueError, match='radius'):
        replace(definition.sites[0], radius=radius)


def test_independent_radii_and_geometry_bound_preserve_identity():
    from orba.application.manage_binding_sites import resize_site
    definition = position_site(replace(BindingSiteMap.empty('job'), shape_id='shape'),
                               raster(), PointPosition(1, 1), 'free')
    definition = position_site(definition, raster(), PointPosition(4, 4), 'free')
    first, second = definition.sites
    assert first.radius == second.radius == 5
    resized = resize_site(definition, raster(), first.site_id, 12.5)
    assert resized.sites[0].site_id == first.site_id
    assert resized.sites[0].radius == 12.5
    assert resized.sites[1] == second
    with pytest.raises(ValueError, match='diagonal'):
        resize_site(definition, raster(), first.site_id, 100)
    preview = replace(definition, sites=(first, replace(second, position=PointPosition(100, 100))))
    repaired_radius = resize_site(preview, raster(), first.site_id, 8)
    assert repaired_radius.sites[0].radius == 8
    with pytest.raises(ValueError, match='outside'):
        validate_sites(repaired_radius, raster())
