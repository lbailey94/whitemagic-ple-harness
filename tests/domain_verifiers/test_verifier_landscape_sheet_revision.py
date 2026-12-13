import json
import math
import zipfile

import pytest

from harness.domain_verifiers.verifier_landscape_sheet_revision import (
    TASK_SPEC,
    check_planting_moisture,
    check_planting_soil_compaction,
    check_sidewalk_dimension_units,
    check_sidewalk_subgrade,
    check_sight_triangle,
    check_soil_volume,
    check_streetscape_section,
    convert_volume_to_ft3,
    crown_area_ft2,
    detect_cubic_yard_mislabel,
    intersection_sight_distance_ft,
    required_soil_volume_ft3,
    stopping_sight_distance_ft,
    verify_deliverables,
)


def _tree():
    return {
        'id': 'T1',
        'species': 'Quercus bicolor',
        'crown_diameter_ft': 20,
        'soil_volume': 700,
        'soil_volume_unit': 'ft3',
        'trees_sharing': 1,
        'sidewalk_width_ft': 10,
        'furnishing_zone_ft': 4,
        'par_clear_width_ft': 5,
        'frontage_zone_ft': 1,
        'tree_pit_width_ft': 3.5,
        'overhead_clearance_in': 96,
        'major_street_speed_mph': 35,
        'time_gap_s': 7.5,
        'decision_setback_ft': 14.5,
        'tree_x_ft': 400,
        'tree_y_ft': 14.5,
        'planting_soil_percent': 82,
        'planting_soil_reference': 'ASTM D698',
        'planting_moisture_percent': 18,
        'planting_optimum_moisture_percent': 18,
        'subgrade_percent': 96,
        'subgrade_reference': 'ASTM D1557',
    }


def _packet():
    return {'revision': 'L-101', 'trees': [_tree()]}


def _message():
    return 'T1 soil 700 ft3, PAR 5 ft, setback 400 ft.'


def test_task_spec_complete():
    assert TASK_SPEC['id'] == 'landscape-sheet-revision'
    assert TASK_SPEC['title'] == 'Street-tree revision worked into a landscape resubmittal'
    assert TASK_SPEC['domain'] == 'Civil engineering'
    assert TASK_SPEC['grading'] == 'rubric'
    assert TASK_SPEC['deliverables'] == ['/app/files/']
    assert len(TASK_SPEC['governing_standards']) >= 4
    assert len(TASK_SPEC['fatal_traps']) >= 6
    blob = ' '.join(TASK_SPEC['governing_standards'])
    assert 'AASHTO' in blob
    assert 'ASTM D698' in blob
    assert 'ASTM D1557' in blob
    assert 'PROWAG' in blob


def test_soil_volume_equation_units_and_traps():
    diameter = 20.0
    required = required_soil_volume_ft3(diameter)
    assert required == pytest.approx(2.0 * math.pi * (diameter / 2.0) ** 2)
    assert crown_area_ft2(20, 'diameter') == pytest.approx(crown_area_ft2(10, 'radius'))
    assert crown_area_ft2(20, 'radius') == pytest.approx(4.0 * crown_area_ft2(20, 'diameter'))
    assert check_soil_volume(diameter, required, unit='ft3').passed
    short = check_soil_volume(diameter, required - 0.05, unit='ft3')
    assert short.passed is False
    assert short.measured == pytest.approx(required - 0.05)
    assert check_soil_volume(diameter, required / 27.0, unit='cy').passed
    assert check_soil_volume(diameter, required / 27.0, unit='ft3').passed is False
    trap = detect_cubic_yard_mislabel(diameter, required / 27.0, unit='ft3')
    assert trap.passed is False
    assert detect_cubic_yard_mislabel(diameter, required, unit='ft3').passed is True
    assert convert_volume_to_ft3(2, 'cy') == pytest.approx(54.0)
    assert convert_volume_to_ft3(1, 'm3') == pytest.approx((1.0 / 0.3048) ** 3)
    assert check_soil_volume(10, 5, unit='m3').passed
    assert check_soil_volume(10, 4, unit='m3').passed is False
    with pytest.raises(ValueError):
        check_soil_volume(20, 10, unit='gallons')


def test_shared_trench_is_divided():
    required = required_soil_volume_ft3(16)
    assert check_soil_volume(16, required * 2, unit='ft3', trees_sharing=2).passed
    assert check_soil_volume(16, required * 2 - 0.1, unit='ft3', trees_sharing=2).passed is False
    assert check_soil_volume(16, required, unit='ft3', trees_sharing=2).passed is False


def test_par_section_boundaries():
    assert check_streetscape_section(8, 4, 4.0, 0, 4, 80).passed
    assert check_streetscape_section(10, 4, 5, 1, 3.5, 96).passed
    low_par = check_streetscape_section(7.999, 4.0, 3.999, 0.0, 3.0, 80)
    assert low_par.passed is False
    assert low_par.measured == pytest.approx(3.999)
    assert low_par.expected == pytest.approx(4.0)
    low_head = check_streetscape_section(8, 4, 4, 0, 4, 79.9)
    assert low_head.passed is False
    assert low_head.expected == pytest.approx(80.0)
    assert check_streetscape_section(8, 4, 4, 0, 4.2, 80).passed is False
    assert check_streetscape_section(8, 4, 5, 0, 3, 80).passed is False


def test_sidewalk_inches_labeled_as_feet():
    assert check_sidewalk_dimension_units(5).passed
    assert check_sidewalk_dimension_units(20).passed
    bogus = check_sidewalk_dimension_units(48)
    assert bogus.passed is False
    assert bogus.measured == pytest.approx(48)
    assert check_sidewalk_dimension_units(0).passed is False
    assert check_sidewalk_dimension_units(-2).passed is False


def test_sight_triangle_and_known_distances():
    assert intersection_sight_distance_ft(40, 7.5) == pytest.approx(441.0, abs=0.001)
    on_leg = check_sight_triangle(40, intersection_sight_distance_ft(40, 7.5), 0.0, 7.5, 14.5)
    assert on_leg.passed
    assert on_leg.measured == pytest.approx(1.0, abs=1e-9)
    inside = check_sight_triangle(40, 10.0, 2.0, 7.5, 14.5)
    assert inside.passed is False
    assert inside.measured < 1.0
    outside = check_sight_triangle(35, 400.0, 14.5, 7.5, 14.5)
    assert outside.passed
    assert outside.measured > 1.0
    level_30 = stopping_sight_distance_ft(30.0, 0.0)
    level_35 = stopping_sight_distance_ft(35.0, 0.0)
    assert level_30 == pytest.approx(196.5, abs=0.001)
    assert level_35 == pytest.approx(246.0208333, abs=0.001)
    grade = -0.06
    expected = 1.47 * 35.0 * 2.5 + (35.0 ** 2) / (30.0 * ((11.2 / 32.2) + grade))
    assert stopping_sight_distance_ft(35.0, grade) == pytest.approx(expected, rel=1e-12)
    assert stopping_sight_distance_ft(35.0, 0.06) < level_35
    assert stopping_sight_distance_ft(35.0, -0.06) > level_35
    with pytest.raises(ValueError):
        stopping_sight_distance_ft(0)
    with pytest.raises(ValueError):
        stopping_sight_distance_ft(35, grade=-0.5)


def test_compaction_and_moisture_windows():
    assert check_planting_soil_compaction(75, 'ASTM D698').passed
    assert check_planting_soil_compaction(85, 'ASTM D698').passed
    assert check_planting_soil_compaction(82, 'Standard Proctor').passed
    assert check_planting_soil_compaction(85.01, 'ASTM D698').passed is False
    assert check_planting_soil_compaction(74.99, 'ASTM D698').passed is False
    assert check_planting_soil_compaction(95, 'ASTM D1557').passed is False
    assert check_planting_soil_compaction(82, 'modified Proctor').passed is False
    assert check_sidewalk_subgrade(95, 'ASTM D1557').passed
    assert check_sidewalk_subgrade(96, 'Modified Proctor').passed
    low_sub = check_sidewalk_subgrade(94.99, 'ASTM D1557')
    assert low_sub.passed is False
    assert low_sub.expected == pytest.approx(95.0)
    assert check_sidewalk_subgrade(98, 'ASTM D698').passed is False
    assert check_planting_moisture(18, 18).passed
    assert check_planting_moisture(15, 18).passed
    assert check_planting_moisture(21, 18).passed
    assert check_planting_moisture(14.9, 18).passed is False
    assert check_planting_moisture(21.1, 18).passed is False
    fraction = check_planting_moisture(0.18, 18)
    assert fraction.passed is False
    assert fraction.measured == pytest.approx(0.18)


def test_loose_json_deliverable_passes(tmp_path):
    (tmp_path / 'landscape_revision.json').write_text(json.dumps(_packet()), encoding='utf-8')
    result = verify_deliverables(tmp_path, final_message=_message())
    assert result['passed'] is True
    assert result['score_estimate'] == 100.0
    assert result['blocking_errors'] == []
    names = {item['name'] for item in result['checks']}
    assert 'urban_soil_volume' in names
    assert 'streetscape_par_section' in names
    assert 'aashto_intersection_sight_triangle' in names
    assert 'planting_soil_proctor_window' in names
    assert 'sidewalk_subgrade_modified_proctor' in names


def test_zip_deliverable_passes(tmp_path):
    zip_path = tmp_path / 'resubmittal.zip'
    with zipfile.ZipFile(zip_path, 'w') as archive:
        archive.writestr('files/landscape_revision.json', json.dumps(_packet()))
    result = verify_deliverables(tmp_path, final_message=_message())
    assert result['passed'] is True
    assert result['score_estimate'] == 100.0
    assert result['blocking_errors'] == []


def test_empty_and_corrupt_archives_fail(tmp_path):
    empty_dir = tmp_path / 'empty'
    empty_dir.mkdir()
    with zipfile.ZipFile(empty_dir / 'empty.zip', 'w'):
        pass
    empty = verify_deliverables(empty_dir, final_message='Revision 2')
    assert empty['passed'] is False
    assert empty['score_estimate'] < 100.0
    assert any('empty' in err.lower() for err in empty['blocking_errors'])
    bad_dir = tmp_path / 'bad'
    bad_dir.mkdir()
    (bad_dir / 'bad.zip').write_bytes(b'this is not a zip')
    corrupt = verify_deliverables(bad_dir, final_message='Revision 3')
    assert corrupt['passed'] is False
    assert any('corrupt' in err.lower() for err in corrupt['blocking_errors'])
    missing = verify_deliverables(tmp_path / 'absent', final_message='Revision 4')
    assert missing['passed'] is False


def test_final_message_and_missing_number_fail(tmp_path):
    target = tmp_path / 'landscape_revision.json'
    target.write_text(json.dumps(_packet()), encoding='utf-8')
    empty = verify_deliverables(tmp_path, final_message='')
    assert empty['passed'] is False
    assert any('final_message' in err for err in empty['blocking_errors'])
    vague = verify_deliverables(tmp_path, final_message='resubmittal complete')
    assert vague['passed'] is False
    assert any('final_message' in err for err in vague['blocking_errors'])
    packet = _packet()
    del packet['trees'][0]['soil_volume']
    target.write_text(json.dumps(packet), encoding='utf-8')
    missing = verify_deliverables(tmp_path, final_message='Soil volume 700 ft3')
    assert missing['passed'] is False
    assert any('soil_volume' in err for err in missing['blocking_errors'])
    assert missing['score_estimate'] < 100.0


def _landscape_tree(**overrides) -> dict:
    tree = _tree()
    diameter = float(overrides.get('crown_diameter_ft', 10.0))
    required = required_soil_volume_ft3(diameter)
    tree.update(
        {
            'crown_diameter_ft': diameter,
            'soil_volume': required,
            'soil_volume_unit': 'ft3',
            'major_street_speed_mph': 40.0,
            'time_gap_s': 7.5,
            'decision_setback_ft': 14.5,
            'tree_x_ft': 1.47 * 40.0 * 7.5,
            'tree_y_ft': 0.0,
            'planting_soil_percent': 80.0,
            'subgrade_percent': 95.0,
        }
    )
    tree.update(overrides)
    return tree


def test_landscape_negative_controls_units_and_4x_radius_trap(tmp_path):
    required = required_soil_volume_ft3(10.0)
    note = 'Resubmittal: PAR 5 ft, headroom 96 in, crown diameter 10 ft.'

    cy_dir = tmp_path / 'cy_mislabel'
    cy_dir.mkdir()
    (cy_dir / 'landscape_revision.json').write_text(
        json.dumps({'trees': [_landscape_tree(soil_volume=required, soil_volume_unit='cy')]}),
        encoding='utf-8',
    )
    cy_res = verify_deliverables(cy_dir, final_message=note)
    assert cy_res['passed'] is False
    assert any(c['name'] == 'cubic_yard_mislabel' and not c['passed'] for c in cy_res['checks'])

    m3_dir = tmp_path / 'm3_mislabel'
    m3_dir.mkdir()
    (m3_dir / 'landscape_revision.json').write_text(
        json.dumps({'trees': [_landscape_tree(soil_volume=required, soil_volume_unit='m3')]}),
        encoding='utf-8',
    )
    m3_res = verify_deliverables(m3_dir, final_message=note)
    assert m3_res['passed'] is False
    assert any(c['name'] == 'cubic_yard_mislabel' and not c['passed'] for c in m3_res['checks'])

    assert detect_cubic_yard_mislabel(10.0, required / ((1.0 / 0.3048) ** 3), unit='ft3').passed is False

    rad_dir = tmp_path / 'radius_4x'
    rad_dir.mkdir()
    (rad_dir / 'landscape_revision.json').write_text(
        json.dumps({'trees': [_landscape_tree(soil_volume=4.0 * required, soil_volume_unit='ft3')]}),
        encoding='utf-8',
    )
    rad_res = verify_deliverables(rad_dir, final_message=note)
    assert rad_res['passed'] is False
    assert any(c['name'] == 'urban_soil_volume' and not c['passed'] for c in rad_res['checks'])

    over_dir = tmp_path / 'over_4x'
    over_dir.mkdir()
    (over_dir / 'landscape_revision.json').write_text(
        json.dumps({'trees': [_landscape_tree(soil_volume=4.5 * required, soil_volume_unit='ft3')]}),
        encoding='utf-8',
    )
    over_res = verify_deliverables(over_dir, final_message=note)
    assert over_res['passed'] is True


def test_landscape_negative_controls_sight_proctor_and_multipacket(tmp_path):
    note = 'Resubmittal: PAR 5 ft, headroom 96 in, crown diameter 10 ft.'

    gap_dir = tmp_path / 'shrunk_gap'
    gap_dir.mkdir()
    (gap_dir / 'landscape_revision.json').write_text(
        json.dumps({'trees': [_landscape_tree(time_gap_s=0.01, tree_x_ft=10.0, tree_y_ft=0.0)]}),
        encoding='utf-8',
    )
    gap_res = verify_deliverables(gap_dir, final_message=note)
    assert gap_res['passed'] is False
    assert any(c['name'] == 'aashto_intersection_sight_triangle' and not c['passed'] for c in gap_res['checks'])

    sb_dir = tmp_path / 'shrunk_setback'
    sb_dir.mkdir()
    (sb_dir / 'landscape_revision.json').write_text(
        json.dumps({'trees': [_landscape_tree(decision_setback_ft=1.0, tree_x_ft=10.0, tree_y_ft=2.0)]}),
        encoding='utf-8',
    )
    sb_res = verify_deliverables(sb_dir, final_message=note)
    assert sb_res['passed'] is False
    assert any(c['name'] == 'aashto_intersection_sight_triangle' and not c['passed'] for c in sb_res['checks'])

    assert check_planting_soil_compaction(80.0, 'standard practice').passed is False
    assert check_sidewalk_subgrade(95.0, 'modified compaction').passed is False

    multi_dir = tmp_path / 'multipacket'
    multi_dir.mkdir()
    (multi_dir / 'aaa.json').write_text(json.dumps({'trees': [_landscape_tree()]}), encoding='utf-8')
    (multi_dir / 'zzz.json').write_text(
        json.dumps({'trees': [_landscape_tree(tree_x_ft=10.0, tree_y_ft=2.0)]}),
        encoding='utf-8',
    )
    multi_res = verify_deliverables(multi_dir, final_message=note)
    assert multi_res['passed'] is False
    assert any(c['name'] == 'aashto_intersection_sight_triangle' and not c['passed'] for c in multi_res['checks'])


def test_landscape_nonfinite_and_bool_rejected():
    assert check_sidewalk_dimension_units(float('nan')).passed is False
    assert check_sidewalk_dimension_units(float('inf')).passed is False
    assert check_streetscape_section(float('nan'), 4.0, 4.0, 0.0, 3.0, 80.0).passed is False
    assert check_sight_triangle(40.0, float('inf'), 0.0).passed is False
    assert check_planting_soil_compaction(float('nan'), 'ASTM D698').passed is False
    assert check_planting_moisture(float('nan'), 18.0).passed is False
    assert check_sidewalk_subgrade(float('inf'), 'ASTM D1557').passed is False
    with pytest.raises(ValueError):
        check_soil_volume(10.0, float('inf'), unit='ft3')
    with pytest.raises(ValueError):
        detect_cubic_yard_mislabel(10.0, float('nan'), unit='ft3')
    with pytest.raises(ValueError):
        stopping_sight_distance_ft(float('nan'))
    with pytest.raises(ValueError):
        crown_area_ft2(float('nan'))


def test_landscape_converted_cy_and_exact_boundaries_pass(tmp_path):
    note = 'Resubmittal: PAR 5 ft, headroom 96 in, crown diameter 10 ft.'
    required = required_soil_volume_ft3(10.0)
    (tmp_path / 'landscape_revision.json').write_text(
        json.dumps(
            {
                'trees': [
                    _landscape_tree(
                        soil_volume=required / 27.0,
                        soil_volume_unit='cy',
                        planting_soil_percent=75.0,
                        planting_moisture_percent=21.0,
                        planting_optimum_moisture_percent=18.0,
                        subgrade_percent=95.0,
                    )
                ]
            }
        ),
        encoding='utf-8',
    )
    result = verify_deliverables(tmp_path, final_message=note)
    assert result['passed'] is True
    assert result['blocking_errors'] == []
    soil = next(item for item in result['checks'] if item['name'] == 'urban_soil_volume')
    assert soil['passed'] is True
    assert soil['measured'] == pytest.approx(required, rel=1e-6)
    assert math.isfinite(soil['measured'])
