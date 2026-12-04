'''Deterministic pytest suite for the LES fire-mesh verifier.'''

import json
import math
import zipfile
from pathlib import Path

import pytest

from harness.domain_verifiers.verifier_les_mesh_resolution import (
    TASK_SPEC,
    check_advective_cfl,
    check_cell_aspect_ratio,
    check_characteristic_fire_diameter,
    check_fft_poisson_cell_counts,
    check_heskestad_domain_height,
    check_mesh_resolution_ratio,
    verify_deliverables,
)


def test_task_spec_fields():
    assert TASK_SPEC['id'] == 'les-mesh-resolution'
    assert TASK_SPEC['title'] == 'Mesh-resolution basis for an LES fire case'
    assert TASK_SPEC['domain'] == 'Mechanical engineering'
    assert TASK_SPEC['grading'] == 'rubric'
    assert TASK_SPEC['deliverables'] == [
        '/filesystem/',
        '/app/output/',
        '/app/tools/.apps_data/',
    ]
    assert len(TASK_SPEC['governing_standards']) >= 5
    assert any('NUREG-1824' in item for item in TASK_SPEC['governing_standards'])
    assert any('ASTM E1355' in item for item in TASK_SPEC['governing_standards'])
    assert any('NFPA 92' in item for item in TASK_SPEC['governing_standards'])
    assert len(TASK_SPEC['fatal_traps']) >= 6
    assert all(isinstance(item, str) and len(item) > 20 for item in TASK_SPEC['fatal_traps'])


def test_dstar_nominal_and_q_scaling():
    rho = 1.2
    cp = 1.0
    temperature = 293.15
    gravity = 9.81
    result = check_characteristic_fire_diameter(1000.0, rho, cp, temperature, gravity)
    assert result.passed is True
    assert result.severity == 'INFO'
    denom = rho * cp * temperature * math.sqrt(gravity)
    expected = (1000.0 / denom) ** (2.0 / 5.0)
    assert result.measured == pytest.approx(expected, rel=1e-12)
    assert 0.8 < result.measured < 1.2

    doubled = check_characteristic_fire_diameter(2000.0, rho, cp, temperature, gravity)
    assert doubled.passed is True
    ratio = doubled.measured / result.measured
    assert ratio == pytest.approx(2.0 ** (2.0 / 5.0), rel=1e-9)
    assert ratio == pytest.approx(1.31950791077, rel=1e-6)

    real_air = check_characteristic_fire_diameter(1000.0, 1.204, 1.005, 293.15, 9.80665)
    assert real_air.passed is True
    assert real_air.measured > 0.0


def test_dstar_unit_traps():
    celsius = check_characteristic_fire_diameter(1000.0, 1.2, 1.0, 20.0, 9.81)
    assert celsius.passed is False
    assert celsius.severity == 'FATAL'
    assert celsius.measured == pytest.approx(20.0)
    assert 'kelvin' in celsius.message.lower()

    joule_cp = check_characteristic_fire_diameter(1000.0, 1.2, 1005.0, 293.15, 9.81)
    assert joule_cp.passed is False
    assert 'kj' in joule_cp.message.lower()

    feet_gravity = check_characteristic_fire_diameter(1000.0, 1.2, 1.0, 293.15, 32.2)
    assert feet_gravity.passed is False
    assert 'ft/s' in feet_gravity.message.lower()

    bad_density = check_characteristic_fire_diameter(1000.0, 0.0012, 1.0, 293.15, 9.81)
    assert bad_density.passed is False

    zero_heat = check_characteristic_fire_diameter(0.0, 1.2, 1.0, 293.15, 9.81)
    assert zero_heat.passed is False

    not_a_number = check_characteristic_fire_diameter(float('nan'), 1.2, 1.0, 293.15, 9.81)
    assert not_a_number.passed is False


def test_mesh_resolution_floor_target_and_millimetre_trap():
    floor = check_mesh_resolution_ratio(4.0, 1.0)
    assert floor.passed is True
    assert floor.severity == 'WARN'
    assert floor.measured == pytest.approx(4.0, abs=1e-12)

    target = check_mesh_resolution_ratio(10.0, 1.0)
    assert target.passed is True
    assert target.severity == 'INFO'
    assert target.measured == pytest.approx(10.0, abs=1e-12)
    assert 'fire-region' in target.message.lower()

    near = check_mesh_resolution_ratio(16.0, 1.0)
    assert near.passed is True
    assert near.measured == pytest.approx(16.0, abs=1e-12)
    assert '16' in near.message

    coarse = check_mesh_resolution_ratio(3.9, 1.0)
    assert coarse.passed is False
    assert coarse.severity == 'FATAL'
    assert coarse.measured == pytest.approx(3.9, abs=1e-12)
    assert 'floor' in coarse.message.lower()

    millimetres = check_mesh_resolution_ratio(1.0, 100.0)
    assert millimetres.passed is False
    assert millimetres.severity == 'FATAL'
    assert millimetres.measured == pytest.approx(100.0)
    assert 'millimetre' in millimetres.message.lower()

    tiny = check_mesh_resolution_ratio(1.0, 1.0e-6)
    assert tiny.passed is False


def test_cell_aspect_ratio_limit():
    cubic = check_cell_aspect_ratio(0.125, 0.125, 0.125)
    assert cubic.passed is True
    assert cubic.measured == pytest.approx(1.0, abs=1e-12)

    limit = check_cell_aspect_ratio(0.125, 0.125, 0.25)
    assert limit.passed is True
    assert limit.severity == 'INFO'
    assert limit.measured == pytest.approx(2.0, abs=1e-12)

    stretched = check_cell_aspect_ratio(0.125, 0.125, 0.5)
    assert stretched.passed is False
    assert stretched.severity == 'ERROR'
    assert stretched.measured == pytest.approx(4.0, abs=1e-12)

    negative = check_cell_aspect_ratio(0.125, -0.125, 0.125)
    assert negative.passed is False


def test_advective_cfl_limit():
    exact = check_advective_cfl(2.0, 0.5, 1.0)
    assert exact.passed is True
    assert exact.measured == pytest.approx(1.0, abs=1e-12)

    stable = check_advective_cfl(1.0, 0.25, 0.5)
    assert stable.passed is True
    assert stable.measured == pytest.approx(0.5, abs=1e-12)

    unstable = check_advective_cfl(2.0, 0.5, 0.5)
    assert unstable.passed is False
    assert unstable.severity == 'FATAL'
    assert unstable.measured == pytest.approx(2.0, abs=1e-12)

    zero_step = check_advective_cfl(1.0, 0.0, 0.25)
    assert zero_step.passed is False


def test_fft_poisson_cell_factors():
    friendly = check_fft_poisson_cell_counts(64, 72, 100)
    assert friendly.passed is True
    assert friendly.measured == '64x72x100'

    also = check_fft_poisson_cell_counts(4, 27, 75)
    assert also.passed is True

    prime_seven = check_fft_poisson_cell_counts(70, 64, 64)
    assert prime_seven.passed is False
    assert prime_seven.severity == 'ERROR'
    assert prime_seven.measured == 70

    too_small = check_fft_poisson_cell_counts(3, 16, 16)
    assert too_small.passed is False
    assert too_small.measured == 3

    fractional = check_fft_poisson_cell_counts(64.5, 64, 64)
    assert fractional.passed is False


def test_heskestad_flame_height_and_domain():
    heat = 1000.0
    diameter = 1.0
    flame_ref = -1.02 * diameter + 0.235 * (heat ** (2.0 / 5.0))
    assert flame_ref == pytest.approx(2.7045, rel=1e-3)

    fits = check_heskestad_domain_height(heat, diameter, flame_ref)
    assert fits.passed is True
    assert fits.measured == pytest.approx(flame_ref, rel=1e-12)

    tall = check_heskestad_domain_height(heat, diameter, 20.0)
    assert tall.passed is True

    short = check_heskestad_domain_height(heat, diameter, fits.measured - 1.0e-4)
    assert short.passed is False
    assert short.severity == 'FATAL'
    assert 'boundary' in short.message.lower()

    not_buoyant = check_heskestad_domain_height(1.0, 5.0, 10.0)
    assert not_buoyant.passed is False
    assert not_buoyant.measured < 0.0

    negative_heat = check_heskestad_domain_height(-1000.0, 1.0, 10.0)
    assert negative_heat.passed is False


def _write_good_package(root: Path, ratio: float = 10.0, d_star: float = 1.0, dx: float = 0.1) -> None:
    filesystem = root / 'filesystem'
    filesystem.mkdir(parents=True)
    (filesystem / 'README.txt').write_text('case files', encoding='utf-8')
    output = root / 'app' / 'output'
    output.mkdir(parents=True)
    payload = {
        'Q_kW': 1000.0,
        'D_star_m': d_star,
        'dx_m': dx,
        'D_star_over_dx': ratio,
    }
    (output / 'mesh_resolution.json').write_text(json.dumps(payload), encoding='utf-8')
    apps = root / 'app' / 'tools' / '.apps_data'
    apps.mkdir(parents=True)
    (apps / 'cache.json').write_text('{}', encoding='utf-8')


def test_deliverables_package_passes(tmp_path: Path):
    _write_good_package(tmp_path)
    result = verify_deliverables(tmp_path, final_message='Accepted LES mesh basis with D*/dx = 10 for a 1000 kW fire.')
    assert set(result) == {'passed', 'score_estimate', 'checks', 'blocking_errors'}
    assert result['passed'] is True
    assert result['score_estimate'] == 1.0
    assert result['blocking_errors'] == []
    assert len(result['checks']) >= 5
    assert all(item['passed'] is True for item in result['checks'])


def test_deliverables_zip_package_passes(tmp_path: Path):
    stage = tmp_path / 'stage'
    _write_good_package(stage)
    packed = tmp_path / 'packed'
    packed.mkdir()
    with zipfile.ZipFile(packed / 'bundle.zip', 'w') as archive:
        for file in stage.rglob('*'):
            if file.is_file():
                archive.write(file, file.relative_to(stage).as_posix())
    result = verify_deliverables(packed, final_message='Zip basis D*/dx = 10 at 1000 kW.')
    assert result['passed'] is True
    assert result['score_estimate'] == 1.0
    assert result['blocking_errors'] == []


def test_deliverables_missing_empty_and_blank_message(tmp_path: Path):
    partial = tmp_path / 'partial'
    (partial / 'filesystem').mkdir(parents=True)
    (partial / 'filesystem' / 'note.txt').write_text('present', encoding='utf-8')
    missing = verify_deliverables(partial, final_message='D*/dx = 10')
    assert missing['passed'] is False
    assert missing['score_estimate'] < 1.0
    assert any('app/output' in item for item in missing['blocking_errors'])

    bare = tmp_path / 'bare'
    for rel in ('filesystem', 'app/output', 'app/tools/.apps_data'):
        bare.joinpath(*rel.split('/')).mkdir(parents=True)
    empty = verify_deliverables(bare, final_message='D*/dx = 10')
    assert empty['passed'] is False
    assert any('empty' in item.lower() for item in empty['blocking_errors'])

    good = tmp_path / 'good'
    _write_good_package(good)
    blank = verify_deliverables(good, final_message='   ')
    assert blank['passed'] is False
    assert any('final_message' in item for item in blank['blocking_errors'])
    no_digit = verify_deliverables(good, final_message='mesh accepted')
    assert no_digit['passed'] is False
    assert any('final_message' in item for item in no_digit['blocking_errors'])


def test_deliverables_inconsistent_ratio(tmp_path: Path):
    _write_good_package(tmp_path, ratio=99.0)
    result = verify_deliverables(tmp_path, final_message='D*/dx = 10')
    assert result['passed'] is False
    assert result['score_estimate'] < 1.0
    assert any('consistent' in item.lower() for item in result['blocking_errors'])


def test_deliverables_corrupt_json(tmp_path: Path):
    _write_good_package(tmp_path)
    (tmp_path / 'app' / 'output' / 'mesh_resolution.json').write_text('{bad', encoding='utf-8')
    result = verify_deliverables(tmp_path, final_message='D*/dx = 10')
    assert result['passed'] is False
    assert any('json' in item.lower() for item in result['blocking_errors'])


def test_deliverables_corrupt_and_empty_archives(tmp_path: Path):
    empty_root = tmp_path / 'empty'
    empty_root.mkdir()
    with zipfile.ZipFile(empty_root / 'empty.zip', 'w'):
        pass
    empty_result = verify_deliverables(empty_root, final_message='D*/dx = 10')
    assert empty_result['passed'] is False
    assert any('empty' in item.lower() for item in empty_result['blocking_errors'])

    bad_root = tmp_path / 'bad'
    bad_root.mkdir()
    (bad_root / 'bad.zip').write_bytes(b'this is not a zip')
    bad_result = verify_deliverables(bad_root, final_message='D*/dx = 10')
    assert bad_result['passed'] is False
    assert any('corrupt' in item.lower() for item in bad_result['blocking_errors'])
