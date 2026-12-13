'''Deterministic tests for the fire-solve convergence disposition verifier.'''

import json
import zipfile
from pathlib import Path

import pytest

from harness.domain_verifiers.verifier_fire_solve_convergence import (
    TASK_SPEC,
    characteristic_fire_diameter_m,
    check_cfl_stability,
    check_exposure_window,
    check_gas_temperature_ceiling,
    check_hrr_energy_balance,
    check_mesh_resolution,
    check_power_unit_bridge,
    check_velocity_residual,
    mandated_disposition,
    verify_deliverables,
)


def test_task_spec_contract():
    assert TASK_SPEC['id'] == 'fire-solve-convergence'
    assert TASK_SPEC['title'] == 'Disposition of a non-converging fire-simulation solve'
    assert TASK_SPEC['domain'] == 'Mechanical engineering'
    assert TASK_SPEC['grading'] == 'rubric'
    assert TASK_SPEC['deliverables'] == ['/filesystem/', '/app/output/', '/app/tools/.apps_data/']
    assert len(TASK_SPEC['governing_standards']) >= 6
    assert len(TASK_SPEC['fatal_traps']) >= 6


def test_dstar_exact_power_and_reference_band():
    unity = characteristic_fire_diameter_m(1.0, rho_inf=1.0, cp_kj_per_kgk=1.0, t_inf_k=1.0, g=1.0)
    assert unity == 1.0
    # (32 / 1) ** (2/5) = 4 exactly in real arithmetic; locks the 2/5 power.
    powered = characteristic_fire_diameter_m(32.0, rho_inf=1.0, cp_kj_per_kgk=1.0, t_inf_k=1.0, g=1.0)
    assert powered == pytest.approx(4.0, rel=1e-12)
    # g = 32 => sqrt(g) = 32**(1/2); D* = 32**(-1/5) = 0.5. Locks sqrt(g).
    with_gravity = characteristic_fire_diameter_m(1.0, rho_inf=1.0, cp_kj_per_kgk=1.0, t_inf_k=1.0, g=32.0)
    assert with_gravity == pytest.approx(0.5, rel=1e-12)
    reference = characteristic_fire_diameter_m(1000.0, rho_inf=1.2, cp_kj_per_kgk=1.0, t_inf_k=300.0, g=9.81)
    assert 0.94 < reference < 0.97
    smaller = characteristic_fire_diameter_m(1.0, rho_inf=1.2, cp_kj_per_kgk=1.0, t_inf_k=300.0, g=9.81)
    assert reference / smaller == pytest.approx(1000.0 ** (2.0 / 5.0), rel=1e-12)
    colder = characteristic_fire_diameter_m(1000.0, rho_inf=1.2, cp_kj_per_kgk=1.0, t_inf_k=250.0, g=9.81)
    assert colder > reference
    with pytest.raises(ValueError):
        characteristic_fire_diameter_m(0.0)
    with pytest.raises(ValueError):
        characteristic_fire_diameter_m(10.0, t_inf_k=-5.0)


def test_mesh_nominal_pass_and_life_safety_boundary():
    q_dot_kw = 1000.0
    d_star = characteristic_fire_diameter_m(q_dot_kw)
    fine = check_mesh_resolution(q_dot_kw, d_star / 16.0)
    assert fine.passed is True
    assert fine.measured == pytest.approx(16.0, rel=1e-9)
    at_limit = check_mesh_resolution(q_dot_kw, d_star / 10.0)
    assert at_limit.passed is True
    assert at_limit.measured == pytest.approx(10.0, abs=1e-6)
    just_coarse = check_mesh_resolution(q_dot_kw, d_star / 9.0)
    assert just_coarse.passed is False
    assert just_coarse.severity == 'major'
    assert just_coarse.measured == pytest.approx(9.0, rel=1e-9)


def test_mesh_coarse_and_unresolved_fail():
    q_dot_kw = 500.0
    d_star = characteristic_fire_diameter_m(q_dot_kw)
    at_floor = check_mesh_resolution(q_dot_kw, d_star / 4.0)
    assert at_floor.passed is False
    assert at_floor.severity == 'major'
    unresolved = check_mesh_resolution(q_dot_kw, d_star / 3.0)
    assert unresolved.passed is False
    assert unresolved.severity == 'fatal'
    assert unresolved.measured == pytest.approx(3.0, rel=1e-9)
    negative = check_mesh_resolution(q_dot_kw, -0.1)
    assert negative.passed is False
    assert negative.severity == 'fatal'


def test_celsius_ambient_trap():
    q_dot_kw = 1000.0
    d_star = characteristic_fire_diameter_m(q_dot_kw)
    trapped = check_mesh_resolution(q_dot_kw, d_star / 16.0, t_inf_k=20.0)
    assert trapped.passed is False
    assert trapped.severity == 'fatal'
    assert trapped.measured == 20.0


def test_cfl_limit_and_unstable_step():
    stable = check_cfl_stability(1.0, 1.0, 1.0)
    assert stable.passed is True
    assert stable.measured == pytest.approx(1.0)
    moderate_dt = 0.02
    moderate_dx = 0.1
    moderate_u = 3.0
    moderate = check_cfl_stability(moderate_dt, moderate_dx, moderate_u)
    assert moderate.passed is True
    assert moderate.measured == pytest.approx(moderate_dt * moderate_u / moderate_dx)
    unstable = check_cfl_stability(1.0, 0.5, 1.0)
    assert unstable.passed is False
    assert unstable.severity == 'fatal'
    assert unstable.measured == pytest.approx(2.0)
    bad_step = check_cfl_stability(0.0, 1.0, 1.0)
    assert bad_step.passed is False
    assert bad_step.severity == 'fatal'


def test_hrr_closure_boundary():
    closed = check_hrr_energy_balance(1000.0, 1050.0)
    assert closed.passed is True
    assert closed.measured == pytest.approx(0.05, abs=1e-12)
    open_fire = check_hrr_energy_balance(1000.0, 1100.0)
    assert open_fire.passed is False
    assert open_fire.severity == 'fatal'
    assert open_fire.measured == pytest.approx(0.1, abs=1e-12)
    zero = check_hrr_energy_balance(0.0, 10.0)
    assert zero.passed is False
    assert zero.severity == 'fatal'


def test_temperature_ceiling_and_nonfinite():
    at_ceiling = check_gas_temperature_ceiling(2600.0)
    assert at_ceiling.passed is True
    assert at_ceiling.measured == 2600.0
    hot = check_gas_temperature_ceiling(2600.1)
    assert hot.passed is False
    assert hot.severity == 'fatal'
    cold = check_gas_temperature_ceiling(180.0)
    assert cold.passed is False
    assert cold.severity == 'fatal'
    nonfinite = check_gas_temperature_ceiling(float('nan'))
    assert nonfinite.passed is False
    assert nonfinite.severity == 'fatal'


def test_velocity_residual_gate():
    at_limit = check_velocity_residual(1.0e-2)
    assert at_limit.passed is True
    zero = check_velocity_residual(0.0)
    assert zero.passed is True
    high = check_velocity_residual(1.0e-2 + 1.0e-4)
    assert high.passed is False
    assert high.severity == 'fatal'
    nonfinite = check_velocity_residual(float('nan'))
    assert nonfinite.passed is False


def test_exposure_window_boundary():
    covered = check_exposure_window(1200.0, 1200.0)
    assert covered.passed is True
    early = check_exposure_window(100.0, 1200.0)
    assert early.passed is False
    assert early.severity == 'major'
    assert early.measured == 100.0


def test_power_unit_bridge_traps():
    matched = check_power_unit_bridge(1000.0, 1000000.0)
    assert matched.passed is True
    assert matched.measured == 1000000.0
    assert matched.expected == 1000000.0
    omitted = check_power_unit_bridge(1000.0, 1000.0)
    assert omitted.passed is False
    assert omitted.severity == 'fatal'
    assert omitted.expected == 1000000.0
    doubled = check_power_unit_bridge(1000.0, 1000000000.0)
    assert doubled.passed is False
    assert doubled.severity == 'fatal'
    assert doubled.expected == 1000000.0


def test_disposition_accept_limited_discard():
    q_dot_kw = 1000.0
    d_star = characteristic_fire_diameter_m(q_dot_kw)
    dx_m = d_star / 16.0
    accept = mandated_disposition(
        q_dot_kw=q_dot_kw,
        dx_m=dx_m,
        dt_s=1.0,
        u_max_m_s=0.5 * dx_m,
        q_realized_kw=1020.0,
        t_max_k=1100.0,
        t_diverge_s=1800.0,
        t_required_s=1200.0,
        velocity_residual=1.0e-4,
    )
    assert accept.passed is True
    assert accept.measured == 'ACCEPT_FOR_DESIGN'
    limited = mandated_disposition(
        q_dot_kw=q_dot_kw,
        dx_m=dx_m,
        dt_s=1.0,
        u_max_m_s=0.5 * dx_m,
        q_realized_kw=1020.0,
        t_max_k=1100.0,
        t_diverge_s=100.0,
        t_required_s=1200.0,
        velocity_residual=1.0e-4,
    )
    assert limited.passed is False
    assert limited.measured == 'LIMITED_USE_PRE_DIVERGENCE'
    assert limited.severity == 'major'
    discard = mandated_disposition(
        q_dot_kw=q_dot_kw,
        dx_m=dx_m,
        dt_s=1.0,
        u_max_m_s=5.0 * dx_m,
        q_realized_kw=1020.0,
        t_max_k=1100.0,
        t_diverge_s=1800.0,
        t_required_s=1200.0,
        velocity_residual=1.0e-4,
    )
    assert discard.passed is False
    assert discard.measured == 'DISCARD_NOT_FOR_DESIGN'
    assert discard.severity == 'fatal'
    celsius = mandated_disposition(
        q_dot_kw=1000.0,
        dx_m=0.05,
        dt_s=1.0,
        u_max_m_s=0.01,
        q_realized_kw=1000.0,
        t_max_k=900.0,
        t_diverge_s=2000.0,
        t_required_s=1200.0,
        t_inf_k=20.0,
    )
    assert celsius.passed is False
    assert celsius.measured == 'DISCARD_NOT_FOR_DESIGN'
    assert celsius.severity == 'fatal'


def _accept_record() -> dict:
    q_dot_kw = 1000.0
    d_star = characteristic_fire_diameter_m(q_dot_kw)
    dx_m = d_star / 16.0
    return {
        'q_dot_kw': q_dot_kw,
        'dx_m': dx_m,
        'd_star_over_dx': d_star / dx_m,
        'max_cfl': 0.8,
        'hrr_rel_error': 0.02,
        't_diverge_s': 2000.0,
        't_required_s': 1200.0,
        'velocity_residual': 1.0e-4,
        't_max_k': 1100.0,
        'disposition': 'ACCEPT_FOR_DESIGN',
    }


def _populate(root: Path, record: dict) -> None:
    (root / 'filesystem').mkdir(parents=True, exist_ok=True)
    (root / 'app' / 'output').mkdir(parents=True, exist_ok=True)
    (root / 'app' / 'tools' / '.apps_data').mkdir(parents=True, exist_ok=True)
    (root / 'filesystem' / 'fds_stdout_tail.txt').write_text('Time 10.0 CFL 0.80 HRR 1020', encoding='utf-8')
    (root / 'app' / 'output' / 'convergence_disposition.json').write_text(json.dumps(record), encoding='utf-8')
    manifest = {'task_id': 'fire-solve-convergence', 'solver': 'FDS'}
    (root / 'app' / 'tools' / '.apps_data' / 'run_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')


def test_verify_deliverables_pass(tmp_path: Path):
    accept_root = tmp_path / 'accept'
    accept_root.mkdir()
    _populate(accept_root, _accept_record())
    accept = verify_deliverables(accept_root, 'Recorded disposition ACCEPT_FOR_DESIGN for the 1200 s exposure.')
    assert accept['passed'] is True
    assert accept['blocking_errors'] == []
    assert accept['score_estimate'] == 100.0
    assert accept['checks']
    assert all(item['passed'] is True for item in accept['checks'])

    limited_root = tmp_path / 'limited'
    limited_root.mkdir()
    limited_record = _accept_record()
    limited_record['t_diverge_s'] = 100.0
    limited_record['disposition'] = 'LIMITED_USE_PRE_DIVERGENCE'
    _populate(limited_root, limited_record)
    limited = verify_deliverables(limited_root, 'Prefix only: LIMITED_USE_PRE_DIVERGENCE.')
    assert limited['passed'] is True
    assert limited['score_estimate'] == 100.0

    discard_root = tmp_path / 'discard'
    discard_root.mkdir()
    discard_record = _accept_record()
    discard_record['max_cfl'] = 2.5
    discard_record['disposition'] = 'DISCARD_NOT_FOR_DESIGN'
    _populate(discard_root, discard_record)
    discard = verify_deliverables(discard_root, 'Do not use: DISCARD_NOT_FOR_DESIGN.')
    assert discard['passed'] is True
    assert discard['score_estimate'] == 100.0


def test_verify_deliverables_incomplete_tree_fails(tmp_path: Path):
    result = verify_deliverables(tmp_path, '')
    assert result['passed'] is False
    assert result['score_estimate'] == 0.0
    assert result['blocking_errors']
    assert any('Missing deliverable directory' in msg for msg in result['blocking_errors'])


def test_verify_deliverables_empty_and_corrupt_zip(tmp_path: Path):
    empty = tmp_path / 'empty.zip'
    with zipfile.ZipFile(empty, 'w'):
        pass
    empty_result = verify_deliverables(empty, 'DISCARD_NOT_FOR_DESIGN')
    assert empty_result['passed'] is False
    assert any('no files' in msg for msg in empty_result['blocking_errors'])

    corrupt = tmp_path / 'corrupt.zip'
    corrupt.write_text('this is not a zip', encoding='utf-8')
    corrupt_result = verify_deliverables(corrupt, 'DISCARD_NOT_FOR_DESIGN')
    assert corrupt_result['passed'] is False
    assert any('corrupt' in msg for msg in corrupt_result['blocking_errors'])


def test_verify_deliverables_zip_roundtrip(tmp_path: Path):
    stage = tmp_path / 'stage'
    stage.mkdir()
    _populate(stage, _accept_record())
    bundle = tmp_path / 'bundle.zip'
    with zipfile.ZipFile(bundle, 'w') as archive:
        for path in stage.rglob('*'):
            if path.is_file():
                archive.write(path, path.relative_to(stage).as_posix())
    result = verify_deliverables(bundle, 'Disposition ACCEPT_FOR_DESIGN.')
    assert result['passed'] is True
    assert result['blocking_errors'] == []
    assert result['score_estimate'] == 100.0


def test_verify_deliverables_false_accept_fails(tmp_path: Path):
    root = tmp_path / 'false_accept'
    root.mkdir()
    record = _accept_record()
    record['max_cfl'] = 3.0
    record['disposition'] = 'ACCEPT_FOR_DESIGN'
    _populate(root, record)
    result = verify_deliverables(root, 'Claiming ACCEPT_FOR_DESIGN anyway.')
    assert result['passed'] is False
    assert any('contradicts' in msg for msg in result['blocking_errors'])


def test_final_message_must_quote_disposition(tmp_path: Path):
    root = tmp_path / 'message'
    root.mkdir()
    _populate(root, _accept_record())
    result = verify_deliverables(root, 'The run looks fine.')
    assert result['passed'] is False
    assert any('final_message' in msg for msg in result['blocking_errors'])


def _fire_record(**overrides) -> dict:
    q_dot_kw = float(overrides.pop('q_dot_kw', 1000.0))
    d_star = characteristic_fire_diameter_m(q_dot_kw)
    ratio = float(overrides.pop('d_star_over_dx', 16.0))
    dx_m = d_star / ratio
    q_realized = float(overrides.pop('q_realized_kw', q_dot_kw * 1.02))
    record = {
        'q_dot_kw': q_dot_kw,
        'q_dot_w': q_dot_kw * 1000.0,
        'q_realized_kw': q_realized,
        'dx_m': dx_m,
        'd_star_over_dx': ratio,
        'max_cfl': 0.8,
        'hrr_rel_error': abs(q_realized - q_dot_kw) / abs(q_dot_kw),
        't_diverge_s': 2000.0,
        't_required_s': 1200.0,
        'velocity_residual': 1.0e-4,
        't_max_k': 1100.0,
        'disposition': 'ACCEPT_FOR_DESIGN',
    }
    record.update(overrides)
    return record


def _populate_with_log(root: Path, record: dict, log_text: str) -> None:
    _populate(root, record)
    (root / 'filesystem' / 'fds_stdout_tail.txt').write_text(log_text, encoding='utf-8')


def test_fire_rejects_watts_stored_as_kilowatts(tmp_path: Path):
    record = _fire_record(q_dot_kw=1.0e6, q_realized_kw=1.02e6, hrr_rel_error=0.02)
    record['q_dot_w'] = 1.0e9
    _populate_with_log(tmp_path, record, 'Time 10.0 CFL 0.80 HRR 1.02e6')
    result = verify_deliverables(tmp_path, 'Disposition ACCEPT_FOR_DESIGN.')
    assert result['passed'] is False


def test_fire_rejects_accept_when_log_cfl_or_markers_contradict_record(tmp_path: Path):
    cfl_root = tmp_path / 'cfl'
    _populate_with_log(cfl_root, _fire_record(max_cfl=0.8, disposition='ACCEPT_FOR_DESIGN'), 'Time 12.0 CFL 2.50 HRR 1020')
    assert verify_deliverables(cfl_root, 'Disposition ACCEPT_FOR_DESIGN.')['passed'] is False

    nan_root = tmp_path / 'nan'
    _populate_with_log(nan_root, _fire_record(), 'Time 12.0 CFL 0.80 T_max=NaN')
    assert verify_deliverables(nan_root, 'Disposition ACCEPT_FOR_DESIGN.')['passed'] is False

    negated_root = tmp_path / 'no_diverge'
    _populate_with_log(negated_root, _fire_record(), 'Time 12.0 CFL 0.80 status: no divergence observed')
    assert verify_deliverables(negated_root, 'Disposition ACCEPT_FOR_DESIGN.')['passed'] is True

    zip_stage = tmp_path / 'zip_stage'
    _populate_with_log(zip_stage, _fire_record(max_cfl=0.8), 'Time 12.0 CFL 2.50 HRR 1020')
    bundle = tmp_path / 'bad_cfl.zip'
    with zipfile.ZipFile(bundle, 'w') as archive:
        for path in zip_stage.rglob('*'):
            if path.is_file():
                archive.write(path, path.relative_to(zip_stage).as_posix())
    assert verify_deliverables(bundle, 'Disposition ACCEPT_FOR_DESIGN.')['passed'] is False


def test_fire_rejects_hrr_and_power_bridge_mismatches_but_allows_honest_hrr_discard(tmp_path: Path):
    bad_w = tmp_path / 'bad_w'
    _populate_with_log(bad_w, _fire_record(q_dot_w=1000.0), 'Time 10.0 CFL 0.80 HRR 1020')
    assert verify_deliverables(bad_w, 'Disposition ACCEPT_FOR_DESIGN.')['passed'] is False

    bad_hrr = tmp_path / 'bad_hrr'
    _populate_with_log(bad_hrr, _fire_record(q_dot_kw=1000.0, q_realized_kw=1200.0, hrr_rel_error=0.02), 'Time 10.0 CFL 0.80 HRR 1200')
    assert verify_deliverables(bad_hrr, 'Disposition ACCEPT_FOR_DESIGN.')['passed'] is False

    honest_discard = tmp_path / 'honest_hrr_discard'
    _populate_with_log(
        honest_discard,
        _fire_record(q_dot_kw=1000.0, q_realized_kw=1200.0, hrr_rel_error=0.20, disposition='DISCARD_NOT_FOR_DESIGN'),
        'Time 10.0 CFL 0.80 HRR 1200',
    )
    assert verify_deliverables(honest_discard, 'Disposition DISCARD_NOT_FOR_DESIGN.')['passed'] is True


def test_fire_accepts_life_safety_mesh_and_cfl_boundary(tmp_path: Path):
    record = _fire_record(
        q_dot_kw=1000.0,
        q_realized_kw=1050.0,
        d_star_over_dx=10.0,
        max_cfl=1.0,
        hrr_rel_error=0.05,
        t_max_k=2600.0,
        t_diverge_s=1200.0,
        t_required_s=1200.0,
    )
    _populate_with_log(tmp_path, record, 'Time 1200 CFL 1.0 HRR 1050')
    result = verify_deliverables(tmp_path, 'Disposition ACCEPT_FOR_DESIGN.')
    assert result['passed'] is True
    assert result['blocking_errors'] == []


def test_fire_accepts_honest_discard_with_matching_log(tmp_path: Path):
    record = _fire_record(max_cfl=2.5, disposition='DISCARD_NOT_FOR_DESIGN')
    _populate_with_log(tmp_path, record, 'Time 40 CFL 2.5 diverged')
    result = verify_deliverables(tmp_path, 'Disposition DISCARD_NOT_FOR_DESIGN.')
    assert result['passed'] is True
