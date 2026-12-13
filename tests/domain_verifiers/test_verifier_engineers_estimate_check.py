'''Deterministic tests for the engineer-estimate pre-bond verifier.'''

import json
import math
from pathlib import Path
import zipfile

from harness.domain_verifiers.verifier_engineers_estimate_check import (
    TASK_SPEC,
    check_aace_accuracy_claim,
    check_bond_premium_allowance,
    check_escalation_to_midpoint,
    check_estimate_buildup,
    check_low_bid_versus_engineers_estimate,
    check_pay_item_extension,
    check_surety_capacity,
    escalated_cost_usd,
    rebuilt_engineers_estimate_usd,
    verify_deliverables,
)


def test_task_spec_identifies_estimate_and_bond_standards():
    assert TASK_SPEC['id'] == 'engineers-estimate-check'
    assert TASK_SPEC['domain'] == 'Civil engineering'
    assert TASK_SPEC['grading'] == 'rubric'
    assert len(TASK_SPEC['governing_standards']) >= 6
    assert len(TASK_SPEC['fatal_traps']) >= 6
    joined = ' '.join(TASK_SPEC['governing_standards'])
    assert '18R-97' in joined
    assert 'Miller Act' in joined


def test_class3_accuracy_claim_passes_and_class5_tight_claim_fails():
    passing = check_aace_accuracy_claim(3, -12.0, 15.0)
    assert passing.passed
    assert passing.measured == -12.0
    boundary = check_aace_accuracy_claim(1, -3.0, 3.0)
    assert boundary.passed
    overstated = check_aace_accuracy_claim(5, -10.0, 15.0)
    assert not overstated.passed
    assert overstated.severity == 'fatal'
    assert overstated.expected == -20.0


def test_accuracy_fraction_and_sign_traps_fail():
    fraction = check_aace_accuracy_claim(3, -0.10, 0.10)
    assert not fraction.passed
    assert fraction.severity == 'fatal'
    swapped = check_aace_accuracy_claim(3, 10.0, 15.0)
    assert not swapped.passed
    unknown = check_aace_accuracy_claim(6, -20.0, 30.0)
    assert not unknown.passed


def test_low_bid_inside_ten_percent_passes_and_underrun_fails():
    inside = check_low_bid_versus_engineers_estimate(2_500_000.0, 2_400_000.0)
    assert inside.passed
    assert inside.measured == -4.0
    exact_edge = check_low_bid_versus_engineers_estimate(2_500_000.0, 2_750_000.0)
    assert exact_edge.passed
    assert exact_edge.measured == 10.0
    underrun = check_low_bid_versus_engineers_estimate(2_500_000.0, 2_200_000.0)
    assert not underrun.passed
    assert underrun.measured == -12.0
    overrun = check_low_bid_versus_engineers_estimate(2_500_000.0, 2_800_000.0)
    assert not overrun.passed
    assert overrun.measured == 12.0


def test_zero_estimate_is_a_fatal_trap():
    result = check_low_bid_versus_engineers_estimate(0.0, 1_000_000.0)
    assert not result.passed
    assert result.severity == 'fatal'
    negative_bid = check_low_bid_versus_engineers_estimate(1_000_000.0, -5.0)
    assert not negative_bid.passed


def test_bond_allowance_nominal_passes_and_omitted_premium_fails():
    nominal = check_bond_premium_allowance(1_500_000.0, 22_500.0)
    assert nominal.passed
    assert abs(nominal.measured - 0.015) < 1e-12
    omitted = check_bond_premium_allowance(1_500_000.0, 1_500.0)
    assert not omitted.passed
    assert abs(omitted.measured - 0.001) < 1e-12
    rich = check_bond_premium_allowance(1_500_000.0, 90_000.0)
    assert not rich.passed
    assert abs(rich.measured - 0.06) < 1e-12


def test_surety_capacity_pass_and_both_limit_failures():
    fits = check_surety_capacity(4_000_000.0, 5_000_000.0, 15_000_000.0, 9_000_000.0)
    assert fits.passed
    assert fits.expected == 5_000_000.0
    single = check_surety_capacity(4_000_000.0, 3_000_000.0, 15_000_000.0, 9_000_000.0)
    assert not single.passed
    assert single.severity == 'fatal'
    aggregate = check_surety_capacity(4_000_000.0, 10_000_000.0, 12_000_000.0, 9_000_000.0)
    assert not aggregate.passed
    assert aggregate.expected == 3_000_000.0
    overextended = check_surety_capacity(1_000_000.0, 5_000_000.0, 8_000_000.0, 9_000_000.0)
    assert not overextended.passed


def test_estimate_buildup_reconciles_and_stale_total_fails():
    expected = rebuilt_engineers_estimate_usd(800_000.0, 50_000.0, 0.10, 0.05, 0.08, 18_000.0)
    assert abs(expected - 1_073_700.0) < 1e-6
    fresh = check_estimate_buildup(800_000.0, 50_000.0, 0.10, 0.05, 0.08, 18_000.0, expected)
    assert fresh.passed
    stale = check_estimate_buildup(800_000.0, 50_000.0, 0.10, 0.05, 0.08, 18_000.0, 1_000_000.0)
    assert not stale.passed
    assert stale.severity == 'major'
    bad_fraction = check_estimate_buildup(800_000.0, 50_000.0, 0.80, 0.05, 0.08, 18_000.0, expected)
    assert not bad_fraction.passed


def test_escalation_compound_amount_and_percent_entry_trap():
    expected = escalated_cost_usd(500_000.0, 0.035, 3.0)
    assert abs(expected - 554_358.9375) < 1e-6
    matched = check_escalation_to_midpoint(500_000.0, 0.035, 3.0, expected)
    assert matched.passed
    percent_trap = check_escalation_to_midpoint(500_000.0, 3.5, 3.0, expected)
    assert not percent_trap.passed
    assert percent_trap.severity == 'fatal'
    short = check_escalation_to_midpoint(500_000.0, 0.035, 3.0, 500_000.0)
    assert not short.passed


def test_pay_item_extension_and_thousands_scale_miss():
    earth = check_pay_item_extension(1250.0, 42.50, 53_125.0, 'CY')
    assert earth.passed
    assert earth.expected == 53_125.0
    scaled = check_pay_item_extension(1250.0, 42.50, 5_312.50, 'CY')
    assert not scaled.passed
    lump = check_pay_item_extension(1.0, 25_000.0, 25_000.0, 'LS')
    assert lump.passed
    bad_lump = check_pay_item_extension(2.0, 25_000.0, 50_000.0, 'LS')
    assert not bad_lump.passed


def _write_passing_package(root: Path) -> None:
    narrative = root / 'filesystem'
    narrative.mkdir(parents=True)
    (narrative / 'estimate_narrative.txt').write_text(
        'Engineer estimate before the bond conversation is 1073700 USD.',
        encoding='utf-8',
    )
    output = root / 'app' / 'output'
    output.mkdir(parents=True)
    (output / 'result.json').write_text('{"estimate_usd": 1073700}', encoding='utf-8')
    apps = root / 'app' / 'tools' / '.apps_data'
    apps.mkdir(parents=True)
    (apps / 'session.txt').write_text('bond-review-session', encoding='utf-8')


def test_verify_deliverables_pass_with_numeric_package(tmp_path: Path):
    _write_passing_package(tmp_path)
    report = verify_deliverables(
        tmp_path,
        'Engineer estimate reconciles to 1073700 USD and fits surety capacity.',
    )
    assert report['passed'] is True
    assert report['blocking_errors'] == []
    assert report['score_estimate'] == 100.0
    names = [item['name'] for item in report['checks']]
    assert 'deliverable_filesystem' in names
    assert 'deliverable_output' in names
    assert 'deliverable_apps_data' in names


def test_verify_deliverables_rejects_empty_message_and_corrupt_zip(tmp_path: Path):
    (tmp_path / 'filesystem.zip').write_bytes(b'not-a-zip-archive')
    output = tmp_path / 'app' / 'output'
    output.mkdir(parents=True)
    (output / 'blank.txt').write_text('no digits here', encoding='utf-8')
    apps = tmp_path / 'app' / 'tools' / '.apps_data'
    apps.mkdir(parents=True)
    report = verify_deliverables(tmp_path, '')
    assert report['passed'] is False
    assert len(report['blocking_errors']) >= 3
    by_name = {item['name']: item for item in report['checks']}
    assert by_name['deliverable_filesystem']['passed'] is False
    assert by_name['deliverable_output']['passed'] is False
    assert by_name['final_message']['passed'] is False


def test_verify_deliverables_accepts_numeric_zip_when_folder_absent(tmp_path: Path):
    archive_path = tmp_path / 'filesystem.zip'
    with zipfile.ZipFile(archive_path, 'w') as archive:
        archive.writestr('estimate.txt', 'Low bid review figure 2500000 USD.')
    output = tmp_path / 'app' / 'output'
    output.mkdir(parents=True)
    (output / 'bid.txt').write_text('low bid 2400000', encoding='utf-8')
    apps = tmp_path / 'app' / 'tools' / '.apps_data'
    apps.mkdir(parents=True)
    (apps / 'note.txt').write_text('ready', encoding='utf-8')
    report = verify_deliverables(
        tmp_path,
        'Packaged engineer estimate 2500000 USD is ready for the bond conversation.',
    )
    assert report['passed'] is True
    by_name = {item['name']: item for item in report['checks']}
    assert by_name['deliverable_filesystem']['passed'] is True


def _write_basis_tree(root: Path, basis: dict, message: str, *, use_zip: bool = False) -> dict:
    if use_zip:
        with zipfile.ZipFile(root / 'filesystem.zip', 'w') as archive:
            archive.writestr('engineers_estimate.json', json.dumps(basis))
    else:
        fs = root / 'filesystem'
        fs.mkdir(parents=True, exist_ok=True)
        (fs / 'engineers_estimate.json').write_text(json.dumps(basis), encoding='utf-8')
    out = root / 'app' / 'output'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'engineers_estimate.json').write_text(json.dumps(basis), encoding='utf-8')
    apps = root / 'app' / 'tools' / '.apps_data'
    apps.mkdir(parents=True, exist_ok=True)
    (apps / 'session.txt').write_text('bond-review', encoding='utf-8')
    return verify_deliverables(root, message)


def _sample_basis(**overrides) -> dict:
    direct, indirect = 800_000.0, 50_000.0
    overhead, profit, contingency, bond = 0.10, 0.05, 0.08, 18_000.0
    stated = rebuilt_engineers_estimate_usd(direct, indirect, overhead, profit, contingency, bond)
    base = {
        'estimate_class': 5,
        'claimed_low_pct': -20.0,
        'claimed_high_pct': 30.0,
        'direct_cost_usd': direct,
        'indirect_cost_usd': indirect,
        'overhead_frac': overhead,
        'profit_frac': profit,
        'contingency_frac': contingency,
        'bond_premium_usd': bond,
        'stated_total_usd': stated,
        'low_bid_usd': stated * 1.10,
        'single_job_limit_usd': stated,
        'aggregate_capacity_usd': stated * 2.0,
        'work_on_hand_usd': 0.0,
        'escalation': {
            'base_cost_usd': stated,
            'annual_rate': 0.0,
            'years_to_midpoint': 0.0,
            'stated_escalated_usd': escalated_cost_usd(stated, 0.0, 0.0),
        },
        'pay_item': {
            'quantity': 1.0,
            'unit_price_usd': stated,
            'extension_usd': stated,
            'unit': 'LS',
        },
    }
    base.update(overrides)
    return base


def test_nonfinite_and_bool_inputs_rejected_by_formula_helpers():
    inf = float('inf')
    nan = float('nan')
    checks = [
        check_aace_accuracy_claim(True, -20.0, 30.0),  # type: ignore[arg-type]
        check_aace_accuracy_claim(5, -inf, inf),
        check_aace_accuracy_claim(5, nan, 30.0),
        check_low_bid_versus_engineers_estimate(1_000_000.0, 1_500_000.0, overrun_limit_pct=inf),
        check_low_bid_versus_engineers_estimate(inf, inf),
        check_bond_premium_allowance(1_000_000.0, 15_000.0, max_rate=inf),
        check_bond_premium_allowance(nan, 15_000.0),
        check_surety_capacity(1_000_000.0, inf, inf, 0.0),
        check_estimate_buildup(800_000.0, 50_000.0, 0.10, 0.05, 0.08, 18_000.0, nan),
        check_escalation_to_midpoint(500_000.0, 0.035, 1e309, 500_000.0),
        check_pay_item_extension(10.0, inf, inf, 'CY'),
    ]
    for item in checks:
        assert item.passed is False
        assert item.severity == 'fatal'
        assert item.measured is None or math.isfinite(item.measured)
        assert item.expected is None or math.isfinite(item.expected)


def test_verify_deliverables_rejects_stub_and_nonfinite_package(tmp_path: Path):
    (tmp_path / 'filesystem').mkdir(parents=True)
    (tmp_path / 'app' / 'output').mkdir(parents=True)
    (tmp_path / 'app' / 'tools' / '.apps_data').mkdir(parents=True)
    (tmp_path / 'filesystem' / 'note.txt').write_text('stub page 1 cost inf', encoding='utf-8')
    (tmp_path / 'app' / 'output' / 'out.txt').write_text('see sheet 2', encoding='utf-8')
    (tmp_path / 'app' / 'tools' / '.apps_data' / 'session.txt').write_text('bond-review', encoding='utf-8')
    report = verify_deliverables(tmp_path, 'Bond conversation estimate is 1 dollar today.')
    assert report['passed'] is False
    by_name = {item['name']: item for item in report['checks']}
    assert by_name['deliverable_filesystem']['passed'] is False
    assert by_name['deliverable_output']['passed'] is False
    assert by_name['deliverable_spec_coverage']['passed'] is False


def test_verify_deliverables_rejects_nonfinite_json_in_output(tmp_path: Path):
    _write_passing_package(tmp_path)
    (tmp_path / 'app' / 'output' / 'result.json').write_text('{"estimate_usd": Infinity}', encoding='utf-8')
    report = verify_deliverables(
        tmp_path,
        'Engineer estimate reconciles to 1073700 USD and fits surety capacity.',
    )
    assert report['passed'] is False
    by_name = {item['name']: item for item in report['checks']}
    assert by_name['deliverable_output']['passed'] is False


def test_verify_deliverables_rejects_percent_rate_and_class5_tight_band_in_basis(tmp_path: Path):
    basis = _sample_basis()
    stated = basis['stated_total_usd']
    basis['claimed_low_pct'] = -5.0
    basis['claimed_high_pct'] = 5.0
    basis['escalation'] = {
        'base_cost_usd': stated,
        'annual_rate': 3.5,
        'years_to_midpoint': 1.0,
        'stated_escalated_usd': stated * 4.5,
    }
    report = _write_basis_tree(tmp_path, basis, f'Engineer estimate is {stated} USD.')
    assert report['passed'] is False
    names = {item['name']: item['passed'] for item in report['checks']}
    assert names['aace_accuracy_claim'] is False
    assert names['escalation_to_midpoint'] is False


def test_verify_deliverables_rejects_divergent_dual_basis_and_message_mismatch(tmp_path: Path):
    basis = _sample_basis()
    stated = basis['stated_total_usd']
    report_msg = _write_basis_tree(tmp_path, basis, 'Engineer estimate is 999999 USD for the bond.')
    assert report_msg['passed'] is False
    assert any(item['name'] == 'estimate_message_parity' and item['passed'] is False for item in report_msg['checks'])

    other_basis = _sample_basis(low_bid_usd=stated * 1.02)
    (tmp_path / 'app' / 'output' / 'engineers_estimate.json').write_text(json.dumps(other_basis), encoding='utf-8')
    report_div = verify_deliverables(tmp_path, f'Engineer estimate is {stated} USD.')
    assert report_div['passed'] is False
    assert any(item['name'] == 'estimate_basis' and item['passed'] is False for item in report_div['checks'])


def test_verify_deliverables_basis_passes_inner_band_and_edge_bounds(tmp_path: Path):
    basis = _sample_basis()
    stated = basis['stated_total_usd']
    report = _write_basis_tree(tmp_path, basis, 'Engineer estimate is $1,073,700 USD.')
    assert report['passed'] is True
    assert report['blocking_errors'] == []
    assert report['score_estimate'] == 100.0

    # 3.0% bond edge with Class 1 inner band (-3, +3) and CY pay item inside filesystem.zip
    zip_root = tmp_path / 'zip_case'
    zip_root.mkdir()
    bond = stated * 0.030
    direct = stated - bond
    edge_basis = _sample_basis(
        estimate_class=1,
        claimed_low_pct=-3.0,
        claimed_high_pct=3.0,
        direct_cost_usd=direct,
        indirect_cost_usd=0.0,
        overhead_frac=0.0,
        profit_frac=0.0,
        contingency_frac=0.0,
        bond_premium_usd=bond,
        stated_total_usd=rebuilt_engineers_estimate_usd(direct, 0.0, 0.0, 0.0, 0.0, bond),
        pay_item={'quantity': 10.0, 'unit_price_usd': 25.0, 'extension_usd': 250.0, 'unit': 'CY'},
    )
    edge_basis['low_bid_usd'] = edge_basis['stated_total_usd']
    edge_basis['single_job_limit_usd'] = edge_basis['stated_total_usd']
    edge_basis['aggregate_capacity_usd'] = edge_basis['stated_total_usd']
    edge_report = _write_basis_tree(
        zip_root,
        edge_basis,
        f"Engineer estimate is {edge_basis['stated_total_usd']} USD.",
        use_zip=True,
    )
    assert edge_report['passed'] is True
    assert edge_report['blocking_errors'] == []
