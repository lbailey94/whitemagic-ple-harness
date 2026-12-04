'''Deterministic tests for the engineer-estimate pre-bond verifier.'''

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
