# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

'''Engineer's estimate verification before a bid-bond or performance-bond conversation.

Units are explicit:
- Money is US customary United States dollars (USD).
- Accuracy bands are percent points (a low of -20 means minus 20 percent, not -0.20).
- Escalation rate is a decimal fraction per year (0.035 means 3.5 percent per year).
- Time is years to the midpoint of construction.
- Pay-item quantity carries its own unit label (CY, LF, TN, or LS) and unit price is USD per that unit.

Planning bond-premium band of 0.5 percent to 3.0 percent of contract price is an
allowance check for estimate completeness. It is not a copyrighted surety rate table.
'''

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import zipfile


TASK_SPEC = {
    'id': 'engineers-estimate-check',
    'title': 'Engineer\'s estimate checked before a bond conversation',
    'domain': 'Civil engineering',
    'grading': 'rubric',
    'deliverables': ['/filesystem/', '/app/output/', '/app/tools/.apps_data/'],
    'governing_standards': [
        'AACE International Recommended Practice 18R-97, Cost Estimate Classification System',
        'AACE International Recommended Practice 56R-08, Cost Estimate Classification System as Applied for Building and General Construction',
        'GAO-20-195G, Cost Estimating and Assessment Guide',
        'Miller Act, 40 U.S.C. sections 3131-3134, performance and payment bonds',
        'FAR 28.102 and FAR 52.228-15, performance and payment bond requirements',
        'AIA Document A310, Bid Bond, and AIA Document A312, Performance Bond and Payment Bond',
        'FHWA Guidelines on Preparing Engineer\'s Estimate, Bid Reviews and Evaluation',
        'CSI MasterFormat estimate organization for unit-price bid items',
    ],
    'fatal_traps': [
        'Quoting Class 5 conceptual accuracy as if it were a Class 1 bid estimate when sitting down with a surety',
        'Stating accuracy as a decimal fraction (0.20) or with the low side signed positive instead of percent points such as -20 and +30',
        'Opening a bond conversation while the low bid is more than 10 percent under or over the engineer\'s estimate',
        'Dropping the performance and payment bond premium, or carrying a premium outside a 0.5 to 3.0 percent planning band of contract price',
        'Letting the contract amount exceed the surety single-job limit or the unused aggregate capacity after work on hand',
        'Escalating with a percent entered as 3.5 instead of the decimal rate 0.035 per year',
        'Publishing a bottom-line engineer\'s estimate that does not rebuild from direct, indirect, overhead, profit, contingency, and bond',
        'Extending a unit-price pay item off by a thousands-scale factor, or dividing by a zero or negative engineer\'s estimate',
    ],
}


# Tightest accuracy a class may claim, in percent points (AACE 18R-97 inner range).
# Low is negative. Claiming a tighter band overstates estimate maturity to a surety.
AACE_INNER_ACCURACY_PCT = {
    5: (-20.0, 30.0),
    4: (-15.0, 20.0),
    3: (-10.0, 10.0),
    2: (-5.0, 5.0),
    1: (-3.0, 3.0),
}

BOND_RATE_MIN = 0.005
BOND_RATE_MAX = 0.030
BID_BAND_PCT = 10.0
MAX_PLAUSIBLE_ESCALATION = 0.15


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    severity: str
    message: str
    measured: float | None
    expected: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def check_aace_accuracy_claim(
    estimate_class: int,
    claimed_low_pct: float,
    claimed_high_pct: float,
) -> CheckResult:
    '''Reject an accuracy claim tighter than the AACE inner band for that class.

    claimed_low_pct and claimed_high_pct are percent points. Class 3 may claim
    -10 percent and +10 percent or a wider band, and may not claim a tighter band.
    '''
    name = 'aace_accuracy_claim'
    if estimate_class not in AACE_INNER_ACCURACY_PCT:
        return CheckResult(
            name, False, 'fatal',
            'Estimate class must be an integer from 1 through 5.',
            float(estimate_class), None,
        )
    inner_low, inner_high = AACE_INNER_ACCURACY_PCT[estimate_class]
    if abs(claimed_low_pct) <= 1.0 and abs(claimed_high_pct) <= 1.0:
        return CheckResult(
            name, False, 'fatal',
            'Accuracy was supplied as a decimal fraction. Use percent points, for example -20 and +30.',
            claimed_low_pct, inner_low,
        )
    if claimed_low_pct > 0.0 or claimed_high_pct < 0.0:
        return CheckResult(
            name, False, 'fatal',
            'Low accuracy must be negative percent and high accuracy must be positive percent.',
            claimed_low_pct, inner_low,
        )
    passed = claimed_low_pct <= inner_low and claimed_high_pct >= inner_high
    if passed:
        message = (
            'Class %d claim of %.1f / +%.1f percent is no tighter than the AACE inner band %.1f / +%.1f.'
            % (estimate_class, claimed_low_pct, claimed_high_pct, inner_low, inner_high)
        )
    else:
        message = (
            'Class %d claim of %.1f / +%.1f percent is tighter than the AACE inner band %.1f / +%.1f and overstates maturity.'
            % (estimate_class, claimed_low_pct, claimed_high_pct, inner_low, inner_high)
        )
    return CheckResult(name, passed, 'fatal' if not passed else 'info', message, claimed_low_pct, inner_low)


def check_low_bid_versus_engineers_estimate(
    engineers_estimate_usd: float,
    low_bid_usd: float,
    underrun_limit_pct: float = BID_BAND_PCT,
    overrun_limit_pct: float = BID_BAND_PCT,
) -> CheckResult:
    '''Percent difference of the low bid versus the engineer estimate, in USD.

    delta_pct = (low_bid - estimate) / estimate * 100.
    A bond conversation proceeds when -underrun_limit_pct <= delta_pct <= overrun_limit_pct.
    '''
    name = 'low_bid_versus_engineers_estimate'
    if engineers_estimate_usd <= 0.0 or low_bid_usd <= 0.0:
        return CheckResult(
            name, False, 'fatal',
            'Engineer estimate and low bid must both be positive USD amounts.',
            low_bid_usd, engineers_estimate_usd,
        )
    if underrun_limit_pct < 0.0 or overrun_limit_pct < 0.0:
        return CheckResult(
            name, False, 'fatal',
            'Bid review limits must be non-negative percent points.',
            underrun_limit_pct, BID_BAND_PCT,
        )
    delta_pct = (low_bid_usd - engineers_estimate_usd) / engineers_estimate_usd * 100.0
    passed = -underrun_limit_pct <= delta_pct <= overrun_limit_pct
    if passed:
        message = 'Low bid differs from the engineer estimate by %.2f percent, inside the review band.' % delta_pct
        severity = 'info'
    else:
        message = (
            'Low bid differs from the engineer estimate by %.2f percent, outside -%.1f to +%.1f. Resolve before bonding.'
            % (delta_pct, underrun_limit_pct, overrun_limit_pct)
        )
        severity = 'major'
    return CheckResult(name, passed, severity, message, delta_pct, 0.0)


def check_bond_premium_allowance(
    contract_amount_usd: float,
    bond_allowance_usd: float,
    min_rate: float = BOND_RATE_MIN,
    max_rate: float = BOND_RATE_MAX,
) -> CheckResult:
    '''Performance and payment bond allowance as a fraction of contract price.

    rate = bond_allowance_usd / contract_amount_usd.
    Planning band is 0.005 to 0.030 (0.5 percent to 3.0 percent) unless overridden.
    '''
    name = 'bond_premium_allowance'
    if contract_amount_usd <= 0.0 or bond_allowance_usd < 0.0:
        return CheckResult(
            name, False, 'fatal',
            'Contract amount must be positive USD and the bond allowance cannot be negative.',
            bond_allowance_usd, contract_amount_usd,
        )
    rate = bond_allowance_usd / contract_amount_usd
    passed = min_rate <= rate <= max_rate
    if passed:
        message = 'Bond allowance is %.2f percent of contract price, inside the planning band.' % (rate * 100.0)
        severity = 'info'
    else:
        message = (
            'Bond allowance is %.2f percent of contract price, outside %.2f to %.2f percent.'
            % (rate * 100.0, min_rate * 100.0, max_rate * 100.0)
        )
        severity = 'major'
    return CheckResult(name, passed, severity, message, rate, min_rate)


def check_surety_capacity(
    contract_amount_usd: float,
    single_job_limit_usd: float,
    aggregate_capacity_usd: float,
    work_on_hand_usd: float,
) -> CheckResult:
    '''Contract must fit the single-job limit and unused aggregate capacity.

    unused_usd = aggregate_capacity_usd - work_on_hand_usd.
    All four inputs are USD.
    '''
    name = 'surety_capacity'
    if min(contract_amount_usd, single_job_limit_usd, aggregate_capacity_usd) <= 0.0 or work_on_hand_usd < 0.0:
        return CheckResult(
            name, False, 'fatal',
            'Contract, single-job limit, and aggregate capacity must be positive USD. Work on hand cannot be negative.',
            contract_amount_usd, single_job_limit_usd,
        )
    unused_usd = aggregate_capacity_usd - work_on_hand_usd
    if unused_usd < 0.0:
        return CheckResult(
            name, False, 'fatal',
            'Bonded work on hand already exceeds aggregate capacity by %.2f USD.' % abs(unused_usd),
            unused_usd, 0.0,
        )
    within_single = contract_amount_usd <= single_job_limit_usd
    within_unused = contract_amount_usd <= unused_usd
    passed = within_single and within_unused
    if passed:
        message = 'Contract fits the single-job limit and unused aggregate capacity of %.2f USD.' % unused_usd
        severity = 'info'
    elif not within_single:
        message = 'Contract exceeds the surety single-job limit of %.2f USD.' % single_job_limit_usd
        severity = 'fatal'
    else:
        message = 'Contract exceeds unused aggregate capacity of %.2f USD.' % unused_usd
        severity = 'fatal'
    return CheckResult(name, passed, severity, message, contract_amount_usd, min(single_job_limit_usd, unused_usd))


def rebuilt_engineers_estimate_usd(
    direct_cost_usd: float,
    indirect_cost_usd: float,
    overhead_frac: float,
    profit_frac: float,
    contingency_frac: float,
    bond_premium_usd: float,
) -> float:
    '''USD total = ((direct + indirect) * (1 + overhead + profit)) * (1 + contingency) + bond.

    Overhead, profit, and contingency are decimal fractions of the subtotal they mark up.
    '''
    subtotal = direct_cost_usd + indirect_cost_usd
    with_markup = subtotal * (1.0 + overhead_frac + profit_frac)
    with_contingency = with_markup * (1.0 + contingency_frac)
    return with_contingency + bond_premium_usd


def check_estimate_buildup(
    direct_cost_usd: float,
    indirect_cost_usd: float,
    overhead_frac: float,
    profit_frac: float,
    contingency_frac: float,
    bond_premium_usd: float,
    stated_total_usd: float,
) -> CheckResult:
    '''Rebuild the engineer estimate and compare it with the stated total in USD.'''
    name = 'estimate_buildup'
    fractions = (overhead_frac, profit_frac, contingency_frac)
    if direct_cost_usd < 0.0 or indirect_cost_usd < 0.0 or bond_premium_usd < 0.0 or stated_total_usd <= 0.0:
        return CheckResult(
            name, False, 'fatal',
            'Costs cannot be negative and the stated engineer estimate must be positive USD.',
            stated_total_usd, None,
        )
    if any(frac < 0.0 or frac > 0.50 for frac in fractions):
        return CheckResult(
            name, False, 'major',
            'Overhead, profit, and contingency fractions must each lie between 0 and 0.50.',
            overhead_frac + profit_frac, 0.50,
        )
    expected = rebuilt_engineers_estimate_usd(
        direct_cost_usd, indirect_cost_usd, overhead_frac, profit_frac, contingency_frac, bond_premium_usd,
    )
    tolerance = max(1.0, abs(expected) * 0.001)
    delta = stated_total_usd - expected
    passed = abs(delta) <= tolerance
    if passed:
        message = 'Stated total matches the rebuilt engineer estimate within %.2f USD.' % tolerance
        severity = 'info'
    else:
        message = 'Stated total differs from the rebuilt estimate by %.2f USD, beyond the 0.1 percent tolerance.' % delta
        severity = 'major'
    return CheckResult(name, passed, severity, message, stated_total_usd, expected)


def escalated_cost_usd(base_cost_usd: float, annual_rate: float, years: float) -> float:
    '''Compound escalation in USD: base_cost_usd * (1 + annual_rate) ** years.'''
    return base_cost_usd * (1.0 + annual_rate) ** years


def check_escalation_to_midpoint(
    base_cost_usd: float,
    annual_rate: float,
    years_to_midpoint: float,
    stated_escalated_usd: float,
) -> CheckResult:
    '''Check compound escalation to the midpoint of construction.

    annual_rate is a decimal per year. A value of 3.5 is treated as a percent-entry trap.
    '''
    name = 'escalation_to_midpoint'
    if base_cost_usd <= 0.0 or stated_escalated_usd <= 0.0 or years_to_midpoint < 0.0:
        return CheckResult(
            name, False, 'fatal',
            'Base cost and escalated cost must be positive USD, and years cannot be negative.',
            stated_escalated_usd, base_cost_usd,
        )
    if annual_rate >= 1.0:
        return CheckResult(
            name, False, 'fatal',
            'Escalation rate %.4f looks like a percent, not a decimal per year. Use 0.035 for 3.5 percent.' % annual_rate,
            annual_rate, 0.035,
        )
    if annual_rate < 0.0 or annual_rate > MAX_PLAUSIBLE_ESCALATION:
        return CheckResult(
            name, False, 'major',
            'Annual escalation decimal %.4f is outside 0 to %.2f for this planning check.' % (annual_rate, MAX_PLAUSIBLE_ESCALATION),
            annual_rate, MAX_PLAUSIBLE_ESCALATION,
        )
    expected = escalated_cost_usd(base_cost_usd, annual_rate, years_to_midpoint)
    tolerance = max(1.0, abs(expected) * 0.001)
    passed = abs(stated_escalated_usd - expected) <= tolerance
    if passed:
        message = 'Escalated cost matches compound growth at %.2f percent per year over %.2f years.' % (annual_rate * 100.0, years_to_midpoint)
        severity = 'info'
    else:
        message = 'Stated escalated cost does not match base * (1 + rate) ** years within 0.1 percent.'
        severity = 'major'
    return CheckResult(name, passed, severity, message, stated_escalated_usd, expected)


def check_pay_item_extension(
    quantity: float,
    unit_price_usd: float,
    extension_usd: float,
    unit: str,
) -> CheckResult:
    '''Extension USD = quantity * unit price, for a single bid pay item.

    unit is a label such as CY, LF, TN, or LS. Tolerance is the greater of 1 USD and 0.1 percent.
    '''
    name = 'pay_item_extension'
    allowed_units = {'CY', 'LF', 'TN', 'LS', 'SF', 'SY', 'EA', 'HR'}
    if unit not in allowed_units:
        return CheckResult(
            name, False, 'major',
            'Pay item unit %s is not in the supported set.' % unit,
            None, None,
        )
    if quantity < 0.0 or unit_price_usd < 0.0 or extension_usd < 0.0:
        return CheckResult(
            name, False, 'fatal',
            'Quantity, unit price, and extension cannot be negative.',
            extension_usd, None,
        )
    if unit == 'LS' and abs(quantity - 1.0) > 1e-9:
        return CheckResult(
            name, False, 'major',
            'A lump-sum pay item must have quantity 1.',
            quantity, 1.0,
        )
    expected = quantity * unit_price_usd
    tolerance = max(1.0, abs(expected) * 0.001)
    passed = abs(extension_usd - expected) <= tolerance
    if passed:
        message = 'Pay item extension matches quantity times %.2f USD per %s.' % (unit_price_usd, unit)
        severity = 'info'
    else:
        message = (
            'Pay item extension %.2f USD does not equal %.4f %s times %.2f USD (expected %.2f).'
            % (extension_usd, quantity, unit, unit_price_usd, expected)
        )
        severity = 'major'
    return CheckResult(name, passed, severity, message, extension_usd, expected)


def _has_digit(text: str) -> bool:
    return any(ch.isdigit() for ch in text)


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding='utf-8', errors='replace')
    except OSError:
        return ''


def _directory_has_numeric_file(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    for path in directory.rglob('*'):
        if path.is_file() and path.stat().st_size > 0 and _has_digit(_read_text(path)):
            return True
    return False


def _zip_has_numeric_member(path: Path) -> tuple[bool, str]:
    if not path.is_file():
        return False, 'missing'
    try:
        with zipfile.ZipFile(path) as archive:
            names = [info for info in archive.infolist() if not info.is_dir()]
            if not names:
                return False, 'empty'
            for info in names:
                payload = archive.read(info)
                if payload and _has_digit(payload.decode('utf-8', errors='replace')):
                    return True, 'ok'
            return False, 'no-number'
    except zipfile.BadZipFile:
        return False, 'corrupt'


def verify_deliverables(root_dir: str | Path, final_message: str = '') -> dict:
    '''Verify estimate deliverable folders, optional ZIP packaging, and the final message.'''
    root = Path(root_dir)
    checks: list[dict] = []
    blocking_errors: list[str] = []

    def record(result: CheckResult, blocking: bool) -> None:
        checks.append(result.to_dict())
        if blocking and not result.passed:
            blocking_errors.append(result.message)

    filesystem_dir = root / 'filesystem'
    output_dir = root / 'app' / 'output'
    apps_dir = root / 'app' / 'tools' / '.apps_data'
    archive_path = root / 'filesystem.zip'

    if filesystem_dir.is_dir() and _directory_has_numeric_file(filesystem_dir):
        record(CheckResult(
            'deliverable_filesystem', True, 'info',
            'filesystem/ contains a non-empty file with a numeric estimate value.',
            1.0, 1.0,
        ), True)
    else:
        ok_zip, zip_state = _zip_has_numeric_member(archive_path)
        record(CheckResult(
            'deliverable_filesystem', ok_zip, 'fatal' if not ok_zip else 'info',
            'filesystem.zip state is %s. A numeric estimate narrative must be in filesystem/ or a readable ZIP.' % zip_state,
            1.0 if ok_zip else 0.0, 1.0,
        ), True)

    output_ok = _directory_has_numeric_file(output_dir)
    record(CheckResult(
        'deliverable_output', output_ok, 'fatal' if not output_ok else 'info',
        'app/output/ must contain a non-empty file that includes a number.',
        1.0 if output_ok else 0.0, 1.0,
    ), True)

    apps_ok = apps_dir.is_dir() and any(path.is_file() and path.stat().st_size > 0 for path in apps_dir.rglob('*'))
    record(CheckResult(
        'deliverable_apps_data', apps_ok, 'fatal' if not apps_ok else 'info',
        'app/tools/.apps_data/ must exist and hold a non-empty file.',
        1.0 if apps_ok else 0.0, 1.0,
    ), True)

    message = final_message.strip()
    message_ok = len(message) >= 20 and _has_digit(message)
    record(CheckResult(
        'final_message', message_ok, 'major' if not message_ok else 'info',
        'Final message must be at least 20 characters and must cite a numeric estimate or bid figure.',
        float(len(message)), 20.0,
    ), True)

    required = list(TASK_SPEC['deliverables'])
    record(CheckResult(
        'deliverable_spec_coverage', True, 'info',
        'Checked relative forms of %s.' % ', '.join(required),
        float(len(required)), 3.0,
    ), False)

    score = 100.0 * sum(1 for item in checks if item['passed']) / len(checks)
    return {
        'passed': len(blocking_errors) == 0,
        'score_estimate': round(score, 2),
        'checks': checks,
        'blocking_errors': blocking_errors,
    }


def run_prebond_review(
    estimate_class: int,
    claimed_low_pct: float,
    claimed_high_pct: float,
    engineers_estimate_usd: float,
    low_bid_usd: float,
    bond_allowance_usd: float,
    single_job_limit_usd: float,
    aggregate_capacity_usd: float,
    work_on_hand_usd: float,
) -> dict:
    '''Run the estimate, bid-spread, premium, and capacity checks used before a bond meeting.'''
    results = [
        check_aace_accuracy_claim(estimate_class, claimed_low_pct, claimed_high_pct),
        check_low_bid_versus_engineers_estimate(engineers_estimate_usd, low_bid_usd),
        check_bond_premium_allowance(engineers_estimate_usd, bond_allowance_usd),
        check_surety_capacity(
            engineers_estimate_usd, single_job_limit_usd, aggregate_capacity_usd, work_on_hand_usd,
        ),
    ]
    payload = {
        'task_id': TASK_SPEC['id'],
        'passed': all(item.passed for item in results),
        'checks': [item.to_dict() for item in results],
    }
    return json.loads(json.dumps(payload))
