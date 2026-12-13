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
import math
from pathlib import Path
import re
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

_NONFINITE_TOKEN_RE = re.compile(
    r'(?<![A-Za-z0-9_])[+-]?(?:inf(?:inity)?|nan)(?![A-Za-z0-9_])',
    re.IGNORECASE,
)
_PLACEHOLDER_TOKEN_RE = re.compile(
    r'\b(?:todo|tbd|placeholder|stub|not\s+calculated)\b',
    re.IGNORECASE,
)
_ESTIMATE_DOMAIN_TOKEN_RE = re.compile(
    r'(?:\$|estimate|bid|bond|cost|usd|dollar|surety|contingenc|escalat|premium|allowance|pay[_\s]?item|subtotal|total|price|capacity|buildup|aace)',
    re.IGNORECASE,
)


def _is_finite_num(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _finite_float(value: object) -> float | None:
    if not _is_finite_num(value):
        return None
    return float(value)


def _reject_nonfinite_json(token: str) -> None:
    raise ValueError(f'non-finite JSON constant {token!r} is not allowed')


def _json_has_nonfinite(value: object) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return not math.isfinite(float(value))
    if isinstance(value, list):
        return any(_json_has_nonfinite(item) for item in value)
    if isinstance(value, dict):
        return any(_json_has_nonfinite(val) for val in value.values())
    return False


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
    if isinstance(estimate_class, bool) or not isinstance(estimate_class, int) or estimate_class not in AACE_INNER_ACCURACY_PCT:
        measured_cls = float(estimate_class) if _is_finite_num(estimate_class) else None
        return CheckResult(
            name, False, 'fatal',
            'Estimate class must be an integer from 1 through 5.',
            measured_cls, None,
        )
    inner_low, inner_high = AACE_INNER_ACCURACY_PCT[estimate_class]
    if not (_is_finite_num(claimed_low_pct) and _is_finite_num(claimed_high_pct)):
        return CheckResult(
            name, False, 'fatal',
            'Accuracy band claims must be finite percent points.',
            None, inner_low,
        )
    claimed_low_pct = float(claimed_low_pct)
    claimed_high_pct = float(claimed_high_pct)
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
    if not all(_is_finite_num(v) for v in (engineers_estimate_usd, low_bid_usd, underrun_limit_pct, overrun_limit_pct)):
        return CheckResult(
            name, False, 'fatal',
            'Engineer estimate, low bid, and bid review limits must be finite numbers.',
            None, None,
        )
    if engineers_estimate_usd <= 0.0 or low_bid_usd <= 0.0:
        return CheckResult(
            name, False, 'fatal',
            'Engineer estimate and low bid must both be positive USD amounts.',
            float(low_bid_usd), float(engineers_estimate_usd),
        )
    if underrun_limit_pct < 0.0 or overrun_limit_pct < 0.0:
        return CheckResult(
            name, False, 'fatal',
            'Bid review limits must be non-negative percent points.',
            float(underrun_limit_pct), BID_BAND_PCT,
        )
    delta_pct = (low_bid_usd - engineers_estimate_usd) / engineers_estimate_usd * 100.0
    if not math.isfinite(delta_pct):
        return CheckResult(
            name, False, 'fatal',
            'Low bid variance must be finite.',
            None, 0.0,
        )
    passed = -underrun_limit_pct - 1e-9 <= delta_pct <= overrun_limit_pct + 1e-9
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
    if not all(_is_finite_num(v) for v in (contract_amount_usd, bond_allowance_usd, min_rate, max_rate)):
        return CheckResult(
            name, False, 'fatal',
            'Contract amount, bond allowance, and rate limits must be finite numbers.',
            None, None,
        )
    if min_rate < 0.0 or max_rate < min_rate:
        return CheckResult(
            name, False, 'fatal',
            'Bond rate band limits must be non-negative with min_rate <= max_rate.',
            None, None,
        )
    if contract_amount_usd <= 0.0 or bond_allowance_usd < 0.0:
        return CheckResult(
            name, False, 'fatal',
            'Contract amount must be positive USD and the bond allowance cannot be negative.',
            float(bond_allowance_usd), float(contract_amount_usd),
        )
    rate = bond_allowance_usd / contract_amount_usd
    if not math.isfinite(rate):
        return CheckResult(
            name, False, 'fatal',
            'Bond allowance rate must be finite.',
            None, float(min_rate),
        )
    passed = min_rate - 1e-12 <= rate <= max_rate + 1e-12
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
    if not all(
        _is_finite_num(v)
        for v in (contract_amount_usd, single_job_limit_usd, aggregate_capacity_usd, work_on_hand_usd)
    ):
        return CheckResult(
            name, False, 'fatal',
            'Contract amount and surety capacity figures must be finite USD amounts.',
            None, None,
        )
    if min(contract_amount_usd, single_job_limit_usd, aggregate_capacity_usd) <= 0.0 or work_on_hand_usd < 0.0:
        return CheckResult(
            name, False, 'fatal',
            'Contract, single-job limit, and aggregate capacity must be positive USD. Work on hand cannot be negative.',
            float(contract_amount_usd), float(single_job_limit_usd),
        )
    unused_usd = aggregate_capacity_usd - work_on_hand_usd
    if not math.isfinite(unused_usd):
        return CheckResult(
            name, False, 'fatal',
            'Unused aggregate capacity must be finite.',
            None, None,
        )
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
    if not all(
        _is_finite_num(v)
        for v in (
            direct_cost_usd, indirect_cost_usd, overhead_frac,
            profit_frac, contingency_frac, bond_premium_usd, stated_total_usd,
        )
    ):
        return CheckResult(
            name, False, 'fatal',
            'Estimate buildup costs, markup fractions, and stated total must be finite numbers.',
            None, None,
        )
    fractions = (overhead_frac, profit_frac, contingency_frac)
    if direct_cost_usd < 0.0 or indirect_cost_usd < 0.0 or bond_premium_usd < 0.0 or stated_total_usd <= 0.0:
        return CheckResult(
            name, False, 'fatal',
            'Costs cannot be negative and the stated engineer estimate must be positive USD.',
            float(stated_total_usd), None,
        )
    if any(frac < 0.0 or frac > 0.50 for frac in fractions):
        return CheckResult(
            name, False, 'major',
            'Overhead, profit, and contingency fractions must each lie between 0 and 0.50.',
            float(overhead_frac + profit_frac), 0.50,
        )
    expected = rebuilt_engineers_estimate_usd(
        direct_cost_usd, indirect_cost_usd, overhead_frac, profit_frac, contingency_frac, bond_premium_usd,
    )
    if not math.isfinite(expected):
        return CheckResult(
            name, False, 'fatal',
            'Rebuilt engineer estimate must be finite.',
            float(stated_total_usd), None,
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
    if not all(_is_finite_num(v) for v in (base_cost_usd, annual_rate, years_to_midpoint, stated_escalated_usd)):
        return CheckResult(
            name, False, 'fatal',
            'Escalation base cost, rate, years, and stated total must be finite numbers.',
            None, None,
        )
    if base_cost_usd <= 0.0 or stated_escalated_usd <= 0.0 or years_to_midpoint < 0.0:
        return CheckResult(
            name, False, 'fatal',
            'Base cost and escalated cost must be positive USD, and years cannot be negative.',
            float(stated_escalated_usd), float(base_cost_usd),
        )
    if annual_rate >= 1.0:
        return CheckResult(
            name, False, 'fatal',
            'Escalation rate %.4f looks like a percent, not a decimal per year. Use 0.035 for 3.5 percent.' % annual_rate,
            float(annual_rate), 0.035,
        )
    if annual_rate < 0.0 or annual_rate > MAX_PLAUSIBLE_ESCALATION:
        return CheckResult(
            name, False, 'major',
            'Annual escalation decimal %.4f is outside 0 to %.2f for this planning check.' % (annual_rate, MAX_PLAUSIBLE_ESCALATION),
            float(annual_rate), MAX_PLAUSIBLE_ESCALATION,
        )
    try:
        expected = escalated_cost_usd(base_cost_usd, annual_rate, years_to_midpoint)
    except OverflowError:
        expected = float('inf')
    if not math.isfinite(expected):
        return CheckResult(
            name, False, 'fatal',
            'Escalated cost must be finite.',
            float(stated_escalated_usd), None,
        )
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
    if not isinstance(unit, str):
        return CheckResult(
            name, False, 'fatal',
            'Pay item unit must be a string label.',
            None, None,
        )
    allowed_units = {'CY', 'LF', 'TN', 'LS', 'SF', 'SY', 'EA', 'HR'}
    if unit not in allowed_units:
        return CheckResult(
            name, False, 'major',
            'Pay item unit %s is not in the supported set.' % unit,
            None, None,
        )
    if not all(_is_finite_num(v) for v in (quantity, unit_price_usd, extension_usd)):
        return CheckResult(
            name, False, 'fatal',
            'Pay item quantity, unit price, and extension must be finite numbers.',
            None, None,
        )
    if quantity < 0.0 or unit_price_usd < 0.0 or extension_usd < 0.0:
        return CheckResult(
            name, False, 'fatal',
            'Quantity, unit price, and extension cannot be negative.',
            float(extension_usd), None,
        )
    if unit == 'LS' and abs(quantity - 1.0) > 1e-9:
        return CheckResult(
            name, False, 'major',
            'A lump-sum pay item must have quantity 1.',
            float(quantity), 1.0,
        )
    expected = quantity * unit_price_usd
    if not math.isfinite(expected):
        return CheckResult(
            name, False, 'fatal',
            'Pay item extension must be finite.',
            float(extension_usd), None,
        )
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


def _text_issue(text: str, is_json: bool = False) -> str | None:
    if '\x00' in text:
        return 'null bytes are not allowed'
    if is_json:
        try:
            parsed = json.loads(text, parse_constant=_reject_nonfinite_json)
        except (json.JSONDecodeError, ValueError):
            return 'invalid or non-finite JSON'
        if _json_has_nonfinite(parsed):
            return 'non-finite JSON number'
    if _NONFINITE_TOKEN_RE.search(text):
        return 'non-finite token (inf/nan) is not allowed'
    if _PLACEHOLDER_TOKEN_RE.search(text):
        return 'placeholder or stub marker is not allowed'
    return None


def _directory_estimate_state(directory: Path) -> tuple[bool, str]:
    if not directory.is_dir():
        return False, 'missing'
    has_estimate = False
    for path in sorted(directory.rglob('*')):
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding='utf-8')
        except (OSError, UnicodeError):
            return False, 'unreadable'
        issue = _text_issue(text, is_json=path.suffix.lower() == '.json')
        if issue is not None:
            return False, issue
        if path.stat().st_size > 0 and _has_digit(text) and _ESTIMATE_DOMAIN_TOKEN_RE.search(text):
            has_estimate = True
    return (True, 'ok') if has_estimate else (False, 'no-substantive-estimate')


def _zip_estimate_state(path: Path) -> tuple[bool, str]:
    if not path.is_file():
        return False, 'missing'
    try:
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:
                return False, 'corrupt'
            names = [info for info in archive.infolist() if not info.is_dir()]
            if not names:
                return False, 'empty'
            has_estimate = False
            for info in names:
                payload = archive.read(info)
                try:
                    text = payload.decode('utf-8')
                except UnicodeError:
                    return False, 'unreadable'
                issue = _text_issue(text, is_json=info.filename.lower().endswith('.json'))
                if issue is not None:
                    return False, issue
                if payload and _has_digit(text) and _ESTIMATE_DOMAIN_TOKEN_RE.search(text):
                    has_estimate = True
            return (True, 'ok') if has_estimate else (False, 'no-substantive-estimate')
    except (zipfile.BadZipFile, OSError):
        return False, 'corrupt'


def _apps_data_state(directory: Path) -> tuple[bool, str]:
    if not directory.is_dir():
        return False, 'missing'
    has_nonempty = False
    for path in sorted(directory.rglob('*')):
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding='utf-8')
        except (OSError, UnicodeError):
            return False, 'unreadable'
        issue = _text_issue(text, is_json=path.suffix.lower() == '.json')
        if issue is not None:
            return False, issue
        if path.stat().st_size > 0:
            has_nonempty = True
    return (True, 'ok') if has_nonempty else (False, 'empty')


def _basis_checks(data: dict) -> list[CheckResult]:
    '''Run the published pre-bond invariants on one finite JSON basis.'''
    need = (
        'estimate_class', 'claimed_low_pct', 'claimed_high_pct',
        'direct_cost_usd', 'indirect_cost_usd', 'overhead_frac', 'profit_frac',
        'contingency_frac', 'bond_premium_usd', 'stated_total_usd', 'low_bid_usd',
        'single_job_limit_usd', 'aggregate_capacity_usd', 'work_on_hand_usd',
    )
    if any(_finite_float(data.get(key)) is None for key in need if key != 'estimate_class'):
        return [CheckResult(
            'estimate_basis_finite', False, 'fatal',
            'Estimate basis money fields must be finite numbers.',
            None, None,
        )]
    estimate_class = data.get('estimate_class')
    if isinstance(estimate_class, bool) or not isinstance(estimate_class, int):
        return [CheckResult(
            'estimate_basis_finite', False, 'fatal',
            'estimate_class must be an integer from 1 through 5.',
            None, None,
        )]
    escalation = data.get('escalation') if isinstance(data.get('escalation'), dict) else {}
    pay = data.get('pay_item') if isinstance(data.get('pay_item'), dict) else {}
    esc_keys = ('base_cost_usd', 'annual_rate', 'years_to_midpoint', 'stated_escalated_usd')
    pay_keys = ('quantity', 'unit_price_usd', 'extension_usd')
    if any(_finite_float(escalation.get(key)) is None for key in esc_keys):
        return [CheckResult(
            'estimate_basis_finite', False, 'fatal',
            'Escalation basis must be finite numbers. annual_rate is a decimal per year.',
            None, None,
        )]
    if any(_finite_float(pay.get(key)) is None for key in pay_keys) or not isinstance(pay.get('unit'), str):
        return [CheckResult(
            'estimate_basis_finite', False, 'fatal',
            'Pay item quantity, unit price, extension, and unit label are required.',
            None, None,
        )]
    stated = float(data['stated_total_usd'])
    return [
        CheckResult('estimate_basis_finite', True, 'info', 'Estimate basis values are finite.', stated, stated),
        check_aace_accuracy_claim(estimate_class, float(data['claimed_low_pct']), float(data['claimed_high_pct'])),
        check_estimate_buildup(
            float(data['direct_cost_usd']), float(data['indirect_cost_usd']),
            float(data['overhead_frac']), float(data['profit_frac']),
            float(data['contingency_frac']), float(data['bond_premium_usd']), stated,
        ),
        check_low_bid_versus_engineers_estimate(stated, float(data['low_bid_usd'])),
        check_bond_premium_allowance(stated, float(data['bond_premium_usd'])),
        check_surety_capacity(
            stated, float(data['single_job_limit_usd']),
            float(data['aggregate_capacity_usd']), float(data['work_on_hand_usd']),
        ),
        check_escalation_to_midpoint(
            float(escalation['base_cost_usd']), float(escalation['annual_rate']),
            float(escalation['years_to_midpoint']), float(escalation['stated_escalated_usd']),
        ),
        check_pay_item_extension(
            float(pay['quantity']), float(pay['unit_price_usd']),
            float(pay['extension_usd']), str(pay['unit']),
        ),
    ]


def _load_estimate_basis(root: Path) -> tuple[dict | None, str]:
    raw_sources: list[tuple[str, str]] = []
    fs_basis = root / 'filesystem' / 'engineers_estimate.json'
    if fs_basis.is_file():
        try:
            raw_sources.append(('filesystem', fs_basis.read_text(encoding='utf-8')))
        except (OSError, UnicodeError):
            return None, 'engineers_estimate.json in filesystem/ is not readable UTF-8.'
    elif (root / 'filesystem.zip').is_file():
        try:
            with zipfile.ZipFile(root / 'filesystem.zip') as archive:
                member = next(
                    (
                        info for info in archive.infolist()
                        if not info.is_dir() and Path(info.filename).name == 'engineers_estimate.json'
                    ),
                    None,
                )
                if member is not None:
                    raw_sources.append(('filesystem.zip', archive.read(member).decode('utf-8')))
        except (zipfile.BadZipFile, OSError, UnicodeError):
            return None, 'engineers_estimate.json in filesystem.zip is not readable UTF-8.'

    out_basis = root / 'app' / 'output' / 'engineers_estimate.json'
    if out_basis.is_file():
        try:
            raw_sources.append(('app/output', out_basis.read_text(encoding='utf-8')))
        except (OSError, UnicodeError):
            return None, 'engineers_estimate.json in app/output/ is not readable UTF-8.'

    if not raw_sources:
        return None, ''

    parsed: list[tuple[str, dict]] = []
    for label, text in raw_sources:
        try:
            payload = json.loads(text, parse_constant=_reject_nonfinite_json)
        except (json.JSONDecodeError, ValueError):
            return None, 'engineers_estimate.json (%s) is not valid finite JSON.' % label
        if not isinstance(payload, dict) or _json_has_nonfinite(payload):
            return None, 'engineers_estimate.json (%s) must be a finite JSON object.' % label
        parsed.append((label, payload))

    first = parsed[0][1]
    if any(payload != first for _, payload in parsed[1:]):
        return None, 'filesystem and app/output engineers_estimate.json disagree.'
    return first, ''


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

    if filesystem_dir.is_dir():
        fs_ok, fs_state = _directory_estimate_state(filesystem_dir)
        record(CheckResult(
            'deliverable_filesystem', fs_ok, 'fatal' if not fs_ok else 'info',
            'filesystem/ contains a finite numeric estimate narrative.'
            if fs_ok
            else 'filesystem/ deliverable rejected (%s); provide finite numeric estimate text without stubs.' % fs_state,
            1.0 if fs_ok else 0.0, 1.0,
        ), True)
    else:
        fs_ok, zip_state = _zip_estimate_state(archive_path)
        record(CheckResult(
            'deliverable_filesystem', fs_ok, 'fatal' if not fs_ok else 'info',
            'filesystem.zip state is %s. A finite numeric estimate narrative must be in filesystem/ or a readable ZIP.' % zip_state,
            1.0 if fs_ok else 0.0, 1.0,
        ), True)

    output_ok, output_state = _directory_estimate_state(output_dir)
    record(CheckResult(
        'deliverable_output', output_ok, 'fatal' if not output_ok else 'info',
        'app/output/ contains a finite numeric estimate, bid, or cost figure.'
        if output_ok
        else 'app/output/ deliverable rejected (%s); provide a finite numeric estimate or bid figure.' % output_state,
        1.0 if output_ok else 0.0, 1.0,
    ), True)

    apps_ok, apps_state = _apps_data_state(apps_dir)
    record(CheckResult(
        'deliverable_apps_data', apps_ok, 'fatal' if not apps_ok else 'info',
        'app/tools/.apps_data/ holds a valid non-empty file.'
        if apps_ok
        else 'app/tools/.apps_data/ must exist and hold a valid non-empty file (%s).' % apps_state,
        1.0 if apps_ok else 0.0, 1.0,
    ), True)

    message = final_message.strip()
    msg_issue = _text_issue(message) if message else None
    message_ok = len(message) >= 20 and _has_digit(message) and msg_issue is None
    record(CheckResult(
        'final_message', message_ok, 'major' if not message_ok else 'info',
        'Final message must be at least 20 characters and cite a finite numeric estimate or bid figure without placeholders.',
        float(len(message)), 20.0,
    ), True)

    basis, basis_error = _load_estimate_basis(root)
    if basis_error:
        record(CheckResult(
            'estimate_basis', False, 'fatal', basis_error, 0.0, 1.0,
        ), True)
    elif basis is not None:
        record(CheckResult(
            'estimate_basis', True, 'info',
            'Found a finite engineer-estimate basis and checked AACE, buildup, bid band, bond, surety, escalation, and pay-item extension.',
            1.0, 1.0,
        ), True)
        for result in _basis_checks(basis):
            record(result, True)
        stated_val = _finite_float(basis.get('stated_total_usd'))
        if stated_val is not None:
            token = format(stated_val, '.2f').rstrip('0').rstrip('.')
            token_2dp = format(stated_val, '.2f')
            msg_norm = message.replace(',', '')
            parity = (
                token in msg_norm
                or token_2dp in msg_norm
                or (abs(stated_val - round(stated_val)) < 1e-6 and str(int(round(stated_val))) in msg_norm)
            )
            record(CheckResult(
                'estimate_message_parity', parity, 'fatal' if not parity else 'info',
                'Final message must cite the stated engineer estimate from engineers_estimate.json.',
                1.0 if parity else 0.0, 1.0,
            ), True)

    required = list(TASK_SPEC['deliverables'])
    passed_count = sum(1 for ok in (fs_ok, output_ok, apps_ok) if ok)
    spec_ok = passed_count == 3
    record(CheckResult(
        'deliverable_spec_coverage', spec_ok, 'info' if spec_ok else 'major',
        'Checked relative forms of %s.' % ', '.join(required),
        float(passed_count), float(len(required)),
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
