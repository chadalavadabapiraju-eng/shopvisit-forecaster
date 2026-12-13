"""Contract-aware replacement-engine planning on explicitly fictional eligibility data.

Dates use half-open occupancy intervals [start, end). Proposals are planning records,
not lease authorizations, technical releases or a guarantee against unplanned removals.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from datetime import date, timedelta
import hashlib
import json
import os
from pathlib import Path
import tempfile

import pandas as pd
from .history import CUSTOMERS, customer_of


@dataclass(frozen=True)
class Asset:
    esn: str
    owner: str
    ownership_verified: bool
    compatible_specs: str  # semicolon-separated, explicitly approved demo configurations
    serviceable: bool
    available_from: date


@dataclass(frozen=True)
class Agreement:
    agreement_id: str
    esn: str
    owner: str
    pooling: str  # allowed, prohibited, unverified
    permitted_customers: str  # explicit semicolon-separated allowlist
    valid_from: date
    valid_to: date  # inclusive


@dataclass(frozen=True)
class Contract:
    contract_id: str
    supported_esn: str
    customer: str
    required_spec: str
    obligation: str  # eligible or specific
    required_pool_esn: str
    valid_from: date
    valid_to: date


@dataclass(frozen=True)
class Lease:
    lease_id: str
    esn: str
    customer: str
    start: date
    return_date: date
    status: str  # confirmed or cancelled; return is scheduled, not an actual technical release


@dataclass(frozen=True)
class Reservation:
    reservation_id: str
    request_id: str
    esn: str
    customer: str
    start: date
    end: date
    status: str  # confirmed or cancelled
    scenario_id: str


TABLES = {"assets": Asset, "agreements": Agreement, "contracts": Contract,
          "leases": Lease, "reservations": Reservation}
DATE_FIELDS = {"available_from", "valid_from", "valid_to", "start", "end", "return_date"}


def tokens(text):
    return {value.strip() for value in text.split(";") if value.strip()}


def inputs_identity(payload, baseline_id, generation):
    return hashlib.sha256(f"{baseline_id}:{generation}:{payload}".encode()).hexdigest()[:16]


def parse_config(payload: dict) -> dict[str, list]:
    """Strict structure and types; missing permission never becomes implicit consent."""
    if not isinstance(payload, dict) or set(payload) != {"version", *TABLES} or type(payload["version"]) is not int or payload["version"] != 1:
        raise ValueError("Support configuration must have version 1 and exactly the five record tables")
    result = {}
    try:
        for table, cls in TABLES.items():
            rows = payload[table]
            if not isinstance(rows, list):
                raise ValueError(f"{table} must be a list")
            result[table] = []
            names = {f.name for f in fields(cls)}
            for row in rows:
                if not isinstance(row, dict) or set(row) != names:
                    raise ValueError(f"{table}: missing or unexpected columns")
                values = {}
                for key, value in row.items():
                    if key in DATE_FIELDS:
                        values[key] = date.fromisoformat(str(value))
                    elif key in {"ownership_verified", "serviceable"}:
                        if type(value) is not bool:
                            raise ValueError(f"{table}.{key} must be true or false")
                        values[key] = value
                    else:
                        if not isinstance(value, str) or (not value.strip() and key != "required_pool_esn" and key != "permitted_customers"):
                            raise ValueError(f"{table}.{key} must be text")
                        values[key] = value.strip()
                record = cls(**values)
                if hasattr(record, "valid_to") and record.valid_to < record.valid_from:
                    raise ValueError(f"{table}: agreement end precedes start")
                if table in {"leases", "reservations"}:
                    end = record.return_date if table == "leases" else record.end
                    if end <= record.start or record.status not in {"confirmed", "cancelled"}:
                        raise ValueError(f"{table}: require end after start and confirmed/cancelled status")
                if table == "agreements" and record.pooling not in {"allowed", "prohibited", "unverified"}:
                    raise ValueError("pooling must be allowed, prohibited or unverified")
                if table == "contracts" and (record.obligation not in {"eligible", "specific"} or
                                              (record.obligation == "specific" and not record.required_pool_esn)):
                    raise ValueError("Contract requires eligible or specific obligation; specific needs an ESN")
                result[table].append(record)
            primary = {"assets": "esn", "agreements": "esn", "contracts": "supported_esn",
                       "leases": "lease_id", "reservations": "reservation_id"}[table]
            if len({getattr(r, primary) for r in result[table]}) != len(rows):
                raise ValueError(f"{table}: duplicate {primary}")
        assets = {a.esn for a in result["assets"]}
        for table in ("agreements", "leases", "reservations"):
            if any(r.esn not in assets for r in result[table]):
                raise ValueError(f"{table}: unknown pool engine")
        for c in result["contracts"]:
            if c.obligation == "specific" and c.required_pool_esn not in assets:
                raise ValueError("Specific-engine contract refers to an unknown pool engine")
        active = [r.request_id for r in result["reservations"] if r.status == "confirmed"]
        if len(set(active)) != len(active):
            raise ValueError("A request cannot have two confirmed reservations")
    except (TypeError, KeyError, OverflowError) as exc:
        raise ValueError(f"Invalid support records: {exc}") from exc
    return result


def config_payload(records):
    return {"version": 1, **{name: [asdict(r) for r in records[name]] for name in TABLES}}


def encode_config(records):
    return json.dumps(config_payload(records), default=str, sort_keys=True, indent=2)


def load_config(path):
    raw = Path(path).read_bytes()
    return parse_config(json.loads(raw)), hashlib.sha256(raw).hexdigest()


def save_config(path, records, expected_revision):
    """Atomic local save with optimistic locking; a stale browser cannot overwrite another save."""
    path = Path(path)
    raw = encode_config(parse_config(json.loads(encode_config(records)))).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive lock also serializes check-and-replace across local writers.
    lock = path.with_suffix(path.suffix + ".lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise ValueError("Support records are being saved. Reload and retry.") from exc
    temp = None
    try:
        os.close(fd)
        current = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
        if current != expected_revision:
            raise ValueError("Support records changed on disk. Reload before saving.")
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            temp = Path(f.name)
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
        return hashlib.sha256(raw).hexdigest()
    finally:
        if temp and temp.exists():
            temp.unlink()
        lock.unlink()


def overlaps(start, end, other_start, other_end):
    return start < other_end and other_start < end


def permission_reason(asset, agreement, customer, start, end):
    if not asset.ownership_verified:
        return "Ownership not verified"
    if asset.owner == customer:
        return ""  # owner use is not onward pooling
    if agreement is None:
        return "No pooling agreement"
    if agreement.owner != asset.owner:
        return "Agreement owner does not match registered owner"
    if agreement.pooling != "allowed":
        return f"Pooling {agreement.pooling}"
    if customer not in tokens(agreement.permitted_customers):
        return "Customer not permitted by pooling agreement"
    if start < agreement.valid_from or end - timedelta(days=1) > agreement.valid_to:
        return "Pooling agreement does not cover the full support period"
    return ""


def plan_support(forecast, records, today, tat_days, prep_days=30, recovery_days=7, scenario_id="demo"):
    """Deterministic first-fit proposals; protect specific-engine obligations before general demand.

    Occupancy covers preparation before the earliest removal through the latest removal
    plus shop TAT and recovery. This is conservative scheduling, not global optimization.
    """
    for value in (tat_days, prep_days, recovery_days):
        if type(value) is not int or value < 0:
            raise ValueError("Support day buffers must be nonnegative integers")
    records = parse_config(json.loads(encode_config(records)))
    assets = {a.esn: a for a in records["assets"]}
    agreements = {a.esn: a for a in records["agreements"]}
    contracts = {c.supported_esn: c for c in records["contracts"]}
    reservations = [r for r in records["reservations"] if r.status == "confirmed"]
    leases = [l for l in records["leases"] if l.status == "confirmed"]
    requests = []
    for r in forecast.itertuples():
        early, late = pd.Timestamp(r.sv_date_early).date(), pd.Timestamp(r.sv_date_late).date()
        point = pd.Timestamp(r.sv_date).date()
        if not early <= point <= late:
            raise ValueError("Removal windows must contain their point date")
        contract = contracts.get(r.esn)
        requests.append(dict(request_id="NEXT:" + r.esn, supported_esn=r.esn,
                             customer=customer_of(r.aircraft), visit_early=early, visit_late=late,
                             start=early - timedelta(days=prep_days),
                             end=max(late + timedelta(days=tat_days + recovery_days), early + timedelta(days=1)), contract=contract))
    requests.sort(key=lambda q: (not(q["contract"] and q["contract"].obligation == "specific"), q["start"], q["request_id"]))
    plans, reasons, proposals, deadlines = [], [], [], []
    for q in requests:
        c = q["contract"]
        base = {k: v for k, v in q.items() if k != "contract"}
        base.update(required_spec=c.required_spec if c else "", obligation=c.obligation if c else "missing",
                    required_pool_esn=c.required_pool_esn if c else "")
        if c and c.obligation == "specific":
            for lease in leases:
                if lease.esn == c.required_pool_esn and lease.start < q["end"]:
                    deadlines.append(dict(request_id=q["request_id"], customer=q["customer"], esn=lease.esn,
                                          lease_id=lease.lease_id, scheduled_return=lease.return_date,
                                          latest_return=q["start"], days_late=max(0, (lease.return_date-q["start"]).days)))
        contract_error = ("No customer support contract" if c is None else
                          "Contract customer mismatch" if c.customer != q["customer"] else
                          "Support contract does not cover the full period" if
                          q["start"] < c.valid_from or q["end"] - timedelta(days=1) > c.valid_to else
                          "Preparation deadline already passed" if q["start"] < today else "")
        existing = next((r for r in reservations if r.request_id == q["request_id"]), None)
        candidates = sorted(assets.values(), key=lambda a: (a.owner != q["customer"], a.esn))
        if existing:
            candidates = [assets[existing.esn]]  # a confirmed commitment must be reviewed, never silently replaced
        selected = None
        for asset in candidates:
            reason = contract_error
            if not reason and c.obligation == "specific" and asset.esn != c.required_pool_esn:
                reason = "Contract requires a different specific engine"
            if not reason and c.required_spec not in tokens(asset.compatible_specs):
                reason = "Configuration not approved for this requirement"
            if not reason and not asset.serviceable:
                reason = "Engine not serviceable"
            if not reason and asset.available_from > q["start"]:
                reason = "Engine available after preparation must start"
            if not reason:
                reason = permission_reason(asset, agreements.get(asset.esn), q["customer"], q["start"], q["end"])
            if not reason and c.obligation != "specific":
                # A late/ineligible return is still an owner commitment, not spare capacity.
                protected = next((other for other in requests if other["request_id"] != q["request_id"] and
                                  other["contract"] and other["contract"].obligation == "specific" and
                                  other["contract"].required_pool_esn == asset.esn and
                                  other["contract"].customer == other["customer"] and
                                  other["start"] >= other["contract"].valid_from and
                                  other["end"]-timedelta(days=1) <= other["contract"].valid_to and
                                  overlaps(q["start"], q["end"], other["start"], other["end"])), None)
                if protected:
                    reason = f"Protected for specific-engine obligation {protected['request_id']}"
            if not reason and existing and not (existing.customer == q["customer"] and
                                               existing.start <= q["start"] and existing.end >= q["end"]):
                reason = "Confirmed reservation does not cover the revised requirement"
            if not reason:
                conflict = next((l for l in leases if l.esn == asset.esn and
                                 overlaps(q["start"], q["end"], l.start, l.return_date)), None)
                if conflict:
                    reason = f"Lease {conflict.lease_id} conflicts; return required by {q['start']}"
            if not reason:
                conflict = next((r for r in reservations + proposals if r.esn == asset.esn and r != existing and
                                 overlaps(q["start"], q["end"], r.start, r.end)), None)
                if conflict:
                    reason = f"Reservation {conflict.reservation_id} conflicts"
            reasons.append(dict(request_id=q["request_id"], esn=asset.esn, eligible=not bool(reason), reason=reason or "Eligible"))
            if not reason and selected is None:
                selected = asset
        if selected:
            if not existing:
                identity = hashlib.sha256(f"{scenario_id}:{q['request_id']}:{selected.esn}:{q['start']}:{q['end']}".encode()).hexdigest()[:16]
                proposals.append(Reservation("RES-"+identity, q["request_id"], selected.esn, q["customer"],
                                             q["start"], q["end"], "confirmed", scenario_id))
            plans.append(dict(**base, allocated_esn=selected.esn, status="confirmed" if existing else "proposed",
                              reason="Existing commitment verified" if existing else "Subject to technical release and scheduled returns"))
        else:
            detail = "; ".join(sorted({r["reason"] for r in reasons if r["request_id"] == q["request_id"]}))
            plans.append(dict(**base, allocated_esn="", status="gap", reason=contract_error or detail or "No registered engines"))
    return {"plan": pd.DataFrame(plans), "eligibility": pd.DataFrame(reasons),
            "lease_deadlines": pd.DataFrame(deadlines), "proposals": proposals}


def demo_config(forecast, today):
    """Authored demo ownership/permissions/configurations, not OEM compatibility data."""
    first = forecast.iloc[0]
    owner = customer_of(first.aircraft)
    expiry = today + timedelta(days=3650)
    assets = [Asset(f"POOL-{i:03d}", owner if i == 1 else CUSTOMERS[(i-2) % 3] if i <= 4 else "Demo PoolCo",
                    i != 8, "DEMO-CFG-A;DEMO-CFG-B" if i <= 2 else "DEMO-CFG-A" if i % 2 else "DEMO-CFG-B",
                    i != 7, today) for i in range(1, 9)]
    agreements = [Agreement(f"AGR-{i}", a.esn, a.owner, "prohibited" if i == 3 else "unverified" if i == 4 else "allowed",
                            ";".join(CUSTOMERS), today, expiry) for i, a in enumerate(assets, 1)]
    contracts = [Contract("SUP-"+r.esn, r.esn, customer_of(r.aircraft), "DEMO-CFG-A" if r.position == 1 else "DEMO-CFG-B",
                          "specific" if r.esn == first.esn else "eligible", "POOL-001" if r.esn == first.esn else "",
                          today-timedelta(days=365), expiry) for r in forecast.itertuples()]
    leases = [Lease("LEASE-01", "POOL-001", next(c for c in CUSTOMERS if c != owner), today,
                    pd.Timestamp(first.sv_date_early).date()+timedelta(days=10), "confirmed")]
    return {"assets": assets, "agreements": agreements, "contracts": contracts, "leases": leases, "reservations": []}
