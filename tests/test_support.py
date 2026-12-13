from dataclasses import replace
from datetime import date, timedelta
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd
from svf import support as s
from svf.history import CUSTOMERS

TODAY = date(2026, 1, 1)
A, B = CUSTOMERS[:2]


def fleet(esn="ENGINE-A", early=date(2026, 6, 1), late=date(2026, 7, 1)):
    return pd.DataFrame([dict(esn=esn, aircraft="VT-SBA", position=1, sv_date=early,
                             sv_date_early=early, sv_date_late=late)])


def records(owner="PoolCo"):
    return dict(assets=[s.Asset("POOL-1", owner, True, "CFG-A", True, TODAY)],
                agreements=[s.Agreement("AGR-1", "POOL-1", owner, "allowed", A, TODAY, date(2030, 1, 1))],
                contracts=[s.Contract("SUP-1", "ENGINE-A", A, "CFG-A", "eligible", "", TODAY, date(2030, 1, 1))],
                leases=[], reservations=[])


def plan(data=None, fc=None, **kwargs):
    return s.plan_support(fleet() if fc is None else fc, records() if data is None else data,
                          TODAY, 30, 10, 5, **kwargs)


class EligibilityTests(unittest.TestCase):
    def test_verified_permission_allows_proposal_and_dates_cover_full_uncertainty(self):
        result = plan()
        row = result["plan"].iloc[0]
        self.assertEqual(row.status, "proposed")
        self.assertEqual(row.start, date(2026, 5, 22))
        self.assertEqual(row.end, date(2026, 8, 5))
        self.assertEqual(result["proposals"][0].esn, "POOL-1")

    def test_owner_can_use_own_asset_without_onward_pooling_consent(self):
        data = records(owner=A)
        data["agreements"] = [replace(data["agreements"][0], pooling="prohibited")]
        self.assertEqual(plan(data)["plan"].iloc[0].status, "proposed")

    def test_third_party_pooling_is_fail_closed(self):
        for permission in ("prohibited", "unverified", "missing", "expired", "wrong-owner", "wrong-customer"):
            with self.subTest(permission=permission):
                data = records()
                agreement = data["agreements"][0]
                if permission == "missing": data["agreements"] = []
                elif permission == "expired": data["agreements"] = [replace(agreement, valid_to=date(2026, 7, 15))]
                elif permission == "wrong-owner": data["agreements"] = [replace(agreement, owner="Different owner")]
                elif permission == "wrong-customer": data["agreements"] = [replace(agreement, permitted_customers=B)]
                else: data["agreements"] = [replace(agreement, pooling=permission)]
                self.assertEqual(plan(data)["plan"].iloc[0].status, "gap")

    def test_configuration_serviceability_ownership_and_availability_block(self):
        for change in (dict(compatible_specs="CFG-B"), dict(serviceable=False), dict(ownership_verified=False),
                       dict(available_from=date(2026, 5, 23))):
            with self.subTest(change=change):
                data = records()
                data["assets"] = [replace(data["assets"][0], **change)]
                self.assertEqual(plan(data)["plan"].iloc[0].status, "gap")

    def test_missing_wrong_customer_and_expired_support_contract_block(self):
        for mode in ("missing", "customer", "expiry"):
            with self.subTest(mode=mode):
                data = records()
                c = data["contracts"][0]
                data["contracts"] = [] if mode == "missing" else [replace(c, customer=B)] if mode == "customer" else [replace(c, valid_to=date(2026, 7, 1))]
                self.assertEqual(plan(data)["plan"].iloc[0].status, "gap")

    def test_specific_engine_cannot_be_substituted_by_eligible_other_asset(self):
        data = records()
        data["assets"] += [replace(data["assets"][0], esn="POOL-2", owner=A)]
        data["assets"][0] = replace(data["assets"][0], serviceable=False)
        data["contracts"] = [replace(data["contracts"][0], obligation="specific", required_pool_esn="POOL-1")]
        self.assertEqual(plan(data)["plan"].iloc[0].status, "gap")

    def test_same_day_agreement_expiry_covers_last_occupied_day(self):
        data = records()
        data["agreements"] = [replace(data["agreements"][0], valid_to=date(2026, 8, 4))]
        self.assertEqual(plan(data)["plan"].iloc[0].status, "proposed")
        data["agreements"] = [replace(data["agreements"][0], valid_to=date(2026, 8, 3))]
        self.assertEqual(plan(data)["plan"].iloc[0].status, "gap")

    def test_missed_preparation_deadline_is_not_reported_as_ready(self):
        self.assertEqual(plan(fc=fleet(early=TODAY, late=TODAY))["plan"].iloc[0].status, "gap")


class SchedulingTests(unittest.TestCase):
    def test_lease_return_boundary_and_recall_deadline_include_preparation(self):
        data = records(owner=A)
        data["contracts"] = [replace(data["contracts"][0], obligation="specific", required_pool_esn="POOL-1")]
        data["leases"] = [s.Lease("L1", "POOL-1", B, TODAY, date(2026, 5, 23), "confirmed")]
        result = plan(data)
        self.assertEqual(result["plan"].iloc[0].status, "gap")
        self.assertEqual(result["lease_deadlines"].iloc[0].latest_return, date(2026, 5, 22))
        self.assertEqual(result["lease_deadlines"].iloc[0].days_late, 1)
        data["leases"] = [replace(data["leases"][0], return_date=date(2026, 5, 22))]
        self.assertEqual(plan(data)["plan"].iloc[0].status, "proposed")

    def test_later_lease_blocks_full_late_window_and_turnaround(self):
        data = records()
        data["leases"] = [s.Lease("L1", "POOL-1", B, date(2026, 8, 4), date(2026, 9, 1), "confirmed")]
        self.assertEqual(plan(data)["plan"].iloc[0].status, "gap")
        data["leases"] = [replace(data["leases"][0], start=date(2026, 8, 5))]
        self.assertEqual(plan(data)["plan"].iloc[0].status, "proposed")

    def test_specific_obligation_is_protected_before_general_allocation(self):
        data = records(owner=A)
        data["assets"] += [replace(data["assets"][0], esn="POOL-2")]
        data["contracts"] += [replace(data["contracts"][0], contract_id="SUP-2", supported_esn="ENGINE-B",
                                       obligation="specific", required_pool_esn="POOL-1")]
        fc = pd.concat([fleet(), fleet("ENGINE-B", date(2026, 6, 15), date(2026, 7, 15))])
        result = plan(data, fc)["plan"].set_index("supported_esn")
        self.assertEqual(result.loc["ENGINE-B", "allocated_esn"], "POOL-1")
        self.assertEqual(result.loc["ENGINE-A", "allocated_esn"], "POOL-2")
        # A missed owner return cannot turn that same obligation into capacity for others.
        data["assets"][1] = replace(data["assets"][1], serviceable=False)
        data["leases"] = [s.Lease("L1", "POOL-1", B, TODAY, date(2026, 6, 6), "confirmed")]
        fc = pd.concat([fleet(early=date(2026, 6, 20), late=date(2026, 7, 30)),
                        fleet("ENGINE-B", date(2026, 6, 15), date(2026, 7, 15))])
        result = plan(data, fc)["plan"].set_index("supported_esn")
        self.assertEqual(result.loc["ENGINE-B", "status"], "gap")
        self.assertEqual(result.loc["ENGINE-A", "status"], "gap")
        self.assertIn("Protected", result.loc["ENGINE-A", "reason"])

    def test_one_engine_cannot_cover_overlapping_requests(self):
        data = records()
        data["contracts"] += [replace(data["contracts"][0], contract_id="SUP-2", supported_esn="ENGINE-B")]
        result = plan(data, pd.concat([fleet(), fleet("ENGINE-B")]))
        self.assertEqual(list(result["plan"].status), ["proposed", "gap"])
        self.assertEqual(len(result["proposals"]), 1)

    def test_confirmation_is_idempotent_and_conflicting_reservations_block(self):
        data = records()
        data["reservations"] = plan(data)["proposals"]
        confirmed = plan(data)
        self.assertEqual(confirmed["plan"].iloc[0].status, "confirmed")
        self.assertFalse(confirmed["proposals"])
        data["reservations"] = [replace(data["reservations"][0], request_id="OTHER")]
        self.assertEqual(plan(data)["plan"].iloc[0].status, "gap")
        data["reservations"] = [replace(data["reservations"][0], status="cancelled")]
        self.assertEqual(plan(data)["plan"].iloc[0].status, "proposed")

    def test_changed_forecast_or_permission_requires_review_of_confirmed_commitment(self):
        data = records()
        data["reservations"] = plan(data)["proposals"]
        result = plan(data, fleet(early=date(2026, 5, 31)))
        self.assertEqual(result["plan"].iloc[0].status, "gap")
        self.assertIn("revised requirement", result["plan"].iloc[0].reason)
        data["agreements"] = [replace(data["agreements"][0], pooling="prohibited")]
        self.assertEqual(plan(data)["plan"].iloc[0].status, "gap")

    def test_cancelled_lease_does_not_block(self):
        data = records()
        data["leases"] = [s.Lease("L1", "POOL-1", B, TODAY, date(2027, 1, 1), "cancelled")]
        self.assertEqual(plan(data)["plan"].iloc[0].status, "proposed")

    def test_zero_day_turnaround_still_reserves_an_installation_day(self):
        result = s.plan_support(fleet(early=date(2026, 6, 1), late=date(2026, 6, 1)), records(), TODAY, 0, 0, 0)
        r = result["proposals"][0]
        self.assertEqual(r.end-r.start, timedelta(days=1))


class SupportRecordTests(unittest.TestCase):
    def test_json_roundtrip_and_stale_writer_cannot_overwrite_reservations(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "support.json"
            original = records()
            revision = s.save_config(path, original, None)
            loaded, actual = s.load_config(path)
            self.assertEqual(revision, actual)
            self.assertEqual(loaded, original)
            committed = {**loaded, "reservations": plan(loaded)["proposals"]}
            s.save_config(path, committed, actual)
            with self.assertRaisesRegex(ValueError, "changed on disk"):
                s.save_config(path, original, revision)
            latest, _ = s.load_config(path)
            self.assertEqual(len(latest["reservations"]), 1)
            self.assertEqual(plan(latest)["plan"].iloc[0].status, "confirmed")
            self.assertFalse(path.with_suffix(".json.lock").exists())

    def test_invalid_records_do_not_modify_saved_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "support.json"
            revision = s.save_config(path, records(), None)
            raw = path.read_bytes()
            invalid = records()
            invalid["assets"] += invalid["assets"]
            with self.assertRaises(ValueError):
                s.save_config(path, invalid, revision)
            self.assertEqual(path.read_bytes(), raw)

    def test_import_rejects_ambiguous_or_unverified_types(self):
        base = json.loads(s.encode_config(records()))
        for mode in ("duplicate", "bool", "permission", "unknown", "date", "version"):
            payload = json.loads(json.dumps(base))
            if mode == "duplicate": payload["assets"] += payload["assets"]
            elif mode == "bool": payload["assets"][0]["ownership_verified"] = "false"
            elif mode == "permission": payload["agreements"][0]["pooling"] = "maybe"
            elif mode == "unknown": payload["leases"] = [dict(lease_id="L", esn="UNKNOWN", customer=B, start="2026-01-01", return_date="2026-02-01", status="confirmed")]
            elif mode == "date": payload["agreements"][0]["valid_to"] = "2025-01-01"
            else: payload["version"] = True
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                s.parse_config(payload)


if __name__ == "__main__":
    unittest.main()
