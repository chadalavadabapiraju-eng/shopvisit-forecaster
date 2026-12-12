"""Cross-feature regressions for the trial integration."""
import unittest
from datetime import date
from svf.forecast import Params
from svf.service import build_snapshot
from svf import savings
from svf.history import build_visit_history

class BranchIntegrationTests(unittest.TestCase):
    def test_small_imported_build_goal_stays_valid_in_spend_levers(self):
        params=Params(build_goal_cycles=1)
        snap=build_snapshot(date(2026,11,15),params)
        visits=build_visit_history(snap.engines,snap.today)
        result=savings.spend_comparison(snap.engines,visits,snap.today,snap.params)
        self.assertFalse(result.empty)
        self.assertTrue(result.next_12m_usd_m.ge(0).all())

if __name__=="__main__":unittest.main()
