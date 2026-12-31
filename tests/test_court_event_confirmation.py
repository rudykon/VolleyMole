import unittest

from volleymole.court_event_confirmation import confirmed_labels, window_observations


class CourtEventConfirmationTest(unittest.TestCase):
    def proposals(self, joint):
        return [{"t":t,"confidence":.8,"moving_pixels":.1,"joint_distance":joint,"label":"spike"}
                for t in (1.,1.12)]

    def test_stationary_veto_preserves_raw_confirmation(self):
        rows = self.proposals(.02)
        self.assertEqual(confirmed_labels(rows, filter_stationary=False), ["spike"])
        self.assertEqual(confirmed_labels(rows, filter_stationary=True), [])

    def test_missing_joints_or_moving_player_preserve_evidence(self):
        for joint in (None,.16):
            self.assertEqual(confirmed_labels(self.proposals(joint), filter_stationary=True), ["spike"])

    def test_same_timestamp_cannot_confirm(self):
        rows=self.proposals(None)
        rows[1]["t"]=rows[0]["t"]
        self.assertEqual(confirmed_labels(rows, filter_stationary=True), [])
        with self.assertRaises(ValueError):
            window_observations([], [1.,1.], [])
