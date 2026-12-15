import unittest
from productions.beyond_the_horizon.composition.hud import readouts, render_hud


class Navigation(unittest.TestCase):
    def test_no_missing_telemetry_is_invented(self):
        self.assertEqual(readouts({}), {})
        self.assertNotIn("shift", readouts(dict(frequency_shift=None)))
        self.assertIn("0.50 s",readouts(dict(horizon_status="outside",time_to_horizon_s=.5))["status"])
        self.assertRaises(ValueError,readouts,dict(horizon_status="outside",time_to_horizon_s=-1))

    def test_no_attitude_dependence_and_centre_clear(self):
        state=dict(radius=1.66,proper_time_s=451.4,time_s=26.78,horizon_status="inside",
                   time_to_horizon_s=-.2,tidal_gradient_s2=.0001,frequency_shift=.68)
        for size in [(480,270),(960,540),(1920,1080)]:
            a=render_hud(size,state)
            b=render_hud(size,dict(state,yaw_deg=64,pitch_deg=1))
            self.assertEqual(a.tobytes(),b.tobytes())
            self.assertIsNotNone(a.getbbox())
            w,h=size
            self.assertIsNone(a.crop((0,int(h*.20),w,int(h*.8))).getbbox())


if __name__ == "__main__":
    unittest.main()
