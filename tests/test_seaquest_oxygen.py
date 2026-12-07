import unittest

import numpy as np

from switching.seaquest_oxygen import pixel_check


class OxygenV2Tests(unittest.TestCase):
    def screen(self,width,color):
        screen=np.zeros((210,160,3),dtype=np.uint8)
        screen[172,49:112]=[163,57,21]
        screen[172,49:49+width]=color
        return screen

    def test_white_and_dark_warning_have_same_oxygen_width(self):
        for color in ([214,214,214],[0,0,0]):
            result=pixel_check(self.screen(16,color),16)
            self.assertTrue(result["matches"])
            self.assertEqual(result["pixel_width"],16)

    def test_full_empty_and_wrong_value(self):
        self.assertTrue(pixel_check(self.screen(63,[214,214,214]),64)["matches"])
        self.assertTrue(pixel_check(self.screen(0,[214,214,214]),0)["matches"])
        self.assertFalse(pixel_check(self.screen(15,[0,0,0]),16)["matches"])

    def test_unknown_color_and_noncontiguous_segment_are_rejected(self):
        self.assertFalse(pixel_check(self.screen(16,[200,72,72]),16)["matches"])
        screen=self.screen(16,[214,214,214])
        screen[172,49]=[163,57,21]
        screen[172,65]=[214,214,214]
        self.assertFalse(pixel_check(screen,16)["matches"])
