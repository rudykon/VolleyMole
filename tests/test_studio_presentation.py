"""Presentation contracts across the actual suite renderer and overlay pipeline."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from volleymole.common import DEFAULT_FONT
from volleymole.design_suites import SUITES, SuiteCard, design_manifest, suite_assets, suite_overlay
from volleymole.presentation import overlay_asset, lively_title
from volleymole.studio_graphics import SuiteTransitionRenderer, regular_font
from volleymole.title_templates import display_title, words


class StudioPresentationTests(unittest.TestCase):
    def test_directional_transitions_keep_exact_endpoints_and_reading_hold(self):
        before=np.full((96,54,3),(17,81,133),np.uint8)
        after=np.full_like(before,(201,178,131))
        card=np.full_like(before,(54,31,18))
        for suite in SUITES:
            renderer=SuiteTransitionRenderer(suite,before,card,after)
            np.testing.assert_array_equal(renderer.frame(0),before)
            np.testing.assert_array_equal(renderer.frame(89),after)
            for index in (11,12,45,77,78):
                np.testing.assert_array_equal(renderer.frame(index),card)
            for index in (2,5,8,81,84,87):
                frame=renderer.frame(index)
                self.assertEqual(frame.dtype,np.uint8)
                self.assertFalse(np.array_equal(frame,card))
            for index in (-1,90):
                with self.assertRaises(ValueError):renderer.frame(index)
        with self.assertRaises(ValueError):SuiteTransitionRenderer(SUITES[0],before,card[:50],after)

    def test_actual_speed_and_teaser_count_reach_the_rendered_caption(self):
        from volleymole.design_suites import text_layer
        with tempfile.TemporaryDirectory() as temp:
            for suite in SUITES:
                for language in ('zh','en'):
                    for speed,label in ((.5,'0.5×'),(2/3,'0.67×'),(1.,'1×')):
                        path=Path(temp)/'overlay.png'
                        with patch('volleymole.design_suites.text_layer',wraps=text_layer) as text:
                            overlay_asset(path,'replay',DEFAULT_FONT,title_template=suite.template(language),
                                          design_suite=suite.name,playback_rate=speed)
                        self.assertIn(label,[call.args[0] for call in text.call_args_list])
                        with Image.open(path) as image:
                            self.assertEqual(image.mode,'RGBA')
                            self.assertEqual(image.getchannel('A').crop((0,194,720,1280)).getextrema(),(0,0))
                    path=Path(temp)/'teaser.png'
                    suite_overlay(path,'teaser',1,suite.name,language,teaser_count=2,collection='bloopers')
                    with Image.open(path) as image:
                        alpha=np.asarray(image)[:,:,3]
                    self.assertGreater(alpha[111,45],0)
                    self.assertGreater(alpha[111,74],0)
                    self.assertEqual(alpha[111,103],0)
                    self.assertEqual(alpha[1180:].max(),0)

    def test_studio_dependencies_are_in_cache_identity(self):
        for suite in SUITES:
            self.assertEqual(design_manifest(suite.name)['transition'],suite.transition)
            paths=suite_assets(suite.name)
            self.assertTrue(any(path.name=='studio_graphics.py' for path in paths))
            for language in ('zh','en'):self.assertIn(regular_font(language),paths)
            self.assertTrue(all(path.is_file() for path in paths))

    def test_copy_does_not_assume_five_picks_or_claim_scores(self):
        for suite in SUITES:
            for language in ('zh','en'):
                template=suite.template(language)
                self.assertNotIn('五',words(template,'teaser_sub'))
                self.assertNotIn('FIVE',words(template,'teaser_sub'))
                for source in ('长回合二传组织','拦网','扣球','发球','救球','未知动作'):
                    title=display_title({'title':source},template)
                    self.assertEqual(len(title.splitlines()),2)
                    self.assertNotIn('得分',title)
                    self.assertNotIn('获胜',title)
                    if language=='en':self.assertTrue(title.isascii())
        self.assertIn('攻防之间',display_title({'title':'长回合二传组织'},'minimal-zh'))

    def test_long_event_titles_and_ten_ranks_fit_all_five_suites(self):
        for suite in SUITES:
            item={'rank':10,'title':'网前争夺之后再次组织进攻','collection':'bloopers'}
            scene=SuiteCard(item,item['title'],10,suite.name)
            image=scene.image()
            self.assertEqual(image.size,(720,1280))
            pixels=np.asarray(image)
            # The title is fully settled before the timed reading interval.
            np.testing.assert_array_equal(np.asarray(scene.image(11))[:480],pixels[:480])
            # No display glyph can run through the 40 px outside gutter.
            alpha=np.asarray(scene.foreground)[:,:,3]
            self.assertEqual(alpha[220:400,:40].max(),0)
            self.assertEqual(alpha[220:400,680:].max(),0)


if __name__=='__main__':unittest.main()
