"""Sumi scene composition, stable reading intervals and real-footage boundaries."""
from concurrent.futures import ThreadPoolExecutor
import unittest

import numpy as np
from PIL import Image

from volleymole.sumi_scenes import SCENES, SCENE_IDS, SumiScene, art_image, paper, scene_assets, scene_spec


class SumiSceneTests(unittest.TestCase):
    def test_eight_distinct_complete_compositions_within_the_safe_area(self):
        self.assertEqual(len(SCENES),8)
        frames=[]
        for spec in SCENES:
            scene=SumiScene(spec.name)
            result=scene.image()
            self.assertEqual(result.size,(720,1280))
            frames.append(result.tobytes())
            for text,(x0,y0,x1,y1) in scene.text_bounds:
                self.assertGreaterEqual(x0,56,(spec.name,text))
                self.assertLessEqual(x1,664,(spec.name,text))
                self.assertGreaterEqual(y0,56,(spec.name,text))
                self.assertLessEqual(y1,1240,(spec.name,text))
        self.assertEqual(len(set(frames)),8)
        self.assertEqual(sum(spec.seconds for spec in SCENES),29)
        for bad in ('unknown','../opening','',None):
            with self.assertRaises(ValueError):scene_spec(bad)

    def test_text_stays_still_while_ink_and_art_animate(self):
        for spec in SCENES:
            scene=SumiScene(spec.name)
            count=round(spec.seconds*30)
            opaque=np.asarray(scene.foreground)[:,:,3]==255
            self.assertTrue(opaque.any())
            expected=np.asarray(scene.image(count//2,total=count))
            for index in (24,count-20):
                actual=np.asarray(scene.image(index,total=count))
                np.testing.assert_array_equal(expected[opaque],actual[opaque])
            self.assertFalse(np.array_equal(np.asarray(scene.image(6,total=count)),expected))
            for index in (0,count-1):
                np.testing.assert_array_equal(np.asarray(scene.image(index,total=count)),np.asarray(paper().convert('RGB')))

    def test_visible_paint_bounds_keep_tall_figures_at_the_requested_scale(self):
        figure=art_image('volley_set',(362,590))
        self.assertEqual(figure.height,590)
        self.assertLess(figure.width,300)
        alpha=np.asarray(figure)[:,:,3]
        ys,xs=np.nonzero(alpha>32)
        self.assertGreater(ys.max()-ys.min(),figure.height*.9)
        self.assertLessEqual(figure.width,362)

    def test_real_frame_is_contained_and_never_altered_in_place(self):
        scene=SumiScene('replay',playback_rate=.5)
        frame=Image.new('RGB',(1920,1080),(28,112,183))
        original=frame.tobytes()
        output=np.asarray(scene.image(video_frame=frame))
        np.testing.assert_array_equal(output[750,360],(28,112,183))
        x0,y0,x1,y1=scene.video_box
        blue=np.all(output==np.array((28,112,183)),axis=2)
        ys,xs=np.nonzero(blue)
        self.assertGreaterEqual(xs.min(),x0)
        self.assertLess(xs.max(),x1)
        self.assertGreaterEqual(ys.min(),y0)
        self.assertLess(ys.max(),y1)
        self.assertEqual(frame.tobytes(),original)
        self.assertIn('0.5×',[text for text,_ in scene.text_bounds])
        with self.assertRaises(TypeError):scene.image(video_frame=np.zeros((20,20,3),np.uint8))

    def test_invalid_motion_speed_and_rank_are_rejected(self):
        for speed in (.1,1.1,float('nan'),True):
            with self.assertRaises(ValueError):SumiScene('replay',playback_rate=speed)
        for rank in (0,11):
            with self.assertRaises(ValueError):SumiScene('attack',rank=rank,top_k=10)
        scene=SumiScene('serve')
        for index,total in ((-1,90),(90,90),(10,30),(True,90)):
            with self.assertRaises(ValueError):scene.image(index,total=total)

    def test_reproducible_layers_are_isolated_across_renderers(self):
        def draw(name):return SumiScene(name).image().tobytes()
        names=('opening','set','save','replay')
        expected=list(map(draw,names))
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(expected,list(pool.map(draw,names)))
        self.assertTrue(all(path.is_file() for path in scene_assets()))


if __name__=='__main__':unittest.main()
