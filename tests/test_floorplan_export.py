import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np


class FloorplanExportTests(unittest.TestCase):
    def module(self):
        spec=importlib.util.spec_from_file_location('floorplan_export',Path(__file__).resolve().parents[1]/'scripts/export_room_tour.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        return module

    def test_observer_outside_mesh_does_not_clip_geometric_evidence(self):
        spec=importlib.util.spec_from_file_location('floorplan_export',Path(__file__).resolve().parents[1]/'scripts/export_room_tour.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        wall=np.array([[[0,0],[2,0]],[[2,0],[2,2]],[[2,2],[0,2]],[[0,2],[0,0]]],float)
        path=[dict(point=[-4,1],time=0,index=0,break_before=True),dict(point=[-3,1],time=1,index=1,break_before=False)]
        with TemporaryDirectory() as temporary:
            result=module.drawing([wall]*3,[[0,0],[2,2]],path,Path(temporary),'test')
        self.assertEqual(result['bounds'],[[0,0],[2,2]])
        image_lo,image_hi=np.array(result['image_bounds'])
        self.assertTrue((image_lo<=[-4,0]).all())
        self.assertTrue((image_hi>=[2,2]).all())
        self.assertGreaterEqual(len(result['segments']),4)

    def test_topdown_image_matches_evidence_mapping(self):
        try:
            import cv2
        except ImportError:
            self.skipTest('OpenCV geometry backend is server-only')
        module=self.module()
        wall=np.array([[[0,0],[2,0]],[[2,0],[2,2]],[[2,2],[0,2]],[[0,2],[0,0]]],float)
        path=[dict(point=[0,0],time=0,index=0,break_before=True),dict(point=[2,2],time=1,index=1,break_before=False)]
        grid=np.linspace(0,2,1601)
        x,z=np.meshgrid(grid,grid)
        vertices=np.stack([x.ravel(),np.zeros(x.size),z.ravel()],1)
        colors=np.tile(np.array([[200,100,50]],np.uint8),(len(vertices),1))
        with TemporaryDirectory() as temporary:
            run=Path(temporary)
            plain=module.drawing([wall]*3,[[0,0],[2,2]],path,run,'plain')
            result=module.drawing([wall]*3,[[0,0],[2,2]],path,run,'test',topdown=dict(vertices=vertices,colors=colors,cut_y=1.))
            image=cv2.imread(str(run/result['topdown_file']),cv2.IMREAD_UNCHANGED)
            evidence=cv2.imread(str(run/result['image_file']))
        self.assertNotIn('topdown_file',plain)
        self.assertEqual(result['topdown_file'],'test-topdown.png')
        self.assertEqual(result['topdown_cut_y'],1.)
        self.assertEqual(image.shape,evidence.shape[:2]+(4,))
        self.assertEqual(image[image.shape[0]//2,image.shape[1]//2].tolist(),[50,100,200,255])


if __name__=='__main__':unittest.main()
