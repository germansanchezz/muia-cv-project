import sys,unittest,tempfile,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from protocol import NAMES,load_records,ap_at_iou,submission,ious

class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.r=[dict(filename='xview_train/a.tif',width=100,height=100,boxes=[[0,0,10,10]],labels=[1])]
        self.tp=dict(box=[0,0,10,10],score=.8,label=1)
    def score(self,ps):return ap_at_iou(self.r,{'xview_train/a.tif':ps})
    def test_perfect(self):self.assertEqual(self.score([self.tp])['map'],1)
    def test_empty(self):self.assertEqual(self.score([])['map'],0)
    def test_score_sort(self):
        fp=dict(box=[20,20,30,30],score=.9,label=1)
        self.assertEqual(self.score([self.tp,fp])['map'],.5)
    def test_duplicates(self):
        m=self.score([self.tp,dict(self.tp,score=.7)])
        self.assertEqual(m['classes']['Small car']['fp'],1)
        self.assertEqual(m['map'],1)
    def test_absent(self):self.assertIsNone(self.score([])['classes']['Bus']['ap'])
    def test_threshold(self):
        np.testing.assert_allclose(ious([0,0,5,10],[[0,0,10,10]]),[.5])
        self.assertEqual(self.score([dict(self.tp,box=[0,0,5,10])])['map'],1)
    def test_wrong_class(self):self.assertEqual(self.score([dict(self.tp,label=2)])['map'],0)
    def test_export_count_labels(self):
        out=submission(self.r,{'xview_train/a.tif':[self.tp,self.tp]})
        self.assertEqual(out['images']['0']['num_objects'],2)
        self.assertEqual(len(out['annotations']),2)
        self.assertEqual(out['annotations']['0']['category_id'],'Small car')
    def test_export_empty(self):self.assertEqual(submission(self.r,{})['images']['0']['num_objects'],0)
    def test_load_clip_split(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);images={};anns={}
            for i in range(20):
                f=f'{i}.tif';(root/f).touch()
                images[str(i)]=dict(image_id=str(i),filename=f,width=100,height=100)
                anns[str(i)]=dict(image_id=str(i),category_id='Small car',bbox=[90,90,110,110])
            anns['zero']=dict(image_id='0',category_id='Truck',bbox=[3,3,3,3])
            (root/'xview_det_train.json').write_text(json.dumps(dict(images=images,annotations=anns)))
            r,tr,va,m,a=load_records(root)
            self.assertEqual(r[0]['boxes'][0],[90,90,100,100]);self.assertEqual(a['clipped'],20)
            self.assertEqual(a['zero_area'],1);self.assertEqual(len(va),2)
            self.assertFalse(set(tr)&set(va));self.assertEqual(len(tr)+len(va),20)
            self.assertEqual(load_records(root)[3],m)

if __name__=='__main__':unittest.main()
