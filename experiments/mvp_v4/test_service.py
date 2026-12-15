"""API contract tests without model loading, network, or UI automation."""
import unittest
from service import create_app

class FakeEngine:
    def predict(self,text,policy,mode):
        if policy!='known':raise ValueError('invalid policy')
        return {'decision':'auto_pass','source':{'label':'not_assessed' if mode=='cascade' else 'undetermined'},
                'needs_human_review':False,'processing_status':'completed_automatically','text_length':len(text)}

class ServiceTests(unittest.TestCase):
    def setUp(self):self.client=create_app(FakeEngine(),audit_dir=None).test_client()
    def test_requires_policy(self):
        self.assertEqual(self.client.post('/api/detect',json={'text':'评论'}).status_code,400)
        self.assertEqual(self.client.post('/api/detect',json={'text':'评论','policy_id':'bad'}).status_code,400)
    def test_single_batch_consistency(self):
        one=self.client.post('/api/detect',json={'text':'评论','policy_id':'known','mode':'cascade'})
        many=self.client.post('/api/batch',json={'texts':['评论'],'policy_id':'known','mode':'cascade'})
        self.assertEqual(one.status_code,200);self.assertEqual(many.status_code,200)
        self.assertEqual(one.json,many.json['results'][0])
        self.assertFalse(one.json['needs_human_review'])
    def test_validation(self):
        for body in [[],{'text':''},{'text':3},{'text':'评论','policy_id':'known','mode':'bad'}]:
            self.assertEqual(self.client.post('/api/detect',json=body).status_code,400)
        self.assertEqual(self.client.post('/api/batch',json={'texts':['评论']*201,'policy_id':'known'}).status_code,400)
    def test_preserved_ui_controls(self):
        r=self.client.get('/');self.assertEqual(r.status_code,200)
        text=r.data.decode();self.assertIn('budget-select',text);self.assertIn('sourceNames',text);self.assertNotIn('真人误报 ${pct',text);r.close()
    def test_confirmed_default_and_corrected_metrics(self):
        r=self.client.get('/api/model_info');self.assertEqual(r.status_code,200)
        self.assertEqual(r.json['default_policy'],'a0.005_b0.005_r0')
        self.assertEqual(r.json['default_mode'],'full')
        rows=[x for x in r.json['results'] if x['alpha']==.005 and x['beta']==.005 and not x['rules']]
        full=next(x for x in rows if x['mode']=='full')
        casc=next(x for x in rows if x['mode']=='cascade')
        self.assertEqual(full['human_normal'],{'n':139,'pass':105,'flag':4,'review':30})
        self.assertEqual(casc['source']['human_as_ai']['n'],72)
        self.assertAlmostEqual(casc['source']['human_as_ai']['rate'],5/72)

if __name__=='__main__':unittest.main()
