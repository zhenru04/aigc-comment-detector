import unittest
from common import *

class Policies(unittest.TestCase):
    def test_constraints_ties_and_overlap(self):
        # Tied classes, perfectly separable classes, and reversed rankings.
        for p,y in [(np.array([.1,.1,.5,.5,.9,.9]),np.array([0,1,0,1,0,1],bool)),
                    (np.array([.1,.2,.8,.9]),np.array([0,0,1,1],bool)),
                    (np.array([.1,.2,.8,.9]),np.array([1,1,0,0],bool))]:
            for alpha,beta in [(0,0),(.5,.5),(.01,.02)]:
                pol=select_intent(p,y,alpha,beta);a=intent_actions(p,pol)
                self.assertLessEqual(np.mean(a[y]=='auto_pass'),alpha)
                self.assertLessEqual(np.mean(a[~y]=='auto_flag'),beta)
                self.assertLessEqual(pol['tau_clean'],pol['tau_risk'])
    def test_rules_only_escalate_pass(self):
        p=np.array([.01,.5,.99]);pol={'tau_clean':.1,'tau_risk':.9}
        self.assertEqual(intent_actions(p,pol,[True,True,True]).tolist(),['manual_review','manual_review','auto_flag'])
    def test_source_not_used_for_review(self):
        p=np.array([.01,.5,.99]);pol={'tau_clean':.1,'tau_risk':.9}
        self.assertEqual(intent_actions(p,pol).tolist(),['auto_pass','manual_review','auto_flag'])
        self.assertEqual(source_labels([.5,.5,.5],{'s_lo':.2,'s_hi':.8}).tolist(),['undetermined']*3)
    def test_source_ties_no_overlap(self):
        p=np.array([.1,.1,.9,.9]);y=np.array([0,0,1,1],bool);pol=select_source(p,y,0)
        self.assertLess(pol['s_lo'],pol['s_hi'])
        self.assertEqual(source_labels(p,pol).tolist(),['human','human','ai','ai'])

if __name__=='__main__':unittest.main()
