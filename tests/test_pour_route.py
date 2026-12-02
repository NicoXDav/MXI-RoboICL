"""Catch lip drift, incomplete-route acceptance and stale plan execution."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from roboicl.pour_route import trajectory, search, execution


class RouteTests(unittest.TestCase):
    def scene(self):
        return dict(source=[-.2,0,.85], destination=[.2,0,.95], radius=.035,
                    depth=.08, opening=.025, exterior=.05, neck=.03,
                    neck_depth=.06, contact=[-.2,0,.83], angle=125,
                    clearance=.07, gap=.015, hold=1.)

    def test_pivot_preserves_attachment_and_keeps_low_edge_over_target(self):
        r=np.eye(3); g=np.array([-.2,0,.83]); edge=np.array([-.2,-.035,.85])
        target=np.array([.2,0,1.]); q=trajectory.pivot_pose(g,r,edge,target,[1,0,0],90)
        np.testing.assert_allclose(q[:3,3]+q[:3,:3]@(edge-g),target,atol=1e-10)
        np.testing.assert_allclose(q[:3,3],[.2,.02,1.035],atol=1e-10)

    def test_complete_route_includes_reverse_and_supported_release(self):
        stages=trajectory.build(self.scene(),np.eye(4),np.eye(3),1)
        names=[x['phase'] for x in stages]
        self.assertLess(names.index('grasp'), names.index('pour'))
        self.assertLess(names.index('restore'), names.index('place'))
        self.assertLess(names.index('place'), names.index('release'))
        self.assertLess(names.index('release'), names.index('withdraw'))
        self.assertEqual(names[-1],'home')

    def test_search_rejects_grasp_if_later_route_is_unreachable(self):
        # Offline compiler stands in for unavailable cuRobo; search is real.
        visited=[]
        def compile_candidate(candidate):
            visited.append(candidate)
            if candidate==0: raise ValueError('restore unreachable')
            return ['approach','pour','restore','home']
        chosen,compiled=search.first_complete([0,1],compile_candidate)
        self.assertEqual(chosen,1)
        self.assertEqual(visited,[0,1])
        self.assertEqual(compiled[-1],'home')

    def test_all_failed_candidates_produce_no_executable_plan(self):
        with self.assertRaisesRegex(ValueError,'no_complete_route'):
            search.first_complete([0,1],lambda _: (_ for _ in ()).throw(ValueError('late failure')))

    def test_stale_joint_state_invalidates_cached_plan(self):
        saved={'step':10,'joints':{'left':[0]*6,'right':[0]*6},'grippers':{'left':1,'right':1}}
        current={'step':10,'joints':{'left':[0,0,.2,0,0,0],'right':[0]*6},'grippers':{'left':1,'right':1}}
        with self.assertRaisesRegex(ValueError,'state_changed'):
            execution.validate_start(saved,current)

    def test_changed_episode_step_invalidates_cached_plan(self):
        s={'step':10,'joints':{},'grippers':{}}
        with self.assertRaisesRegex(ValueError,'stale_plan'):
            execution.validate_start(s,dict(s,step=11))

    def test_home_failure_does_not_claim_unexecuted_pour_or_erase_completed_sweep(self):
        result=execution.progress_result(['grasp','carry','pour','flow_hold','restore','place','release'], 'home', 'joint_tracking')
        self.assertTrue(result['pour_motion_completed'])
        self.assertTrue(result['restored_upright'])
        self.assertFalse(result['home_completed'])
        self.assertIsNone(result['capture_verified'])
        self.assertFalse(execution.progress_result(['grasp'],'carry','tracking')['pour_motion_completed'])

    def test_route_variant_registers_executable_plan_and_stays_pour_only(self):
        from roboicl.icl_pour_tools import icl_pour_schemas, icl_validate_pour_scope
        self.assertEqual(len(icl_pour_schemas('R')),4)
        with self.assertRaises(ValueError):
            icl_validate_pour_scope('store_laptop_and_headphones','R')

    def test_stale_plan_is_consumed_even_when_execution_is_rejected(self):
        from roboicl.pour_route import tools
        class API: pass
        api=API();api.pour_route_plans={'old':{'start':{'step':0,'joints':{},'grippers':{}}}}
        api.env=type('Env',(),{'take_action_cnt':[1]})()
        api.arm=lambda t:SimpleNamespace(joints=lambda:np.zeros(6),gripper=lambda:1.)
        result,code=tools.icl_run_pour_tool(api,'execute-route',{'plan_id':'old'})
        self.assertNotEqual(code,0)
        self.assertEqual(result['plan_fail_reason'],'stale_plan_observation')
        self.assertNotIn('old',api.pour_route_plans)

    def test_cached_plan_executes_exact_sequence_once_without_replanning(self):
        from roboicl.pour_route import tools
        # Exercise the public command dispatcher and execution with a recording native API.
        class Arm:
            home_joints=np.zeros(6)
            def __init__(self):self.q=np.zeros(6);self.g=1.
            def joints(self):return self.q.copy()
            def gripper(self):return self.g
            def tcp(self):return np.eye(4)
        class API:
            over=False
            def __init__(self):self.env=SimpleNamespace(take_action_cnt=[0]);self.arms={t:Arm() for t in ('left','right')};self.calls=[]
            def arm(self,t):return self.arms[t]
            def sim_time_left(self):return 24
            def run(self,seqs):
                self.calls.append(('run',list(seqs)))
                for t,seq in seqs.items():self.arms[t].q=seq[-1].copy();self.env.take_action_cnt[0]+=len(seq)
                return True
            def set_gripper(self,arm,value):arm.g=value;self.calls.append(('gripper',value));self.env.take_action_cnt[0]+=8;return True
            def hold(self,steps):self.calls.append(('hold',steps));self.env.take_action_cnt[0]+=steps;return True
        api=API()
        compiled=[dict(phase='grasp',arm='left',value=0,steps=8),dict(phase='flow_hold',arm='left',steps=25),
                  dict(phase='release',arm='left',value=1,steps=8),dict(phase='home',arm='left',steps=1,sequence=np.zeros((1,6)))]
        api.pour_route_plans={'checked':dict(start=execution.snapshot(api),scene={'opening':.025},compiled=compiled,selected={'arm':'left'})}
        with patch.object(search,'plan',side_effect=AssertionError('must execute the cached plan')):
            result,code=tools.icl_run_pour_tool(api,'execute-route',{'plan_id':'checked'})
        self.assertEqual(code,0);self.assertTrue(result['pour_motion_completed']);self.assertTrue(result['home_completed'])
        self.assertIsNone(result['capture_verified']);self.assertEqual(api.calls,[('gripper',0),('hold',25),('gripper',1),('run',['left'])])
        self.assertEqual(api.env.take_action_cnt[0],42)
        self.assertNotEqual(tools.icl_run_pour_tool(api,'execute-route',{'plan_id':'checked'})[1],0)

if __name__=='__main__': unittest.main()
