"""Full-task grasp search. No actuator calls occur here."""
import math
from types import SimpleNamespace
import numpy as np
from . import trajectory

def first_complete(candidates, compile_candidate):
    failures=[]
    for candidate in candidates:
        try:return candidate,compile_candidate(candidate)
        except ValueError as e:failures.append(str(e))
    raise ValueError('no_complete_route: '+str(dict((x,failures.count(x)) for x in set(failures))))

def calibrated_robot(api,tag):
    # Use FK/observed-EE calibration as a kinematic convention, not object truth.
    arm=api.arm(tag);planner=api.planner(tag);q=arm.joints().copy()
    kin=planner.motion_planner.compute_kinematics(planner._build_joint_state(q.astype(np.float32)))
    fk=kin.tool_poses.get_link_pose(planner.ee_link)
    xyz=np.asarray(fk.position.detach().cpu()).reshape(-1)[:3].copy()-np.asarray(planner.frame_bias)
    quat=np.asarray(fk.quaternion.detach().cpu()).reshape(-1)[:4]
    base=arm.ee()@np.linalg.inv(api.geometry.pose_to_matrix(np.r_[xyz,quat]))
    return SimpleNamespace(entity_origin_pose=api.geometry.matrix_to_pose(base))

def candidates(api,s):
    arms=sorted(('left','right'),key=lambda t:np.linalg.norm(api.arm(t).tcp()[:2,3]-s['destination'][:2]))
    if s['arm']!='auto':arms=[s['arm']]
    for arm in arms:
        for pitch in (15,0,45):
            for yaw in (0,-45,45,-90,90):
                z=trajectory.rotation([0,0,1],yaw);a=math.radians(pitch)
                forward=z@np.array([0,math.cos(a),-math.sin(a)]);across=z@np.array([1.,0,0])
                for flip in (1,-1):
                    r=np.column_stack((forward,across*flip,np.cross(forward,across)*flip))
                    for direction in (1,-1):yield arm,r,direction,dict(pitch=pitch,yaw=yaw,finger_sign=flip)

def compile_stages(api,tag,stages,robot,start_joints=None):
    from .numerics.contract import WORKSPACE
    arm=api.arm(tag);q=arm.joints().copy() if start_joints is None else start_joints.copy()
    tcp=arm.tcp().copy();compiled=[]
    for stage in stages:
        c=dict(stage,arm=tag);phase=c['phase'];target=c.get('target')
        if phase in ('grasp','release','flow_hold'):
            c['sequence']=None;c['steps']=math.ceil(c['value']*25) if phase=='flow_hold' else 8
        else:
            if phase=='home':seq=api.motion.time_path(np.stack((q,arm.home_joints)))
            else:
                if any(not WORKSPACE[k][0]<=target[i,3]<=WORKSPACE[k][1] for i,k in enumerate('xyz')):raise ValueError('workspace_limited')
                seq=api.motion.plan_line(api.planner(tag),robot,q,tcp@arm.tcp_to_ee,target@arm.tcp_to_ee,api.joint_limits(tag));tcp=target
            seq=np.asarray(seq);length=max(len(seq),math.ceil(c['seconds']*25))
            if length>len(seq):
                path=np.vstack((q,seq));seq=np.column_stack([np.interp(np.linspace(0,len(path)-1,length+1)[1:],np.arange(len(path)),path[:,i]) for i in range(len(q))])
            if not len(seq) or not np.isfinite(seq).all():raise ValueError('invalid_ik_sequence')
            c['sequence']=seq;c['steps']=len(seq);q=seq[-1]
        compiled.append(c)
    return compiled

def plan(api,s):
    if any(api.arm(t).gripper()<.95 for t in ('left','right')):raise ValueError('start_requires_open_grippers_and_supported_upright_cup')
    robots={t:calibrated_robot(api,t) for t in ('left','right')}
    def compile_candidate(candidate):
        tag,r,sign,_=candidate;arm=api.arm(tag);other='right' if tag=='left' else 'left';idle=api.arm(other)
        stages=trajectory.build(s,arm.tcp(),r,sign);prefix=[];idle_q=idle.joints().copy()
        start=arm.tcp()[:3,3];end=stages[0]['target'][:3,3];delta=end-start
        point=idle.tcp()[:3,3];f=np.clip(np.dot(point-start,delta)/max(np.dot(delta,delta),1e-12),0,1)
        if np.linalg.norm(point-(start+f*delta))<.2:
            outward=point[:2]-start[:2];length=np.linalg.norm(outward)
            if length<.05:raise ValueError('idle_hand_clearance_uncertain')
            target=idle.tcp().copy();target[:2,3]+=.15*outward/length;target[2,3]+=.1
            try:
                prefix=compile_stages(api,other,[dict(phase='park',target=target,seconds=.5)],robots[other]);idle_q=prefix[-1]['sequence'][-1]
            except Exception as e:raise ValueError(str(e)) from e
        try:
            main=compile_stages(api,tag,stages,robots[tag]);suffix=compile_stages(api,other,[dict(phase='home',target=None,seconds=0)],robots[other],idle_q)
        except Exception as e:raise ValueError(str(e)) from e
        compiled=prefix+main+suffix
        if sum(x['steps'] for x in compiled)+25>api.sim_time_left()*25:raise ValueError('remaining_step_budget')
        return compiled
    chosen,compiled=first_complete(candidates(api,s),compile_candidate)
    return compiled,dict(arm=chosen[0],grasp=chosen[3],rotation_sign=chosen[2],estimated_steps=sum(c['steps'] for c in compiled))
