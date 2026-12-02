"""Execute a cached full plan with distinct phase completion and visual outcome."""
import numpy as np

def snapshot(api):
    return dict(step=int(api.env.take_action_cnt[0]),joints={t:api.arm(t).joints().tolist() for t in ('left','right')},grippers={t:float(api.arm(t).gripper()) for t in ('left','right')})

def validate_start(saved,current):
    if saved['step']!=current['step']:raise ValueError('stale_plan_observation')
    for tag,q in saved['joints'].items():
        if np.max(np.abs(np.asarray(q)-current['joints'][tag]))>.02 or abs(saved['grippers'][tag]-current['grippers'][tag])>.02:raise ValueError('state_changed_since_plan')

def progress_result(completed,phase,error=None):
    return dict(plan_ok=error is None,completed=error is None,phase=phase,plan_fail_reason=error,
                pour_motion_completed='flow_hold' in completed,
                restored_upright='return' in completed or 'place' in completed,
                released='release' in completed,home_completed=error is None and phase=='home',
                capture_verified=None,completed_stages=completed,
                instruction='Inspect current RGB; completed motion does not certify ball capture. Partial motion persists.')

def execute(api,record):
    validate_start(record['start'],snapshot(api))
    done=[];phase='not_started'
    for i,c in enumerate(record['compiled']):
        phase=c['phase'];arm=api.arm(c['arm']);target=c.get('target');seq=c.get('sequence')
        try:
            if api.over:raise ValueError('episode_ended')
            if sum(x['steps'] for x in record['compiled'][i:])>api.sim_time_left()*25:raise ValueError('remaining_step_budget')
            if phase in ('grasp','release'):ok=api.set_gripper(arm,c['value'])
            elif phase=='flow_hold':ok=api.hold(c['steps'])
            else:ok=api.run({c['arm']:seq})
            if not ok:raise ValueError('native_stopped')
            if seq is not None:
                for _ in range(5):
                    if api.over or np.max(np.abs(arm.joints()-seq[-1]))<=.01:break
                    if not api.hold(1):break
                if target is not None:
                    actual=arm.tcp();distance=float(np.linalg.norm(actual[:3,3]-target[:3,3]));angle=float(api.geometry.angle_between_deg(actual[:3,:3],target[:3,:3]))
                    if distance>min(.008,record['scene']['opening']/4) or angle>4:
                        raise ValueError('tracking_error')
                elif np.max(np.abs(arm.joints()-arm.home_joints))>.08:raise ValueError('home_tracking_error')
            done.append(phase)
        except Exception as e:
            result=progress_result(done,phase,str(e));result['current_state']=snapshot(api)
            result['reached_tcp']=api.arm(record['selected']['arm']).tcp().tolist();return result,2
    return progress_result(done,phase),0
