"""Public interface: two optional measurements, complete planning, cached execution."""
import uuid
from roboicl.pour_route import scene,search,execution

ICL_POUR_TOOL={'name':'icl_pour_route','commands':[
 {'name':'measure-table','budget':False,'help':'Estimate table height from calibrated RGB; no motion.',
  'args':[{'name':'refresh','type':'int','default':0,'choices':[0,1]}]},
 {'name':'measure-rim','budget':False,'help':'Optional multi-view horizontal rim fit; no motion. Invalid fit is not a ban on visual estimates.',
  'args':[{'name':'views','type':'str','required':True,'help':'JSON map head/wrist_l/wrist_r to 6-64 native-image [x,y] boundary pixels per view; two or three views.'},
          {'name':'zmin','type':'float','required':True},{'name':'zmax','type':'float','required':True},
          {'name':'tolerance','type':'float','default':.003},{'name':'snap','type':'float','default':4.}]},
 {'name':'plan-route','budget':False,'help':'Search both arms and grasp attitudes; compile ALL phases through return/release/home before returning an executable plan. No motion.',
  'args':[{'name':'geometry','type':'str','required':True,'help':'JSON: source,destination [x,y,z] absolute world metres; radius (source exterior), depth (source below rim), opening (vase inner radius), exterior (vase maximum exterior radius), neck (upper exterior radius), neck_depth. Optional contact [x,y,z], arm auto/left/right, angle degrees, gap metres, clearance metres, hold seconds. Current calibrated RGB estimates only.'}]},
 {'name':'execute-route','budget':True,'help':'Execute a previously checked plan_id from the SAME observation. Consumes the plan once. Stops and reports partial progress on tracking errors.',
  'args':[{'name':'plan_id','type':'str','required':True}]}]}

def icl_run_pour_tool(api,command,args):
    try:
        if command in ('measure-table','measure-rim'):return scene.measurement(api,command,args)
        if command=='plan-route':
            s=scene.parse(args['geometry']);start=execution.snapshot(api);compiled,selected=search.plan(api,s)
            plan_id=uuid.uuid4().hex
            # Keep only the newest plan, bounded in memory and tied to this episode/API.
            api.pour_route_plans={plan_id:dict(start=start,scene=s,compiled=compiled,selected=selected)}
            return dict(plan_ok=True,plan_id=plan_id,**selected,motion_executed=False,reference_step=start['step'],
                        phases=list(dict.fromkeys(c['phase'] for c in compiled)),capture_verified=None,
                        caveat='Kinematic feasibility only. Inspect physical grasp and ball capture from RGB.'),0
        if command=='execute-route':
            record=getattr(api,'pour_route_plans',{}).pop(args['plan_id'],None)
            if record is None:raise ValueError('unknown_or_consumed_plan')
            return execution.execute(api,record)
        raise ValueError('unknown_command')
    except Exception as e:
        return dict(plan_ok=False,plan_fail_reason=str(e),capture_verified=None,
                    instruction='No automatic repeat. Inspect returned progress and current RGB; replan after any motion.'),2
