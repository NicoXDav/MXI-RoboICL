"""Scene contract and attributed RGB measurement adapters; no scene-state access."""
import json
import math
import numpy as np
from .numerics import table, rim

def measurement(api,kind,args):
    if kind == 'measure-table':
        return table.run(api, 'table_plane', args)
    if kind == 'measure-rim':
        return rim.run(api, 'fit-rim', args)
    raise ValueError('unknown_measurement')

def parse(text):
    s=json.loads(text) if isinstance(text,str) else dict(text)
    required={'source','destination','radius','depth','opening','exterior','neck','neck_depth'}
    if required-set(s):raise ValueError('missing_geometry: '+','.join(sorted(required-set(s))))
    for k in ['source','destination']:
        s[k]=np.asarray(s[k],float)
        if s[k].shape!=(3,) or not np.isfinite(s[k]).all():raise ValueError('invalid_'+k)
    defaults=dict(angle=125.,gap=.015,hold=1.,clearance=.07,arm='auto')
    for k,v in defaults.items():s.setdefault(k,v)
    bounds={'radius':(.005,.15),'depth':(.02,.30),'opening':(.01,.15),'exterior':(s['opening'],.30),'neck':(s['opening'],s['exterior']),'neck_depth':(0,.30),'angle':(100,145),'gap':(.01,.03),'hold':(.5,2),'clearance':(.04,.15)}
    for k,(lo,hi) in bounds.items():
        if isinstance(s[k],bool) or not math.isfinite(float(s[k])) or not lo<=float(s[k])<=hi:raise ValueError('invalid_'+k)
        s[k]=float(s[k])
    if s['arm'] not in ('auto','left','right'):raise ValueError('invalid_arm')
    # Upper-wall TCP contact: use supplied current visual estimate or a documented inset.
    s['contact']=np.asarray(s.get('contact',s['source']+[0,0,-min(.02,s['depth']/4)]),float)
    if s['contact'].shape!=(3,) or not np.isfinite(s['contact']).all():raise ValueError('invalid_contact')
    if not s['source'][2]-s['depth']<s['contact'][2]<s['source'][2] or np.linalg.norm(s['contact'][:2]-s['source'][:2])>.01:raise ValueError('contact_not_centered_upper_wall')
    if np.linalg.norm(s['source'][:2]-s['destination'][:2])<s['radius']+s['exterior']+.02:raise ValueError('return_support_overlaps_vase')
    return s
