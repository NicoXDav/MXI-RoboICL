"""Task-local lip-constrained pour trajectory generation."""
import math
import numpy as np

def rotation(axis, degrees):
    a=np.asarray(axis,float); a=a/np.linalg.norm(a)
    x,y,z=a; k=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    t=math.radians(degrees)
    return np.eye(3)+math.sin(t)*k+(1-math.cos(t))*(k@k)

def pose(p,r):
    t=np.eye(4);t[:3,3]=p;t[:3,:3]=r;return t

def pivot_pose(contact, attitude, source_edge, destination_edge, axis, degrees):
    turn=rotation(axis,degrees)
    return pose(np.asarray(destination_edge)+turn@(np.asarray(contact)-source_edge),turn@attitude)

def sweep_seconds(a,b):
    return sum(max(0,min(b,hi)-max(a,lo))/speed for lo,hi,speed in [(0,30,40),(30,60,20),(60,180,12)])

def build(s,start,attitude,direction):
    g=np.asarray(s['contact']);p=np.asarray(s['source']);d=np.asarray(s['destination'])
    stages=[]
    def add(phase,target=None,seconds=0,value=None):
        stages.append(dict(phase=phase,target=target,seconds=seconds,value=value))
    high=g.copy();high[2]=max(start[2,3],g[2]+s['clearance'])
    add('approach',pose(high,start[:3,:3]));add('orient',pose(high,attitude))
    add('above',pose(g+[0,0,s['clearance']],attitude));add('contact',pose(g,attitude))
    add('grasp',value=0)
    carry_z=max(p[2]+s['clearance'],d[2]+s['depth']+s['gap']+.01)
    lifted=pose(g+[0,0,carry_z-p[2]],attitude);add('lift',lifted,.4)
    axis=np.cross(attitude[:,1],[0,0,1.])*direction
    edge=p+s['radius']*np.cross(axis,[0,0,1.])
    margin=(2*s['radius']+s['depth'])*(1-math.cos(math.radians(5)))+.002
    def tilted(angle,previous):
        t=math.radians(previous)
        def overlap(bound):
            return 0 if previous>=90 else min(s['depth'],bound/max(math.sin(t),1e-9))*math.cos(t)
        clearance=max(0,overlap(s['neck']+margin),overlap(s['exterior']+margin)-s['neck_depth'])
        lip=d+[0,0,s['gap']+margin+clearance]
        return pivot_pose(g,attitude,edge,lip,axis,angle)
    aligned=tilted(0,0);above=aligned.copy();above[2,3]=max(lifted[2,3],aligned[2,3])
    add('carry',above,.6);add('align',aligned,.3)
    angles=np.linspace(0,s['angle'],math.ceil(s['angle']/5)+1);sweep=[(0,aligned)]
    for a,b in zip(angles[:-1],angles[1:]):
        target=tilted(b,a);add('pour',target,sweep_seconds(a,b));sweep.append((b,target))
    add('flow_hold',value=s['hold'])
    prev=s['angle']
    for i in list(range(len(sweep)-3,0,-2))+[0]:
        a,t=sweep[i];add('restore',t,(prev-a)/40);prev=a
    back=lifted.copy();back[2,3]=max(lifted[2,3],aligned[2,3])
    add('return',back,.7);add('place',pose(g,attitude),.5);add('release',value=1)
    away=g-.08*attitude[:,0];add('withdraw',pose(away,attitude),.4)
    add('retreat',pose(away+[0,0,.07],attitude),.3);add('home')
    return stages
