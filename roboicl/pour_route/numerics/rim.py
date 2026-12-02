"""Multi-view horizontal-circle estimation from native-view RGB landmarks.

The height search is a one-dimensional fit of a shared circle, not point
correspondence triangulation. Independent marks in each view are permitted.
"""
import json
import cv2
import numpy as np

CAMERAS = {'head':'cam_head','wrist_l':'cam_left_wrist','wrist_r':'cam_right_wrist'}


def _coverage(xy):
    angles = np.sort(np.arctan2(xy[:,1],xy[:,0]))
    return float(np.max(np.diff(np.r_[angles,angles[0]+2*np.pi])))


def _circle(xy):
    origin = np.mean(xy,axis=0)
    centered = xy-origin
    design = np.c_[2*centered,np.ones(len(xy))]
    answer,_,rank,_ = np.linalg.lstsq(design,np.einsum('ij,ij->i',centered,centered),rcond=None)
    squared = answer[2]+np.dot(answer[:2],answer[:2])
    if rank<3 or squared<=0:
        return None
    return origin+answer[:2],float(np.sqrt(squared))


def fit_circle(points,tolerance):
    samples = np.asarray(points,float)
    centroid = samples.mean(axis=0)
    centered = samples-centroid
    # Covariance eigensystem supplies the plane; circle fitting happens in it.
    eigenvalues,basis = np.linalg.eigh(centered.T@centered)
    sizes = np.sqrt(np.maximum(eigenvalues,0))
    if sizes[1]<.002 or sizes[1]/sizes[2]<.2:
        raise ValueError('degenerate_boundary')
    plane = basis[:,[2,1]]
    xy = centered@plane
    circle = _circle(xy)
    if circle is None:
        raise ValueError('degenerate_boundary')
    center,radius = circle
    world = centroid+plane@center
    normal = basis[:,0]*(-1 if basis[2,0]<0 else 1)
    radial = np.linalg.norm(xy-center,axis=1)-radius
    residual = np.hypot((samples-world)@normal,radial)
    if radius<.005 or radius>.20 or _coverage(xy-center)>np.pi:
        raise ValueError('insufficient_boundary_coverage')
    if residual.max()>tolerance:
        raise ValueError('inconsistent_boundary')
    return dict(center_world=world.tolist(),radius_m=radius,normal_world=normal.tolist(),
                max_residual_m=float(residual.max()),samples=len(samples))


def _edge_shift(signal,offsets,distance):
    interior = np.arange(1,len(signal)-1)
    chosen = interior[(signal[1:-1]>=signal[:-2]) & (signal[1:-1]>signal[2:]) &
                      (signal[1:-1]>=8.) & (np.abs(offsets[1:-1])<=distance)]
    if not len(chosen):
        raise ValueError('boundary_not_supported_by_rgb')
    ranked = np.lexsort((-signal[chosen],np.abs(offsets[chosen])))
    i = chosen[ranked[0]]
    curvature = signal[i-1]-2*signal[i]+signal[i+1]
    fraction = 0. if abs(curvature)<1e-8 else (signal[i-1]-signal[i+1])/(2*curvature)
    return float(np.clip(offsets[i]+.25*fraction,-distance,distance))


def refine_pixels(image,pixels,distance):
    origin,diameters,degrees = cv2.fitEllipse(pixels.astype('float32'))
    radii = np.asarray(diameters)/2
    if radii.min()<2:
        raise ValueError('degenerate_image_boundary')
    angle = np.deg2rad(degrees)
    axes = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    metric = axes@np.diag(radii**-2)@axes.T
    normals = (pixels-origin)@metric
    lengths = np.linalg.norm(normals,axis=1)
    if np.any(lengths<1e-8):
        raise ValueError('degenerate_image_boundary')
    normals /= lengths[:,None]
    offsets = np.arange(-distance-1,distance+1.001,.25)
    locations = pixels[:,None,:]+normals[:,None,:]*offsets[None,:,None]
    if np.any(locations<0) or np.any(locations[...,0]>=image.shape[1]-1) or np.any(locations[...,1]>=image.shape[0]-1):
        raise ValueError('refinement_out_of_bounds')
    filtered = cv2.GaussianBlur(image.astype('float32'),(0,0),.6)
    profile = cv2.remap(filtered,locations[...,0].astype('float32'),locations[...,1].astype('float32'),cv2.INTER_LINEAR)
    slopes = np.abs(np.gradient(profile,.25,axis=1))
    shifts = [_edge_shift(signal,offsets,distance) for signal in slopes]
    return pixels+normals*np.asarray(shifts)[:,None],shifts


class HeightFit:
    def __init__(self,rays):
        self.rays = rays

    def evaluate(self,height):
        groups = []
        for origin,direction in self.rays:
            travel = (height-origin[2])/direction[:,2]
            if np.any(travel<=0):
                return np.inf,None,None
            groups.append(origin+travel[:,None]*direction)
        xy = np.concatenate(groups)[:,:2]
        circle = _circle(xy)
        if circle is None:
            return np.inf,None,None
        center,radius = circle
        residual = np.linalg.norm(xy-center,axis=1)-radius
        return float(np.mean(residual**2)),groups,residual

    def solve(self,zmin,zmax,tolerance):
        heights = np.linspace(zmin,zmax,501)
        errors = np.array([self.evaluate(z)[0] for z in heights])
        index = int(np.argmin(errors))
        if index==0 or index==500 or not np.isfinite(errors[index]):
            raise ValueError('height_outside_bracket')
        interval = heights[[index-1,index+1]].copy()
        for _ in range(40):
            left,right = interval@np.array([[2.,1.],[1.,2.]])/3
            if self.evaluate(left)[0]<self.evaluate(right)[0]:interval[1]=right
            else:interval[0]=left
        height = float(interval.mean())
        error,groups,residual = self.evaluate(height)
        if np.max(np.abs(residual))>tolerance:
            raise ValueError('inconsistent_multiview_boundary')
        if np.any(errors[np.abs(heights-height)>.01]<=error+.00025**2):
            raise ValueError('ambiguous_height')
        result = fit_circle(np.concatenate(groups),tolerance)
        if result['max_residual_m']>.1*result['radius_m']:
            raise ValueError('excessive_relative_boundary_error')
        center = np.asarray(result['center_world'])
        if any(_coverage(group[:,:2]-center[:2])>np.pi for group in groups):
            raise ValueError('insufficient_view_coverage')
        return dict(result,source='rgb_multiview_horizontal_circle',rms_residual_m=float(np.sqrt(error)))


def reconstruct(rays,zmin,zmax,tolerance):
    return HeightFit(rays).solve(zmin,zmax,tolerance)


def _view_rays(observation,name,selected,snap):
    pixels = np.asarray(selected,float)
    if pixels.ndim!=2 or pixels.shape[1]!=2 or not 6<=len(pixels)<=64 or not np.isfinite(pixels).all() or len(np.unique(pixels,axis=0))!=len(pixels):
        raise ValueError('invalid_pixels')
    source = CAMERAS[name]
    camera = observation['cameras'][source]
    gray = cv2.imdecode(np.frombuffer(observation['png'][source],np.uint8),cv2.IMREAD_GRAYSCALE)
    k = np.asarray(camera['intrinsics'],float);transform=np.asarray(camera['extrinsics_world'],float)
    if gray is None or k.shape!=(3,3) or transform.shape!=(4,4) or not np.isfinite(k).all() or not np.isfinite(transform).all() or min(k[0,0],k[1,1])<=0:
        raise ValueError('invalid_camera_data')
    rotation = transform[:3,:3]
    if not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-3):
        raise ValueError('invalid_camera_data')
    if np.any(pixels<0) or np.any(pixels[:,0]>=gray.shape[1]) or np.any(pixels[:,1]>=gray.shape[0]):
        raise ValueError('pixel_out_of_bounds')
    refinement = None
    if snap:
        pixels,shifts = refine_pixels(gray,pixels,snap)
        refinement = dict(pixels=pixels.tolist(),normal_shifts_px=shifts,max_shift_px=max(map(abs,shifts)))
    local = np.linalg.solve(k,np.c_[pixels,np.ones(len(pixels))].T)
    directions = (rotation@local).T
    if np.any(np.abs(directions[:,2])<1e-5):
        raise ValueError('parallel_ray')
    return (transform[:3,3],directions),refinement


def run(api,command,args):
    try:
        if command!='fit-rim':raise ValueError('invalid_command')
        views = json.loads(args['views'])
        lower,upper = float(args['zmin']),float(args['zmax'])
        tolerance,snap = float(args.get('tolerance',.003)),float(args.get('snap',4.))
        if not isinstance(views,dict) or not 2<=len(views)<=3 or not np.isfinite([lower,upper,tolerance,snap]).all() or not 0<=snap<=6 or not 0<upper-lower<=1 or not .0005<=tolerance<=.01:
            raise ValueError('invalid_arguments')
        observation = api.observe()
        rays,refinement = [],{}
        for name,marks in views.items():
            ray,detail = _view_rays(observation,name,marks,snap)
            rays.append(ray)
            if detail is not None:refinement[name]=detail
        origins = np.array([ray[0] for ray in rays])
        if np.max(np.linalg.norm(origins[:,None]-origins[None,:],axis=-1))<.03:
            raise ValueError('insufficient_baseline')
        result = reconstruct(rays,lower,upper,tolerance)
        return dict(result,plan_ok=True,plan_fail_reason=None,cameras=list(views),refinement=refinement,rgb_refined=bool(snap)),0
    except Exception as error:
        return dict(plan_ok=False,plan_fail_reason='geometry_fit_failed',plan_detail=str(error)),2
