"""Ideal source positions with power-conserving subpixel deposition."""
import numpy as np
from src.optics import get_star_positions,validate_source_powers
def angular_to_pixel(position,grid):
    x=grid.x.shaped[0,:]; y=grid.y.shaped[:,0]
    return (position[0]-x[0])/(x[1]-x[0]),(position[1]-y[0])/(y[1]-y[0])
def deposit_point_source(image,pixel_x,pixel_y,power):
    x,y=pixel_x,pixel_y
    if not (0<=x<=image.shape[1]-1 and 0<=y<=image.shape[0]-1 and np.isfinite(power) and power>=0): raise ValueError('Invalid source')
    i,j=int(np.floor(x)),int(np.floor(y)); dx,dy=x-i,y-j
    for xx,yy,w in [(i,j,(1-dx)*(1-dy)),(i+1,j,dx*(1-dy)),(i,j+1,(1-dx)*dy),(i+1,j+1,dx*dy)]:
        if w: image[yy,xx]+=power*w
    return image
def generate_ground_truth_cube(c,grid,w,a,b):
    w,a,b=validate_source_powers(c,w,a,b)
    cube=np.zeros((len(w),c.image_pixels,c.image_pixels))
    # Spatial templates are reused across spectral bands.
    for pos,power in zip(get_star_positions(c),(a,b)):
        if pos is None: continue
        template=np.zeros(cube.shape[-2:])
        deposit_point_source(template,*angular_to_pixel(pos,grid),1.)
        cube+=power[:,None,None]*template
    return cube.astype(np.float32)
