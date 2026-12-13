import numpy as np
from PIL import Image
def _a(i): return np.array(i) if isinstance(i, Image.Image) else np.asarray(i)
def binarize_mask(mask):
    m=_a(mask)
    if m.ndim==3: m=m[:,:,0]
    return (m>127).astype(np.uint8)*255
def protect_subject(mask, bbox, pad=20):
    m=binarize_mask(mask).copy()
    if bbox is None: return m
    h,w=m.shape; x0,y0,x1,y1=bbox
    m[max(0,int(y0)-pad):min(h,int(y1)+pad), max(0,int(x0)-pad):min(w,int(x1)+pad)]=0
    return m
def hard_paste(original, inpainted, mask):
    o=_a(original).astype(np.uint8); i=_a(inpainted).astype(np.uint8)
    m=binarize_mask(mask)>127
    if o.shape[:2]!=i.shape[:2]:
        i=np.array(Image.fromarray(i).resize((o.shape[1],o.shape[0]),Image.LANCZOS))
    r=o.copy(); r[m]=i[m]
    return Image.fromarray(r)
