"""Turns the raw renders in figures/img into the cropped images used by the .tex files."""
import os, numpy as np
from PIL import Image
D='figures/img/'
def white(n):
    im=Image.open(D+n+'.png')
    if im.mode=='RGBA': bg=Image.new('RGB',im.size,'white'); bg.paste(im,mask=im.split()[3]); return bg
    return im.convert('RGB')
for n in ('a','b','c0','c1','c2','c3'):
    if os.path.exists(D+n+'.png'): white(n).save(D+n+'_w.png')
for n in ('cone0','cone_B','cone_da','cone_lag','tr_a','tr_b'):
    if os.path.exists(D+n+'.png'):
        im=white(n); y,x=np.where(np.array(im).min(2)<250); im.crop((x.min()-4,y.min()-4,x.max()+4,y.max()+4)).save(D+n+'_t.png')
for n in ('NH3','CH4','PF3'):
    if os.path.exists(D+'m_%s.png'%n): im=white('m_'+n); w,h=im.size; im.crop((w//10,h//10,w-w//10,h-h//10)).save(D+'mc_%s.png'%n)
