import numpy as np,subprocess as sp,glob,sys
names=dict(x.strip().split(' ',1) for x in open('names'))
x=np.frombuffer(sp.check_output(['ffmpeg','-v','error','-i',sys.argv[1],'-vf','fps=12,crop=60:70:312:190,scale=1:1:flags=area','-pix_fmt','rgb24','-f','rawvideo','-']),'u1').reshape(-1,3).astype(float)
print(len(x),x[::24].astype(int).tolist())
def score(a,b):
 a=a-a.mean(0); n=len(a)
 s=np.vstack([np.zeros(3),np.cumsum(b,0)]);q=np.vstack([np.zeros(3),np.cumsum(b*b,0)])
 v=q[n:]-q[:-n]-(s[n:]-s[:-n])**2/n
 return np.mean(np.array([np.correlate(d,c,'valid') for c,d in zip(a.T,b.T)]).T/np.sqrt(np.maximum(v,1)*(a*a).sum(0)),1)
out=[]
for f in glob.glob('sig/*.npy'):
 y=np.load(f).astype(float).mean((1,2))
 best=(-2,)
 for rate in [1]:
  a=x[np.round(np.arange(0,len(x)-.51,1/rate)).astype(int)]
  if len(y)<len(a):continue
  c=score(a,y)*.6+score(a[2:]-a[:-2],y[2:]-y[:-2])*.4
  i=c.argmax();best=max(best,(round(float(c[i]),3),rate,round(float(i)/12,2)))
 if len(best)>1:out.append((*best,names[f[4:-4]]))
print(len(out),sorted(out,reverse=True)[:6])
