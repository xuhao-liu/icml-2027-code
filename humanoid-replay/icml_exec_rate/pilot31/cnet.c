// HoloMotion v2.0 for a few robots, one thread per robot. All matrices row-major [out,in] except the experts [in,out].
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <omp.h>
typedef const float* F;
static inline void mv(F W,F b,F x,int o,int n,float*y){ int i=0; for(;i+4<=o;i+=4){ F a=W+(size_t)i*n,c=a+n,d=c+n,e=d+n; float s0=0,s1=0,s2=0,s3=0;
#pragma omp simd reduction(+:s0,s1,s2,s3)
  for(int j=0;j<n;j++){s0+=a[j]*x[j];s1+=c[j]*x[j];s2+=d[j]*x[j];s3+=e[j]*x[j];} y[i]=s0;y[i+1]=s1;y[i+2]=s2;y[i+3]=s3;} for(;i<o;i++){F a=W+(size_t)i*n;float s=0;
#pragma omp simd reduction(+:s)
  for(int j=0;j<n;j++)s+=a[j]*x[j]; y[i]=s;} if(b)for(i=0;i<o;i++)y[i]+=b[i]; }
static inline void vm(F W,F x,int n,int o,float*y){ memset(y,0,o*4); for(int i=0;i<n;i+=4){ F a=W+(size_t)i*o,b=a+o,c=b+o,d=c+o; float p=x[i],q=x[i+1],r=x[i+2],s=x[i+3];
#pragma omp simd
  for(int j=0;j<o;j++) y[j]+=p*a[j]+q*b[j]+r*c[j]+s*d[j]; } }
static inline void silu(float*x,int n){
#pragma omp simd
  for(int i=0;i<n;i++) x[i]=x[i]/(1.f+expf(-x[i])); }
static inline void rms(F x,F w,int n,float*y){ float s=0;
#pragma omp simd reduction(+:s)
  for(int i=0;i<n;i++) s+=x[i]*x[i]; s=1.f/sqrtf(s/n+1e-6f);
#pragma omp simd
  for(int i=0;i<n;i++) y[i]=x[i]*s*w[i]; }
// p: 0 mean,1 1/std,2 oe0,3 oe0b,4 oe2,5 oe2b,6 re0,7 re0b,8 re2,9 re2b,10 norm1,11 Wq,12 qn,13 Wkv,14 kn,15 Wg(8,512),16 Wo,17 norm2,18 sh_up,19 sh_upb,20 sh_dn,21 sh_dnb,22 router(1024,512),23 half[1024,512,512],24 down[1024,256,512],25 normf,26 a0,27 a0b,28 a2,29 a2b,30 cos,31 sin
void net(int nt,int n,F*p,const long*idx,F obs,float*K,float*V,long*T,float*out){
  #pragma omp parallel for num_threads(nt) schedule(static,1)
  for(int r=0;r<n;r++){
    static __thread float x[1378],xi[655],a[2048],h[512],g[512],z[512],q[512],kv[512],o[512],u[512],m[512],lo[1024],y[512],w[512],f[512]; F ob=obs+r*1378; long t=T[r]; float *Kr=K+(size_t)r*8192,*Vr=V+(size_t)r*8192;
    for(int i=0;i<1378;i++){ float v=(ob[i]-p[0][i])*p[1][i]; x[i]=v>10?10:v<-10?-10:v; } for(int i=0;i<655;i++) xi[i]=x[idx[i]];
    mv(p[2],p[3],x,2048,1378,a); silu(a,2048); mv(p[4],p[5],a,512,2048,h); mv(p[6],p[7],xi,2048,655,a); silu(a,2048); mv(p[8],p[9],a,512,2048,g);
    rms(h,p[10],512,z); mv(p[11],0,z,512,512,q); mv(p[13],0,z,512,512,kv); F co=p[30]+t*64,si=p[31]+t*64; float b[64],gate[8]; int s=t%32;
    for(int i=0;i<8;i++){ rms(q+64*i,p[12],64,b); for(int j=0;j<32;j++){ q[64*i+j]=b[j]*co[j]-b[j+32]*si[j]; q[64*i+j+32]=b[j+32]*co[j+32]+b[j]*si[j+32]; } }
    for(int i=0;i<4;i++){ rms(kv+64*i,p[14],64,b); float*d=Kr+(s*4+i)*64; for(int j=0;j<32;j++){ d[j]=b[j]*co[j]-b[j+32]*si[j]; d[j+32]=b[j+32]*co[j+32]+b[j]*si[j+32]; } memcpy(Vr+(s*4+i)*64,kv+256+64*i,256); }
    int nv=t+1<32?t+1:32; mv(p[15],0,z,8,512,gate); memset(o,0,2048);
    for(int i=0;i<8;i++){ float at[32],mx=-1e30f,su=0; for(int k=0;k<nv;k++){ F d=Kr+(k*4+i/2)*64; float c=0; for(int j=0;j<64;j++) c+=q[64*i+j]*d[j]; at[k]=c/8; if(at[k]>mx)mx=at[k]; } for(int k=0;k<nv;k++){at[k]=expf(at[k]-mx);su+=at[k];} float G=1.f/(1.f+expf(-gate[i])); for(int k=0;k<nv;k++){ F d=Vr+(k*4+i/2)*64; float c=at[k]/su*G; for(int j=0;j<64;j++) o[64*i+j]+=c*d[j]; } }
    mv(p[16],0,o,512,512,y); for(int j=0;j<512;j++) h[j]+=y[j]; T[r]=t+1;
    rms(h,p[17],512,z); mv(p[18],p[19],z,512,512,u); silu(u,256); for(int j=0;j<256;j++) u[j]*=u[j+256]; mv(p[20],p[21],u,512,256,m);
    mv(p[22],0,g,1024,512,lo); int e0=0,e1=-1; for(int i=1;i<1024;i++){ if(lo[i]>lo[e0]){e1=e0;e0=i;} else if(e1<0||lo[i]>lo[e1]) e1=i; } float c1=1.f/(1.f+expf(lo[e1]-lo[e0])); int ee[2]={e0,e1}; float cc[2]={c1,1-c1};
    for(int k=0;k<2;k++){ vm(p[23]+(size_t)ee[k]*262144,z,512,512,w); silu(w,256); for(int j=0;j<256;j++) w[j]*=w[j+256]; vm(p[24]+(size_t)ee[k]*131072,w,256,512,y); for(int j=0;j<512;j++) m[j]+=cc[k]*y[j]; }
    for(int j=0;j<512;j++) h[j]+=m[j]; rms(h,p[25],512,f); mv(p[26],p[27],f,512,512,a); silu(a,512); mv(p[28],p[29],a,29,512,out+r*29);
  }
}
