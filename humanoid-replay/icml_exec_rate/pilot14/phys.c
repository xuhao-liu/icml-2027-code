// CPU physics for a few copies: `blocks` PD updates of `sub` steps each, one thread per copy
#include <mujoco/mujoco.h>
#include <string.h>
static mjModel* M; static mjData* D[256];
int init(const char* xml,double dt,int n){ char e[500]; M=mj_loadXML(xml,0,e,500); if(!M) return -1; M->opt.timestep=dt; for(int i=0;i<n;i++) D[i]=mj_makeData(M); return M->nq; }
void step(int n,double* q,double* v,double* w,const double* tgt,const double* kp,const double* kd,int blocks,int sub){
  int nq=M->nq,nv=M->nv,nu=M->nu;
  #pragma omp parallel for schedule(static,1)
  for(int i=0;i<n;i++){ mjData* d=D[i]; d->time=0; memcpy(d->qpos,q+i*nq,nq*8); memcpy(d->qvel,v+i*nv,nv*8); memcpy(d->qacc_warmstart,w+i*nv,nv*8);
    for(int b=0;b<blocks;b++){ for(int j=0;j<nu;j++) d->ctrl[j]=kp[j]*(tgt[i*nu+j]-d->qpos[7+j])-kd[j]*d->qvel[6+j]; for(int k=0;k<sub;k++) mj_step(M,d); }
    memcpy(q+i*nq,d->qpos,nq*8); memcpy(v+i*nv,d->qvel,nv*8); memcpy(w+i*nv,d->qacc_warmstart,nv*8); }
}