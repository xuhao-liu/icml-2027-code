// one control step (nsub PD updates of nphys physics steps) for n robots on nt threads
#include <mujoco/mujoco.h>
#include <omp.h>
#include <string.h>
void steps(const mjModel* m, mjData** D, int nt, int n, int nsub, int nphys, int lat, double* q, double* v, double* w, const double* tg, const double* to, const double* kp, const double* kd, const double* tq){
  int nq=m->nq,nv=m->nv,nu=m->nu;
  #pragma omp parallel for num_threads(nt) schedule(dynamic,1)
  for(int i=0;i<n;i++){
    mjData* d=D[omp_get_thread_num()]; double *Q=q+i*nq,*V=v+i*nv,*A=w+i*nv; const double *T=tg+i*nu,*O=to+i*nu;
    memcpy(d->qpos,Q,nq*sizeof(double)); memcpy(d->qvel,V,nv*sizeof(double)); memcpy(d->qacc_warmstart,A,nv*sizeof(double));
    for(int s=0;s<nsub;s++){
      for(int j=0;j<nu;j++){ double u=kp[j]*((s<lat?O[j]:T[j])-d->qpos[7+j])-kd[j]*d->qvel[6+j]; if(tq){ if(u>tq[j])u=tq[j]; if(u<-tq[j])u=-tq[j]; } d->ctrl[j]=u; }
      for(int p=0;p<nphys;p++) mj_step(m,d);
    }
    memcpy(Q,d->qpos,nq*sizeof(double)); memcpy(V,d->qvel,nv*sizeof(double)); memcpy(A,d->qacc_warmstart,nv*sizeof(double));
  }
}