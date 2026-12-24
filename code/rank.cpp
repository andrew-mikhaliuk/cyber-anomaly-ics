// Weighted step AP and trapezoidal PR area, grouping tied scores before integration.
extern "C" void rankboot(int n,int b,int reps,int *groups,int *truth,int *end,int *weights,double *out){
#pragma omp parallel for num_threads(3)
 for(int t=0;t<reps;t++){
  int *w=weights+t*b, pos=0,total=0,d=0,k=0;
  double prev=1,ap=0,tr=0;
  for(int i=0;i<n;i++){
   int v=w[groups[i]]; d+=v*truth[i];k+=v;
   if(end[i] && k){
    pos+=d;total+=k;double pr=double(pos)/total;
    ap+=d*pr;tr+=d*(prev+pr)*.5;prev=pr;d=0;k=0;
   }
  }
  out[2*t]=ap/pos;out[2*t+1]=tr/pos;
 }
}
