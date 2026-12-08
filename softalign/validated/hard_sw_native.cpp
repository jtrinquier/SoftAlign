// Explicit path of SoftAlign's recovered three-state affine recurrence.
// See hard_sw.py/hard_sw_reference.py for provenance and two-match sink.
// IEEE double, first maximum wins; no fast-math or reassociation.
#include <vector>
#include <limits>
#include <algorithm>
#include <cmath>
extern "C" int decode(const double* x, int n, int m, double gap, double opening, int* pairs, double* score) {
  if(n<2 || m<2 || !std::isfinite(gap) || !std::isfinite(opening)) return -1;
  for(int k=0;k<n*m;k++) if(!std::isfinite(x[k])) return -1;
  const int w=m-1;
  std::vector<double> h((n-1)*w*3,-std::numeric_limits<double>::infinity());
  std::vector<int> prev(h.size(),-1);
  auto at=[w](int i,int j,int s){return (i*w+j)*3+s;};
  for(int i=0;i<n-1;i++) for(int j=0;j<m-1;j++) {
    double v=-std::numeric_limits<double>::infinity(); int best=0;
    if(i && j) for(int s=0;s<3;s++) if(h[at(i-1,j-1,s)]>v) {v=h[at(i-1,j-1,s)];best=s;}
    if(0>v){v=0;best=3;}
    h[at(i,j,0)]=v+x[i*m+j]; prev[at(i,j,0)]=best;
    if(j) {
      v=h[at(i,j-1,0)]+opening; best=0;
      double r=h[at(i,j-1,1)]+gap; if(r>v){v=r;best=1;}
      h[at(i,j,1)]=v;prev[at(i,j,1)]=best;
    }
    if(i) {
      v=h[at(i-1,j,0)]+opening;best=0;
      for(int s=1;s<3;s++){double d=h[at(i-1,j,s)]+(s==2?gap:opening);if(d>v){v=d;best=s;}}
      h[at(i,j,2)]=v;prev[at(i,j,2)]=best;
    }
  }
  double v=-std::numeric_limits<double>::infinity(); int bi=0,bj=0,bs=0;
  for(int i=0;i<n-1;i++) for(int j=0;j<m-1;j++) for(int s=0;s<3;s++) {
    double z=h[at(i,j,s)]+x[(i+1)*m+j+1];if(z>v){v=z;bi=i;bj=j;bs=s;}
  }
  *score=v; int count=1; pairs[0]=bi+1;pairs[1]=bj+1;
  while(true){
    int prior=prev[at(bi,bj,bs)];
    if(bs==0){pairs[2*count]=bi;pairs[2*count+1]=bj;count++;if(prior==3)break;bi--;bj--;}
    else if(bs==1)bj--;else bi--;
    bs=prior;if(bi<0 || bj<0 || bs<0 || count>std::min(n,m))return -2;
  }
  for(int k=0;k<count/2;k++) for(int s=0;s<2;s++) std::swap(pairs[2*k+s],pairs[2*(count-1-k)+s]);
  return count;
}
