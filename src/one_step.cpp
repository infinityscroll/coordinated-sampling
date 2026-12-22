// All-token acceptance profiles for two iid samplers. See notes/INTEGRATION.md.
// Input is one probability row for each of p and q. The code normalizes each.
#include <algorithm>
#include <cmath>
#include <vector>
#include <numeric>
#include <limits>

namespace {
struct Item {int id;double p,q,r,D,Q;};

bool sorted_row(const double *p, const double *q, int n, std::vector<Item> &a){
    double ps=0.,qs=0.;
    for(int i=0;i<n;++i){
        if(!(p[i]>=0 && q[i]>=0))return false;
        ps+=p[i];qs+=q[i];
    }
    if(!(ps>0&&qs>0&&std::isfinite(ps)&&std::isfinite(qs)))return false;
    a.reserve(n);
    for(int i=0;i<n;++i) if(q[i]>0){
        double pi=p[i]/ps, qi=q[i]/qs,r=pi/qi;
        if(!(qi>0 && std::isfinite(r)))return false;
        a.push_back({i,pi,qi,r,0.,0.});
    }
    std::sort(a.begin(),a.end(),[](const Item& x,const Item& y){return x.r<y.r;});
    double D=0, Q=0,last=0,cd=0,cq=0;
    // Compensate summation to stabilize long tails with a large first atom.
    for(auto& x:a){
        double step=(x.r-last)*Q - cd, total=D+step;
        cd=(total-D)-step;
        x.D=D=total;
        double delta=x.q-cq;
        total=Q+delta;
        cq=(total-Q)-delta;
        x.Q=Q=total;
        last=x.r;
    }
    return true;
}
}
extern "C" int match_all(int n,int k,const double *p,const double *q,double h,
                         double *gls,double *mpfr){
    if(n<1||k<1||k>16||!(h>=.01&&h<=.22))return 1;
    std::fill_n(gls,n,0.);
    std::fill_n(mpfr,n,0.);
    std::vector<Item>a;
    if(!sorted_row(p,q,n,a))return 2;
    const int m=int(a.size());
    for(const auto& x:a)if(x.p>0){
        mpfr[x.id]=x.D==0 ? 1. : -std::expm1(-k*std::log1p(1./x.D));
    }
    // Common target time divided by k has distribution Exp(k).
    for(int l=int(std::floor(-42/h));l<=int(std::ceil(4/h));++l){
        double t=std::exp(l*h),scale=t/k,mass=h*t*std::exp(-t);
        double integral=0., after=0.;
        for(int j=m-1;j>=0;--j){
            const auto& x=a[j];
            if(x.p==0)break;
            double now=std::exp(-x.D*scale);
            integral+=std::max(0.,now-after)/x.Q;
            double b=x.q*integral;
            double success=now;
            for(int r=1;r<k;r++)success+=(1-success)*b;
            gls[x.id]+=success*mass;
            after=now;
        }
    }
    return 0;
}
