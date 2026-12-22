// Tail probabilities for a specified target token conditional on its draw.
// x = processed target time, s = processed proposal cutoff time for the mth
// copy of the conditioning label. All other first exponential clocks have
// threshold p_j*x, with independent exponential residuals. See notes/GAMMA.md.
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstddef>

namespace {
constexpr int K=4;
struct Atom {double p,q;};

// Convolve with one other count distribution, discarding all terms > degree.
inline void add(double *a, int degree, double lambda, double cut) {
    if(lambda<=cut)return;
    double c=lambda-cut, prob[4];
    prob[0]=std::exp(-c);
    // Small c can hide mass lost in 1-exp(-c), use expm1 there.
    double left=c<.1 ? -std::expm1(-c) : 1-prob[0];
    double term=prob[0];
    int m=0;
    while(m<degree && left>0) {
        ++m;
        term*=lambda/m;
        prob[m]=std::min(left,term);
        left-=prob[m];
    }
    for(int j=degree;j>=0;j--) {
        double v=a[j]*prob[0];
        for(int ell=1;ell<=std::min(j,m);ell++)v+=prob[ell]*a[j-ell];
        a[j]=v;
    }
}
inline void poisson(double *a,int degree,double rate){
    a[0]=std::exp(-rate);
    for(int j=1;j<=degree;j++)a[j]=a[j-1]*(rate/j);
}
}

// w is a panel (n,2,d), t and wt are quadrature nodes/weights for
// Exp(1), times is (n,3,nodes) gamma inverse *before* division by q_i.
extern "C" int qtail(int n,int d,const double*w,const int*col,int nodes,
                      const double*t,const double*wt,const double*times,double*out) {
    std::vector<Atom> a;
    a.reserve(d);
    for(int b=0;b<n;b++,w+=2*d,times+=3*nodes,out+=K*(K+1)/2){
        const double *p=w,*q=w+d;
        int i=col[b];
        if(i<0||i>=d||!(p[i]>0))return b+1;
        std::fill(out,out+K*(K+1)/2,0.);
        if(!q[i])continue;
        a.clear();
        for(int j=0;j<d;j++) if(i!=j && q[j]>0) a.push_back({p[j],q[j]});
        for(int m=1;m<=K;m++) {
            int degree=K-m;
            for(int h=0;h<nodes;h++){
                double x=t[h];
                double s=(m==1?p[i]*x:times[(m-2)*nodes+h])/q[i];
                if(!(s>0 && std::isfinite(s)))return b+1;
                double z[4]={1.,0,0,0};
                if(!degree){
                    double c=0;
                    for(auto j:a)c+=std::max(0.,j.q*s-j.p*x);
                    z[0]=std::exp(-c);
                }else{
                    for(auto j:a)add(z,degree,j.q*s,j.p*x);
                }
                double cumul=0;
                for(int k=m;k<=K;k++){
                    cumul+=z[k-m];
                    out[(k-1)*k/2+m-1]+=wt[h]*cumul;
                }
            }
        }
    }
    return 0;
}

// Hit probability for any location on the sorted likelihood-ratio curve.
// Unretained competitors have ordinary Poisson clocks. D and atom ratios
// are supplied already normalized. Aggregate the tail into a single rate.
extern "C" int qhits(int n,int d,const double*data,const double*r,
                      const double*D,int nodes,const double*xs,const double*wt,double*out){
    std::vector<Atom> active;
    active.reserve(d);
    for(int i=0;i<n;i++) {
        const double norm=1+D[i];
        if(!(r[i]>=0 && norm>=1 && std::isfinite(norm)))return i+1;
        double tail=D[i];
        active.clear();
        for(int j=0;j<d;j++){
            double q=data[2*j+1]*r[i],p=data[2*j];
            if(q>p){
                tail-=q-p;
                active.push_back({p/norm,q/norm});
            }
        }
        if(tail< -1.e-10*norm)return i+1;
        tail=std::max(0.,tail/norm);
        double s[K]={};
        for(int h=0;h<nodes;h++){
            double x=xs[h],prob[4];
            poisson(prob,3,tail*x);
            for(auto a:active)add(prob,3,a.q*x,a.p*x);
            double mass=wt[h]*std::exp(-x/norm)/norm, accum=0;
            for(int j=0;j<K;j++){
                accum+=prob[j];
                s[j]+=mass*accum;
            }
        }
        std::copy(s,s+K,out+K*i);
    }
    return 0;
}
