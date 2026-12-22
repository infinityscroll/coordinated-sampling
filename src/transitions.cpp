// Survivor counts conditional on a specified target draw, widths 1 to 8.
// See notes/INTEGRATION.md for the formula and quadrature error in real arithmetic.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <vector>

namespace {
constexpr int K=8, W=K+1;
struct Law {
    double t[W][W]{};
    void save(double *dest)const{
        for(int b=1;b<=K;b++)
            for(int m=1;m<=b;m++)
                dest[(b-1)*b/2 + m-1]=t[b][m];
    }
};
struct Knot {double delta,weight;};
struct Axis {double u,v;};
struct Atom {double r,q;};

struct Formula {
    double qi, D=0; // q(i), B(p_i/q_i)
    std::vector<Knot> knots;
    Law pr;
    void segment(Axis lo, Axis hi, double measure){
        // Positive Gauss rule for a polynomial of degree <=6 in [0,1].
        constexpr double x[4]={.0694318442029737124,.3300094782075718676,
                                 .6699905217924281324,.9305681557970262876};
        constexpr double w[4]={.1739274225687269287,.3260725774312730713,
                                 .3260725774312730713,.1739274225687269287};
        for(int j=0;j<4;++j) {
            double u=(1-x[j])*lo.u+x[j]*hi.u;
            double v=(1-x[j])*lo.v+x[j]*hi.v;
            double base=measure*w[j];
            for(int m=2;m<=K;++m){
                double term=base*(m-1);
                for(int b=m;b<=K;++b) {
                    pr.t[b][m]+=term;
                    term*=v*b/(b-m+1);
                }
                base*=u;
            }
        }
    }
    bool build(const double*p,const double*q,int n,int i){
        double ps=0, qs=0;
        for(int j=0;j<n;j++){
            if(!(p[j]>=0 && q[j]>=0))return false;
            ps+=p[j];qs+=q[j];
        }
        if(!(std::isfinite(ps)&&std::isfinite(qs)&&ps>0&&qs>0&&p[i]>0))return false;
        qi=q[i]/qs;
        if(qi==0)return true;
        const double r=(p[i]/ps)/qi;
        if(!std::isfinite(r))return false;
        std::vector<Atom> waiting;
        waiting.reserve(n);
        double active=0;
        for(int j=0;j<n;++j) if(j!=i && q[j]>0){
            double a=p[j]/ps, b=q[j]/qs;
            if(a<=r*b) {
                active+=b;
                D+=std::max(0.,r*b-a);
            }else{
                double delta=a/b-r;
                if(!std::isfinite(delta))return false;
                waiting.push_back({std::max(0.,delta),b});
            }
        }
        if(!std::isfinite(D))return false;
        std::sort(waiting.begin(),waiting.end(),[](Atom a,Atom b){return a.r<b.r;});
        double last=0, extra=0;
        Axis z{0,D/(1+D)};
        double norm=1+D;
        for(auto [d,b]:waiting){
            double width=d-last;
            double flanks=active+qi;
            extra+=active*width;
            double t1=qi*d, denom=1+D+extra+t1;
            if(!std::isfinite(denom))return false;
            Axis next{t1/denom,(D+extra)/denom};
            segment(z,next, (qi*width/denom)/norm);
            knots.push_back({extra+t1,(qi/flanks)*(b/(flanks+b))});
            z=next;
            last=d; norm=denom; active+=b;
        }
        segment(z,{qi, std::max(0.,1-qi)},qi/norm);
        double one=1/(1+D), miss=D/(1+D);
        for(int b=1;b<=K;b++){
            pr.t[b][1]=pr.t[b-1][1]*miss+one;
            for(int m=2;m<b;m++)pr.t[b][m]+=pr.t[b-1][m];
        }
        return true;
    }
    Law gls(double h) const {
        Law result;
        if(qi==0)return result;
        // t is the unscaled minimum of b target times, density b exp(-b t).
        for(int l=int(std::floor(-42/h));l<=int(std::ceil(4/h));++l){
            double t=std::exp(l*h), a=std::exp(-D*t);
            if(a==0)continue;
            double b=qi;
            for(auto z:knots)b+=z.weight*(-std::expm1(-z.delta*t));
            b=std::min(1.,b*a);
            // Given the first target row, one Bernoulli(a) and k-1 Bernoulli(b).
            // Update tails of the count directly by a positive recurrence.
            double tails[W]={1,a};
            double base=std::exp(-t),measure=h*t*base;
            for(int n=1;n<=K;n++){
                double mass=measure*n;
                for(int m=1;m<=n;m++) result.t[n][m]+=mass*tails[m];
                if(n<K)for(int m=n+1;m>=1;m--)
                    tails[m]=tails[m]*(1-b)+b*tails[m-1];
                measure*=base;
            }
        }
        return result;
    }
};
}

extern "C" int survive(int count,int n,const double *weights,const int *cols,
                       double h,double *out){
    if(n<1 || count<0 || !(h>=0.001 && h<=0.2))return -1;
    for(int l=0;l<count;++l){
        int i=cols[l];
        Formula form{};
        if(i<0||i>=n||!form.build(weights,weights+n,n,i))return l+1;
        form.gls(h).save(out);
        form.pr.save(out+K*(K+1)/2);
        weights+=2*n; out+=K*(K+1);
    }
    return 0;
}
