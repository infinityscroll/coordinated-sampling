// Simulation conditional on an emitted label. Simulate at most three marks
// of the inhomogeneous process after conditioning on target time. Integrate
// over the identity of the final mark conditional on this history.
#include <cmath>
#include <vector>
#include <algorithm>
#include <random>
#include <cstdint>

namespace {
struct Atom {double r,p,q;};
struct Row {
    std::vector<Atom> atoms;
    std::vector<double> cut,ratio,P,Q;
    double r,q;
    void init(const double* p,const double* w,int d,int i){
        q=w[i];r=p[i]/q;
        for(int j=0;j<d;j++)if(j!=i && w[j]>0)atoms.push_back({p[j]/w[j],p[j],w[j]});
        std::sort(atoms.begin(),atoms.end(),[](Atom a,Atom b){return a.r<b.r;});
        double u=0,v=0;
        for(auto a:atoms){
            ratio.push_back(a.r);
            cut.push_back(std::max(0.,v*a.r-u));
            u+=a.p; v+=a.q;
            P.push_back(u);Q.push_back(v);
        }
    }
    // Other labels have first arrivals t*(p_j/q_j)+Exp(q_j).
    double volume(double s,double t)const{
        auto pos=std::upper_bound(ratio.begin(),ratio.end(),s/t)-ratio.begin();
        return !pos?0.:std::max(0.,s*Q[pos-1]-t*P[pos-1]);
    }
    // Integral of the probability no new arrival of any kind occurs in (s,s+w].
    // Y=i has already arrived. In particular its repetitions have rate q.
    double idle(double s,double t,double prev) const {
        int j=std::upper_bound(ratio.begin(),ratio.end(),s/t)-ratio.begin();
        double rate=q+(j?Q[j-1]:0.), survival=1., val=0.;
        for(;j<int(ratio.size());j++){
            double at=ratio[j]*t;
            double elapsed=std::max(0.,q*(at-s)+t*cut[j]-prev);
            double next=std::exp(-elapsed);
            val+=(survival-next)/rate;
            if(next<1.e-16)return val;
            rate+=atoms[j].q;survival=next;
        }
        return val+survival/rate;
    }
    void runs(std::mt19937_64 &rng,int n,double* dest)const{
        std::exponential_distribution<double> exponential(1.);
        std::uniform_real_distribution<double> uniform;
        const int d=int(atoms.size());
        std::fill(dest,dest+20,0.);
        for(int v=0;v<n;v++){
            double t=0.;while(!t)t=exponential(rng);
            double first=t*r, ti=first;
            double next=0, intensity=0;
            int label=-1;
            auto fresh=[&](){
                if(d==0){next=INFINITY;return;}
                intensity+=exponential(rng);
                int j=std::upper_bound(cut.begin(),cut.end(),intensity/t)-cut.begin()-1;
                j=std::max(j,0);
                next=(intensity+t*P[j])/Q[j];
                label=std::lower_bound(Q.begin(),Q.begin()+j+1,uniform(rng)*Q[j])-Q.begin();
            };
            fresh();
            int cnt=0,seen[3]={-1,-1,-1};
            double mass=0.;
            for(int step=0;step<3;step++) {
                int who=ti<next?d:label;
                double s=std::min(ti,next);
                if(who==d){
                    cnt++;
                    ti+=exponential(rng)/q;
                    if(!step){dest[0]+=1.;dest[10]+=1.;}
                }else fresh();
                bool duplicate=false;
                for(int j=0;j<step;j++)duplicate|=seen[j]==who;
                if(!duplicate)mass+=who==d?q:atoms[who].q;
                seen[step]=who;
                double a=mass>=1?1.:-std::log(mass)/(1-mass);
                double base=volume(s,t), old,fixed;
                if(!cnt){
                    // The next possible i is its predetermined first arrival.
                    double wait=first-s;
                    double x=std::max(0.,volume(first,t)-base);
                    old=std::exp(-x);
                    fixed=wait<=a?std::exp(-std::max(0.,x-mass*wait)):0.;
                }else{
                    old=q*idle(s,t,base);
                    double hazard=std::max(0.,volume(s+a,t)-base-(mass-q)*a);
                    fixed=q/mass*std::exp(-hazard);
                }
                const int offset=(step+1)*(step+2)/2;
                for(int j=0;j<cnt;j++){
                    dest[offset+j]+=1.;dest[10+offset+j]+=1.;
                }
                dest[offset+cnt]+=old;
                dest[10+offset+cnt]+=fixed;
            }
        }
        for(int j=0;j<20;j++)dest[j]/=n;
    }
};
}
extern "C" int terminal(int count,int d,const double* w,const int*col,int n,
                         std::uint64_t seed,double*out){
    if(count<1 || d<1 || n<=0)return 1;
    std::mt19937_64 rng(seed);
    for(int j=0;j<count;j++,w+=2*d,out+=20){
        int i=col[j];
        if(i<0||i>=d || !(w[i]>0.))return j+1;
        if(w[d+i]==0.){std::fill_n(out,20,0.);continue;}
        Row row;
        row.init(w,w+d,d,i);
        row.runs(rng,n,out);
        for(int k=0;k<20;k++)
            if(!(out[k]>=-1.e-10 && out[k]<=1.+1.e-10))return j+1;
    }
    return 0;
}
