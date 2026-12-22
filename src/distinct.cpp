// Conditional rank of the target winner among four distinct proposals.
// Independent direct-product and moment-based evaluation. The latter keeps
// all labels. The quadrature bound does not enclose floating point error.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <limits>
namespace {
constexpr int N=32;
constexpr double cap=48.;
struct Atom {double q,p,r; int id;};
struct Nodes {
    struct Node{double x,w;};
    std::vector<Node> pts;
    explicit Nodes(double step){
        for(int l=int(std::floor(-32/step));l*step<=std::log(52.0);++l){
            double t=std::exp(l*step);
            pts.push_back({t,t*step});
        }
    }
};
struct Moment {
    double w[N+1][N+1]{}, corr[N+1][N+1]{};
    double choose[N+1][N+1]{}, invfact[N+1]{};
    bool any=false;
    Moment(){
        invfact[0]=1; choose[0][0]=1;
        for(int d=1;d<=N;++d){
            choose[d][0]=1;
            for(int l=1;l<=d;++l)choose[d][l]=choose[d-1][l-1]+choose[d-1][l];
            invfact[d]=invfact[d-1]/d;
        }
    }
    void add(double u,double v){
        // u=q/residual after deleting the three largest weights, v=p
        any=true;
        double pp[N+1]; pp[0]=1;
        for(int l=1;l<=N;++l)pp[l]=pp[l-1]*v;
        double qp=1;
        for(int a=0;a<=N;++a){
            for(int d=std::max(1,a);d<=N;++d){
                double diff=qp*pp[d-a]-corr[d][a],total=w[d][a]+diff;
                corr[d][a]=(total-w[d][a])-diff;
                w[d][a]=total;
            }
            qp*=u;
        }
    }
    void evaluate(double x,double y,double* c)const{
        double px[N+1],py[N+1];
        px[0]=py[0]=1;
        for(int d=1;d<=N;++d){
            px[d]=px[d-1]*x; py[d]=-py[d-1]*y;
            double s=0;
            for(int l=0;l<=d;++l)s+=choose[d][l]*w[d][l]*(px[l]*py[d-l]);
            c[d]=std::max(0.,s)*invfact[d];
        }
    }
};
inline void add_clock(double z,double *p){
    double b=std::exp(-z), v=-std::expm1(-z);
    for(int j=3;j>0;--j)p[j]=b*p[j]+v*p[j-1];
    p[0]*=b;
}
double value(const Nodes &grid, double l,const double*c,const std::vector<double>&big){
    double ans=0;
    for(auto [t,h]:grid.pts){
        double p[4]={1.,0,0,0};
        if(c && c[1]>0){
            double a=0,b=0,d=0;
            for(int j=N;j>=1;--j){
                a=(a+c[j])*t;
                b=(b+c[j])*(2*t);
                d=(d+c[j])*(3*t);
            }
            double v=b-2*a, z=d-3*b+3*a;
            p[0]=std::exp(-t*c[1]);
            p[1]=a*p[0];
            p[2]=std::max(0.,(a*a-v)*p[0]*.5);
            p[3]=std::max(0.,(a*a*a-3*a*v+2*z)*p[0]/6.);
        }
        for(double u:big)add_clock(u*t,p);
        ans+=h*l*std::exp(-l*t)*((p[0]+p[1])+(p[2]+p[3]));
    }
    return ans;
}
}
extern "C" int distinct4(int n,const double*p,const double*q,double step,int direct,double *out){
    if(n<1 || !(step>=.02 && step<=.19))return 1;
    std::vector<Atom>a;
    double ps=0,qs=0;
    for(int j=0;j<n;j++){
        if(!(q[j]>=0&&p[j]>=0))return 1;
        ps+=p[j]; qs+=q[j];
    }
    if(!(ps>0&&qs>0&&std::isfinite(ps)&&std::isfinite(qs)))return 1;
    std::fill_n(out,n,0.);
    for(int j=0;j<n;j++)if(q[j]>0){
        double v=q[j]/qs, u=p[j]/ps;
        if(!(v>0&&std::isfinite(u/v)))return 1;
        a.push_back({v,u,u/v,j});
    }
    if(a.size()<=4){for(auto x:a)if(x.p>0)out[x.id]=1;return 0;}
    std::sort(a.begin(),a.end(),[](Atom u,Atom v){return u.q>v.q;});
    double s0=0;
    for(int j=int(a.size())-1;j>=3;--j)s0+=a[j].q;
    std::sort(a.begin(),a.end(),[](Atom u,Atom v){return u.r<v.r;});
    Nodes grid(step);
    Moment moments;
    std::vector<Atom>heavy;
    std::vector<double>rates;
    for(auto x:a){
        if(x.p>0 && (direct<2 || direct==x.id+2)){
            double z=x.r*s0;
            double l=1/std::max(1.,z), r=l*x.r;
            if(!(l>0))return 1;
            double c[N+1]{};
            if(moments.any)moments.evaluate(l*z,l,c);
            rates.clear();
            for(auto y:heavy)rates.push_back(std::max(0.,r*y.q-l*y.p));
            if(heavy.size()<4 && !moments.any)out[x.id]=1;
            else out[x.id]=value(grid,l,moments.any?c:nullptr,rates);
        }
        if(direct || x.q*cap>=s0)heavy.push_back(x);
        else moments.add(x.q/s0,x.p);
    }
    return 0;
}
