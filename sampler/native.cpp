// CPU-only minimal heap sampler. With mode 0, use independent
// exponential increments. With mode 1, use one quantile per label.
// Only the first k positive first arrivals can contribute.
// Requires Boost.Math headers, C++17. No model or global RNG state.
#include <boost/math/special_functions/gamma.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {
using policy = boost::math::policies::policy<boost::math::policies::promote_double<false>>;
struct Point {
    double t;
    int id;
    int level;
    bool operator<(Point b)const {return t<b.t || (t==b.t && id<b.id);}
};
struct First {bool operator()(Point x,Point y)const {return y<x;}};
inline double next_gamma(int m,double exp){
    if(exp<=.6931471805599453)
        return boost::math::gamma_p_inv(double(m),-std::expm1(-exp),policy{});
    return boost::math::gamma_q_inv(double(m),std::exp(-exp),policy{});
}
}

extern "C" int race_rows(int n,int v,int k,int mode,const double*q,const double*e,
                         const double*repeats,int*out){
    if(v<=0 || k<=0 || k>1000000 || n<0 || mode<0 || mode>1 || !q || !e || !out || (!mode && !repeats))return -1;
    try{
        std::vector<Point> heap;
        heap.reserve(std::min(k,v));
        for(int b=0;b<n;b++,q+=v,e+=v,out+=k){
            heap.clear();
            for(int j=0;j<v;j++){
                if(!(q[j]>=0. && std::isfinite(q[j]) && e[j]>0. && std::isfinite(e[j])))return b+1;
                if(q[j]>0.){
                    Point p{e[j]/q[j],j,1};
                    if(int(heap.size())==k){
                        if(!(p<heap[0]))continue;
                        std::pop_heap(heap.begin(),heap.end());
                        heap.pop_back();
                    }
                    heap.push_back(p);
                    std::push_heap(heap.begin(),heap.end());
                }
            }
            if(heap.empty())return b+1;
            std::make_heap(heap.begin(),heap.end(),First{});
            for(int l=0;l<k;l++) {
                std::pop_heap(heap.begin(),heap.end(),First{});
                auto &z=heap.back();
                if(!std::isfinite(z.t))return b+1;
                out[l]=z.id;
                if(l==k-1)break;
                const int m=++z.level;
                if(!mode){
                    const double aux=*repeats++;
                    if(!(aux>0. && std::isfinite(aux)))return b+1;
                    z.t+=aux/q[z.id];
                }else{
                    double updated=next_gamma(m,e[z.id])/q[z.id];
                    if(!(updated>z.t))return b+1;
                    z.t=updated;
                }
                std::push_heap(heap.begin(),heap.end(),First{});
            }
        }
    }catch(...){return -2;}
    return 0;
}
