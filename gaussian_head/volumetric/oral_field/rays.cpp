// SPDX-License-Identifier: MIT
// Original CPU reference integrator for projected anisotropic Gaussian fields.
#include <algorithm>
#include <cmath>
#include <cstdint>
#ifdef _WIN32
#define ORAL_API __declspec(dllexport)
#else
#define ORAL_API __attribute__((visibility("default")))
#endif
#include <vector>
struct G {
    float u,v,xx,xy,yy,z,o,c[3];
};
struct Hit {int k,p; float a,w;};
extern "C" ORAL_API
int integrate(int N,int w,int h,const G* splats,const int *order,const float *bg,float *rgb,
              float* T, const int* labels, int C, float* mix,
              int capacity,Hit* out, const float* img_grad, G* dst, const float* reg) {
    std::fill(rgb, rgb+w*h*3, 0.0f);
    std::fill(T,T+w*h,1.0f);
    if(C>0)std::fill(mix,mix+w*h*C*4,0.0f);
    int count=0;
    for(int ord=0;ord<N;ord++){
        int k=order[ord]; auto &g=splats[k];
        if(g.z<=1 || g.z>=5000 || g.o<1.f/255)continue;
        float det=g.xx*g.yy-g.xy*g.xy;
        if(!(det>0.f))continue;
        float xx=g.yy/det,xy=-g.xy/det,yy=g.xx/det;
        float rx=std::sqrt(g.xx)*3.36f,ry=std::sqrt(g.yy)*3.36f;
        int x0=std::max(0,int(std::ceil(g.u-rx-.5f))),x1=std::min(w-1,int(g.u+rx-.5f));
        int y0=std::max(0,int(std::ceil(g.v-ry-.5f))),y1=std::min(h-1,int(g.v+ry-.5f));
        for(int y=y0;y<=y1;y++){
            float dy=y+.5f-g.v;
            for(int x=x0;x<=x1;x++){
                int p=y*w+x;
                if(T[p]<0)continue;
                float dx=x+.5f-g.u;
                float m=0.5f*((dx*xx+2.f*dy*xy)*dx+yy*dy*dy);
                if(m>5.55f || m<0.f)continue;
                float a=std::min(.999f,g.o*std::exp(-m));
                if(a<1.f/255)continue;
                float after=T[p]*(1-a);
                if(after<=1.e-4f){T[p]=-T[p];continue;}
                float mass=T[p]*a;
                T[p]=after;
                for (int b=0;b<3;b++)rgb[p*3+b]+=mass*g.c[b];
                if(C){
                    int q=labels[k];
                    if(q>=0 && q<C){
                        float* row=mix+(p*C+q)*4;
                        row[0]+=mass;
                        for(int b=0;b<3;b++)row[b+1]+=mass*g.c[b];
                    }
                }
                if(capacity){
                    if(count<capacity)out[count]={k,p,a,mass};
                    count++;
                }
            }
        }
    }
    for (int p=0;p<w*h;p++){
        T[p]=std::abs(T[p]);
        for(int b=0;b<3;b++)rgb[p*3+b]+=T[p]*bg[b];
    }
    return count;
}
extern "C" ORAL_API
void backward(int count,int w,int h,const G* splats,const float *bg,
              const Hit* hits,const float* img_grad,G* dst,float *tail) {
    for(int p=0;p<w*h;p++)for(int b=0;b<3;b++)tail[p*3+b]=bg[b];
    for(int j=count-1;j>=0;j--){
        auto [k,p,a,mass]=hits[j]; auto &g=splats[k]; auto &d=dst[k];
        float der=0.f;
        for (int b=0;b<3;b++){
            float v=mass*img_grad[p*3+b];
            d.c[b]+=v;
            float& back=tail[p*3+b];
            float delta=g.c[b]-back;
            der+=v*delta;
            back+=a*delta;
        }
        if(a>=.999f)continue;
        d.o+=der/g.o;
        float det=g.xx*g.yy-g.xy*g.xy;
        float x=float(p%w)+.5f-g.u, y=float(p/w)+.5f-g.v;
        float nx=(x*g.yy-y*g.xy)/det,ny=(y*g.xx-x*g.xy)/det;
        d.u+=der*nx;d.v+=der*ny;
        d.xx+=.5f*der*nx*nx;d.xy+=der*nx*ny;d.yy+=.5f*der*ny*ny;
    }
}
