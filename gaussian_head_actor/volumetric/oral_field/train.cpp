// SPDX-License-Identifier: MIT
// Metric, rigid-arch perturbations evaluated by projecting angular camera offsets directly.
#include <cmath>
#include <algorithm>
#include <cstdint>
#ifdef _WIN32
#define ORAL_API __declspec(dllexport)
#else
#define ORAL_API __attribute__((visibility("default")))
#endif
struct G {float u,v,xx,xy,yy,z,o,c[3];};
struct V {float x,y,z,scale,density,dc[3],contact,open;};
struct M {float R[9];};
extern "C" ORAL_API
void transform(int n,const G* g,const int* index,const int* tags,const V* D,
               const M* mat,const float *cam,float contact,float open,G* out,
               const G* dG,V* grad){
    const float fx=cam[0],fy=cam[1],cx=cam[2],cy=cam[3],eps=cam[4];
    for(int i=0;i<n;i++){
        int j=index[i];
        if(j<0)continue;
        auto& r=g[i];
        auto& s=out[i];
        auto& d=D[j];
        auto& a=mat[int(tags[i]==10)].R;
        if(dG==nullptr){
            float x=a[0]*d.x+a[1]*d.y+a[2]*d.z;
            float y=a[3]*d.x+a[4]*d.y+a[5]*d.z;
            float z=a[6]*d.x+a[7]*d.y+a[8]*d.z;
            s.z=r.z+z;
            s.u=r.u+(fx*x-(r.u-cx)*z)/s.z;
            s.v=r.v+(fy*y-(r.v-cy)*z)/s.z;
            float area=std::exp(d.scale);
            s.xx=(r.xx-eps)*area+eps;
            s.xy=r.xy*area;
            s.yy=(r.yy-eps)*area+eps;
            float op=std::exp(d.density);
            s.o=(r.o*op)/(1.f+(op-1.f)*r.o);
            for(int b=0;b<3;b++){
                s.c[b]=std::clamp(r.c[b]+d.dc[b]+d.contact*contact+d.open*open,0.f,2.f);
            }
        } else {
            auto& v=dG[i];auto& u=grad[j];
            float dx=v.u*fx/s.z;
            float dy=v.v*fy/s.z;
            float dz=-(v.u*(s.u-cx)+v.v*(s.v-cy))/s.z;
            u.x+=a[0]*dx+a[3]*dy+a[6]*dz;
            u.y+=a[1]*dx+a[4]*dy+a[7]*dz;
            u.z+=a[2]*dx+a[5]*dy+a[8]*dz;
            u.scale+=(s.xx-eps)*v.xx+s.xy*v.xy+(s.yy-eps)*v.yy;
            u.density+=s.o*(1.f-s.o)*v.o;
            for(int b=0;b<3;b++)if(s.c[b]>0.f && s.c[b]<2.f){
                u.dc[b]+=v.c[b];
                u.contact+=contact*v.c[b];
                u.open+=open*v.c[b];
            }
        }
    }
}
