// Exact form of the deployed per-primitive material model. Device-only C++17.
// Operands are arrays of contiguous float32, matrices are row-major.
using scalar = float;
using index_t = int;
struct mat { scalar a[3][3]; };
struct row { scalar a[3]; };
struct grad7 { scalar a[7]; };
struct modes { scalar a[4]; };
struct band { scalar a[5]; };
#define DEVICE __device__ __forceinline__
#define KERNEL extern "C" __global__
#define THREE _Pragma("unroll") for(int r=0;r<3;r++)
#define EACH _Pragma("unroll") for(int col=0;col<3;col++)
#define ADD3 _Pragma("unroll") for(int k=0;k<3;k++)
DEVICE float sat(float x){return fminf(fmaxf(x,0.f),2.f);}
DEVICE mat mm(const mat &x,const mat &y) {
    mat out;
    THREE EACH {
        float s=0;
        ADD3 s=fmaf(x.a[r][k],y.a[k][col],s);
        out.a[r][col]=s;
    }
    return out;
}
DEVICE mat mmt(const mat &x,const mat &y) {
    mat out;
    THREE EACH {
        float s=0;
        ADD3 s=fmaf(x.a[r][k],y.a[col][k],s);
        out.a[r][col]=s;
    }
    return out;
}
DEVICE mat rotation(const row &v) {
    float x=v.a[0],y=v.a[1],z=v.a[2];
    float q=x*x+y*y+z*z;
    float angle=sqrtf(q+1e-12f);
    float a=q<1e-8f ? 1.f-q/6.f : sinf(angle)/angle;
    float b=q<1e-8f ? .5f-q/24.f : (1.f-cosf(angle))/(q+1e-12f);
    mat k={{{0.f,-z,y},{z,0.f,-x},{-y,x,0.f}}};
    mat kk=mm(k,k);
    THREE EACH kk.a[r][col]=((r==col?1.f:0.f)+a*k.a[r][col])+b*kk.a[r][col];
    return kk;
}
DEVICE mat scale3(mat Q,const row &scale) {
    THREE EACH Q.a[r][col]*=scale.a[col];
    return Q;
}
DEVICE float blend(float x,float y,float a) {
    return a<.5f?x+a*(y-x):y-(1.f-a)*(y-x);
}
KERNEL void orient_field(int n, const int *face,const int *bind,
                 const float *foot,const mat *basis,const row *size,
                 const float *logit,const mat *jac,const mat *body,
                 const row *d0,const row *s0,const row *d1,
                 const row *s1,const float *dlog,mat *cov,mat *L,mat *Q,float *op){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    int j=face[i];
    mat rot=mm(mm(basis[i],rotation(d0[i])),rotation(d1[i]));
    row z;
    THREE z.a[r]=size[i].a[r]*expf(s0[i].a[r])*expf(s1[i].a[r]);
    mat s=scale3(mm(jac[i],rot),z);
    L[i]=s;
    cov[j]=mmt(s,s);
    mat spin=body[bind[i]];
    float w=foot[i];
    THREE EACH spin.a[r][col]=blend(float(r==col),spin.a[r][col],w);
    Q[i]=mmt(mm(spin,rot),basis[i]);
    op[j]=1.f/(1.f+expf(-(logit[i]+dlog[i])));
}
KERNEL void skin(int n,const int *local,const int *world,const row *base,
                 const row *dimensions,const float *fade,const float *border,
                 const grad7 *adjust,const modes *mode,const band *shine,
                 const row *diffuse,const mat *support,const mat *axis,
                 const float *camera,row *x,mat *cov,float *o,row *color) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    int j=world[i],q=local[i];
    row X=x[j];
    float d2=0.f,v2=0.f;
    row v,u;
    THREE {
        float dx=X.a[r]-base[i].a[r];
        d2+=dx*dx;
        v.a[r]=camera[r]-X.a[r];
        v2+=v.a[r]*v.a[r];
    }
    float inv=1.f/sqrtf(fmaxf(1.e-24f,v2));
    THREE v.a[r]*=inv;
    mat A=axis[q];
    THREE {
        float p=0.f;
        ADD3 p+=A.a[k][r]*v.a[k];
        u.a[r]=p;
    }
    u.a[2]+=1.f;
    const mat S=support[q];
    float s=0.f;
    #pragma unroll
    for(int h=0;h<2;h++){
        float f=0.f;
        THREE f+=S.a[r][h]*S.a[r][h];
        s+=logf(sqrtf(fmaxf(f,1.e-10f))/fmaxf(dimensions[i].a[h],.001f));
    }
    float drive=tanhf(sqrtf(d2)/4.2f)*fade[i];
    float strain=tanhf(-s*1.35f)*fade[i];
    modes lam=mode[i];
    float factor=(1.f+drive*lam.a[0]*.55f)*border[i];
    grad7 g=adjust[i];
    row offset,stretch,update;
    THREE {
        offset.a[r]=g.a[r]*factor*(r==2?.34f:.52f);
        stretch.a[r]=expf(.45f*(g.a[r+3]*factor));
    }
    float n2=0.f;
    THREE {
        float d=0.f;
        ADD3 d+=S.a[r][k]*offset.a[k];
        update.a[r]=d;
        n2+=d*d;
    }
    float amp=sqrtf(1.f+n2/(.37f*.37f));
    THREE X.a[r]+=update.a[r]/amp;
    x[j]=X;
    mat F=scale3(S,stretch);
    cov[j]=mmt(F,F);
    float odds=expf(2.55f*(g.a[6]*factor));
    float alpha=o[j];
    o[j]=alpha*odds/(1.f+alpha*(odds-1.f));
    band sh=shine[i];
    float a=0.f;
    THREE a+=u.a[r]*sh.a[r];
    float directional=a*.122f+.08f*(u.a[0]*u.a[1]*sh.a[3]+
                      (u.a[0]*u.a[0]-u.a[1]*u.a[1])*sh.a[4]);
    row c=color[j];
    THREE {
        float hue=(r==0?.65f:r==1?.1f:-.61f)*.051f*lam.a[3]*drive;
        float tint=(.132f*lam.a[1]*drive+.13f*lam.a[2]*strain+hue);
        c.a[r]=sat(c.a[r]+factor*(diffuse[i].a[r]+directional)+border[i]*tint);
    }
    color[j]=c;
}

// Each child refers to exactly one parent chart or to the static group.
struct conditioning {float scales[3], amplitude, border, support;};
struct pulse {float v[11];};
struct fixed10 {float offset[3], stretch[3], alpha, color[3];};
KERNEL void parent_delta(int n, const int *idx, const conditioning *factor,
        const mat *T, const pulse *signal, row *pos,row *rot,row *scale,row *tint){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    int j=idx[i];
    row x{},a{},b{},c{};
    if(j>=0){
        const conditioning w=factor[j];
        const pulse f=signal[j];
        row mu;
        THREE {
            mu.a[r]=tanhf(f.v[r])*w.scales[r]*w.border*w.support;
            a.a[r]=tanhf(f.v[3+r])*.35f*w.border*w.support;
            b.a[r]=r<2?tanhf(f.v[6+r])*w.amplitude*w.border*w.support:0.f;
            c.a[r]=tanhf(f.v[8+r])*.20f*w.border*w.support;
        }
        const mat R=T[i];
        THREE {
            float h=0.f;
            ADD3 h=fmaf(R.a[r][k],mu.a[k],h);
            x.a[r]=h;
        }
    }
    pos[i]=x;rot[i]=a;scale[i]=b;tint[i]=c;
}
KERNEL void face_properties(int n, const pulse *input,const float *gain,
        const pulse *scale,const mat *basis,const fixed10 *rest,
        row *dp,row *angle,row *ds,float *opacity,row *rgb) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    const mat Q=basis[i];
    const fixed10 fix=rest[i];
    const pulse f=input[i],w=scale[i];
    float g=gain[i];
    pulse a;
    #pragma unroll
    for(int k=0;k<11;k++) a.v[k]=tanhf(f.v[k])*g;
    row x,b,s,c;
    float gray=a.v[9]*(w.v[9]>.2f?.32f:.235f);
    float tone=a.v[10]*w.v[10];
    THREE {
        float v=0.f;
        ADD3 v=fmaf(Q.a[r][k],a.v[k]*w.v[k],v);
        x.a[r]=v+fix.offset[r];
        b.a[r]=a.v[r+3]*w.v[r+3];
        s.a[r]=(r==2?0.f:a.v[6+r]*w.v[6+r])+fix.stretch[r];
        float warmth=r==0?.54f:(r==1?-.15f:-.49f);
        c.a[r]=(gray+tone*warmth)+fix.color[r];
    }
    dp[i]=x; angle[i]=b; ds[i]=s; rgb[i]=c;
    opacity[i]=a.v[8]*1.8f+fix.alpha;
}
