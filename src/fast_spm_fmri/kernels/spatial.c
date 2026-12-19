// Quartic pull and separable smoothing for groups of four int16 BOLD frames.
// Frame lanes are independent. Retain x/y/z summation order and both rounding steps.
#include <stdint.h>
#include <math.h>
#include <string.h>
typedef double Quad __attribute__((ext_vector_type(4),aligned(8)));

static inline int mirror(int i,int n) {
    if(n==1) return 0;
    if(i<0) i=-i;
    if(i>=n) i=2*(n-1)-i;
    return i<0 ? -i : i;
}

static inline void taps(double x,int n,int *idx,double *w) {
    int a=(int)floor(x-1.5);
    for(int j=0;j<5;j++) idx[j]=mirror(a+j,n);
    double u=(x-a)-2., v=u*u, l=u-.5, r=-.5-u;
    double d=1.+u, e=1.-u;
    w[0]=(l*l)*(l*l)*(1./24.);
    w[1]=d*(d*(d*(5./6.-d*(1./6.))-1.25)+5./24.)+55./96.;
    w[2]=v*(v*.25-.625)+115./192.;
    w[3]=e*(e*(e*(5./6.-e*(1./6.))-1.25)+5./24.)+55./96.;
    w[4]=(r*r)*(r*r)*(1./24.);
}

static inline int16_t quant(double x) {
    if (!isfinite(x)) return 0;
    return (int16_t)copysign(floor(fmin(32767.,fmax(-32768.,x))*(x<0?-1.:1.)+.5),x);
}

static inline Quad pull(const Quad *c,int nx,int ny,int nz,double x,double y,double z) {
    int ix[5],iy[5],iz[5];
    double a[5],b[5],d[5];
    taps(x,nx,ix,a); taps(y,ny,iy,b); taps(z,nz,iz,d);
    Quad total={0};
    for(int k=0;k<5;k++) {
        Quad plane={0};
        for(int j=0;j<5;j++) {
            const Quad *row=c+nx*(iy[j]+ny*iz[k]);
            Quad line=row[ix[0]]*a[0]+row[ix[1]]*a[1]+row[ix[2]]*a[2]
                      +row[ix[3]]*a[3]+row[ix[4]]*a[4];
            plane+=line*b[j];
        }
        total+=plane*d[k];
    }
    return total;
}

void spatial4(int nx,int ny,int nz,int X,int Y,int Z,int workers,int kx,int ky,int kz,
              const Quad *coeff,const double *x,const double *y,const double *z,
              const double *wx,const double *wy,const double *wz,
              double *restrict a,double *restrict b,int16_t *norm,int16_t *smooth) {
    int plane=X*Y, n=plane*Z;
    #pragma omp parallel num_threads(workers)
    {
        #pragma omp for schedule(static)
        for(int i=0;i<n;i++) {
            Quad s={0};
            if(x[i]>=1 && x[i]<=nx && y[i]>=1 && y[i]<=ny && z[i]>=1 && z[i]<=nz)
                s=pull(coeff,nx,ny,nz,x[i]-1,y[i]-1,z[i]-1);
            for(int lane=0;lane<4;lane++) {
                int pos=lane*n+i;
                int16_t q=quant(s[lane]);
                norm[pos]=q;
                a[pos]=q;
            }
        }
        // Keep adjacent x and y passes on the same worker for cache locality.
        #pragma omp for schedule(static)
        for(int p=0;p<4*Z;p++) {
            double *src=a+p*plane, *tmp=b+p*plane;
            memset(tmp,0,plane*sizeof(double));
            for(int j=0;j<Y;j++) for(int k=0;k<kx;k++) {
                int shift=kx/2-k, lo=shift<0?-shift:0, hi=shift>0?X-shift:X;
                for(int i=lo;i<hi;i++) tmp[j*X+i]+=src[j*X+i+shift]*wx[k];
            }
            memset(src,0,plane*sizeof(double));
            for(int j=0;j<Y;j++) for(int k=0;k<ky;k++) {
                int q=j+ky/2-k;
                if(q<0 || q>=Y) continue;
                for(int i=0;i<X;i++) src[j*X+i]+=tmp[q*X+i]*wy[k];
            }
        }
        #pragma omp for schedule(static)
        for(int p=0;p<4*Z;p++) {
            double *dst=b+p*plane;
            memset(dst,0,plane*sizeof(double));
            double sum=0;
            for(int k=0;k<kz;k++) {
                int shift=kz/2-k;
                if(p%Z+shift<0 || p%Z+shift>=Z) continue;
                sum+=wz[k];
                const double *src=a+(p+shift)*plane;
                for(int i=0;i<plane;i++) dst[i]+=src[i]*wz[k];
            }
            for(int i=0;i<plane;i++) smooth[p*plane+i]=quant(dst[i]/sum);
        }
    }
}
