// Degree-two, six-parameter fit, following spm_realign.m (SPM 26.10.01).
// Compile without FP contraction. All reductions stay in input order.
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

static inline int weights(double x, double w[3]) {
    int i = (int)(x + 0.5);
    double d = x-i;
    w[0] = 0.5*(0.5-d)*(0.5-d);
    w[1] = 0.75-d*d;
    w[2] = 0.5*(0.5+d)*(0.5+d);
    return i;
}

static inline double sample(const double *v, int sy, int sz, double x, double y, double z) {
    double a[3], b[3], c[3];
    int ix = weights(x,a), iy = weights(y,b), iz = weights(z,c);
    v += ix + sy*iy + sz*iz;
    double result = 0;
    #pragma unroll
    for (int k=0;k<3;k++) {
        double plane = 0;
        #pragma unroll
        for (int j=0;j<3;j++) {
            const double *p = v + k*sz + j*sy;
            plane += (a[0]*p[0]+a[1]*p[1]+a[2]*p[2])*b[j];
        }
        result += plane*c[k];
    }
    return result;
}

#if defined(__aarch64__)
#include <arm_neon.h>
typedef float64x2_t pair;

static inline int64x2_t pair_weights(pair x, pair w[3]) {
    int64x2_t i=vcvtq_s64_f64(x+0.5);
    pair d=x-vcvtq_f64_s64(i);
    w[0]=0.5*(0.5-d)*(0.5-d);
    w[1]=0.75-d*d;
    w[2]=0.5*(0.5+d)*(0.5+d);
    return i;
}

// Pack independent points in NEON lanes, never combine reductions across lanes.
static inline pair sample_pair(const double *v,int sy,int sz,pair x,pair y,pair z) {
    pair a[3],b[3],c[3];
    int64x2_t ix=pair_weights(x,a), iy=pair_weights(y,b), iz=pair_weights(z,c);
    const double *lo=v+ix[0]+iy[0]*sy+iz[0]*sz;
    const double *hi=v+ix[1]+iy[1]*sy+iz[1]*sz;
    pair result={0,0};
    #pragma unroll
    for (int k=0;k<3;k++) {
        pair plane={0,0};
        #pragma unroll
        for (int j=0;j<3;j++) {
            int pos=k*sz+j*sy;
            pair l=vld1q_f64(lo+pos), h=vld1q_f64(hi+pos);
            pair last={lo[pos+2],hi[pos+2]};
            plane+=(vzip1q_f64(l,h)*a[0]+vzip2q_f64(l,h)*a[1]+last*a[2])*b[j];
        }
        result+=plane*c[k];
    }
    return result;
}

static inline pair map_pair(const double *t,float64x2x3_t p) {
    return p.val[0]*t[0]+p.val[1]*t[1]+p.val[2]*t[2]+t[3];
}
#endif

static inline double dot(const double *a, const double *b) {
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}

// out = [R, -R*t] * B, including the in-place case.
static void compose(double *out, const double *r, const double *t, const double *b) {
    double tmp[12];
    for (int i=0;i<3;i++,r+=3)
        for (int j=0;j<4;j++)
            tmp[4*i+j] = r[0]*b[j]+r[1]*b[4+j]+r[2]*b[8+j]+(j==3 ? -dot(r,t) : 0);
    memcpy(out,tmp,sizeof tmp);
}

static void transform(double *out, const double *a, const double *ref) {
    double inv[9], t[3]={a[3],a[7],a[11]};
    for (int i=0;i<3;++i) for (int j=0;j<3;++j) {
        int u=4*((j+1)%3), v=4*((j+2)%3), x=(i+1)%3, y=(i+2)%3;
        inv[3*i+j]=a[u+x]*a[v+y]-a[u+y]*a[v+x];
    }
    double det_inv=1.0/(a[0]*inv[0]+a[1]*inv[3]+a[2]*inv[6]);
    for (int i=0;i<9;i++) inv[i]*=det_inv;
    compose(out,inv,t,ref);
}

static void update(double *a, const double *p) {
    double ca=cos(p[3]), sa=sin(p[3]), cb=cos(p[4]), sb=sin(p[4]);
    double cc=cos(p[5]), sc=sin(p[5]);
    double rt[9]={cb*cc, -sa*sb*cc-ca*sc, -ca*sb*cc+sa*sc,
                  cb*sc, -sa*sb*sc+ca*cc, -ca*sb*sc-sa*cc,
                  sb, sa*cb, ca*cb};
    compose(a,rt,p,a);
}

// All frames and iterations in one pass solve against the same normal matrix.
// Store each elimination multiplier before later row swaps. Replay the pivots
// in order on each RHS to preserve the original floating-point operations.
typedef struct {
    double matrix[6][6];
    int pivot[6];
} Factor;

static int factorize(const double *normal, Factor *lu) {
    double (*m)[6]=lu->matrix;
    memcpy(m,normal,sizeof lu->matrix);
    for (int i=0;i<6;i++) {
        int p=i;
        for (int j=i+1;j<6;j++) if (fabs(m[j][i])>fabs(m[p][i])) p=j;
        if (m[p][i]==0) return -3;
        lu->pivot[i]=p;
        if (p!=i) {
            for (int k=i;k<6;k++) {
                double tmp=m[i][k]; m[i][k]=m[p][k]; m[p][k]=tmp;
            }
        }
        double inv=1.0/m[i][i];
        for (int j=i+1;j<6;j++) {
            double f=m[j][i]*inv;
            for (int k=i;k<6;k++) m[j][k]-=f*m[i][k];
            m[j][i]=f;
        }
    }
    return 0;
}

static void solve(const Factor *lu, double *g) {
    const double (*m)[6]=lu->matrix;
    for (int i=0;i<6;i++) {
        int p=lu->pivot[i];
        double tmp=g[i]; g[i]=g[p]; g[p]=tmp;
        for (int j=i+1;j<6;j++) g[j]-=m[j][i]*g[i];
    }
    for (int i=5;i>=0;i--) {
        for (int j=i+1;j<6;j++) g[i]-=m[i][j]*g[j];
        g[i]/=m[i][i];
    }
}

static int fit(int nx,int ny,int nz,int n,int second,const double *v,double *a,
               const double *ref,const double *points,const double *values,
               const double *design,const Factor *lu,double *scale,double *t,
               double *obs,unsigned char *valid) {
    int sy=nx+2, sz=sy*(ny+2);
    double first=1, prev=INFINITY;
    for (int it=0;it<128;it++) {
        transform(t,a,ref);
        int count=0;
        double bo=0,bb=0;
        int i=0;
#if defined(__aarch64__)
        for (;i+1<n;i+=2) {
            float64x2x3_t p=vld3q_f64(points+3*i);
            pair x=map_pair(t,p), y=map_pair(t+4,p), z=map_pair(t+8,p);
            uint64x2_t ok=(x>=1.0)&(x<=(double)nx)&(y>=1.0)&(y<=(double)ny)&(z>=1.0)&(z<=(double)nz);
            // Most pairs overlap fully. Avoid redundant masks and scalar lane tests.
            if ((ok[0] & ok[1]) != 0) {
                pair f=sample_pair(v,sy,sz,x-1,y-1,z-1);
                vst1q_f64(obs+i,f);
                valid[i]=valid[i+1]=1;
                count+=2;
                bo+=values[i]*f[0];
                bo+=values[i+1]*f[1];
                bb+=values[i]*values[i];
                bb+=values[i+1]*values[i+1];
                continue;
            }
            if (!(ok[0] | ok[1])) {
                valid[i]=valid[i+1]=0;
                continue;
            }
            pair zero={0,0};
            pair f=sample_pair(v,sy,sz,vbslq_f64(ok,x-1,zero),
                               vbslq_f64(ok,y-1,zero),vbslq_f64(ok,z-1,zero));
            vst1q_f64(obs+i,f);
            valid[i]=ok[0]!=0;
            valid[i+1]=ok[1]!=0;
            if (valid[i]) {
                count++;
                bo+=values[i]*f[0];
                bb+=values[i]*values[i];
            }
            if (valid[i+1]) {
                count++;
                bo+=values[i+1]*f[1];
                bb+=values[i+1]*values[i+1];
            }
        }
#endif
        for (;i<n;i++) {
            const double *p=points+3*i;
            double x=dot(t,p)+t[3], y=dot(t+4,p)+t[7], z=dot(t+8,p)+t[11];
            valid[i]=(x>=1)&(x<=nx)&(y>=1)&(y<=ny)&(z>=1)&(z<=nz);
            if (!valid[i]) continue;
            obs[i]=sample(v,sy,sz,x-1,y-1,z-1);
            count++;
            bo+=values[i]*obs[i];
            bb+=values[i]*values[i];
        }
        if (count<32) return -1;
        if (!bb) return -2;
        *scale=bo/bb;
        double g[6]={0}, err=0;
        const double sc=*scale;
#if defined(__aarch64__)
        pair g01={0,0}, g23={0,0}, g45={0,0};
        if (count==n) {
            for (int i=0;i<n;i++) {
                double r=values[i]-obs[i]*sc;
                err+=r*r;
                pair vr=vdupq_n_f64(r);
                const double *d=design+6*i;
                g01+=vld1q_f64(d)*vr;
                g23+=vld1q_f64(d+2)*vr;
                g45+=vld1q_f64(d+4)*vr;
            }
        } else {
            for (int i=0;i<n;i++) if (valid[i]) {
                double r=values[i]-obs[i]*sc;
                err+=r*r;
                pair vr=vdupq_n_f64(r);
                const double *d=design+6*i;
                g01+=vld1q_f64(d)*vr;
                g23+=vld1q_f64(d+2)*vr;
                g45+=vld1q_f64(d+4)*vr;
            }
        }
        vst1q_f64(g, g01);
        vst1q_f64(g+2, g23);
        vst1q_f64(g+4, g45);
#else
        for (int i=0;i<n;i++) if (valid[i]) {
            double r=values[i]-obs[i]*sc;
            err+=r*r;
            for (int j=0;j<6;j++) g[j]+=design[6*i+j]*r;
        }
#endif
        solve(lu,g);
        update(a,g);
        err/=count;
        if (!err) break;
        if (!it) first=err;
        else if ((second ? prev-err : fabs(prev-err))/first<1e-7) break;
        prev=err;
    }
    return 0;
}

int fit_series_padded(int frames,int nx,int ny,int nz,int n,int start,int second,int workers,
               const double *coeff,double *affines,const double *ref,const double *points,
               const double *values,const double *design,const double *normal,
               double *scales,double *sampled,int32_t *status) {
    Factor lu;
    if (factorize(normal,&lu)) { status[start]=-3; return 0; }
    int failed=0;
    #pragma omp parallel num_threads(workers) reduction(|:failed)
    {

        double *obs=malloc(n*sizeof(double));
        unsigned char *valid=malloc(n);
        #pragma omp for schedule(dynamic,1)
        for (int i=start;i<frames;i++) {
            if (!obs || !valid) { failed=1; continue; }
            status[i]=fit(nx,ny,nz,n,second,coeff+(size_t)i*(nx+2)*(ny+2)*(nz+2),affines+16*i,
                          ref,points,values,design,&lu,scales+i,sampled+12*i,obs,valid);
        }
        free(valid); free(obs);
    }
    return failed;
}

static inline int weights_grad(double x, double w[3], double d[3]) {
    int i = (int)floor(x + 0.5);
    double f = x - i;
    double l = 0.5 - f, r = 0.5 + f;
    w[0] = 0.5 * l * l;
    w[1] = 0.75 - f * f;
    w[2] = 0.5 * r * r;
    d[0] = -l;
    d[1] = -2.0 * f;
    d[2] = r;
    return i;
}

static inline void sample_grad(const double *v, int sy, int sz, double x, double y, double z,
                               double *val, double *gx, double *gy, double *gz) {
    double a[3], b[3], c[3], da[3], db[3], dc[3];
    int ix = weights_grad(x, a, da), iy = weights_grad(y, b, db), iz = weights_grad(z, c, dc);
    v += ix + sy * iy + sz * iz;
    double rv = 0, rgx = 0, rgy = 0, rgz = 0;
    #pragma unroll
    for (int k = 0; k < 3; k++) {
        double plane = 0, plane_dx = 0, plane_dy = 0;
        #pragma unroll
        for (int j = 0; j < 3; j++) {
            const double *p = v + k * sz + j * sy;
            double row = p[0] * a[0] + p[1] * a[1] + p[2] * a[2];
            double row_dx = p[0] * da[0] + p[1] * da[1] + p[2] * da[2];
            plane += row * b[j];
            plane_dx += row_dx * b[j];
            plane_dy += row * db[j];
        }
        rv += plane * c[k];
        rgx += plane_dx * c[k];
        rgy += plane_dy * c[k];
        rgz += plane * dc[k];
    }
    *val = rv; *gx = rgx; *gy = rgy; *gz = rgz;
}

#if defined(__aarch64__)
static inline int64x2_t pair_weights_grad(pair x, pair w[3], pair d[3]) {
    pair fl = vrndmq_f64(x + 0.5);
    int64x2_t i = vcvtq_s64_f64(fl);
    pair f = x - fl;
    pair l = 0.5 - f, r = 0.5 + f;
    w[0] = 0.5 * l * l;
    w[1] = 0.75 - f * f;
    w[2] = 0.5 * r * r;
    d[0] = -l;
    d[1] = -2.0 * f;
    d[2] = r;
    return i;
}

static inline void sample_pair_grad(const double *v, int sy, int sz, pair x, pair y, pair z,
                                    pair *val, pair *gx, pair *gy, pair *gz) {
    pair a[3], b[3], c[3], da[3], db[3], dc[3];
    int64x2_t ix = pair_weights_grad(x, a, da);
    int64x2_t iy = pair_weights_grad(y, b, db);
    int64x2_t iz = pair_weights_grad(z, c, dc);
    const double *lo = v + ix[0] + iy[0] * sy + iz[0] * sz;
    const double *hi = v + ix[1] + iy[1] * sy + iz[1] * sz;
    pair rv = {0, 0}, rgx = {0, 0}, rgy = {0, 0}, rgz = {0, 0};
    #pragma unroll
    for (int k = 0; k < 3; k++) {
        pair plane = {0, 0}, plane_dx = {0, 0}, plane_dy = {0, 0};
        #pragma unroll
        for (int j = 0; j < 3; j++) {
            int pos = k * sz + j * sy;
            pair l = vld1q_f64(lo + pos), h = vld1q_f64(hi + pos);
            pair s0 = vzip1q_f64(l, h), s1 = vzip2q_f64(l, h);
            pair s2 = {lo[pos + 2], hi[pos + 2]};
            pair row = s0 * a[0] + s1 * a[1] + s2 * a[2];
            pair row_dx = s0 * da[0] + s1 * da[1] + s2 * da[2];
            plane += row * b[j];
            plane_dx += row_dx * b[j];
            plane_dy += row * db[j];
        }
        rv += plane * c[k];
        rgx += plane_dx * c[k];
        rgy += plane_dy * c[k];
        rgz += plane * dc[k];
    }
    *val = rv; *gx = rgx; *gy = rgy; *gz = rgz;
}
#endif

// Match _accumulate_mean_d2_jit tile=4096 and exact frame-partition reduction order.
int accumulate_mean_padded(int frames, int nx, int ny, int nz, int n, int workers,
                           const double *coeff, const double *sampled, const double *scales,
                           const double *points, const double *values, const double *gradient,
                           double *mean_values, double *mean_gradient) {
    const int sy = nx + 2, sz = sy * (ny + 2);
    const size_t vol_stride = (size_t)sz * (nz + 2);
    const int tile = 4096;
    const int n_blocks = (n + tile - 1) / tile;
    const double tiny = 5e-2;
    const double lo_lim = 1.0 - tiny;
    const double hi_x = (double)nx + tiny, hi_y = (double)ny + tiny, hi_z = (double)nz + tiny;
    const int total_f = frames - 1;
    const int width = total_f / workers;
    const int extra = total_f % workers;

    #pragma omp parallel for num_threads(workers) schedule(dynamic, 1)
    for (int block = 0; block < n_blocks; block++) {
        int start = block * tile;
        int size = n - start;
        if (size > tile) size = tile;
        int64_t counts[4096];
        int64_t c_loc[4096];
        double v_loc[4096];
        double g_loc[4096 * 3];
        for (int j = 0; j < size; j++) {
            int i = start + j;
            counts[j] = 1;
            mean_values[i] = values[i];
            mean_gradient[3 * i + 0] = gradient[3 * i + 0];
            mean_gradient[3 * i + 1] = gradient[3 * i + 1];
            mean_gradient[3 * i + 2] = gradient[3 * i + 2];
        }
        for (int tid = 0; tid < workers; tid++) {
            memset(c_loc, 0, (size_t)size * sizeof(int64_t));
            memset(v_loc, 0, (size_t)size * sizeof(double));
            memset(g_loc, 0, (size_t)size * 3 * sizeof(double));
            int lo_f = 1 + tid * width + (tid < extra ? tid : extra);
            int hi_f = lo_f + width + (tid < extra ? 1 : 0);
            for (int idx = lo_f; idx < hi_f; idx++) {
                const double *t = sampled + 12 * idx;
                const double sc = scales[idx];
                const double *c_vol = coeff + (size_t)idx * vol_stride;
                int j = 0;
#if defined(__aarch64__)
                for (; j + 1 < size; j += 2) {
                    int i = start + j;
                    float64x2x3_t p = vld3q_f64(points + 3 * i);
                    pair mx = map_pair(t, p), my = map_pair(t + 4, p), mz = map_pair(t + 8, p);
                    uint64x2_t ok = (mx >= lo_lim) & (mx <= hi_x)
                                  & (my >= lo_lim) & (my <= hi_y)
                                  & (mz >= lo_lim) & (mz <= hi_z);
                    if ((ok[0] & ok[1]) != 0) {
                        pair val, gx, gy, gz;
                        sample_pair_grad(c_vol, sy, sz, mx - 1.0, my - 1.0, mz - 1.0, &val, &gx, &gy, &gz);
                        c_loc[j] += 1;
                        c_loc[j + 1] += 1;
                        v_loc[j] += val[0] * sc;
                        v_loc[j + 1] += val[1] * sc;
                        g_loc[3 * j + 0] += gx[0] * sc;
                        g_loc[3 * j + 1] += gy[0] * sc;
                        g_loc[3 * j + 2] += gz[0] * sc;
                        g_loc[3 * (j + 1) + 0] += gx[1] * sc;
                        g_loc[3 * (j + 1) + 1] += gy[1] * sc;
                        g_loc[3 * (j + 1) + 2] += gz[1] * sc;
                        continue;
                    }
                    if (!(ok[0] | ok[1])) continue;
                    pair zero = {0, 0};
                    pair val, gx, gy, gz;
                    sample_pair_grad(c_vol, sy, sz,
                                     vbslq_f64(ok, mx - 1.0, zero),
                                     vbslq_f64(ok, my - 1.0, zero),
                                     vbslq_f64(ok, mz - 1.0, zero),
                                     &val, &gx, &gy, &gz);
                    if (ok[0]) {
                        c_loc[j] += 1;
                        v_loc[j] += val[0] * sc;
                        g_loc[3 * j + 0] += gx[0] * sc;
                        g_loc[3 * j + 1] += gy[0] * sc;
                        g_loc[3 * j + 2] += gz[0] * sc;
                    }
                    if (ok[1]) {
                        c_loc[j + 1] += 1;
                        v_loc[j + 1] += val[1] * sc;
                        g_loc[3 * (j + 1) + 0] += gx[1] * sc;
                        g_loc[3 * (j + 1) + 1] += gy[1] * sc;
                        g_loc[3 * (j + 1) + 2] += gz[1] * sc;
                    }
                }
#endif
                for (; j < size; j++) {
                    int i = start + j;
                    const double *p = points + 3 * i;
                    double mx = dot(t, p) + t[3], my = dot(t + 4, p) + t[7], mz = dot(t + 8, p) + t[11];
                    if (mx >= lo_lim && mx <= hi_x && my >= lo_lim && my <= hi_y && mz >= lo_lim && mz <= hi_z) {
                        double val, gx, gy, gz;
                        sample_grad(c_vol, sy, sz, mx - 1.0, my - 1.0, mz - 1.0, &val, &gx, &gy, &gz);
                        c_loc[j] += 1;
                        v_loc[j] += val * sc;
                        g_loc[3 * j + 0] += gx * sc;
                        g_loc[3 * j + 1] += gy * sc;
                        g_loc[3 * j + 2] += gz * sc;
                    }
                }
            }
            for (int j = 0; j < size; j++) {
                int i = start + j;
                counts[j] += c_loc[j];
                mean_values[i] += v_loc[j];
                mean_gradient[3 * i + 0] += g_loc[3 * j + 0];
                mean_gradient[3 * i + 1] += g_loc[3 * j + 1];
                mean_gradient[3 * i + 2] += g_loc[3 * j + 2];
            }
        }
        for (int j = 0; j < size; j++) {
            int i = start + j;
            double inv_c = 1.0 / (double)counts[j];
            mean_values[i] *= inv_c;
            mean_gradient[3 * i + 0] *= inv_c;
            mean_gradient[3 * i + 1] *= inv_c;
            mean_gradient[3 * i + 2] *= inv_c;
        }
    }
    return 0;
}
