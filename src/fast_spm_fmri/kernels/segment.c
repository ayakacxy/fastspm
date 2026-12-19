// SPM-style quadratic log-priors. Keep spatial sums in order, vectorize over tissues.
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <arm_neon.h>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif

typedef float64x2_t Pair;
typedef struct { int index[3]; double w[3], d[3]; } Axis;

static inline Axis axis(double x, int n) {
    int c=(int)(x+0.5);
    double f=x-c, a=.5-f, b=.5+f;
    return (Axis){{c ? c-1 : 1,c,c+1<n ? c+1 : n-2},
                  {.5*(a*a),.75-f*f,.5*(b*b)}, {-a,-2*f,b}};
}

static inline Pair load(const float *x) {
    return vcvt_f64_f32(vld1_f32(x));
}

#ifndef __APPLE__
static inline void sample(const float *vol, int nx, int ny, int nz, const double *point,
                          const float *low, const float *high, float *out, float *grad) {
    double x=point[0], y=point[1], z=point[2];
    int inside=x>=0 && x<=nx-1 && y>=0 && y<=ny-1 && z>=0 && z<=nz-1;
    if (inside) {
        Axis a=axis(x,nx), b=axis(y,ny), c=axis(z,nz);
        Pair value[3]={0}, gx[3]={0}, gy[3]={0}, gz[3]={0};
        for (int i=0;i<3;i++) for (int j=0;j<3;j++) {
            const float *base=vol+6*((int64_t)a.index[i]*ny+b.index[j])*nz;
            double w=a.w[i]*b.w[j], dx=a.d[i]*b.w[j], dy=a.w[i]*b.d[j];
            #pragma unroll
            for (int k=0;k<3;k++) {
                Pair l=load(base+6*c.index[0]+2*k);
                Pair m=load(base+6*c.index[1]+2*k);
                Pair r=load(base+6*c.index[2]+2*k);
                Pair line=c.w[0]*l+c.w[1]*m+c.w[2]*r;
                value[k]+=w*line;
                if (grad) {
                    gx[k]+=dx*line;
                    gy[k]+=dy*line;
                    gz[k]+=w*(c.d[0]*l+c.d[1]*m+c.d[2]*r);
                }
            }
        }
        for (int k=0;k<3;k++) {
            out[2*k]=exp(value[k][0]);
            out[2*k+1]=exp(value[k][1]);
            if (grad) {
                float32x2x3_t packed={{vcvt_f32_f64(gx[k]),vcvt_f32_f64(gy[k]),vcvt_f32_f64(gz[k])}};
                vst3_f32(grad+6*k,packed);
            }
        }
    } else {
        memcpy(out,z<0 ? low : high,6*sizeof(float));
        if (grad) memset(grad,0,18*sizeof(float));
    }
    double sum=0;
    for (int k=0;k<6;k++) sum+=out[k];
    if (!sum) { sum=1; out[5]=1; }
    for (int k=0;k<6;k++) out[k]/=sum;
    if (grad && inside) for (int j=0;j<3;j++) {
        double mean=0;
        for (int k=0;k<6;k++) mean+=out[k]*grad[3*k+j];
        for (int k=0;k<6;k++) grad[3*k+j]=out[k]*(grad[3*k+j]-mean);
    }
}
#endif

void sample_six(int nx,int ny,int nz,int n,int workers,const float *vol,const double *points,
                const float *low,const float *high,float *out,float *grad) {
#ifdef __APPLE__
    const int CHUNK = 64;
    #pragma omp parallel for num_threads(workers) schedule(static)
    for (int base_i = 0; base_i < n; base_i += CHUNK) {
        int cnt = n - base_i;
        if (cnt > CHUNK) cnt = CHUNK;
        double log_buf[64 * 6];
        double exp_buf[64 * 6];
        int inside_idx[64];
        int n_in = 0;
        for (int t = 0; t < cnt; t++) {
            int idx = base_i + t;
            const double *pt = points + 3 * idx;
            double x = pt[0], y = pt[1], z = pt[2];
            float *dst = out + 6 * idx;
            float *gdst = grad ? grad + 18 * idx : NULL;
            if (x >= 0 && x <= nx - 1 && y >= 0 && y <= ny - 1 && z >= 0 && z <= nz - 1) {
                Axis a = axis(x, nx), b = axis(y, ny), c = axis(z, nz);
                Pair value[3] = {0}, gx[3] = {0}, gy[3] = {0}, gz[3] = {0};
                for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
                    const float *vbase = vol + 6 * ((int64_t)a.index[i] * ny + b.index[j]) * nz;
                    double w = a.w[i] * b.w[j], dx = a.d[i] * b.w[j], dy = a.w[i] * b.d[j];
                    #pragma unroll
                    for (int k = 0; k < 3; k++) {
                        Pair l = load(vbase + 6 * c.index[0] + 2 * k);
                        Pair m = load(vbase + 6 * c.index[1] + 2 * k);
                        Pair r = load(vbase + 6 * c.index[2] + 2 * k);
                        Pair line = c.w[0] * l + c.w[1] * m + c.w[2] * r;
                        value[k] += w * line;
                        if (gdst) {
                            gx[k] += dx * line;
                            gy[k] += dy * line;
                            gz[k] += w * (c.d[0] * l + c.d[1] * m + c.d[2] * r);
                        }
                    }
                }
                double *lb = log_buf + 6 * n_in;
                for (int k = 0; k < 3; k++) {
                    lb[2 * k] = value[k][0];
                    lb[2 * k + 1] = value[k][1];
                    if (gdst) {
                        float32x2x3_t packed = {{vcvt_f32_f64(gx[k]), vcvt_f32_f64(gy[k]), vcvt_f32_f64(gz[k])}};
                        vst3_f32(gdst + 6 * k, packed);
                    }
                }
                inside_idx[n_in++] = idx;
            } else {
                memcpy(dst, z < 0 ? low : high, 6 * sizeof(float));
                if (gdst) memset(gdst, 0, 18 * sizeof(float));
                double sum = 0;
                for (int k = 0; k < 6; k++) sum += dst[k];
                if (!sum) { sum = 1; dst[5] = 1; }
                for (int k = 0; k < 6; k++) dst[k] /= sum;
            }
        }
        if (n_in > 0) {
            int n_exp = n_in * 6;
            vvexp(exp_buf, log_buf, &n_exp);
            for (int t = 0; t < n_in; t++) {
                int idx = inside_idx[t];
                float *dst = out + 6 * idx;
                float *gdst = grad ? grad + 18 * idx : NULL;
                const double *eb = exp_buf + 6 * t;
                double sum = 0;
                for (int k = 0; k < 6; k++) {
                    dst[k] = (float)eb[k];
                    sum += dst[k];
                }
                if (!sum) { sum = 1; dst[5] = 1; }
                for (int k = 0; k < 6; k++) dst[k] /= sum;
                if (gdst) for (int j = 0; j < 3; j++) {
                    double mean = 0;
                    for (int k = 0; k < 6; k++) mean += dst[k] * gdst[3 * k + j];
                    for (int k = 0; k < 6; k++) gdst[3 * k + j] = dst[k] * (gdst[3 * k + j] - mean);
                }
            }
        }
    }
#else
    #pragma omp parallel for num_threads(workers) schedule(static)
    for (int i=0;i<n;i++)
        sample(vol,nx,ny,nz,points+3*i,low,high,out+6*i,grad ? grad+18*i : NULL);
#endif
}

// The standard single-channel model has 1,1,2,3,4,2 Gaussian components.
// Caller checks this ordering. Preserve exp, normalization and accumulation order.
enum { NC=13, BLOCK=2048 };
static const int group[NC]={0,1,2,2,3,3,3,4,4,4,4,5,5};
#ifndef __APPLE__
static inline double densities(double x, const double *mu, const double *precision,
                               const double *intercept, const double *prior,
                               double *q, double *shift, double *error) {
    double mass=0;
    *shift=0;
    #pragma unroll
    for (int k=0;k<NC;k++) {
        error[k]=x-mu[k];
        q[k]=exp(intercept[k]-error[k]*error[k]*precision[k])*prior[group[k]];
        mass+=q[k];
    }
    if (mass<1e-250) {
        *shift=-INFINITY;
        for (int k=0;k<NC;k++) {
            q[k]=prior[group[k]]==0 ? -INFINITY : intercept[k]-error[k]*error[k]*precision[k];
            if (q[k]>*shift) *shift=q[k];
        }
        mass=0;
        for (int k=0;k<NC;k++) {
            q[k]=exp(q[k]-*shift)*prior[group[k]];
            mass+=q[k];
        }
    }
    return mass;
}
#endif

void em_blocks(int n,int workers,const double *data,const float *prior,const double *mu,
               const double *precision,const double *intercept,const double *weights,
               double *moments,double *expected,double *scores) {
    #pragma omp parallel for num_threads(workers) schedule(static)
    for (int block=0;block<(n+BLOCK-1)/BLOCK;block++) {
        double stats[3][NC]={0}, counts[6]={0}, score=0;
        int b_start = block * BLOCK;
        int b_end = b_start + BLOCK;
        if (b_end > n) b_end = n;
#ifdef __APPLE__
        const int CHUNK = 64;
        double arg_buf[64 * NC];
        double exp_buf[64 * NC];
        double err_buf[64 * NC];
        double ratio_buf[64];
        double log_buf[64];
        double shift_buf[64];
        for (int base = b_start; base < b_end; base += CHUNK) {
            int cnt = b_end - base;
            if (cnt > CHUNK) cnt = CHUNK;
            for (int t = 0; t < cnt; t++) {
                double x = data[base + t];
                double *eb = err_buf + t * NC;
                double *ab = arg_buf + t * NC;
                #pragma unroll
                for (int k = 0; k < NC; k++) {
                    double e = x - mu[k];
                    eb[k] = e;
                    ab[k] = intercept[k] - e * e * precision[k];
                }
            }
            int n_exp = cnt * NC;
            vvexp(exp_buf, arg_buf, &n_exp);
            for (int t = 0; t < cnt; t++) {
                int i = base + t;
                const float *pr = prior + 6 * i;
                double w[6], norm = 0;
                for (int k = 0; k < 6; k++) {
                    w[k] = pr[k] * weights[k];
                    norm += w[k];
                }
                double *qb = exp_buf + t * NC;
                const double *eb = err_buf + t * NC;
                const double *ab = arg_buf + t * NC;
                double mass = 0, shift = 0;
                #pragma unroll
                for (int k = 0; k < NC; k++) {
                    qb[k] *= w[group[k]];
                    mass += qb[k];
                }
                if (mass < 1e-250) {
                    shift = -INFINITY;
                    for (int k = 0; k < NC; k++) {
                        double lg = w[group[k]] == 0 ? -INFINITY : ab[k];
                        qb[k] = lg;
                        if (lg > shift) shift = lg;
                    }
                    mass = 0;
                    for (int k = 0; k < NC; k++) {
                        qb[k] = exp(qb[k] - shift) * w[group[k]];
                        mass += qb[k];
                    }
                }
                for (int k = 0; k < 6; k++) counts[k] += pr[k] / norm;
                double x = data[i];
                #pragma unroll
                for (int k = 0; k < NC; k++) {
                    double q = qb[k] / mass;
                    stats[0][k] += q;
                    stats[1][k] += q * x;
                    stats[2][k] += q * eb[k] * eb[k];
                }
                shift_buf[t] = shift;
                ratio_buf[t] = mass / norm;
            }
            vvlog(log_buf, ratio_buf, &cnt);
            for (int t = 0; t < cnt; t++) score += shift_buf[t] + log_buf[t];
        }
#else
        for (int i=b_start;i<b_end;i++) {
            double w[6],norm=0,logits[NC],shift,err[NC];
            for (int k=0;k<6;k++) {
                w[k]=prior[6*i+k]*weights[k];
                norm+=w[k];
            }
            const double x=data[i];
            const double mass=densities(x,mu,precision,intercept,w,logits,&shift,err);
            for (int k=0;k<6;k++) counts[k]+=prior[6*i+k]/norm;
            #pragma unroll
            for (int k=0;k<NC;k++) {
                double q=logits[k]/mass;
                stats[0][k]+=q;
                stats[1][k]+=q*x;
                stats[2][k]+=q*err[k]*err[k];
            }
            score+=shift+log(mass/norm);
        }
#endif
        memcpy(moments+block*3*NC,stats,sizeof stats);
        memcpy(expected+block*6,counts,sizeof counts);
        scores[block]=score;
    }
}

void bias_blocks(int n,int workers,const double *data,const float *prior,const double *mu,
                 const double *precision,const double *intercept,const double *weights,
                 double *derivatives,double *scores) {
    #pragma omp parallel for num_threads(workers) schedule(static)
    for (int block=0;block<(n+BLOCK-1)/BLOCK;block++) {
        double score=0;
        int b_start = block * BLOCK;
        int b_end = b_start + BLOCK;
        if (b_end > n) b_end = n;
#ifdef __APPLE__
        const int CHUNK = 64;
        double arg_buf[64 * NC];
        double exp_buf[64 * NC];
        double ratio_buf[64];
        double log_buf[64];
        double shift_buf[64];
        for (int base = b_start; base < b_end; base += CHUNK) {
            int cnt = b_end - base;
            if (cnt > CHUNK) cnt = CHUNK;
            for (int t = 0; t < cnt; t++) {
                double x = data[base + t];
                double *ab = arg_buf + t * NC;
                #pragma unroll
                for (int k = 0; k < NC; k++) {
                    double e = x - mu[k];
                    ab[k] = intercept[k] - e * e * precision[k];
                }
            }
            int n_exp = cnt * NC;
            vvexp(exp_buf, arg_buf, &n_exp);
            for (int t = 0; t < cnt; t++) {
                int i = base + t;
                const float *pr = prior + 6 * i;
                double w[6], norm = 0;
                for (int k = 0; k < 6; k++) {
                    w[k] = pr[k] * weights[k];
                    norm += w[k];
                }
                double *qb = exp_buf + t * NC;
                const double *ab = arg_buf + t * NC;
                double mass = 0, shift = 0;
                #pragma unroll
                for (int k = 0; k < NC; k++) {
                    qb[k] *= w[group[k]];
                    mass += qb[k];
                }
                if (mass < 1e-250) {
                    shift = -INFINITY;
                    for (int k = 0; k < NC; k++) {
                        double lg = w[group[k]] == 0 ? -INFINITY : ab[k];
                        qb[k] = lg;
                        if (lg > shift) shift = lg;
                    }
                    mass = 0;
                    for (int k = 0; k < NC; k++) {
                        qb[k] = exp(qb[k] - shift) * w[group[k]];
                        mass += qb[k];
                    }
                }
                double x = data[i];
                double first = 0, second = 0;
                #pragma unroll
                for (int k = 0; k < NC; k++) {
                    double p = (qb[k] / mass) * (2.0 * precision[k]);
                    first += p * (mu[k] - x);
                    second += p;
                }
                derivatives[2 * i] = 1.0 + x * first;
                derivatives[2 * i + 1] = 1.0 + x * x * second;
                shift_buf[t] = shift;
                ratio_buf[t] = mass / norm;
            }
            vvlog(log_buf, ratio_buf, &cnt);
            for (int t = 0; t < cnt; t++) score += shift_buf[t] + log_buf[t];
        }
#else
        for (int i=b_start;i<b_end;i++) {
            double w[6],norm=0,logits[NC],shift,err[NC];
            for (int k=0;k<6;k++) {
                w[k]=prior[6*i+k]*weights[k];
                norm+=w[k];
            }
            const double x=data[i];
            const double mass=densities(x,mu,precision,intercept,w,logits,&shift,err);
            double first=0, second=0;
            #pragma unroll
            for (int k=0;k<NC;k++) {
                double p=(logits[k]/mass)*(2.0*precision[k]);
                first+=p*(mu[k]-x);
                second+=p;
            }
            derivatives[2*i]=1.0+x*first;
            derivatives[2*i+1]=1.0+x*x*second;
            score+=shift+log(mass/norm);
        }
#endif
        scores[block]=score;
    }
}

void likelihood_blocks(int n,int workers,const double *data,const float *prior,const double *mu,
                       const double *precision,const double *intercept,const double *weights,
                       double *scores) {
    #pragma omp parallel for num_threads(workers) schedule(static)
    for (int block=0;block<(n+BLOCK-1)/BLOCK;block++) {
        double score=0;
        int b_start = block * BLOCK;
        int b_end = b_start + BLOCK;
        if (b_end > n) b_end = n;
#ifdef __APPLE__
        const int CHUNK = 64;
        double arg_buf[64 * NC];
        double exp_buf[64 * NC];
        double ratio_buf[64];
        double log_buf[64];
        double shift_buf[64];
        for (int base = b_start; base < b_end; base += CHUNK) {
            int cnt = b_end - base;
            if (cnt > CHUNK) cnt = CHUNK;
            for (int t = 0; t < cnt; t++) {
                double x = data[base + t];
                double *ab = arg_buf + t * NC;
                #pragma unroll
                for (int k = 0; k < NC; k++) {
                    double e = x - mu[k];
                    ab[k] = intercept[k] - e * e * precision[k];
                }
            }
            int n_exp = cnt * NC;
            vvexp(exp_buf, arg_buf, &n_exp);
            for (int t = 0; t < cnt; t++) {
                int i = base + t;
                const float *pr = prior + 6 * i;
                double w[6], norm = 0;
                for (int k = 0; k < 6; k++) {
                    w[k] = pr[k] * weights[k];
                    norm += w[k];
                }
                double *qb = exp_buf + t * NC;
                const double *ab = arg_buf + t * NC;
                double mass = 0, shift = 0;
                #pragma unroll
                for (int k = 0; k < NC; k++) {
                    qb[k] *= w[group[k]];
                    mass += qb[k];
                }
                if (mass < 1e-250) {
                    shift = -INFINITY;
                    for (int k = 0; k < NC; k++) {
                        double lg = w[group[k]] == 0 ? -INFINITY : ab[k];
                        qb[k] = lg;
                        if (lg > shift) shift = lg;
                    }
                    mass = 0;
                    for (int k = 0; k < NC; k++) {
                        qb[k] = exp(qb[k] - shift) * w[group[k]];
                        mass += qb[k];
                    }
                }
                shift_buf[t] = shift;
                ratio_buf[t] = mass / norm;
            }
            vvlog(log_buf, ratio_buf, &cnt);
            for (int t = 0; t < cnt; t++) score += shift_buf[t] + log_buf[t];
        }
#else
        for (int i=b_start;i<b_end;i++) {
            double w[6],norm=0,logits[NC],shift,err[NC];
            for (int k=0;k<6;k++) {
                w[k]=prior[6*i+k]*weights[k];
                norm+=w[k];
            }
            const double x=data[i];
            const double mass=densities(x,mu,precision,intercept,w,logits,&shift,err);
            score+=shift+log(mass/norm);
        }
#endif
        scores[block]=score;
    }
}

// Keep the six sampled priors local and write the final float map directly.
// The output pass needs neither the log likelihood nor a double posterior volume.
void native_maps(int nx,int ny,int nz,int n,int workers,int depth,int start,int width,
                 const float *vol,const double *points,const float *low,const float *high,
                 const double *data,const double *mu,const double *precision,
                 const double *intercept,const double *weights,float *out) {
#ifdef __APPLE__
    const int CHUNK = 64;
    #pragma omp parallel for num_threads(workers) schedule(static)
    for (int base_i = 0; base_i < n; base_i += CHUNK) {
        int cnt = n - base_i;
        if (cnt > CHUNK) cnt = CHUNK;
        double log_buf[64 * 6];
        double exp_buf[64 * 6];
        float p_buf[64 * 6];
        int inside_map[64];
        int n_in = 0;
        for (int t = 0; t < cnt; t++) {
            int idx = base_i + t;
            const double *pt = points + 3 * idx;
            double x = pt[0], y = pt[1], z = pt[2];
            if (x >= 0 && x <= nx - 1 && y >= 0 && y <= ny - 1 && z >= 0 && z <= nz - 1) {
                Axis a = axis(x, nx), b = axis(y, ny), c = axis(z, nz);
                Pair value[3] = {0};
                for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
                    const float *vbase = vol + 6 * ((int64_t)a.index[i] * ny + b.index[j]) * nz;
                    double w = a.w[i] * b.w[j];
                    #pragma unroll
                    for (int k = 0; k < 3; k++) {
                        Pair l = load(vbase + 6 * c.index[0] + 2 * k);
                        Pair m = load(vbase + 6 * c.index[1] + 2 * k);
                        Pair r = load(vbase + 6 * c.index[2] + 2 * k);
                        value[k] += w * (c.w[0] * l + c.w[1] * m + c.w[2] * r);
                    }
                }
                double *lb = log_buf + 6 * n_in;
                for (int k = 0; k < 3; k++) {
                    lb[2 * k] = value[k][0];
                    lb[2 * k + 1] = value[k][1];
                }
                inside_map[n_in++] = t;
            } else {
                float *p = p_buf + 6 * t;
                memcpy(p, z < 0 ? low : high, 6 * sizeof(float));
                double sum = 0;
                for (int k = 0; k < 6; k++) sum += p[k];
                if (!sum) { sum = 1; p[5] = 1; }
                for (int k = 0; k < 6; k++) p[k] /= sum;
            }
        }
        if (n_in > 0) {
            int n_exp = n_in * 6;
            vvexp(exp_buf, log_buf, &n_exp);
            for (int u = 0; u < n_in; u++) {
                float *p = p_buf + 6 * inside_map[u];
                const double *eb = exp_buf + 6 * u;
                double sum = 0;
                for (int k = 0; k < 6; k++) {
                    p[k] = (float)eb[k];
                    sum += p[k];
                }
                if (!sum) { sum = 1; p[5] = 1; }
                for (int k = 0; k < 6; k++) p[k] /= sum;
            }
        }
        double arg_buf[64 * NC];
        double gexp_buf[64 * NC];
        int fin_map[64];
        int n_fin = 0;
        for (int t = 0; t < cnt; t++) {
            double x = data[base_i + t];
            if (isfinite(x)) {
                double *ab = arg_buf + n_fin * NC;
                #pragma unroll
                for (int k = 0; k < NC; k++) {
                    double e = x - mu[k];
                    ab[k] = intercept[k] - e * e * precision[k];
                }
                fin_map[n_fin++] = t;
            }
        }
        if (n_fin > 0) {
            int n_gexp = n_fin * NC;
            vvexp(gexp_buf, arg_buf, &n_gexp);
        }
        int fin_pos = 0;
        for (int t = 0; t < cnt; t++) {
            int idx = base_i + t;
            const float *p = p_buf + 6 * t;
            double w[6], norm = 0, post[6] = {0};
            for (int k = 0; k < 6; k++) {
                w[k] = p[k] * weights[k];
                norm += w[k];
            }
            if (fin_pos < n_fin && fin_map[fin_pos] == t) {
                double *qb = gexp_buf + fin_pos * NC;
                const double *ab = arg_buf + fin_pos * NC;
                fin_pos++;
                double mass = 0;
                #pragma unroll
                for (int k = 0; k < NC; k++) {
                    qb[k] *= w[group[k]];
                    mass += qb[k];
                }
                if (mass < 1e-250) {
                    double shift = -INFINITY;
                    for (int k = 0; k < NC; k++) {
                        double lg = w[group[k]] == 0 ? -INFINITY : ab[k];
                        qb[k] = lg;
                        if (lg > shift) shift = lg;
                    }
                    mass = 0;
                    for (int k = 0; k < NC; k++) {
                        qb[k] = exp(qb[k] - shift) * w[group[k]];
                        mass += qb[k];
                    }
                }
                for (int k = 0; k < NC; k++) post[group[k]] += qb[k] / mass;
            } else {
                for (int k = 0; k < 6; k++) post[k] = w[k] / norm;
            }
            float *dst = out + 6 * ((int64_t)(idx / width) * depth + start + idx % width);
            for (int k = 0; k < 6; k++) dst[k] = (float)post[k];
        }
    }
#else
    #pragma omp parallel for num_threads(workers) schedule(static)
    for (int i=0;i<n;i++) {
        float p[6];
        sample(vol,nx,ny,nz,points+3*i,low,high,p,NULL);
        double w[6], norm=0, post[6]={0};
        for (int k=0;k<6;k++) {
            w[k]=p[k]*weights[k];
            norm+=w[k];
        }
        if (isfinite(data[i])) {
            double logits[NC],shift,err[NC];
            double mass=densities(data[i],mu,precision,intercept,w,logits,&shift,err);
            for (int k=0;k<NC;k++) post[group[k]]+=logits[k]/mass;
        } else {
            for (int k=0;k<6;k++) post[k]=w[k]/norm;
        }
        float *dst=out+6*((int64_t)(i/width)*depth+start+i%width);
        for (int k=0;k<6;k++) dst[k]=post[k];
    }
#endif
}
