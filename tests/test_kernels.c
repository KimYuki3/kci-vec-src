/* The vector forms of the kernels (AVX2 / AVX-512 / NEON, whichever this build has) against plain loops, on
 * every length up to 300 and on the largest values the index can hold: integer sums must be equal, float ones close.
 *   gcc -O2 -march=native -I. tests/test_kernels.c -lpthread -lm -o test_kernels     (includes kci_vec.c; run under ASan too)
 */
#include "kci_vec.c"
#include <stdio.h>

static int fails=0;
#define CHECK(c, ...) do{ if(!(c)){ if(fails++<20){ printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); } } }while(0)
static uint32_t rs=12345; static uint32_t rnd(void){ rs^=rs<<13; rs^=rs>>17; rs^=rs<<5; return rs; }
static float frnd(void){ return (float)(rnd()>>8)/(float)(1<<24)*2.0f-1.0f; }

int main(void){
    for(int big=0; big<2; big++) for(int n=1;n<=300;n++){
        /* exact sizes from malloc, so that ASan sees a read past the end */
        int8_t *a=malloc(n), *b=malloc(n); int16_t *w=malloc(2*n), *x=malloc(2*n); uint8_t *c=malloc(n); float *f=malloc(4*n), *g=malloc(4*n); uint16_t *h=malloc(2*n);
        const int wm = big ? (int)(2.1e9/(127.0*n)>32767 ? 32767 : 2.1e9/(127.0*n)) : 1000;
        for(int i=0;i<n;i++){ a[i]=(int8_t)(big ? 127 : (int)(rnd()%255)-127); b[i]=(int8_t)(big ? (n&1 ? -127 : 127) : (int)(rnd()%255)-127);
            w[i]=(int16_t)(big ? wm : (int)(rnd()%2001)-1000); x[i]=(int16_t)(big ? 2000 : (int)(rnd()%4001)-2000); f[i]=frnd(); g[i]=frnd(); }
        int64_t s1=0, s2=0, s3=0; for(int i=0;i<n;i++){ s1+=a[i]*b[i]; s2+=(int64_t)w[i]*b[i]; s3+=(int64_t)w[i]*x[i]; }
        int32_t as=0; for(int i=0;i<n;i++) as+=a[i];
        CHECK(sdot_n(n,a,b)==s1, "sdot_n %d", n); CHECK(kv_sdot_v(n,a,as,b)==s1, "kv_sdot_v %d", n);
        CHECK(kv_dot_i16i8(n,w,b)==s2, "kv_dot_i16i8 %d", n);
        if(llabs(s3)<2000000000LL) CHECK(kv_dot_i16(n,w,x)==s3, "kv_dot_i16 %d", n);
        for(int bits=2;bits<=4;bits+=2){ const size_t pb = bits==4 ? kv_pk4(n) : kv_pk2(n); uint8_t *p=malloc(pb); int64_t t=0;
            for(int i=0;i<n;i++){ c[i]=(uint8_t)(big ? (1<<bits)-1 : rnd()&((1u<<bits)-1)); t+=(int64_t)w[i]*c[i]; }
            kv_pack(bits,n,c,p);
            CHECK((bits==4 ? kv_dot_i16pk(4,n,w,p) : kv_dot_i16pk(2,n,w,p))==t, "kv_dot_i16pk %d bits %d", bits, n); free(p); }
        /* halves, the largest value, rounding to 16 bits */
        kv_f2h_row(n,f,h); double e=0; float mx=0;
        for(int i=0;i<n;i++){ CHECK(h[i]==kv_f2h(f[i]), "kv_f2h_row %d", n); e+=(double)g[i]*kv_h2f(h[i]); if(fabsf(f[i])>mx) mx=fabsf(f[i]); }
        CHECK(fabs(hdot(n,g,h)-e)<1e-4, "hdot %d", n); CHECK(kv_absmax(n,f)==mx, "kv_absmax %d", n);
        kv_round16(n,f,32000.0f,x); for(int i=0;i<n;i++) CHECK(x[i]==(int16_t)lrintf(f[i]*32000.0f), "kv_round16 %d", n);
        if(n>2){ float keep=f[n/2]; f[n/2]=NAN; mx=0; for(int i=0;i<n;i++) if(fabsf(f[i])>mx) mx=fabsf(f[i]); CHECK(kv_absmax(n,f)==mx, "kv_absmax with a NaN %d", n); f[n/2]=keep; }
        free(a); free(b); free(w); free(x); free(c); free(f); free(g); free(h);
    }
    /* the sums of the quantized graph's blocks */
    for(int M=1;M<=260;M++) for(int big=0;big<2;big++){ const int P=(M+1)/2; uint8_t *blk=malloc(M*16), *lut=malloc(M*16), *E=malloc(P*16), *O=calloc(P,16); uint16_t o[32], o2[16];
        const int top = 65000/M<255 ? 65000/M : 255;
        for(int i=0;i<M*16;i++){ blk[i]=(uint8_t)rnd(); lut[i]=(uint8_t)(big ? top : (int)(rnd()%(unsigned)(top+1))); }
        for(int p=0;p<P;p++){ memcpy(E+p*16,lut+2*p*16,16); if(2*p+1<M) memcpy(O+p*16,lut+(2*p+1)*16,16); }
        kv_qg_sum32(blk,lut,M,o); kv_qg_sum16(blk,E,O,P,o2);
        for(int j=0;j<16;j++){ unsigned lo=0, hi=0, t=0; for(int m=0;m<M;m++){ lo+=lut[m*16+(blk[m*16+j]&15)]; hi+=lut[m*16+(blk[m*16+j]>>4)]; }
            for(int p=0;p<P;p++) t+=E[p*16+(blk[p*16+j]&15)]+O[p*16+(blk[p*16+j]>>4)];
            CHECK(o[j]==lo && o[16+j]==hi, "kv_qg_sum32 M %d", M); CHECK(o2[j]==t, "kv_qg_sum16 M %d", M); }
        free(blk); free(lut); free(E); free(O); }
    /* a query's table */
    for(int M=1;M<=130;M+=3) for(int dp=1;dp<=2;dp++){ float *pq=malloc(M*32*4), *q=malloc((size_t)dp*M*4), *lf=malloc(M*16*4), base, invs; uint8_t *lut=malloc((M+4)*16);
        for(int i=0;i<M*32;i++) pq[i]=frnd();
        for(int i=0;i<dp*M;i++) q[i]=frnd();
        kv_lut_build(pq,M,dp,q,dp*M,lf,lut,&base,&invs,255); double sm=0;
        for(int m=0;m<M;m++){ float v[16], lo=1e30f; for(int j=0;j<16;j++){ v[j]=q[dp*m]*pq[m*32+2*j]+(dp==2 ? q[2*m+1] : 0)*pq[m*32+2*j+1]; if(v[j]<lo) lo=v[j]; } sm+=lo;
            for(int j=0;j<16;j++){ CHECK(fabsf(lf[m*16+j]-(v[j]-lo))<1e-5f, "kv_lut_build M %d dp %d", M, dp); CHECK(fabsf((float)lut[m*16+j]*invs-(v[j]-lo))<=0.501f*invs+1e-5f, "kv_lut_build, bytes, M %d", M); } }
        CHECK(fabs(sm-base)<1e-3, "kv_lut_build base"); free(pq); free(q); free(lf); free(lut); }
    printf(fails ? "%d FAILED\n" : "ALL PASS\n", fails); return fails!=0;
}
