/*
 * VERSIÓN 04 — Sincronización y False Sharing
 *
 * Compara tres implementaciones del histograma de colores:
 *  A) atomic   — exclusión mutua con #pragma omp atomic
 *  B) critical — exclusión mutua con #pragma omp critical
 *  C) reduction — variables locales por hilo + reducción manual
 *                 (EVITA false sharing completamente)
 *
 * FALSE SHARING en el histograma:
 *   hist[256] con 'long' (8 bytes) ocupa 256*8 = 2048 bytes.
 *   Una línea de caché típica = 64 bytes = 8 longs.
 *   Si el hilo 0 escribe hist[0] y el hilo 1 escribe hist[1],
 *   ambas entradas caen en la MISMA línea de caché → invalidación
 *   mutua constante = false sharing severo.
 *   La solución: cada hilo mantiene su propio histograma local (privado)
 *   y al final se suman (reduce).
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

#define WIDTH    7680
#define HEIGHT   4320
#define MAX_ITER 2000
#define RE_MIN  -2.5
#define RE_MAX   1.0
#define IM_MIN  -1.25
#define IM_MAX   1.25
#define GAUSS_RADIUS 15
#define GAUSS_SIGMA  5.0

typedef struct { unsigned char r, g, b; } Pixel;

/* ── Helpers reutilizados ───────────────────────────────────────────── */
static inline void iter_to_color(int iter, double zr, double zi,
                                  unsigned char *R, unsigned char *G, unsigned char *B)
{
    if(iter==MAX_ITER){*R=*G=*B=0;return;}
    double log_zn=log(zr*zr+zi*zi)*0.5;
    double nu=iter-log(log_zn/log(2.0))/log(2.0);
    double t=fmod(nu*0.015,1.0); if(t<0)t+=1.0;
    double h=t*360.0,s=0.9,v=1.0-0.3*t;
    int hi=(int)(h/60.0)%6; double f=h/60.0-(int)(h/60.0);
    double p=v*(1-s),q=v*(1-f*s),tv=v*(1-(1-f)*s),rr,gg,bb;
    switch(hi){case 0:rr=v;gg=tv;bb=p;break;case 1:rr=q;gg=v;bb=p;break;
               case 2:rr=p;gg=v;bb=tv;break;case 3:rr=p;gg=q;bb=v;break;
               case 4:rr=tv;gg=p;bb=v;break;default:rr=v;gg=p;bb=q;break;}
    *R=(unsigned char)(rr*255);*G=(unsigned char)(gg*255);*B=(unsigned char)(bb*255);
}

static void build_gaussian_kernel(double *kern,int radius,double sigma)
{
    int size=2*radius+1; double sum=0;
    for(int j=0;j<size;j++) for(int i=0;i<size;i++){
        double x=i-radius,y=j-radius,v=exp(-(x*x+y*y)/(2*sigma*sigma));
        kern[j*size+i]=v; sum+=v;
    }
    for(int k=0;k<size*size;k++) kern[k]/=sum;
}

static void mandelbrot_optimal(Pixel *img)
{
    const double dx=(RE_MAX-RE_MIN)/WIDTH, dy=(IM_MAX-IM_MIN)/HEIGHT;
    #pragma omp parallel for schedule(dynamic,4) default(none) shared(img) firstprivate(dx,dy)
    for(int y=0;y<HEIGHT;y++){
        double ci=IM_MIN+y*dy;
        for(int x=0;x<WIDTH;x++){
            double cr=RE_MIN+x*dx,zr=0,zi=0; int it=0;
            while(it<MAX_ITER&&zr*zr+zi*zi<4.0){double tmp=zr*zr-zi*zi+cr;zi=2*zr*zi+ci;zr=tmp;it++;}
            Pixel *p=&img[y*WIDTH+x]; iter_to_color(it,zr,zi,&p->r,&p->g,&p->b);
        }
    }
}

static void gaussian_omp(const Pixel *src,Pixel *dst,const double *kern,int radius)
{
    int size=2*radius+1;
    #pragma omp parallel for schedule(static) default(none) shared(src,dst,kern) firstprivate(radius,size)
    for(int y=0;y<HEIGHT;y++){
        for(int x=0;x<WIDTH;x++){
            double aR=0,aG=0,aB=0;
            for(int ky=-radius;ky<=radius;ky++){
                int ny=y+ky; if(ny<0)ny=0; if(ny>=HEIGHT)ny=HEIGHT-1;
                for(int kx=-radius;kx<=radius;kx++){
                    int nx=x+kx; if(nx<0)nx=0; if(nx>=WIDTH)nx=WIDTH-1;
                    double w=kern[(ky+radius)*size+(kx+radius)];
                    aR+=w*src[ny*WIDTH+nx].r; aG+=w*src[ny*WIDTH+nx].g; aB+=w*src[ny*WIDTH+nx].b;
                }
            }
            dst[y*WIDTH+x].r=(unsigned char)(aR+.5);
            dst[y*WIDTH+x].g=(unsigned char)(aG+.5);
            dst[y*WIDTH+x].b=(unsigned char)(aB+.5);
        }
    }
}

/* ================================================================== */
/*  A) HISTOGRAMA con omp atomic — PADECE FALSE SHARING               */
/* ================================================================== */
static double histogram_atomic(const Pixel *img,
                                long *hr, long *hg, long *hb)
{
    memset(hr,0,256*sizeof(long));
    memset(hg,0,256*sizeof(long));
    memset(hb,0,256*sizeof(long));
    double t0=omp_get_wtime();
    #pragma omp parallel for schedule(static) default(none) shared(img,hr,hg,hb)
    for(long i=0;i<(long)WIDTH*HEIGHT;i++){
        #pragma omp atomic
        hr[img[i].r]++;
        #pragma omp atomic
        hg[img[i].g]++;
        #pragma omp atomic
        hb[img[i].b]++;
    }
    return omp_get_wtime()-t0;
}

/* ================================================================== */
/*  B) HISTOGRAMA con omp critical — más exclusión, más overhead      */
/* ================================================================== */
static double histogram_critical(const Pixel *img,
                                  long *hr, long *hg, long *hb)
{
    memset(hr,0,256*sizeof(long));
    memset(hg,0,256*sizeof(long));
    memset(hb,0,256*sizeof(long));
    double t0=omp_get_wtime();
    #pragma omp parallel for schedule(static) default(none) shared(img,hr,hg,hb)
    for(long i=0;i<(long)WIDTH*HEIGHT;i++){
        #pragma omp critical
        {
            hr[img[i].r]++;
            hg[img[i].g]++;
            hb[img[i].b]++;
        }
    }
    return omp_get_wtime()-t0;
}

/* ================================================================== */
/*  C) HISTOGRAMA con reducción local — SIN false sharing             */
/*     Cada hilo tiene su arreglo local en stack (privado).           */
/*     Al final se suma en una sección crítica breve.                  */
/* ================================================================== */
static double histogram_reduction(const Pixel *img,
                                   long *hr, long *hg, long *hb)
{
    memset(hr,0,256*sizeof(long));
    memset(hg,0,256*sizeof(long));
    memset(hb,0,256*sizeof(long));
    double t0=omp_get_wtime();

    #pragma omp parallel default(none) shared(img,hr,hg,hb)
    {
        /* Variables PRIVADAS por hilo — sin compartición de caché */
        long local_r[256], local_g[256], local_b[256];
        memset(local_r,0,sizeof(local_r));
        memset(local_g,0,sizeof(local_g));
        memset(local_b,0,sizeof(local_b));

        #pragma omp for schedule(static) nowait
        for(long i=0;i<(long)WIDTH*HEIGHT;i++){
            local_r[img[i].r]++;
            local_g[img[i].g]++;
            local_b[img[i].b]++;
        }

        /* Reducción manual — una sola sección crítica por hilo */
        #pragma omp critical
        for(int k=0;k<256;k++){
            hr[k]+=local_r[k];
            hg[k]+=local_g[k];
            hb[k]+=local_b[k];
        }
    }
    return omp_get_wtime()-t0;
}

int main(void)
{
    int nth=omp_get_max_threads();
    printf("=== Sincronización y False Sharing — %d hilos ===\n\n",nth);

    size_t npix=(size_t)WIDTH*HEIGHT;
    Pixel *img_m=malloc(npix*sizeof(Pixel));
    Pixel *img_b=malloc(npix*sizeof(Pixel));
    int ks=2*GAUSS_RADIUS+1;
    double *kern=malloc((size_t)ks*ks*sizeof(double));
    long hr[256],hg[256],hb[256];

    build_gaussian_kernel(kern,GAUSS_RADIUS,GAUSS_SIGMA);
    mandelbrot_optimal(img_m);
    gaussian_omp(img_m,img_b,kern,GAUSS_RADIUS);

    double tA,tB,tC;
    int REPS=3;
    tA=tB=tC=0;
    for(int r=0;r<REPS;r++){
        tA+=histogram_atomic(img_b,hr,hg,hb);
        tB+=histogram_critical(img_b,hr,hg,hb);
        tC+=histogram_reduction(img_b,hr,hg,hb);
    }
    tA/=REPS; tB/=REPS; tC/=REPS;

    printf("Histograma atomic   : %.4f s  ← false sharing posible\n", tA);
    printf("Histograma critical : %.4f s  ← serialización total\n",   tB);
    printf("Histograma reduction: %.4f s  ← sin false sharing\n",     tC);
    printf("\nSpeedup reduction vs atomic  : %.2fx\n", tA/tC);
    printf("Speedup reduction vs critical: %.2fx\n", tB/tC);

    printf("\n--- Análisis de False Sharing ---\n");
    printf("Un arreglo long[256] = %zu bytes. Línea caché = 64 bytes = 8 longs.\n",
           256*sizeof(long));
    printf("Con atomic: cada incremento invalida la línea de otros hilos → false sharing.\n");
    printf("Con reduction: arreglos locales en stack, cada hilo en su propio espacio → no compartido.\n");

    FILE *csv=fopen("results/sync_comparison.csv","w");
    if(csv){
        fprintf(csv,"method,time_s\natomic,%.4f\ncritical,%.4f\nreduction,%.4f\n",tA,tB,tC);
        fclose(csv);
    }

    free(img_m); free(img_b); free(kern);
    return 0;
}
