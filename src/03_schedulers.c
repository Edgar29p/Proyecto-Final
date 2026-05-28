/*
 * VERSIÓN 03 — Evaluación de Planificadores (Schedulers)
 * Compara static / dynamic / guided para Tarea A (Mandelbrot — carga irregular)
 * Salida CSV → results/schedulers.csv
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>
#include <string.h>

#define WIDTH    7680
#define HEIGHT   4320
#define MAX_ITER 2000
#define RE_MIN  -2.5
#define RE_MAX   1.0
#define IM_MIN  -1.25
#define IM_MAX   1.25

typedef struct { unsigned char r, g, b; } Pixel;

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

/* Mandelbrot con scheduler configurable en runtime */
static double run_mandelbrot(Pixel *img, omp_sched_t kind, int chunk)
{
    const double dx=(RE_MAX-RE_MIN)/WIDTH, dy=(IM_MAX-IM_MIN)/HEIGHT;
    omp_set_schedule(kind, chunk);
    double t0=omp_get_wtime();
    #pragma omp parallel for schedule(runtime) default(none) shared(img) firstprivate(dx,dy)
    for(int y=0;y<HEIGHT;y++){
        double ci=IM_MIN+y*dy;
        for(int x=0;x<WIDTH;x++){
            double cr=RE_MIN+x*dx,zr=0,zi=0; int it=0;
            while(it<MAX_ITER&&zr*zr+zi*zi<4.0){
                double tmp=zr*zr-zi*zi+cr; zi=2*zr*zi+ci; zr=tmp; it++;
            }
            Pixel *p=&img[y*WIDTH+x];
            iter_to_color(it,zr,zi,&p->r,&p->g,&p->b);
        }
    }
    return omp_get_wtime()-t0;
}

int main(void)
{
    int nth=omp_get_max_threads();
    printf("=== Benchmarking Schedulers — %d hilos ===\n\n",nth);

    size_t npix=(size_t)WIDTH*HEIGHT;
    Pixel *img=malloc(npix*sizeof(Pixel));
    if(!img){perror("malloc");return 1;}

    FILE *csv=fopen("results/schedulers.csv","w");
    if(csv) fprintf(csv,"scheduler,chunk,time_s\n");

    struct { const char *name; omp_sched_t kind; int chunk; } tests[] = {
        {"static",   omp_sched_static,  0},
        {"static",   omp_sched_static,  1},
        {"static",   omp_sched_static,  4},
        {"dynamic",  omp_sched_dynamic, 1},
        {"dynamic",  omp_sched_dynamic, 4},
        {"dynamic",  omp_sched_dynamic, 16},
        {"dynamic",  omp_sched_dynamic, 64},
        {"guided",   omp_sched_guided,  1},
        {"guided",   omp_sched_guided,  4},
        {"guided",   omp_sched_guided,  16},
    };
    int ntests = (int)(sizeof(tests)/sizeof(tests[0]));

    for(int i=0;i<ntests;i++){
        double t = run_mandelbrot(img, tests[i].kind, tests[i].chunk);
        printf("%-10s chunk=%-4d : %.4f s\n", tests[i].name, tests[i].chunk, t);
        if(csv) fprintf(csv,"%s,%d,%.4f\n",tests[i].name,tests[i].chunk,t);
    }

    printf("\nResultados → results/schedulers.csv\n");
    if(csv) fclose(csv);
    free(img);
    return 0;
}
