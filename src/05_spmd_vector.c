/*
 * VERSIÓN 05 — SPMD + Vectorización + Afinidad de Hilos
 *
 * Mejoras sobre la versión paralela:
 *  1. Bucle interno del filtro reestructurado para forzar vectorización
 *     (acceso contiguo a memoria, sin branches en el bucle interno).
 *  2. Separación horizontal + vertical del Gaussiano (separable filter)
 *     → reducción de O(R²) a O(R) por pixel.
 *  3. SPMD explícito: cada hilo calcula su rango de filas sin directiva for.
 *  4. Afinidad: OMP_PROC_BIND=close OMP_PLACES=cores
 *     (para correr: OMP_PROC_BIND=close OMP_PLACES=cores ./05_spmd_vector)
 *
 * Compilar con:
 *   gcc -O3 -march=native -fopt-info-vec -fopenmp -o 05_spmd_vector \
 *       05_spmd_vector.c -lm
 * La bandera -fopt-info-vec imprime qué bucles se vectorizaron.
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

/* ── Color ───────────────────────────────────────────────────────── */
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

/* ================================================================== */
/*  TAREA A — SPMD explícito (sin omp for, partición manual de rango) */
/* ================================================================== */
static void task_A_spmd(Pixel *img)
{
    const double dx=(RE_MAX-RE_MIN)/WIDTH, dy=(IM_MAX-IM_MIN)/HEIGHT;

    #pragma omp parallel default(none) shared(img) firstprivate(dx,dy)
    {
        int tid  = omp_get_thread_num();
        int nth  = omp_get_num_threads();
        /* Cada hilo calcula su propio rango de filas */
        int y0   = tid * HEIGHT / nth;
        int y1   = (tid+1) * HEIGHT / nth;

        for(int y=y0; y<y1; y++){
            double ci = IM_MIN + y*dy;
            for(int x=0; x<WIDTH; x++){
                double cr=RE_MIN+x*dx, zr=0, zi=0; int it=0;
                while(it<MAX_ITER && zr*zr+zi*zi<4.0){
                    double tmp=zr*zr-zi*zi+cr; zi=2*zr*zi+ci; zr=tmp; it++;
                }
                Pixel *p=&img[y*WIDTH+x];
                iter_to_color(it,zr,zi,&p->r,&p->g,&p->b);
            }
        }
    }
}

/* ================================================================== */
/*  FILTRO GAUSSIANO SEPARABLE — vectorización forzada                */
/*                                                                    */
/*  Un filtro Gaussiano 2D = convolución horizontal 1D + vertical 1D  */
/*  El bucle interno itera sobre floats contiguos en memoria → el     */
/*  compilador lo vectoriza con SIMD (SSE/AVX).                       */
/*                                                                    */
/*  Usamos float (en lugar de double) para aprovechar vectores AVX    */
/*  de 256 bits con 8 floats simultáneos.                             */
/* ================================================================== */
static void build_1d_kernel(float *k, int radius, double sigma)
{
    double sum=0;
    for(int i=-radius; i<=radius; i++){
        k[i+radius]=(float)exp(-(double)i*i/(2*sigma*sigma));
        sum+=k[i+radius];
    }
    for(int i=0; i<2*radius+1; i++) k[i]/=(float)sum;
}

/*
 * Paso horizontal: para cada fila, convolucionamos en X.
 * El bucle interno sobre 'x' es contiguo en memoria y sin branches
 * → candidato ideal para auto-vectorización.
 */
static void gaussian_h(const float * restrict src_r,
                        const float * restrict src_g,
                        const float * restrict src_b,
                        float * restrict dst_r,
                        float * restrict dst_g,
                        float * restrict dst_b,
                        const float * restrict kern, int radius)
{
    int klen=2*radius+1;
    int y0, y1;
    #pragma omp parallel default(none) \
            shared(src_r,src_g,src_b,dst_r,dst_g,dst_b,kern) \
            firstprivate(radius,klen) private(y0,y1)
    {
        int tid=omp_get_thread_num(), nth=omp_get_num_threads();
        y0=tid*HEIGHT/nth; y1=(tid+1)*HEIGHT/nth;

        for(int y=y0; y<y1; y++){
            for(int x=0; x<WIDTH; x++){
                float aR=0.f, aG=0.f, aB=0.f;
                /* ─── ESTE BUCLE SE VECTORIZA ───────────────────── */
                for(int k=0; k<klen; k++){
                    int nx=x+(k-radius);
                    if(nx<0) nx=0; if(nx>=WIDTH) nx=WIDTH-1;
                    float w=kern[k];
                    aR+=w*src_r[y*WIDTH+nx];
                    aG+=w*src_g[y*WIDTH+nx];
                    aB+=w*src_b[y*WIDTH+nx];
                }
                dst_r[y*WIDTH+x]=aR;
                dst_g[y*WIDTH+x]=aG;
                dst_b[y*WIDTH+x]=aB;
            }
        }
    }
}

static void gaussian_v(const float * restrict src_r,
                        const float * restrict src_g,
                        const float * restrict src_b,
                        Pixel * restrict dst,
                        const float * restrict kern, int radius)
{
    int klen=2*radius+1;
    int y0, y1;
    #pragma omp parallel default(none) \
            shared(src_r,src_g,src_b,dst,kern) \
            firstprivate(radius,klen) private(y0,y1)
    {
        int tid=omp_get_thread_num(), nth=omp_get_num_threads();
        y0=tid*HEIGHT/nth; y1=(tid+1)*HEIGHT/nth;

        for(int y=y0; y<y1; y++){
            for(int x=0; x<WIDTH; x++){
                float aR=0.f, aG=0.f, aB=0.f;
                /* ─── ESTE BUCLE SE VECTORIZA ───────────────────── */
                for(int k=0; k<klen; k++){
                    int ny=y+(k-radius);
                    if(ny<0) ny=0; if(ny>=HEIGHT) ny=HEIGHT-1;
                    float w=kern[k];
                    aR+=w*src_r[ny*WIDTH+x];
                    aG+=w*src_g[ny*WIDTH+x];
                    aB+=w*src_b[ny*WIDTH+x];
                }
                dst[y*WIDTH+x].r=(unsigned char)(aR+.5f);
                dst[y*WIDTH+x].g=(unsigned char)(aG+.5f);
                dst[y*WIDTH+x].b=(unsigned char)(aB+.5f);
            }
        }
    }
}

/* ================================================================== */
/*  HISTOGRAMA con reducción (sin false sharing)                      */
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
        long lr[256],lg[256],lb[256];
        memset(lr,0,sizeof lr); memset(lg,0,sizeof lg); memset(lb,0,sizeof lb);
        #pragma omp for schedule(static) nowait
        for(long i=0;i<(long)WIDTH*HEIGHT;i++){
            lr[img[i].r]++; lg[img[i].g]++; lb[img[i].b]++;
        }
        #pragma omp critical
        for(int k=0;k<256;k++){ hr[k]+=lr[k]; hg[k]+=lg[k]; hb[k]+=lb[k]; }
    }
    return omp_get_wtime()-t0;
}

static int write_ppm(const char *path, const Pixel *img)
{
    FILE *f=fopen(path,"wb"); if(!f){perror(path);return -1;}
    fprintf(f,"P6\n%d %d\n255\n",WIDTH,HEIGHT);
    fwrite(img,sizeof(Pixel),(size_t)WIDTH*HEIGHT,f);
    fclose(f); return 0;
}

/* ================================================================== */
/*  BENCHMARK de escalabilidad (threads 1..max)                       */
/* ================================================================== */
static void bench_scalability(FILE *csv)
{
    printf("\n=== Benchmark de Escalabilidad ===\n");
    printf("%-8s %-14s %-14s %-12s %-10s\n",
           "Hilos","T_Mandel(s)","T_Gauss(s)","T_Total(s)","Speedup");

    /* Tiempo secuencial de referencia */
    int max_nth = omp_get_max_threads();
    float *tmp_r=malloc((size_t)WIDTH*HEIGHT*sizeof(float));
    float *tmp_g=malloc((size_t)WIDTH*HEIGHT*sizeof(float));
    float *tmp_b=malloc((size_t)WIDTH*HEIGHT*sizeof(float));
    float *buf_r=malloc((size_t)WIDTH*HEIGHT*sizeof(float));
    float *buf_g=malloc((size_t)WIDTH*HEIGHT*sizeof(float));
    float *buf_b=malloc((size_t)WIDTH*HEIGHT*sizeof(float));
    float  kern1d[2*GAUSS_RADIUS+1];
    Pixel *img_m=malloc((size_t)WIDTH*HEIGHT*sizeof(Pixel));
    Pixel *img_b=malloc((size_t)WIDTH*HEIGHT*sizeof(Pixel));
    long   hr[256],hg[256],hb[256];

    build_1d_kernel(kern1d,GAUSS_RADIUS,GAUSS_SIGMA);

    double t_ref = -1.0;
    if(csv) fprintf(csv,"threads,tA,tB,total,speedup\n");

    for(int nth=1; nth<=max_nth; nth++){
        omp_set_num_threads(nth);

        double t0,t1,tA,tB,tH;

        t0=omp_get_wtime(); task_A_spmd(img_m); t1=omp_get_wtime(); tA=t1-t0;

        /* Convertir a float para filtro separable */
        for(long i=0;i<(long)WIDTH*HEIGHT;i++){
            tmp_r[i]=img_m[i].r; tmp_g[i]=img_m[i].g; tmp_b[i]=img_m[i].b;
        }
        t0=omp_get_wtime();
        gaussian_h(tmp_r,tmp_g,tmp_b,buf_r,buf_g,buf_b,kern1d,GAUSS_RADIUS);
        gaussian_v(buf_r,buf_g,buf_b,img_b,kern1d,GAUSS_RADIUS);
        t1=omp_get_wtime(); tB=t1-t0;

        tH=histogram_reduction(img_b,hr,hg,hb);
        double total=tA+tB+tH;
        if(nth==1) t_ref=total;
        double speedup=t_ref/total;

        printf("%-8d %-14.3f %-14.3f %-12.3f %-10.3f\n",nth,tA,tB,total,speedup);
        if(csv) fprintf(csv,"%d,%.4f,%.4f,%.4f,%.4f\n",nth,tA,tB,total,speedup);
    }

    /* Guardar una imagen final */
    write_ppm("mandelbrot_spmd_blur.ppm", img_b);

    free(tmp_r);free(tmp_g);free(tmp_b);
    free(buf_r);free(buf_g);free(buf_b);
    free(img_m);free(img_b);
}

int main(void)
{
    printf("=== SPMD + Vectorización + Afinidad ===\n");
    printf("Hilos máximos: %d\n", omp_get_max_threads());

    /* Verificar afinidad */
    const char *bind  = getenv("OMP_PROC_BIND");
    const char *places= getenv("OMP_PLACES");
    printf("OMP_PROC_BIND = %s\n", bind   ? bind   : "(no definida)");
    printf("OMP_PLACES    = %s\n", places ? places : "(no definida)");
    printf("\nPara activar afinidad:\n");
    printf("  export OMP_PROC_BIND=close\n");
    printf("  export OMP_PLACES=cores\n\n");

    FILE *csv=fopen("results/scalability.csv","w");

    bench_scalability(csv);

    if(csv) fclose(csv);
    printf("\nDatos guardados en results/scalability.csv\n");
    printf("Imagen: mandelbrot_spmd_blur.ppm\n");
    return 0;
}
