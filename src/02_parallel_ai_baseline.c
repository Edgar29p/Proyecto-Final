/*
 * PROYECTO: Mandelbrot 8K + Filtro Gaussiano
 * VERSIÓN:  02 - Línea Base Paralela de la IA (OpenMP)
 *
 * Prompt usado para paralelizar (IA generativa):
 * "Take the sequential C program below and parallelize it using OpenMP.
 *  Parallelize both Task A (Mandelbrot rendering) and Task B (Gaussian blur)
 *  using #pragma omp parallel for. Use schedule(static) as the default scheduler.
 *  Also parallelize the color histogram computation using omp atomic.
 *  Add omp_get_wtime() for timing. Keep all OpenMP directives minimal and correct."
 *
 * ERRORES / CUELLOS DE BOTELLA DETECTADOS en el código inicial de la IA:
 *  1. La IA colocó la directiva parallel for fuera del bucle y sin collapse,
 *     dejando el bucle interior (kx) sin paralelismo adecuado en Tarea B.
 *  2. El histograma con atomic presentaba false sharing (ver versión 04).
 *  3. La IA no eligió chunk size óptimo para Mandelbrot (carga muy irregular).
 *     Eso se corrige en la versión 03.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

/* ─── Parámetros ───────────────────────────────────────────────────── */
#define WIDTH        7680
#define HEIGHT       4320
#define MAX_ITER     2000
#define RE_MIN  -2.5
#define RE_MAX   1.0
#define IM_MIN  -1.25
#define IM_MAX   1.25
#define GAUSS_RADIUS 15
#define GAUSS_SIGMA  5.0

typedef struct { unsigned char r, g, b; } Pixel;

/* ──────────────────────── Color ───────────────────────────────────── */
static inline void iter_to_color(int iter, double zr, double zi,
                                  unsigned char *R, unsigned char *G,
                                  unsigned char *B)
{
    if (iter == MAX_ITER) { *R = *G = *B = 0; return; }
    double log_zn = log(zr * zr + zi * zi) * 0.5;
    double nu     = iter - log(log_zn / log(2.0)) / log(2.0);
    double t      = fmod(nu * 0.015, 1.0);
    if (t < 0) t += 1.0;
    double h = t * 360.0;
    double s = 0.9, v = 1.0 - 0.3 * t;
    int    hi = (int)(h / 60.0) % 6;
    double f  = h / 60.0 - (int)(h / 60.0);
    double p  = v*(1-s), q = v*(1-f*s), tv = v*(1-(1-f)*s);
    double rr, gg, bb;
    switch (hi) {
        case 0: rr=v;  gg=tv; bb=p;  break;
        case 1: rr=q;  gg=v;  bb=p;  break;
        case 2: rr=p;  gg=v;  bb=tv; break;
        case 3: rr=p;  gg=q;  bb=v;  break;
        case 4: rr=tv; gg=p;  bb=v;  break;
        default:rr=v;  gg=p;  bb=q;  break;
    }
    *R=(unsigned char)(rr*255); *G=(unsigned char)(gg*255); *B=(unsigned char)(bb*255);
}

/* ──────────────────────── Kernel Gaussiano ────────────────────────── */
static void build_gaussian_kernel(double *kern, int radius, double sigma)
{
    int size = 2 * radius + 1;
    double sum = 0.0;
    for (int j = 0; j < size; j++)
        for (int i = 0; i < size; i++) {
            double x = i-radius, y2 = j-radius;
            double v = exp(-(x*x+y2*y2)/(2.0*sigma*sigma));
            kern[j*size+i] = v; sum += v;
        }
    for (int k = 0; k < size*size; k++) kern[k] /= sum;
}

/* ================================================================== */
/*  TAREA A — Mandelbrot con OpenMP (static, schedule por defecto)    */
/* ================================================================== */
static void task_A_mandelbrot_omp(Pixel *img)
{
    const double dx = (RE_MAX - RE_MIN) / WIDTH;
    const double dy = (IM_MAX - IM_MIN) / HEIGHT;

    /* IA baseline: schedule(static) sin chunk size explícito */
    #pragma omp parallel for schedule(static) default(none) \
            shared(img) firstprivate(dx, dy)
    for (int y = 0; y < HEIGHT; y++) {
        double ci = IM_MIN + y * dy;
        for (int x = 0; x < WIDTH; x++) {
            double cr = RE_MIN + x * dx;
            double zr = 0.0, zi = 0.0;
            int iter = 0;
            while (iter < MAX_ITER && zr*zr+zi*zi < 4.0) {
                double tmp = zr*zr - zi*zi + cr;
                zi = 2.0*zr*zi + ci; zr = tmp; iter++;
            }
            Pixel *p = &img[y*WIDTH+x];
            iter_to_color(iter, zr, zi, &p->r, &p->g, &p->b);
        }
    }
}

/* ================================================================== */
/*  TAREA B — Gaussiano con OpenMP                                    */
/* ================================================================== */
static void task_B_gaussian_omp(const Pixel *src, Pixel *dst,
                                 const double *kern, int radius)
{
    int size = 2 * radius + 1;

    #pragma omp parallel for schedule(static) default(none) \
            shared(src, dst, kern) firstprivate(radius, size)
    for (int y = 0; y < HEIGHT; y++) {
        for (int x = 0; x < WIDTH; x++) {
            double accR = 0.0, accG = 0.0, accB = 0.0;
            for (int ky = -radius; ky <= radius; ky++) {
                int ny = y + ky;
                if (ny < 0) ny = 0; if (ny >= HEIGHT) ny = HEIGHT-1;
                for (int kx = -radius; kx <= radius; kx++) {
                    int nx = x + kx;
                    if (nx < 0) nx = 0; if (nx >= WIDTH) nx = WIDTH-1;
                    double w = kern[(ky+radius)*size+(kx+radius)];
                    const Pixel *sp = &src[ny*WIDTH+nx];
                    accR += w*sp->r; accG += w*sp->g; accB += w*sp->b;
                }
            }
            dst[y*WIDTH+x].r = (unsigned char)(accR+0.5);
            dst[y*WIDTH+x].g = (unsigned char)(accG+0.5);
            dst[y*WIDTH+x].b = (unsigned char)(accB+0.5);
        }
    }
}

/* ================================================================== */
/*  HISTOGRAMA — con omp atomic (versión con posible false sharing)   */
/* ================================================================== */
static void compute_histogram_atomic(const Pixel *img,
                                      long *hist_r, long *hist_g, long *hist_b)
{
    memset(hist_r, 0, 256*sizeof(long));
    memset(hist_g, 0, 256*sizeof(long));
    memset(hist_b, 0, 256*sizeof(long));

    #pragma omp parallel for schedule(static) default(none) \
            shared(img, hist_r, hist_g, hist_b)
    for (long i = 0; i < (long)WIDTH*HEIGHT; i++) {
        #pragma omp atomic
        hist_r[img[i].r]++;
        #pragma omp atomic
        hist_g[img[i].g]++;
        #pragma omp atomic
        hist_b[img[i].b]++;
    }
}

/* ──────────────────────── PPM ─────────────────────────────────────── */
static int write_ppm(const char *path, const Pixel *img)
{
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); return -1; }
    fprintf(f, "P6\n%d %d\n255\n", WIDTH, HEIGHT);
    fwrite(img, sizeof(Pixel), (size_t)WIDTH*HEIGHT, f);
    fclose(f); return 0;
}

/* ================================================================== */
/*  MAIN                                                               */
/* ================================================================== */
int main(void)
{
    int nthreads = omp_get_max_threads();
    printf("=== Mandelbrot 8K — Línea Base Paralela de la IA (OpenMP) ===\n");
    printf("Hilos disponibles: %d\n\n", nthreads);

    size_t npix = (size_t)WIDTH * HEIGHT;
    Pixel  *img_m = malloc(npix * sizeof(Pixel));
    Pixel  *img_b = malloc(npix * sizeof(Pixel));
    int     ks = 2*GAUSS_RADIUS+1;
    double *kern = malloc((size_t)ks*ks*sizeof(double));
    long    hr[256], hg[256], hb[256];

    build_gaussian_kernel(kern, GAUSS_RADIUS, GAUSS_SIGMA);

    double t0, t1;

    t0 = omp_get_wtime();
    task_A_mandelbrot_omp(img_m);
    t1 = omp_get_wtime();
    printf("Tarea A (Mandelbrot)  : %.3f s\n", t1-t0);

    t0 = omp_get_wtime();
    task_B_gaussian_omp(img_m, img_b, kern, GAUSS_RADIUS);
    t1 = omp_get_wtime();
    printf("Tarea B (Gaussiano)   : %.3f s\n", t1-t0);

    t0 = omp_get_wtime();
    compute_histogram_atomic(img_b, hr, hg, hb);
    t1 = omp_get_wtime();
    printf("Histograma (atomic)   : %.3f s\n", t1-t0);

    write_ppm("mandelbrot_8k_omp.ppm",  img_m);
    write_ppm("mandelbrot_blur_omp.ppm", img_b);

    free(img_m); free(img_b); free(kern);
    return 0;
}
