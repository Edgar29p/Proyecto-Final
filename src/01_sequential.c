/*
 * PROYECTO: Mandelbrot 8K + Filtro Gaussiano
 * VERSIÓN:  01 - Código Secuencial Base
 *
 * Prompt usado para generar este código (IA generativa):
 * "Write a purely sequential C program that:
 *  1) Renders an 8K (7680x4320) Mandelbrot set image with 2000 max iterations,
 *     storing pixel colors via a smooth coloring formula into a PPM file.
 *  2) Applies a heavy 2D Gaussian blur (radius=15, sigma=5) convolution filter
 *     over the generated image and saves the result to another PPM file.
 *  Use only standard C99, no external libraries."
 */

#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

/* ─── Parámetros de imagen ─────────────────────────────────────────── */
#define WIDTH        7680
#define HEIGHT       4320
#define MAX_ITER     2000

/* ─── Parámetros del fractal ───────────────────────────────────────── */
#define RE_MIN  -2.5
#define RE_MAX   1.0
#define IM_MIN  -1.25
#define IM_MAX   1.25

/* ─── Parámetros del filtro Gaussiano ─────────────────────────────── */
#define GAUSS_RADIUS 15      /* kernel de (2R+1)^2 = 31x31 */
#define GAUSS_SIGMA  5.0

/* ─── Tipo de pixel RGB ────────────────────────────────────────────── */
typedef struct { unsigned char r, g, b; } Pixel;

/* ================================================================== */
/*  PALETA DE COLOR (mapeo iteración → RGB usando smooth coloring)     */
/* ================================================================== */
static void iter_to_color(int iter, double zr, double zi,
                           unsigned char *R, unsigned char *G, unsigned char *B)
{
    if (iter == MAX_ITER) { *R = *G = *B = 0; return; }

    /* Smooth coloring: nu = iter - log2(log2(|z|)) */
    double log_zn  = log(zr * zr + zi * zi) * 0.5;
    double nu      = iter - log(log_zn / log(2.0)) / log(2.0);
    double t       = fmod(nu * 0.015, 1.0);
    if (t < 0) t += 1.0;

    /* Gradiente cíclico: azul → cyan → blanco → amarillo → naranja */
    double h = t * 360.0;
    double s = 0.9, v = 1.0 - 0.3 * t;
    int    hi = (int)(h / 60.0) % 6;
    double f  = h / 60.0 - (int)(h / 60.0);
    double p  = v * (1 - s), q = v * (1 - f * s), tv = v * (1 - (1 - f) * s);
    double rr, gg, bb;
    switch (hi) {
        case 0: rr=v;  gg=tv; bb=p;  break;
        case 1: rr=q;  gg=v;  bb=p;  break;
        case 2: rr=p;  gg=v;  bb=tv; break;
        case 3: rr=p;  gg=q;  bb=v;  break;
        case 4: rr=tv; gg=p;  bb=v;  break;
        default:rr=v;  gg=p;  bb=q;  break;
    }
    *R = (unsigned char)(rr * 255);
    *G = (unsigned char)(gg * 255);
    *B = (unsigned char)(bb * 255);
}

/* ================================================================== */
/*  TAREA A: Generar imagen Mandelbrot                                 */
/* ================================================================== */
static void task_A_mandelbrot(Pixel *img)
{
    const double dx = (RE_MAX - RE_MIN) / WIDTH;
    const double dy = (IM_MAX - IM_MIN) / HEIGHT;

    for (int y = 0; y < HEIGHT; y++) {
        double ci = IM_MIN + y * dy;
        for (int x = 0; x < WIDTH; x++) {
            double cr = RE_MIN + x * dx;
            double zr = 0.0, zi = 0.0;
            int iter = 0;
            while (iter < MAX_ITER && zr * zr + zi * zi < 4.0) {
                double tmp = zr * zr - zi * zi + cr;
                zi = 2.0 * zr * zi + ci;
                zr = tmp;
                iter++;
            }
            Pixel *p = &img[y * WIDTH + x];
            iter_to_color(iter, zr, zi, &p->r, &p->g, &p->b);
        }
    }
}

/* ================================================================== */
/*  CONSTRUCCIÓN DEL KERNEL GAUSSIANO                                  */
/* ================================================================== */
static void build_gaussian_kernel(double *kern, int radius, double sigma)
{
    int size = 2 * radius + 1;
    double sum = 0.0;
    for (int j = 0; j < size; j++) {
        for (int i = 0; i < size; i++) {
            double x = i - radius, y2 = j - radius;
            double v = exp(-(x * x + y2 * y2) / (2.0 * sigma * sigma));
            kern[j * size + i] = v;
            sum += v;
        }
    }
    /* Normalizar */
    for (int k = 0; k < size * size; k++) kern[k] /= sum;
}

/* ================================================================== */
/*  TAREA B: Filtro de Convolución Gaussiana 2D                       */
/* ================================================================== */
static void task_B_gaussian(const Pixel *src, Pixel *dst,
                             const double *kern, int radius)
{
    int size = 2 * radius + 1;

    for (int y = 0; y < HEIGHT; y++) {
        for (int x = 0; x < WIDTH; x++) {
            double accR = 0.0, accG = 0.0, accB = 0.0;
            for (int ky = -radius; ky <= radius; ky++) {
                int ny = y + ky;
                if (ny < 0) ny = 0;
                if (ny >= HEIGHT) ny = HEIGHT - 1;
                for (int kx = -radius; kx <= radius; kx++) {
                    int nx = x + kx;
                    if (nx < 0) nx = 0;
                    if (nx >= WIDTH) nx = WIDTH - 1;
                    double w = kern[(ky + radius) * size + (kx + radius)];
                    const Pixel *sp = &src[ny * WIDTH + nx];
                    accR += w * sp->r;
                    accG += w * sp->g;
                    accB += w * sp->b;
                }
            }
            Pixel *dp = &dst[y * WIDTH + x];
            dp->r = (unsigned char)(accR + 0.5);
            dp->g = (unsigned char)(accG + 0.5);
            dp->b = (unsigned char)(accB + 0.5);
        }
    }
}

/* ================================================================== */
/*  HISTOGRAMA DE COLORES (versión secuencial simple)                  */
/* ================================================================== */
static void compute_histogram(const Pixel *img, long *hist_r,
                               long *hist_g, long *hist_b)
{
    memset(hist_r, 0, 256 * sizeof(long));
    memset(hist_g, 0, 256 * sizeof(long));
    memset(hist_b, 0, 256 * sizeof(long));
    for (long i = 0; i < (long)WIDTH * HEIGHT; i++) {
        hist_r[img[i].r]++;
        hist_g[img[i].g]++;
        hist_b[img[i].b]++;
    }
}

/* ================================================================== */
/*  ESCRITURA PPM                                                      */
/* ================================================================== */
static int write_ppm(const char *path, const Pixel *img)
{
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); return -1; }
    fprintf(f, "P6\n%d %d\n255\n", WIDTH, HEIGHT);
    fwrite(img, sizeof(Pixel), (size_t)WIDTH * HEIGHT, f);
    fclose(f);
    return 0;
}

/* ================================================================== */
/*  MAIN                                                               */
/* ================================================================== */
int main(void)
{
    printf("=== Mandelbrot 8K + Gaussiano — Versión SECUENCIAL ===\n");
    printf("Resolución: %d x %d  |  MaxIter: %d  |  Kernel: %dx%d\n\n",
           WIDTH, HEIGHT, MAX_ITER, 2*GAUSS_RADIUS+1, 2*GAUSS_RADIUS+1);

    size_t npix = (size_t)WIDTH * HEIGHT;

    /* Asignar buffers */
    Pixel  *img_mandel = malloc(npix * sizeof(Pixel));
    Pixel  *img_blurred = malloc(npix * sizeof(Pixel));
    int     ksize = 2 * GAUSS_RADIUS + 1;
    double *kern  = malloc((size_t)ksize * ksize * sizeof(double));
    if (!img_mandel || !img_blurred || !kern) {
        fprintf(stderr, "Error: sin memoria.\n"); return 1;
    }

    build_gaussian_kernel(kern, GAUSS_RADIUS, GAUSS_SIGMA);

    /* ── Tarea A ── */
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    task_A_mandelbrot(img_mandel);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double tA = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
    printf("Tarea A (Mandelbrot)  : %.3f s\n", tA);

    /* ── Tarea B ── */
    clock_gettime(CLOCK_MONOTONIC, &t0);
    task_B_gaussian(img_mandel, img_blurred, kern, GAUSS_RADIUS);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double tB = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
    printf("Tarea B (Gaussiano)   : %.3f s\n", tB);

    /* ── Histograma ── */
    long hist_r[256], hist_g[256], hist_b[256];
    clock_gettime(CLOCK_MONOTONIC, &t0);
    compute_histogram(img_blurred, hist_r, hist_g, hist_b);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double tH = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
    printf("Histograma            : %.3f s\n", tH);
    printf("TOTAL                 : %.3f s\n\n", tA + tB + tH);

    /* ── Guardar imágenes ── */
    write_ppm("mandelbrot_8k.ppm",  img_mandel);
    write_ppm("mandelbrot_blur.ppm", img_blurred);
    printf("Imágenes guardadas: mandelbrot_8k.ppm, mandelbrot_blur.ppm\n");

    free(img_mandel); free(img_blurred); free(kern);
    return 0;
}
