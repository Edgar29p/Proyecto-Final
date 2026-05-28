# ============================================================
#  Makefile — Proyecto Mandelbrot 8K con OpenMP
# ============================================================
CC      = gcc
CFLAGS  = -O3 -march=native -std=c99
OMPF    = -fopenmp
VECF    = -fopt-info-vec-optimized   # muestra bucles vectorizados
LIBS    = -lm
SRCDIR  = src
RESDIR  = results

TARGETS = 01_sequential 02_parallel_ai_baseline 03_schedulers \
          04_sync_falsesharing 05_spmd_vector

.PHONY: all clean results_dir bench report

all: results_dir $(TARGETS)

results_dir:
	mkdir -p $(RESDIR)

01_sequential: $(SRCDIR)/01_sequential.c
	$(CC) $(CFLAGS) $< -o $@ $(LIBS)

02_parallel_ai_baseline: $(SRCDIR)/02_parallel_ai_baseline.c
	$(CC) $(CFLAGS) $(OMPF) $< -o $@ $(LIBS)

03_schedulers: $(SRCDIR)/03_schedulers.c
	$(CC) $(CFLAGS) $(OMPF) $< -o $@ $(LIBS)

04_sync_falsesharing: $(SRCDIR)/04_sync_falsesharing.c
	$(CC) $(CFLAGS) $(OMPF) $< -o $@ $(LIBS)

# Versión con reporte de vectorización
05_spmd_vector: $(SRCDIR)/05_spmd_vector.c
	$(CC) $(CFLAGS) $(OMPF) $(VECF) $< -o $@ $(LIBS)

# ── Benchmark completo ────────────────────────────────────────
bench: all
	@echo "\n>>> [1/5] Secuencial..."
	./01_sequential
	@echo "\n>>> [2/5] Paralelo IA baseline..."
	./02_parallel_ai_baseline
	@echo "\n>>> [3/5] Schedulers..."
	./03_schedulers
	@echo "\n>>> [4/5] False Sharing..."
	./04_sync_falsesharing
	@echo "\n>>> [5/5] SPMD + Vectorización..."
	./05_spmd_vector

# ── Benchmark con afinidad de hilos ──────────────────────────
bench_affinity: 05_spmd_vector
	OMP_PROC_BIND=close OMP_PLACES=cores ./05_spmd_vector

clean:
	rm -f $(TARGETS) *.ppm $(RESDIR)/*.csv
