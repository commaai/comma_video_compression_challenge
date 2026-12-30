/* The threads. Up to three besides the main one, all looking for work: see work_once in small.h. The main thread helps while it
   has to wait. Who does what never changes a result. */
#ifndef THREADS_H
#define THREADS_H
#include <limits.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <sys/syscall.h>
#include <unistd.h>
#include "common.h"

static int use_avx512;   /* is it worth using 512-bit registers here? Same steps, same bits */

/* How the processor treats numbers next to zero is part of the result: the training of the small networks runs with "next to zero
   is zero", all else without */
static unsigned plain_mode = 0x1f80;
#define TRAINING_MODE (plain_mode | 0x8040)

/* ---- sleeping and waking. Whoever finds no work remembers `changes`, looks once more, and sleeps until it is another number */

static _Atomic uint32_t changes, sleepers;

static void wake_all(void) {
  atomic_fetch_add(&changes, 1);
  if (atomic_load(&sleepers)) syscall(SYS_futex, &changes, FUTEX_WAKE_PRIVATE, 1 << 30, NULL, NULL, 0);
}
static void sleep_since(uint32_t seen) {
  for (int i = 0; i < 300; i++) {   /* news often comes at once */
    if (atomic_load_explicit(&changes, memory_order_acquire) != seen) return;
    _mm_pause();
  }
  atomic_fetch_add(&sleepers, 1);
  if (atomic_load(&changes) == seen) syscall(SYS_futex, &changes, FUTEX_WAIT_PRIVATE, seen, NULL, NULL, 0);
  atomic_fetch_sub(&sleepers, 1);
}
static int take_next(_Atomic long *counter, long end, long *taken) {
  long v = atomic_load_explicit(counter, memory_order_relaxed);
  while (v < end) if (atomic_compare_exchange_weak(counter, &v, v + 1)) { *taken = v; return 1; }
  return 0;
}

/* ---- one job of the main thread, cut into pieces: f(a, 0), f(a, 1) .. f(a, n - 1) */

static struct {
  void (*f)(void *, int);
  void *a;
  _Atomic long next;   /* job number << 32 | pieces << 16 | next piece */
  _Atomic long done;
  _Atomic int on;
} job;

static int do_job_piece(void) {
  if (!atomic_load(&job.on)) return 0;
  long v = atomic_load(&job.next);
  while ((v & 0xffff) < (v >> 16 & 0xffff)) if (atomic_compare_exchange_weak(&job.next, &v, v + 1)) {
    const unsigned mode = _mm_getcsr();
    _mm_setcsr(plain_mode);
    job.f(job.a, (int)(v & 0xffff));
    _mm_setcsr(mode);
    if (atomic_fetch_add(&job.done, 1) + 1 == (v >> 16 & 0xffff)) wake_all();
    return 1;
  }
  return 0;
}
static void run_on_threads(void (*f)(void *, int), void *a, int n) {   /* main thread; returns when all is done */
  static long number = 0;
  atomic_store(&job.on, 0);
  job.f = f;
  job.a = a;
  atomic_store(&job.done, 0);
  number = (number + 1) & 0x3fffffff;
  atomic_store(&job.next, number << 32 | (long)n << 16);
  atomic_store(&job.on, 1);
  wake_all();
  while (do_job_piece());
  for (;;) {
    const uint32_t seen = atomic_load(&changes);
    if (atomic_load(&job.done) >= n) break;
    sleep_since(seen);
  }
  atomic_store(&job.on, 0);
}

static int helpers_wanted(void) {   /* one for each processor we may use, less the main thread's: 1 to 3 */
  enum { MOST = 3 };
  unsigned long mask[16] = {0};
  int n = 0;
  if (syscall(SYS_sched_getaffinity, 0, sizeof mask, mask) > 0) {
    for (int i = 0; i < 16; i++) n += __builtin_popcountl(mask[i]);
    n--;
  } else n = MOST;
  return n < 1 ? 1 : n > MOST ? MOST : n;
}
#endif
