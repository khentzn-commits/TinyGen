package com.tinygen.app.ml;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/**
 * Data-parallel trainer: each worker thread owns a replica of the model that
 * shares the weights but accumulates its own gradients. The main thread sums
 * them and applies one Adam step (warmup + cosine learning-rate schedule,
 * gradient clipping, EMA weights).
 */
public final class Trainer {
    public interface Progress {
        void onProgress(int step, float smoothedLoss, float samplesPerSec);
    }

    public interface StopFlag {
        boolean shouldStop();
    }

    public interface Checkpoint {
        void save();
    }

    public static final class Config {
        public final int steps;
        public final int batch;
        public final float lr;
        public final float beta;
        public final boolean flip;
        public final int threads;
        public final float dropCaption;

        public Config(int steps, int batch, float lr, float beta, boolean flip, int threads, float dropCaption) {
            this.steps = steps;
            this.batch = batch;
            this.lr = lr;
            this.beta = beta;
            this.flip = flip;
            this.threads = threads;
            this.dropCaption = dropCaption;
        }
    }

    private final TinyGen model;
    private final List<Sample> data;
    private final Config cfg;

    public Trainer(TinyGen model, List<Sample> data, Config cfg) {
        this.model = model;
        this.data = data;
        this.cfg = cfg;
    }

    /** Returns false if training diverged (non-finite gradients). */
    public boolean run(StopFlag stop, Progress progress, Checkpoint checkpoint) throws Exception {
        if (data.isEmpty()) return true;
        final int nT = Math.max(1, Math.min(8, cfg.threads));
        final List<TinyGen> reps = new ArrayList<>();
        for (int t = 0; t < nT; t++) reps.add(new TinyGen(model.res, 100L + t, model));
        final ExecutorService pool = Executors.newFixedThreadPool(nT);
        try {
            final Random rnd = new Random(System.nanoTime());
            final int[] idx = new int[cfg.batch];
            final int per = (cfg.batch + nT - 1) / nT;
            float smooth = -1f;
            final long t0 = System.nanoTime();
            for (int s = 0; s < cfg.steps; s++) {
                if (stop.shouldStop()) break;
                for (int j = 0; j < idx.length; j++) idx[j] = rnd.nextInt(data.size());
                final List<Callable<Float>> tasks = new ArrayList<>();
                for (int t = 0; t < nT; t++) {
                    final int from = t * per;
                    final int to = Math.min(cfg.batch, from + per);
                    if (from >= to) continue;
                    final TinyGen rep = reps.get(t);
                    tasks.add(() -> rep.trainSlice(data, idx, from, to, cfg.beta, cfg.dropCaption, cfg.flip));
                }
                double total = 0.0;
                for (Future<Float> f : pool.invokeAll(tasks)) total += f.get();
                final float loss = (float) (total / cfg.batch);

                final float warm = Math.min(1f, (s + 1) / 30f);
                final float cosine = 0.1f + 0.9f * 0.5f * (1f + (float) Math.cos(Math.PI * s / Math.max(1, cfg.steps)));
                final float lr = cfg.lr * warm * cosine;
                if (!Float.isFinite(loss) || !model.applyAdam(reps, lr, cfg.batch, 100f, 0.995f)) {
                    return false;
                }
                smooth = smooth < 0f ? loss : 0.95f * smooth + 0.05f * loss;
                if ((s + 1) % 5 == 0 || s == cfg.steps - 1) {
                    float sec = (System.nanoTime() - t0) / 1e9f;
                    progress.onProgress(s + 1, smooth, (s + 1) * (float) cfg.batch / Math.max(sec, 1e-3f));
                }
                if ((s + 1) % 250 == 0) checkpoint.save();
            }
            return true;
        } finally {
            pool.shutdown();
        }
    }
}
