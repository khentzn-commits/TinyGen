package com.tinygen.app.ml;

import java.util.Random;

/** Fully connected layer, row-major weights [nOut][nIn]. */
final class Dense {
    final int nIn;
    final int nOut;
    final Param wp;
    final Param bp;

    Dense(int nIn, int nOut, Dense src) {
        this.nIn = nIn;
        this.nOut = nOut;
        this.wp = new Param(nIn * nOut, src != null ? src.wp : null);
        this.bp = new Param(nOut, src != null ? src.bp : null);
    }

    void init(Random rnd, float gain) {
        float std = (float) (gain * Math.sqrt(1.0 / nIn));
        for (int i = 0; i < wp.n; i++) wp.w[i] = (float) (rnd.nextGaussian() * std);
    }

    void forward(float[] x, float[] out, boolean ema) {
        final float[] w = ema ? wp.e : wp.w;
        final float[] b = ema ? bp.e : bp.w;
        final int n4 = nIn & ~3;
        for (int o = 0; o < nOut; o++) {
            final int base = o * nIn;
            float s0 = 0f, s1 = 0f, s2 = 0f, s3 = 0f;
            int i = 0;
            for (; i < n4; i += 4) {
                s0 += w[base + i] * x[i];
                s1 += w[base + i + 1] * x[i + 1];
                s2 += w[base + i + 2] * x[i + 2];
                s3 += w[base + i + 3] * x[i + 3];
            }
            for (; i < nIn; i++) s0 += w[base + i] * x[i];
            out[o] = b[o] + ((s0 + s1) + (s2 + s3));
        }
    }

    /** Accumulates gradients; dIn (optional) receives d/dx for inputs >= dInFrom. */
    void backward(float[] x, float[] dOut, float[] dIn, int dInFrom) {
        final float[] w = wp.w;
        final float[] gw = wp.g;
        final float[] gb = bp.g;
        for (int o = 0; o < nOut; o++) {
            final float g = dOut[o];
            if (g == 0f) continue;
            gb[o] += g;
            final int base = o * nIn;
            for (int i = 0; i < nIn; i++) gw[base + i] += g * x[i];
            if (dIn != null) {
                for (int i = dInFrom; i < nIn; i++) dIn[i] += g * w[base + i];
            }
        }
    }
}
