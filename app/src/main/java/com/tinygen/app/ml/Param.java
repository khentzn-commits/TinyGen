package com.tinygen.app.ml;

/**
 * A trainable tensor: weights, gradient, Adam moments and an EMA copy.
 * A replica Param (src != null) shares weight and EMA arrays with its source
 * but owns its gradient buffer, so worker threads can accumulate gradients
 * in parallel without copying the model.
 */
public final class Param {
    private static final float[] NONE = new float[0];

    public final int n;
    public final float[] w;
    public final float[] e;
    public final float[] g;
    public final float[] m;
    public final float[] v;

    public Param(int n, Param src) {
        this.n = n;
        this.w = src != null ? src.w : new float[n];
        this.e = src != null ? src.e : new float[n];
        this.g = new float[n];
        this.m = src != null ? NONE : new float[n];
        this.v = src != null ? NONE : new float[n];
    }
}
